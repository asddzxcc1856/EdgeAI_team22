# Strategies toward ~200x KV compression (literature review, 2026-12-12)

Scope: literature and code survey (2023–2026) plus one CPU-only rate-distortion calculation on our
calibration statistics (`calib/stats.pt`). No GPU experiments. Setting: Qwen3-8B, 4k–16k contexts, the grader
is query-agnostic, decompress cannot use model weights (assets ≤ 100 MiB allowed), and the score is relative
to the uncompressed run with 95 as the pass mark. The hard tasks are RULER qa_1/qa_2, cwe/fwe, multikey/multivalue,
and LongBench QA.

## 0. Budget arithmetic (why 200x is hard)

200x = 16/200 = **0.080 bits per original element** (K and V together). With a kept fraction `f` of
(layer, head, token) entries and `b` bits per kept dimension (all overhead included):

| keep f | bits/kept dim for 200x | for 100x |
|---|---|---|
| 16% | 0.50 | 1.00 |
| 12.5% | 0.64 | 1.28 |
| 10% | 0.80 | 1.60 |
| 8% | 1.00 | 2.00 |
| 6.4% | 1.25 | 2.50 |

- Our measured floor is about 1.25 bits/dim with scalar Lloyd-Max coding, and 16% keep at that rate already
  loses about 13 points on the hard tasks (grader 87 at 64x). Reaching 200x therefore needs roughly
  **2x from coding efficiency and 2x from keeping fewer entries at equal quality, or the equivalent mix.**
- Index overhead: a raw 1-bit mask per (layer, head, token) costs 1/256 = 0.0039 bits/element (5% of the 200x
  budget). Entropy-coded at f = 10%, it costs H(0.1) = 0.47 bits per entry, about 0.0018 bits/element.
- External reference point: Qwen3-8B RULER-16k with full-precision KVzip eviction (kvpress, from the KV² paper)
  scores 92.6 at 25% keep, 78.3 at 10%, and 39.1 at 5% (full cache 93.0). At 10% keep, qa_1 is 59.8 vs 75.6,
  qa_2 52.4 vs 58.0, cwe 50.4 vs 83.0, and mk3 49.2 vs 99.6. **Plain KVzip eviction is not near-lossless on the
  hard tasks below ~15–20%, even before any quantization.** Our coding loss stacks on top of this.

Conclusion: no single published method reaches 200x near-lossless on information-dense retrieval and aggregation
tasks. The realistic route stacks (a) better use of the kept entries (attention-matching refit), (b)
near-entropy coding with fractional bit allocation, and (c) better query-agnostic selection on aggregation tasks.
A defensible target is roughly 100–130x at ≥95; 200x needs every component to work.

## 1. Methods surveyed

Columns: what it is · headline claim · how to read the claim · query-agnostic? · decode without model weights? · fit to our pipeline.

### 1.1 Token compaction / eviction (query-agnostic)

**Attention Matching (AM): "Fast KV Compaction via Attention Matching"**, Zweiger, Fu, Guo, Kim (MIT), arXiv
[2602.16284](https://arxiv.org/abs/2602.16284), ICML 2026. *Most relevant find.*
- Mechanism: per KV head, replace (K, V) by (C_k, β, C_v) so that **attention output and attention mass** match
  over a set of reference queries.
  - C_k is a subset of the original keys, chosen by RMS of attention (fast) or by OMP.
  - β is a per-kept-key log-weight fit by NNLS (w = exp β ≥ 0, clamped to [−3, 3]) so that the summed exp-logits
    (the mass) match.
  - C_v is fit by ordinary least squares: C_v = (XᵀX)⁻¹XᵀY, where X is the compacted softmax including β and Y is
    the original attention output. All steps are closed form.
  - Reference queries come from **repeat-prefill** (KVzip's "repeat the context"), from self-study prompts, or even
    random Gaussian vectors. All are question-independent. They use up to 50k queries per KV head.
  - Nonuniform per-head budgets are precomputed once per model. In the ablation, nonuniform budgets matter most.
- Results:
  - RULER, Llama-3.1-8B: 5% cache gives AM 83.3 vs KVzip 46.6; 12.5% gives AM 95.1 vs KVzip 92.3; full is 95.7.
  - RULER, Qwen3-4B: 5% gives 52.8 vs 43.9; 12.5% gives 90.2 vs 89.1; full is 93.9. *The gain is much smaller on
    Qwen.*
  - LongBench-v2 subset, Qwen3-4B-Instruct: 10% gives 70.2 vs full 72.3; 5% gives 66.0.
  - Runtime on a 60k context (Gemma-3-12B, H200): repeat-prefill 8 s, highest-attention selection 3 s, β by NNLS
    2.2 s, values by LS 1.8 s.
- Caveats:
  - Retained entries are stored in bf16; AM never quantizes. Ratios are token fractions.
  - β needs an additive logit bias, which the grader's attention does not support (see §2.1 for two workarounds).
  - No per-task RULER breakdown is given, so the gain on cwe/qa specifically is unknown.
- Fit: very good. We already run repeat-prefill for KVzip scores. Value LS refit costs **zero bytes**: it replaces
  V before coding. It can also absorb K quantization error if the refit uses the *decoded* keys.

**KV² ("A Self-Refining KV Cache")**, arXiv [2610.03198](https://arxiv.org/abs/2610.03198), code
[JohannesWesch/KVsquared](https://github.com/JohannesWesch/KVsquared).
- Mechanism:
  - A cheap proxy score (KeyDiff) picks a few "reconstruction query" tokens per 4k chunk.
  - Those tokens are re-fed after the cache (positions continue), and each cached position is scored by the max
    attention it gets from them.
  - The method is question-agnostic.
- Qwen3-8B, RULER-16k, per task (cwe / fwe / mk1 / mk2 / mk3 / qa1 / qa2, avg):

  | Budget | Method | cwe | fwe | mk1 | mk2 | mk3 | qa1 | qa2 | avg |
  |---|---|---|---|---|---|---|---|---|---|
  | 100% | full | 83.0 | 94.0 | 99.6 | 100 | 99.6 | 75.6 | 58.0 | 93.0 |
  | 10% | KVzip | 50.4 | 93.7 | 68.6 | 70.2 | 49.2 | 59.8 | 52.4 | 78.3 |
  | 10% | KV² | 80.2 | 93.3 | 98.0 | 40.6 | 2.6 | 37.6 | 39.0 | 76.2 |
  | 5% | KVzip | 3.1 | 67.7 | 36.0 | 10.2 | 0.2 | 31.6 | 29.6 | 39.1 |
  | 5% | KV² | 69.2 | 92.3 | 94.2 | 4.4 | 0.2 | 28.4 | 29.2 | 70.4 |
- Lesson: the two scorers fail on *different* tasks. **KV² keeps the aggregation tokens (cwe) and single-key
  needles that KVzip drops; KVzip keeps qa and mk2/mk3.** A union or mixture of the two scores is a cheap
  experiment aimed directly at our cwe losses.

**KVzip** ([2505.23416](https://arxiv.org/abs/2505.23416), NeurIPS 2025 oral) is our current scorer. It claims
3–4x reduction with negligible loss, i.e. a 25–30% budget. **Fast KVzip** ([2601.17668](https://arxiv.org/abs/2601.17668))
and **KVzap** ([2601.07891](https://arxiv.org/abs/2601.07891)) are trained approximations that buy speed, not
quality. They are not useful to us.

**Expected Attention** ([2510.00636](https://arxiv.org/abs/2510.00636), NVIDIA kvpress) scores keys in closed form
under a Gaussian model of future queries. It is weaker than KVzip at 10% on Qwen3-8B (avg 62.8). It is decent on
fwe/mq/mv but poor on cwe (35.4).

**Compactor** ([2507.08143](https://arxiv.org/abs/2507.08143)) uses leverage scores plus attention. It reaches 59.5%
of baseline at 10% retention on RULER, worse than KVzip.

**KeyDiff** (diversity-based) is weak alone but is the proxy inside KV².

**KVSculpt** ([2603.27819](https://arxiv.org/abs/2603.27819)) optimizes free-form keys with L-BFGS and refits values
by LS. On Qwen2.5-1.5B at 2k context, KL is 3.5–4x lower than select-plus-LS-fit. The scale is tiny and the
optimizer iterative. It confirms that "select + LS value fit" is the standard strong baseline and that per-head
difficulty varies up to 467x.

**Cartridges** (self-study plus prefix training) takes about 5 GPU-hours per context. Out.

**KV-Distill** ([2503.10337](https://arxiv.org/abs/2503.10337)) trains a LoRA compressor per model. Claims of
"100–1000x" are for coherent generation, not exact extraction. It needs training infrastructure, so it is out for
this hackathon.

**Token merging (CaM, D2O, KVMerger [2407.08454](https://arxiv.org/abs/2407.08454))** merges to-be-evicted
states into kept ones by cosine or Gaussian-kernel weights. Results are only at 35–50% budgets on Llama-2. AM
reports beating KVMerger. LS refit is the principled version of value merging, so there is no reason to implement
these separately.

**RDKV** ([2605.08317](https://arxiv.org/abs/2605.08317)) does joint eviction and quantization by reverse
water-filling over bit-widths {0, 2, 4, 8, 16}. It reports "2.48% cache, 97.8% of LongBench". *Skeptical:* the
weights come from a SnapKV observation window (last 32 prompt queries), so it is query-aware in our sense, and
metadata accounting is unclear. Its ablation (quant-only 39.1, evict-only 42.5, tri-state 46.9, joint 47.4) is
consistent with our own "evict plus low-bit" finding. ReST-KV, ARKV, and HqeKV are similar hybrids at ≤16x.

### 1.2 Quantization and coding of the kept vectors

**KVTC**, Staniszewski & Łańcucki (NVIDIA), [2511.01815](https://arxiv.org/abs/2511.01815), ICLR 2026.
- Mechanism: calibrated PCA (cross-head), DP bit allocation, and DEFLATE (nvCOMP) entropy coding.
- Claim: about 20x within 1 point, and 40x+ for some uses. This is what our teammate's 12.4x / 99.9 submission
  implements.
- No eviction (sink plus recent window stay in bf16). It shows DEFLATE gives a real gain *when the quantizer
  output is skewed*, i.e. when allocation produces low-entropy symbols.

**CommVQ** ([2506.18879](https://arxiv.org/abs/2506.18879), ICML 2025, code
[UMass-Embodied-AGI/CommVQ](https://github.com/UMass-Embodied-AGI/CommVQ)).
- Mechanism: additive or residual VQ per token vector, with a learned small encoder (Gumbel-softmax MLP).
  - The V codebook is 1024 or 2048 entries over the 1024-d (all heads) vector.
  - The K codebook is RoPE-commutative over 2-d subspaces, with R residual stages of 64-level codes shared by
    groups of 64 sub-vectors.
- Results on LLaMA-3.1-8B (1.03 bit / 2 bit vs fp16):

  | Benchmark | fp16 | 2-bit | 1-bit |
  |---|---|---|---|
  | LongBench avg | 48.05 | 47.98 | 44.94 |
  | InfiniteBench avg | 48.67 | 42.75 | 36.76 |
  | GSM8K | 76.27 | 76.04 | 66.57 |
  | InfiniteBench kv_retrieval | 55.2 | – | 0.0 |

- Bits count codes only; codebooks (about 5 MB fp16) are excluded. No RULER, no Qwen.
- Verdict: **at about 1 bit/dim, even learned VQ is clearly lossy on retrieval.** Not a path to sub-1-bit on
  its own. The useful pieces are joint coding of the 1024-d vector (cross-head) and decode by codebook
  matmul, which is fine for assets.

**Coupled Quantization (CQ), "KV Cache is 1 Bit Per Channel"** ([2405.03917](https://arxiv.org/abs/2405.03917),
NeurIPS 2024).
- Mechanism: k-means centroids over groups of c contiguous channels (e.g. 8 channels × 8 bits = 1 bit/ch),
  Fisher-weighted, learned offline.
- Results: LLaMA-7B WikiText-2 perplexity is 8.09 at 1 bit vs 5.68 fp16; with a 128-token fp16 window it is
  +0.3 perplexity. These are perplexity results only.
- Verdict: same lesson as CommVQ. Our PCA-plus-water-filling already captures most of the inter-channel gain
  that CQ gets from coupling.

**AnTKV** ([2506.19505](https://arxiv.org/abs/2506.19505)) uses sub-bit VQ (d32 / 4096 centroids = 0.375 bit,
d16 / 4096 = 0.75 bit) plus about 1% "anchor" tokens in fp16 chosen by an attention-based score. On LLaMA-3-8B
LongBench, 0.375 bit gives 46.2 → 38.1 (82%). Centroids are not counted. **GSRQ** ([2607.01065](https://arxiv.org/abs/2607.01065),
gain-shape residual VQ, ICML 2026) scores 33.5 on LongBench at 1 bit on LLaMA-3-8B, far from lossless.
**NSNQuant** ([2505.18231](https://arxiv.org/abs/2505.18231)) offers calibration-free normalize-Hadamard VQ at
1–2 bits. **FibQuant** ([2605.11478](https://arxiv.org/abs/2605.11478)) is a spherical VQ with fractional rates.
*Takeaway: sub-1-bit on all tokens is lossy everywhere; sub-1-bit average is only viable with eviction.*

**TurboQuant / QJL / PolarQuant** (Google, [2504.19874](https://arxiv.org/abs/2504.19874)) use random rotation
plus near-optimal scalar or 1-bit residual coding. The real operating point is about 2.5–3.5 bits ("3 bits, no
loss" is marketing). Not relevant at our rates. Our calibrated PCA is strictly better than a random rotation.

**Lexico** ([2412.08890](https://arxiv.org/abs/2412.08890), ICML 2025, code
[krafton-ai/lexico](https://github.com/krafton-ai/lexico)) uses OMP sparse coding over a universal 4096-atom
dictionary with 8-bit coefficients. It keeps 90–95% performance at 15–25% memory (4–6.7x), and the cost per
nonzero is about 12+8 bits. At our rates, sparse coding over a universal dictionary is less efficient than PCA
plus entropy-coded scalars. Not useful except as evidence that the KV lies near a union of subspaces.

**AQUA-KV** ([2501.19392](https://arxiv.org/abs/2501.19392), ICML 2025, code
[goodevening13/aquakv](https://github.com/goodevening13/aquakv)) uses linear predictors from the previous
layer's K (and the current K → V) and quantizes only the residual with HIGGS VQ. It is near-lossless at
2–2.5 bits on Llama-3. The predictors are small matrices (fine for assets; decode is sequential over layers).
- The catch for us: it needs the **same token kept in adjacent layers**. With per-(layer, head) eviction, the
  prediction is available only where kept sets overlap.
- Also, K → V prediction within a layer is cheap and always available, since the same entry is kept for K and V.
- Gains at about 2 bits are about 0.5 bit. At 1 bit the residual energy fraction matters more, so this is worth
  measuring offline.

**CacheGen** ([2310.07240](https://arxiv.org/abs/2310.07240)) uses delta-to-anchor-token coding plus per-channel
arithmetic coding. It reaches 3.5–4.3x vs 8-bit (about 2 bits/elem). The token-delta idea is weak for evicted,
sparse token sets. Its useful part is the arithmetic coding.

### 1.3 Low-rank and cross-layer

**Palu** ([2407.21118](https://arxiv.org/abs/2407.21118)) uses a low-rank latent from SVD of W_k/W_v plus
quantization: 11.4x at 2 bits with +0.6 perplexity. **Eigen Attention** is similar. Both are equivalent to our
fixed PCA basis.

**xKV** ([2503.18893](https://arxiv.org/abs/2503.18893), ICML 2026) uses a shared SVD basis across groups of
layers. It reaches 6.8–8x on RULER with ≤3% loss and needs aligned tokens across layers.

**MiniCache** ([2405.14366](https://arxiv.org/abs/2405.14366)) uses SLERP merging of adjacent layers: 1.53x
alone, 5x with 4-bit.

None of these gives more than about 2x on top of what we have, and all require the same tokens across layers or
heads, which conflicts with per-head eviction (we already measured the union cost: 56% vs 16%).

MLA conversion (TransMLA, MHA2MLA) needs fine-tuning, and CLA / Transformer-FSQ ([2611.09598](https://arxiv.org/abs/2611.09598),
12–97.5x on RULER) change the architecture. All of these are inapplicable because the grader uses unmodified
Qwen3-8B.

## 2. Ideas specific to our grader

### 2.1 How to realize AM's β (logit bias) through the grader's interface

decompress returns per-layer (K, V, mask) with any L ≤ seq_len and a per-head bool mask. Generated tokens continue
at the original positions.
1. **Duplication.** Emit a kept entry m times, which adds log m to its logit exactly. This costs nothing in bytes
   (store small integer multiplicities, entropy-coded) and only needs Σm ≤ seq_len per head, which is easy at
   ≤ 16% keep. It only gives β ≥ 0 in log-integer steps. Fit w by NNLS, round to integers ≥ 1, then refit V by LS
   given the rounded w; the LS absorbs the rounding error.
2. **Key shift along a "constant-logit" direction.** For each KV head, find u (restricted to the slowest RoPE
   pairs, which barely rotate over 16k positions at θ = 1e6) such that q·u ≈ const over calibration queries of
   its 4 query heads. Then k_j + (β_j·√d / c)·u adds about β_j to the logit. This allows fractional and negative
   β.
   - It works only if q·u has low relative variance. That is plausible for Qwen, whose queries carry large,
     nearly constant low-frequency components (the attention-sink mechanism), but it must be measured.
   - β then costs about 2–3 bits per kept entry, roughly 0.01 bits/element, which is 12% of a 200x budget.
     Duplication is cheaper.
3. **No β, LS value refit only.** This costs nothing. It still helps output matching but leaves mass mismatched:
   with evicted context, the question and answer tokens get relatively more attention. Try this first as the
   zero-risk variant.

### 2.2 Quantization-aware refit

Fit V by LS using the **decoded (quantized) keys** and the multiplicities, then quantize V. This turns part of
the K error into a V correction at no rate cost. Optionally do one more pass: quantize V, re-solve β with NNLS.
Reference queries: the repeat-prefill queries already computed for KVzip. Capture post-RoPE Q per layer with the
`observe_prefill` hook or a forward hook during the teacher-forced pass, and subsample to about 8–16k queries per
KV head to keep XᵀX solves cheap: (t × t) with t ≈ keep·seq_len ≤ 2.6k, 288 heads, well under 5 s on a 5090.

### 2.3 Entropy-coded quantization with fractional allocation (replace integer Lloyd-Max water-filling)

- Our allocator gives each PCA component an integer number of bits {0, 1, 2, …} with a fixed-rate Lloyd-Max
  quantizer. Fixed-rate 1-bit Lloyd-Max gives D = 0.363σ²; the Shannon bound at 1 bit is 0.25σ² (1.6 dB, 0.27
  bit gap).
- More importantly, at average rates around 1 bit/dim, reverse water-filling wants many components at fractional
  rates of 0.1–0.8 bit. Integer allocation either drops them (D = σ²) or overpays them (1 bit).
- An **entropy-coded uniform scalar quantizer with deadzone and centroid reconstruction (ECSQ)** approaches the
  Gaussian RD bound as rate → 0 and lets every component take any fractional rate. Its index entropy is then
  realized with a real entropy coder.
- See §3 for the computed gain on our calibrated spectra.
- Entropy coder options (stdlib-only), measured on 4M i.i.d. symbols on this machine:

  | Source entropy | lzma raw preset 0 | lzma raw preset 6 | zlib -9 | bz2 -9 |
  |---|---|---|---|---|
  | 0.224 bit | 0.386 | 0.332 | 0.336 | 0.256 |
  | 0.569 bit | 0.987 | 0.682 | 0.782 | 0.699 |
  | 1.695 bit | 2.422 | 1.908 | 2.090 | 2.091 |

  - Stdlib compressors waste 12–70% over entropy on these sources. **A static-model interleaved rANS written in
    torch** gets within about 1% of entropy.
  - Design: frequencies per (component, bit-level) class from a parametric Gaussian table, so no table needs to
    be transmitted; thousands of parallel streams; 32-bit state with 16-bit renormalization (at most one 16-bit
    word per step).
  - Cost: about 1–2 s of encode/decode on the GPU for about 10–20M symbols. This is the same design as DietGPU and
    nvCOMP ANS. About 150 lines.
- Cheaper fallback: ECSQ indices → bz2 (good at very low entropy) per component class.

### 2.4 Selection mixing for aggregation tasks

KV²'s table shows KVzip's weak spots (cwe, mk1, mq/mv at low budget) are exactly where a diversity or proxy-query
scorer is strong. Mix normalized scores, e.g. rank-union with 70% of the budget by KVzip and 30% by KV²-style
"max attention from re-fed high-KeyDiff tokens". KV²'s extra pass re-feeds only about f·n tokens, which is cheap.
Aggregation-specific bonus: AM's mass matching (β) is what lets one kept occurrence of a repeated word stand in
for many evicted copies. That is the mechanism cwe/fwe need, and plain eviction lacks it.

## 3. Calibrated rate-distortion estimate (CPU, `calib/stats.pt`)

Script: `/tmp/claude-1135000051/s/527550908536/scratchpad/rd_gain.py` (scratch, not in repo).
- Setup: per (layer, head), the spectrum of K covariance in the query-weighted metric (SQQ) and of V covariance in
  the W_oᵀW_o metric. Fixed per-head budgets, as in our pipeline.
- Compared: (A) greedy integer Lloyd-Max allocation (current), (B) ECSQ with Lagrangian fractional allocation,
  (C) Shannon reverse water-filling.
- Output: distortion relative to total metric energy, and the rate B needs to match A's distortion.

Operational curves for a unit Gaussian (MSE):

| rate (bit) | fixed-rate Lloyd-Max | ECSQ (deadzone, entropy-coded) | Shannon |
|---|---|---|---|
| 0.25 | – | 0.790 | 0.707 |
| 0.5 | – | 0.617 | 0.500 |
| 1 | 0.363 | 0.348 | 0.250 |
| 2 | 0.118 | 0.089 | 0.0625 |
| 3 | 0.0345 | 0.0222 | 0.0156 |

Calibrated spectra. Values are relative distortion in the coding metric; "ECSQ rate" is the rate ECSQ needs to
match LM-int's distortion.

| avg rate (bit/dim) | K LM-int | K ECSQ | K Shannon | K ECSQ rate | V LM-int | V ECSQ | V Shannon | V ECSQ rate |
|---|---|---|---|---|---|---|---|---|
| 0.5 | −10.60 dB | −11.11 | −11.88 | 0.446 (−11%) | −3.48 | −3.74 | −4.44 | 0.452 (−10%) |
| 0.75 | −12.55 | −13.17 | −14.11 | 0.670 (−11%) | −4.64 | −5.01 | −5.98 | 0.677 (−10%) |
| 1.0 | −14.24 | −14.99 | −16.09 | 0.895 (−11%) | −5.78 | −6.28 | −7.49 | 0.902 (−10%) |
| 1.25 | −15.82 | −16.72 | −17.94 | 1.118 (−11%) | −6.95 | −7.62 | −9.00 | 1.126 (−10%) |
| 1.5 | −17.33 | −18.41 | −19.71 | 1.339 (−11%) | −8.15 | −9.03 | −10.50 | 1.346 (−10%) |
| 2.0 | −20.27 | −21.70 | −23.10 | 1.781 (−11%) | −10.61 | −11.99 | −13.52 | 1.769 (−12%) |

Reading:
- **ECSQ with fractional allocation and an ideal entropy coder saves about 10–11% rate at equal distortion,
  for both K and V.** That is real, but it is not a 2x.
- The Shannon bound (the limit for any VQ, TCQ, or learned codec at these dimensions) would save about **23%
  (K) / 27% (V)** at 1.25 bits. Interpolating: K reaches −15.8 dB at about 0.97 bit, V reaches −6.95 dB at about
  0.91 bit.
- So **the ceiling for "better quantization of the same kept vectors in the same per-head PCA basis" is about
  1.3x.** Fancy VQ (CommVQ, CQ, AnTKV, GSRQ) can at most close the gap between the ECSQ and Shannon columns. That
  is consistent with the literature, where nobody is near-lossless at about 1 bit/dim.
- The remaining factor toward 200x must come from **fewer or better-used kept entries** (§2.1–2.2, 2.4) and from
  **redundancy the per-head marginal model does not see**: cross-head correlation on overlapping tokens,
  K → V prediction, and cross-layer prediction.
- V is the harder half: its spectrum is flat (top component 8% of energy vs 44% for K), and at 1.25 bits V is
  only −7 dB, about 20% relative error. V is also exactly what the AM least-squares refit re-optimizes.
- Caveats:
  - Calibration spectra, not those of the kept (high-attention) tokens.
  - Per-head budgets fixed as in the pipeline.
  - ECSQ grid: 7 deadzone widths × 120 step sizes, so the ECSQ column is slightly pessimistic.

## 4. Ranked shortlist of experiments

Baseline: KVzip top-16% plus per-head PCA plus integer Lloyd-Max at about 1.25–1.5 bit/dim gives 64x and 87 on the
grader. The rate savings below are at equal quality and roughly multiplicative.

**1. Attention-matching refit of the kept entries (LS values on *decoded* keys, plus mass via duplication).**
- Steps:
  1. Capture repeat-prefill queries (already computed for KVzip scores).
  2. Per KV head, choose keys as now and quantize K.
  3. Fit w = exp β by NNLS on mass, round to integer multiplicities m ≥ 1, and emit each entry m times in
     decompress (Σm ≤ seq_len).
  4. Solve V by (ridge-)LS against the full-cache attention outputs using the decoded K and m.
  5. Quantize V.

  Start with the zero-byte variant (LS V only, m = 1), then add multiplicities (entropy-coded small integers).
- Evidence: AM vs KVzip on RULER, Llama-3.1-8B: 83.3 vs 46.6 at 5%, 95.1 vs 92.3 at 12.5%. Qwen3-4B: 90.2 vs 89.1
  at 12.5%. KVSculpt: select+LS-fit is a strong baseline.
- Expected: keep 16% → about 10–12% at equal quality (**−25–35% rate**), and possibly a lower bit floor because LS
  absorbs K error. This is the only item that also *raises quality at the current rate*, which is what we need
  first (87 → 95).
- Main risks:
  - On Qwen the published gain is small at 12.5%.
  - LS-fitted V can have inflated norms that quantize worse; use ridge and fit in the PCA coordinates.
  - Duplication only gives β ≥ 0 in log-integer steps.
  - Extra compress time: XᵀX solves for 288 heads, a few seconds.
- Code: [adamzweiger/compaction](https://github.com/adamzweiger/compaction) (linked from the paper; not inspected).

**2. Hybrid query-agnostic selection: KVzip ∪ KV²-style proxy-query scores.**
- Re-feed the top-KeyDiff tokens per 4k chunk after the cache and score by max attention. Give a fixed share
  (e.g. 25–35%) of the budget to the best entries not already kept by KVzip.
- Evidence: on Qwen3-8B RULER-16k at 10%, KV² cwe is 80.2 vs KVzip 50.4 and mk1 98.0 vs 68.6, while KVzip wins
  qa and mk2/mk3. Their failures are complementary.
- Expected: recovers cwe/fwe at the same rate; indirectly about **−10–20%** keep at equal quality.
- Risk: dilutes the qa/mk3 budget; needs a hard-proxy sweep; one extra short forward pass of about 1–2 s.

**3. ECSQ (deadzone uniform plus centroid reconstruction) with Lagrangian fractional allocation, coded with a
torch rANS.**
- Expected: **−10–11% rate** at equal distortion (computed in §3, K and V).
- Risks: engineering (rANS encode and decode in torch, about 150 lines); stdlib lzma/zlib/bz2 lose 12–70% of
  the gain, so a real ANS is required.
- The gain is certain but small. Do it after 1–2.

**4. Exploit cross-head, K → V, and cross-layer redundancy only where it is free (conditional coding).**
- Per layer, code heads in order. For an entry whose token is also kept in an already-decoded head, code the
  residual after a calibrated linear prediction from the co-located decoded entries; otherwise code standalone.
- Also predict V from the same entry's decoded K (always available, AQUA-KV-style).
- Evidence:
  - Full-overlap cross-head gain is 3.6 dB (K) / 3 dB (V), measured locally.
  - At 16% per head with a 56% union, each kept token is kept in about 2.3 heads on average, so roughly half of
    all entries have a decoded partner.
  - AQUA-KV gets about 0.5 bit at about 2 bits from layer and K → V predictors.
- Expected: **−10–20%**, but measure the conditional-variance reduction offline first using `calib/stats_crosshead.pt`.
- Risk: the gain shrinks at about 1 bit because prediction from *quantized* partners is noisy; complexity.

**5. (Long shot) True β via a "constant-logit" key direction, and OMP key selection.**
- Fit u on the slow RoPE pairs so q·u ≈ const for the 4 query heads; this allows fractional or negative β.
- OMP selection is about 10x slower than highest-attention selection in AM, but better at very high compaction.
- Only worth it if item 1 shows mass matching matters and duplication is too coarse.

Realistic outlook: 1 + 2 + 3 + 4 stack to roughly 0.45–0.6x of the current rate at equal quality. That turns
the current 64x into **about 105–140x** *if* item 1 also lifts the quality at 64x from 87 to ≥95. **200x at ≥95
on the hard task mix is not supported by any published result:**
- Plain KVzip on Qwen3-8B is already at 78/93 at 10% keep in bf16.
- AM on Qwen3-4B is at 52.8/93.9 at 5%.
- Sub-1-bit VQ without eviction loses ≥15% on LongBench.

Treat 200x as a stretch goal and aim the next grader submissions at about 90–110x with clear margin above 95.

## 5. Selection experiments (2026-12-12, methods/sel)

Context: the KEEP = 0.16 loss on `data/hard.jsonl` comes entirely from token selection. With near-lossless coding
(K_BUDGET = V_BUDGET = 512, capped at 384 bits/vector = 3 bits/dim), KVzip-16% scores the same as sub8. The aim
here is a question-agnostic selection that does clearly better at 12–16% keep.

Code: `methods/sel/compress.py` is a copy of `methods/tc` with extra selection options.
- `SCORER`:
  - `single`: tc's one-pass repeat.
  - `chunk`: official KVzip. Per-2000-token chunk, prompt "Repeat the part of the previous context exactly,
    starting with" plus the 8 previous tokens. The softmax for scoring runs over sink + own chunk + feed only.
  - `chunkg`: chunked, but with the softmax over the whole cache.
- `AGG`: max | mean (sum over reconstruction queries) | mix.
- `KV2_ALPHA`: KV²-style KeyDiff-chosen tokens re-fed after the cache; that share of the budget goes to entries
  not already in KVzip's top.
- `SMOOTH_*`: neighbour smoothing.
- `BUDGET`: global | layer | head.
- `HEAD_W`: calibrated per-(layer, head) multipliers.

Screening tool: `methods/sel/screen.py` / `screen2.py` (script jobs) and `methods/sel/analyze_screen.py`.
- For each hard sample, every selection mask is applied to the *bf16* cache (no quantization).
- The question plus the uncompressed model's own answer (first 48 tokens, from `results/hard_baseline.jsonl`) is
  teacher-forced.
- Reported per variant: excess NLL/token vs the full cache; the share of samples with excess > 0.05 ("bad");
  and the argmax-agreement prefix (full cache: 92%).
- One pass over all 110 samples takes about 25 min per shard and evaluates about 20 masks. It is far less noisy
  than string-match runs.

### 5.1 Screening results (excess NLL ×100 vs full cache, lower = better; 105–110 samples, 16% keep unless noted)

Rounds 1–2 used the first 48 answer tokens; round 3 used 128. Columns: 2wiki / hotpot / passage_retrieval /
cwe / fwe / qa_1 / qa_2 / ALL / bad% / prefix%.

| variant | 2wiki | hotpot | passage | cwe | fwe | qa_1 | qa_2 | ALL | bad | prefix |
|---|---|---|---|---|---|---|---|---|---|---|
| KVzip single-pass (tc) 16% (r2) | 15.6 | 56.2 | 172.4 | 10.1 | 14.3 | 110.5 | 27.2 | 38.4 | 33.6 | 67.6 |
| KVzip single-pass 25% (r2) | 8.9 | 21.9 | 0 | −0.1 | 3.8 | 5.2 | 19.1 | 6.9 | 20.0 | 78.2 |
| **chunked KVzip, local softmax, mean agg (chunk_mean)** (r2) | 9.1 | 15.2 | −0.1 | 4.1 | 26.1 | 35.8 | 18.2 | **13.5** | 26.4 | 79.1 |
| chunk_mean 13% / 10% / 20% (r2) | – | – | – | – | – | – | – | 26.2 / 48.9 / 8.5 | 40.9 / 58.2 / 20.0 | 70.2 / 56.9 / 84.1 |
| chunked KVzip, max agg (official) (r1) | 43.9 | 48.6 | 0 | 8.7 | 22.8 | 105.1 | 30.9 | 28.6 | 35.5 | 68.1 |
| chunked, whole-cache softmax, mean (chunkg_mean) (r2) | 8.3 | 13.9 | −0.1 | 6.6 | 15.0 | 107.1 | 14.9 | 19.2 | 28.2 | 79.8 |
| single-pass, mean agg (r2) | 6.8 | 22.5 | −0.1 | 6.6 | 28.1 | 95.6 | 28.2 | 22.8 | 31.8 | 80.5 |
| KV² only (KeyDiff proxy queries) (r1) | 47.5 | 44.3 | 0.3 | 2.9 | 23.5 | 279.9 | 105.5 | 60.5 | 38.2 | 71.8 |
| single + KV² α = 0.3 / 0.5 / 0.7 (r1) | – | – | – | – | – | – | – | 20.6 / 23.6 / 21.3 | 32.7 / 33.6 / 30.9 | 69.7 / 72.3 / 75.3 |
| chunk_mean + KV² α = 0.3 / 0.5 (r2) | – | – | – | – | – | – | – | 24.8 / 31.7 | 35.5 / 33.6 | 72.9 / 72.1 |
| neighbour smoothing (max r=1 / avg r=2) (r1) | – | – | – | – | – | – | – | 21.3 / 20.4 (chunk max base 28.6) | 36–38 | 57–65 |
| per-layer / per-head equal budgets (r1) | – | – | – | – | – | – | – | 53.5 / 86.3 | 51 / 70 | 66 / 49 |
| calibrated head multipliers (full / ×0.5 / ×0.25) (r2/r3) | – | – | – | – | – | – | – | 106.9 / 18.9 / 21.1 (r3 base 27.5) | 66 / 39 / 44 | 57 / 65 / 65 |
| **union: max percentile rank of single and chunk_sum** (r3) | 18.4 | 8.4 | 0 | 7.5 | 20.6 | 28.4 | 18.9 | **13.2** (base 27.5) | 31.4 (base 40.0) | 72.4 (base 61.1) |
| union single ∪ chunkg_sum / ∪ kv2 / ∪ chunk_sum ∪ kv2 / ∪ chunk_max (r3) | – | – | – | – | – | – | – | 14.7 / 25.1 / 15.8 / 28.5 | 32–42 | 60–71 |

Screening conclusions:
- Two changes to KVzip matter:
  - **Chunked reconstruction with KVzip's local softmax** (sink + own chunk + feed, as in the official code).
  - **Summing** reconstruction attention instead of taking the max.
- Together (chunk_mean) they halve or third the 16% proxy loss, from 38 to 13.5. That is about the level of plain
  KVzip at 20–25%. The gain comes from passage_retrieval (172 → 0), qa_1 (110 → 36), and hotpot (56 → 15).
- KV²-style re-fed KeyDiff tokens, smoothing, per-layer or per-head budgets, and the calibrated head multipliers
  do not help. Union with KV² only helps when the base is single-pass max.
- Calibrated head multipliers, the coordinator's DuoAttention-style idea, were tested as follows:
  - Calibration: 81 fresh RULER/LongBench rows not in dev/test/hard; `methods/sel/calib_heads.py`.
  - Fit: per-head kept counts of top-k(s·w) matched to those of the question+answer-attention oracle at 16%.
  - The fit raised in-sample oracle-mass coverage from 0.51 to 0.63.
  - On the held-out hard set it made things much worse: ALL 38 → 107 in round 2. Shrunk versions are about
    neutral.
  - The oracle shifts budget to early layers (layer 0 wants 41%), which the generation does not reward.
- Caveat: the teacher-forced proxy is blind to RULER **cwe**. There, the score depends on whether the model picks
  the terse "After analyzing the list, the most frequent words are: …" path or the verbose "1. List all the
  words…" path, which runs out of the 120-token budget.

### 5.2 Real runs on data/hard.jsonl (110 samples, qa-split, K = V budget 512, so selection only)

| run | config | ratio | perf | Δ vs KVzip-16 |
|---|---|---|---|---|
| hard_k16b512 (tc KVzip single-pass) | KEEP 0.16 | 32.46 | 85.56 | – |
| hard_sel_singles64 (control) | single-pass + first 64 tokens forced | 31.43 | 84.68 | −0.9 |
| hard_sel_chmean | chunk + mean, KEEP 0.16 | 32.48 | 85.17 | −0.4 (cwe 3.3 → 1.3; qa +2, passage +1) |
| **hard_sel_chmeans64** | **chunk + mean + N_SINK 64, KEEP 0.16** | **31.45** | **90.84** | **+5.3** |
| hard_sel_chmeans64k13 | same, KEEP 0.13 | 38.15 | 86.28 | +0.7 at +18% ratio (multikey_3 6 → 3, multivalue 11.25 → 9.25) |
| **hard_sel_uscs64k13** | **union(single, chunk_sum) + N_SINK 64, KEEP 0.13** | **38.16** | **88.86** | **+3.3 at +18% ratio** |
| hard_sel_chmean20 | chunk + mean, KEEP 0.20 | 26.12 | 88.78 | +3.2 (cwe 2.6) |
| hard_k25b512 (ceiling) | KVzip KEEP 0.25 | 20.97 | 90.70 | +5.1 |
| hard_k35b512 (ceiling) | KVzip KEEP 0.35 | 15.05 | 99.80 | +14.2 |

Per task (sums; baseline / KVzip-16 / chmeans64 / chmeans64-13% / union-13% / KVzip-25%):

| task | baseline | KVzip-16 | chmeans64 | chmeans64-13% | union-13% | KVzip-25% |
|---|---|---|---|---|---|---|
| 2wikimqa | 6 | 5 | 6 | 5 | 5 | 5 |
| hotpotqa | 3 | 2 | 3 | 4 | 1 | 2 |
| passage_retrieval | 8 | 7 | 8 | 8 | 8 | 8 |
| triviaqa | 8 | 8 | 8 | 8 | 8 | 8 |
| cwe | 6.4 | 3.3 | 3.0 | 3.9 | 5.5 | 5.8 |
| fwe | 17 | 16.67 | 16.67 | 15.67 | 16.0 | 17 |
| niah_multikey_3 | 6 | 6 | 6 | 3 | 6 | 6 |
| niah_multivalue | 12 | 11.25 | 11.0 | 9.25 | 10.5 | 11.75 |
| qa_1 | 10 | 7 | 8 | 8 | 8 | 8 |
| qa_2 | 8 | 6 | 7 | 8 | 7 | 5 |

Findings:
- **Winner at 16%: `methods/sel__chmeans64`.** It uses the official-KVzip chunked reconstruction (2000-token chunks,
  "Repeat the part of the previous context exactly, starting with" + 8 previous tokens), softmax restricted to
  sink + own chunk + feed, scores **summed** over reconstruction queries (not max), and the first 64 context tokens
  forced in all heads.
  - Score: 90.8 vs 85.6 for KVzip-16, which matches the KVzip-25% ceiling (90.7) at 1.5x its ratio.
  - It gains on every QA task (2wiki +1, hotpot +1, passage +1, qa_1 +1, qa_2 +1) and is neutral on
    cwe, fwe, and needles.
- The 64 forced leading tokens are needed only by the chunk scorer. Without them, cwe falls from 3.3 to 1.3: the
  model takes the verbose "1. List all the words…" path and runs out of tokens. With single-pass KVzip they change
  nothing (84.7).
  - The diagnostic (`methods/sel/diag_cwe.py`) shows both scorers keep about 32% of the first 64 tokens, but
    chunk_mean puts 2x more budget in layers 0–5 and less in 30–35.
- At 13%, the chunk scorer loses multi-key needles. The **union with single-pass max** (max of the two
  percentile ranks) restores them and recovers cwe: 88.9 at 38.2x, beating KVzip-16 on both quality and ratio.
- Compress time (24 GB worker GPUs, 16k context):

  | method | compress time |
  |---|---|
  | KVzip single-pass | 19.9 s |
  | chmeans64 | 8.3 s (the chunked local softmax is cheaper) |
  | union | 33 s (both passes) |

  Expect roughly half of these on the RTX 5090. The union is the only one near the 60 s budget.
- Did not help: KV²-style KeyDiff re-feeding (alone or mixed), neighbour smoothing, per-layer or per-head equal
  budgets, whole-cache softmax with chunked prompts (worse on qa_1), and calibrated per-head multipliers (see
  §5.1).
- Noise: ±3 points per run. The +5.3 at 16% and the 13% union result are each a single run. Confirm them on
  data/dev+test or the grader before relying on them.

### 5.3 Port to methods/tc (chunk scorer + AM)

- Options were added to `methods/tc/compress.py`, all default OFF (SCORER "kvzip" = previous behaviour):
  - `SCORER="chunk"`, `CHUNK_SZ`, `CHUNK_PREV`, `AGG="max"|"mean"`, `REPEAT_TEXT2`. N_SINK already existed.
  - The chmeans64 recipe is `SCORER="chunk" AGG="mean" N_SINK=64`.
- `_score_chunks` returns AM/REFIT probe queries. It samples N_QCOMP queries across the chunk passes, allocated
  proportionally to each feed's length and spaced linearly within each feed. They keep their true positions
  (S + offset in the chunk feed), and `_am(..., qpos=)` un-rotates them from those positions instead of the old
  linspace.
- Spot check: `tc__chm64` vs `sel__chmeans64` on the first 10 hard ids. Kept fraction and ratio are identical to
  0.01, 9 of 10 predictions are identical, and the sum is 5.47 vs 5.57.
  - The tiny differences come from score ties: sel normalised s/max + 1 in fp32, which merges near-equal low scores.
- AM on top: on 4k contexts, AM val loss goes 0.64 → 0.04 and adds about 8 s (24 GB worker).

Results on hard (110 samples):

| run | keep | bits/vector | ratio | perf | max t_compress at 16k (24 GB worker) |
|---|---|---|---|---|---|
| KVzip (k16b512) | 0.16 | 512 | 32.46 | 85.56 | 24.8 s |
| chunk selection (sel__chmeans64) | 0.16 | 512 | 31.45 | **90.84** | 9.2 s |
| KVzip + AM (tc__am16b512) | 0.16 | 512 | 32.47 | 89.06 | 23.3 s |
| chunk + AM (tc__chm64am16) | 0.16 | 512 | 31.45 | 88.19 | 21.9 s |
| chunk + AM (tc__chm64am12) | 0.12 | 512 | 41.07 | 77.63 | 26.7 s |
| union + sink, no AM (sel__uscs64k13) | 0.13 | 512 | 38.16 | 88.86 | 39 s |
| KVzip + AM (tc__am16b192) | 0.16 | 192 | 63.99 | 80.67 | 26.8 s |
| chunk + AM (tc__chm64am16b192) | 0.16 | 192 | 61.98 | 81.54 | 27.2 s |
| KVzip + AM (tc__am12b192) | 0.12 | 192 | 84.21 | 81.83 | – |

Findings:
- **Not additive.** Chunk selection (+5.3) and AM (+3.5) each help at 16%/b512, but together they give +2.6.
  - On QA tasks, chunk+AM loses the chunk-selection gains: hotpot 3 → 2, qa_1 8 → 7, qa_2 7 → 6.
  - On cwe, AM helps (3.0 → 4.6).
- At b192: chunk+AM is 81.5 vs KVzip+AM 80.7, which is within noise.
- **Chunk selection collapses at 12–13% keep on multi-key needles.** Multikey_3 drops to 2–3 of 6, with or without AM;
  KVzip+AM keeps them.
- So for the low-keep, high-ratio regime, KVzip selection (or the union of KVzip and chunk ranks) is the safer
  base.
- AM probes in chunk mode come from the chunk reconstruction passes, each attending to its own chunk. These may be a
  worse AM training distribution than the single whole-context repeat pass. The direct test (not run) is chunk
  selection + AM probes from the KVzip pass, which costs about 17 s more at 16k.

### 5.4 QA-failure diagnosis (KVzip 16% selection; methods/sel/diag_qa.py → results/sel_diag_qa.jsonl)

Method:
- Covers all 46 QA rows of hard (ruler qa_1, qa_2, hotpot, 2wiki).
- The answer span is the baseline answer (or the ref) located in the context; 41 rows had a match.
- KVzip 16% global top-k mask.
- Attention of question + baseline answer, teacher-forced on the full cache, summed over queries and the group.

| group | n | span kept (entries) | span kept in ≥1 head | median score pct of span | q-attention-weighted span kept | kept in top-16 heads (by q-mass on span) |
|---|---|---|---|---|---|---|
| all | 41 | 0.168 | 0.66 | 0.53 | 0.65 | 0.71 |
| baseline correct | 25 | 0.164 | 0.64 | 0.53 | 0.69 | 0.76 |
| tcpa-16% fails, tc 4-bit (sqb512) correct | 7 | 0.147 | 0.62 | 0.50 | **0.72** | **0.76** |
| tc 4-bit also fails | 3 | 0.135 | 0.57 | 0.50 | 0.60 | 0.69 |

Diagnosis:
- **KVzip does not favour answer spans.** They are kept at the chance rate (16%), with a median score percentile of
  0.5. What it keeps well are the heads the question uses: 70–76% of the question's attention on the span lands
  on kept entries.
- **The tcpa QA losses are mostly coding precision, not selection.**
  - In 7 of the 9 tcpa failures, the span is kept as well as in passing samples, and tc 4-bit (b512) with the
    *same* selection answers correctly.
  - Same-selection runs show the bit-budget effect:

    | sample | b512 | b192 / b136 |
    |---|---|---|
    | hotpot_29 | Karakoram | **Karokoram** |
    | hotpot_107 | Sunflower County | **Sunflower** |
    | hotpot_272 | 2002 Winter Olympics | **2002** |
    | qa_1_1562 | Tancred | **Raimbaud** |
    | qa_2_4468 | Martha Coolidge | **Hugh Jackman** |
    | qa_1_1608 | problem instance | **input string** |

    hotpot is 3/3 at b512 and 0/3 at b192 and b136.
  - The errors are near-copies and wrong-entity retrievals.
  - K precision matters most: tc k30 with K 512 / V 96 bits keeps hotpot 3/3 and qa_1 7. K 96 / V 512 gives
    hotpot 2 and qa_1 4.
- **Real selection misses** are qa_1_1817 ("Los Angeles": q-weighted span kept 0.30) and qa_2_4339. These fail at
  every budget.
- **Score-tiered bits** (`tc__am16t192`: top 4% of entries at 384 bits, the other 12% at 128, average 192; with AM)
  score 81.95 vs 80.67 for flat 192 (`tc__am16b192`), which is noise-level.
  - QA tasks each gain about +1: 2wiki, passage, qa_1, qa_2.
  - cwe goes 1.5 → 0, and hotpot stays 0/3.
  - The answer spans sit at median scores, so they land in the 128-bit tier; tiering by KVzip score does not target
    them.

#### 5.4.1 Fixes at b192 + AM (tc, 16% keep; ref `tc__am16b192` = 80.67 at 64.0x)

| variant | ratio | perf | QA deltas vs ref | max t_compress at 16k |
|---|---|---|---|---|
| score-tiered bits (`tc__am16t192`) | 61.97 | 81.95 | +1 2wiki/passage/qa_1/qa_2, cwe −1.5 | – |
| self-study selection (`tc__am16ssw1b192`, SELFQ_GEN 200, W 1) | 63.98 | 83.08 | hotpot +1, qa_1 −1, cwe +1.2 | 24.2 s |
| **union selection (`tc__un64am16b192`)** | **62.00** | **88.19** | **hotpot +2, passage +2, 2wiki +1, qa_1 +1** | **21.5 s (RTX PRO 6000 Blackwell)** |
| chunk selection + AM, chunk-pass probes (`tc__chm64am16b192`, §5.3) | 61.98 | 81.54 | – | 27.2 s (4090-class) |

The union variant sets `SCORER="union" AGG="mean" N_SINK=64`:
- Score = max of the global percentile ranks of the KVzip max-score and the chunked-KVzip sum-score.
- AM probes come from the KVzip pass.
- Gain: +7.5 points at the same bits, with ratio −3% from the 64 forced sink tokens.
- At b192 this closes most of the gap to tc 4-bit (b512, 90.94).
- Compress at 16k: KVzip pass + chunk pass + AM. Mean 18.2 s and max 21.5 s on an RTX PRO 6000 Blackwell (≈5090);
  expect about 30 s on a 4090.

Contrast with §5.3: chunk selection with probes from the chunk passes was not additive with AM. Taking the AM probes
from the single repeat pass, and keeping the KVzip ranks in the union for the needles, makes them additive.

#### 5.4.2 Per-head bit budgets from a retrieval-head profile (HEAD_BITS)

Calibration (`methods/sel/calib_rheads.py`, script job, args "4 8"):
- 96 fresh rows sampled with `harness/prep_data`, disjoint from dev/test/dev_ap/test_ap/hard:
  - ruler qa_1/qa_2/niah_multikey_2/3/multivalue/multiquery/vt × 3 lengths × 4;
  - LB hotpot/2wiki/trivia/multifieldqa/qasper × 8.
- 79 rows had the gold answer verbatim in the context.
- For each row: teacher-force question + gold answer on the full context cache. r[l, h] = mean over the group's
  queries of the attention mass on the answer span, averaged over rows.
- Output: `methods/sel/rheads.pt` = {"r": float [36, 8], "n": 79, "by_task": {...}}, 288 floats.
- Retrieval mass is concentrated:
  - top (layer, head) pairs: (19,6) .049, (22,5) .045, (29,2) .045, (13,3) .044, (29,3) .044, (24,5) .043, (15,2) .042,
    (21,2) .038;
  - the mean is about 0.006.

Use (tc options `HEAD_BITS="rheads.pt"`, `HB_POW=0.5`, `HB_MIN=0.5`, `HB_MAX=2.5`, `HB_WHICH="k"|"v"|"kv"`):
- m = clamp((r / mean r) ** HB_POW, HB_MIN, HB_MAX).
- Per sample and tier, renormalise m so that sum_h m_h · n_h = sum_h n_h, where n_h is the number of coded
  (kept, non-raw) vectors of head h. Total bits are unchanged.
- Per-head budget b_h = budget · m_h. It replaces the per-layer budget in `_alloc`: water-filling with a
  different number of bits per head, i.e. the top-b_h of that head's 128 × MAXB marginal gains.
- The decoder is unchanged because per-component bit widths are stored.
- **tcpa port.** The same applies wherever tcpa turns a bits-per-vector budget into per-component widths.
  - Multiply the (layer, head) budget by m_h, renormalised by that head's kept count.
  - Ship r (288 floats) in assets.
- Results at b192 + AM, 16% keep, 108 common rows; ref `tc__am16b192` 81.41:

  | variant | perf | per task |
  |---|---|---|
  | K only (`tc__am16hbk192`) | 83.01 | noise |
  | K+V (`tc__am16hbkv192`) | 86.83 | cwe +3.3, hotpot +2, qa_2 +2, fwe +0.7 |
  | | | 2wiki −1, qa_1 −1, multivalue −1.5 |

  - K+V is mixed: positive overall but not a clean QA fix (cwe is the noisiest task).
  - Union selection (§5.4.1) is the cleaner win, 87.90 on the same rows.
  - Union + head bits (`tc__un64am16hbkv192`) and V-only (`tc__am16hbv192`) are running.

#### 5.4.3 Follow-ups (hard, 110)

| run | ratio | perf | vs | max t_compress at 16k |
|---|---|---|---|---|
| tc union 4-bit + SELFQ (`tc__un64am16sqb512`) | 31.46 | **94.14** | `tc__am16sqb512` 90.94 | 34.8 s on RTX 4090 |
| tcpa union 16% b136 (coordinator run) | 88.8 | **91.47** | KVzip 84.42 at 91.6 | – |
| tc HEAD_BITS at b192, no union: v | – | 87.50 | ref 80.67 | – |
| tc HEAD_BITS at b192, no union: kv | – | 85.96 | ref 80.67 | – |
| tc HEAD_BITS at b192, no union: k | – | 82.23 | ref 80.67 | – |
| union + HEAD_BITS kv (`tc__un64am16hbkv192`) | – | 89.89 | union 88.19 | – |

Detail on the 4-bit union run: the gain is mostly cwe (3.0 → 5.7) and passage (+1), with qa_1 −1. Its 34.8 s max is
right at the 35 s target on a 4090; the KVzip and chunk passes plus AM with 1024 SELFQ probes dominate.

Queued next, all at union b192 + AM:
- HB v (`tc__un64am16hbv192`);
- HB v with HB_POW 1 / HB_MAX 4 (`tc__un64am16hbvp1192`);
- HB kv with HB_POW 1 / HB_MAX 4 (`tc__un64am16hbkvp1192`, pending a slot);
- union + AM_SELFQ 1024 (`tc__un64am16sqb192`).

#### 5.4.4 Union + HEAD_BITS / SELFQ combos at b192 + AM (hard, 110; all at 62.0x)

| variant | perf | Δ vs union | per-task notes |
|---|---|---|---|
| union (`tc__un64am16b192`) | 88.19 | – | – |
| **union + HB kv, POW 0.5 / MAX 2.5 (`tc__un64am16hbkv192`)** | **89.89** | +1.7 | hotpot +2, qa_2 +3, 2wiki −1, qa_1 −1, cwe −1.4 |
| union + HB kv, POW 1 / MAX 4 (`tc__un64am16hbkvp1192`) | 88.27 | +0.1 | hotpot +2, qa_2 +3, 2wiki −2, qa_1 −2 |
| union + HB v, POW 0.5 (`tc__un64am16hbv192`) | 86.20 | −2.0 | – |
| union + HB v, POW 1 / MAX 4 (`tc__un64am16hbvp1192`) | 84.79 | −3.4 | – |
| union + AM_SELFQ 1024 (`tc__un64am16sqb192`) | 86.73 | −1.5 | qa_1 −2, qa_2 −1, cwe +1.1 |

Timing note: union + AM_SELFQ 1024 at b192 took a max of 47.3 s (mean 37.0 s) at 16k on an RTX 4090, over the 35 s
target.

Conclusions:
- At b192 on tc, union + HB kv at the mild profile (POW 0.5) is the best combo. All deltas over union alone are
  inside the noise, but the per-task pattern is the same in every HB-kv run (with and without union, both profile
  strengths):
  - gains: hotpot, qa_2 (multi-hop / entity lookup);
  - losses: 2wiki, qa_1.
- Stronger profiles (POW 1, MAX 4) and V-only are worse.
- On tcpc (b136) the coordinator measured HB kv at +7.6 (96.5 vs 88.9), which is consistent with per-head
  reallocation mattering more at lower rates.
- AM_SELFQ does not help at b192 (unlike at 4-bit, +3.2) and pushes compress time over budget. Do not carry it into
  tcpc at b136.
