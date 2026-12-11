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
