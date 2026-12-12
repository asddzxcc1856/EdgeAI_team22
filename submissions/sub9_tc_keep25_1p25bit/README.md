# sub9: KVzip-style selection + learned transform coding (49.7× @ 93.3)

**Official result (2026-12-12):** compression ratio **49.7×**, performance **93.3**. This is just below the 95 pass
threshold. The grader also reported 25.27% of tokens kept on average and 4.3 s for compress + decompress per sample.

**Files:**
- `compress.py`: the whole method, about 26 KB. It is identical to `methods/tc__k25b160/compress.py`.
- `assets.pt`: 38 MB of generic per-(layer, head) transform bases, identical to `methods/tc/assets.pt`. It was built by
  `tools/build_tc_assets.py` from statistics collected on `calib/texts.json`, 96 generic self-written documents that
  share nothing with the benchmark data.

## Idea in one paragraph

The grader compresses a cache built from the **context only**: it gives `compress()` the context and adds the question
afterwards. We confirmed this with the sub10 probe. So we cannot pick tokens by looking at the question. Instead we
(1) keep the 25% of (layer, kv-head, token) entries that matter most for *reconstructing the context*, which is the
KVzip criterion, and (2) store each kept K and V vector at about **1.25 bits per dimension** (160 bits per 128-d vector)
with transform coding. The ratio follows directly: 16 bit / (0.25 × 1.25 bit) ≈ 51×, minus a little side info.

## 1. Selection: query-agnostic importance (KVzip-style)

- `compress()` teacher-forces `"\n\nRepeat the previous context exactly."` plus the context tokens on top of the full
  cache. The forward pass is extra and leaves the cache untouched.
- For every layer, kv-head and context token, the importance score is the maximum attention that any of these
  "reconstruction" queries gives to that token. The maximum is taken over the 4 query heads of each GQA group and over
  query positions.
- A single **global top-k over all layers and heads** keeps 25% of the entries. Each head ends up with its own boolean
  token mask, so dense heads keep many tokens and sparse heads keep few.
- The first 4 tokens are always kept (attention sinks), and so are the last 16. Token 0 is stored raw in bf16.
- The scoring forward pass runs in chunks of 2048 tokens to bound memory.

## 2. Coding: transform coding of the kept vectors

- **K is stored before RoPE.** RoPE is removed from each kept key; its position is known from the mask, and RoPE is
  re-applied on decode. Pre-RoPE keys are far more compressible because their channel statistics don't rotate with
  position.
- **Fixed per-(layer, head) basis** from `assets.pt`:
  - For K: PCA in a *query-energy* metric, so key error is weighted by how much the queries actually see it.
  - For V: PCA in the `W_oᵀW_o` metric, i.e. the error as it appears after the output projection.
  - Each vector becomes `y = F (x − μ)`.
- **Per-sample statistics:** each (layer, head, component) gets a mean and standard deviation, stored in fp16.
- **Bit allocation by greedy water-filling.** A budget of 160 bits per vector is split across the 128 components, so
  high-variance components get up to 8 bits and low-variance ones get 0, in which case the mean is used.
- **Quantization** uses Gaussian **Lloyd-Max** levels per bit width; the codes are bit-packed.
- **Side info:** the per-head token masks (bit-packed), the fp16 means and standard deviations, the bit widths, and the
  raw sink token.

## 3. `decompress()`

Decompress unpacks the codes, maps them to Lloyd levels, rescales, applies the inverse transform, and re-applies RoPE
at each kept position. For each layer it returns the kept entries packed per head, padded to the largest per-head
count, plus a per-head validity mask (the grader's per-head eviction format). It uses only `assets.pt`, not the model
weights.

## Settings

| setting | value |
|---|---|
| `KEEP` | 0.25 |
| `K_BUDGET`, `V_BUDGET` | 160 bits per kept vector (1.25 bit/dim) |
| `N_SINK`, `KEEP_LAST`, `N_RAW` | 4, 16, 1 |
| `MAXB` | 8 bits max per component |
| `REPEAT_TEXT` | `"\n\nRepeat the previous context exactly."` |

## What limits it

- At this ratio almost all of the loss comes from **evicting tokens**, not from quantization. On our local "hard" set,
  the same 25% keep scores 90.7 with 4-bit coding and 89.8 with 1.25-bit coding.
- Both K and V need at least about 1.25 bit/dim. Going lower makes quality collapse quickly.
- Local hard-set → grader calibration: 78.1 → 87.0 (sub8), 89.8 → 93.3 (this one), 94.8 → 99.9 (teammate v2).

Newer work, not part of this submission, is logged in `PROGRESS.md`: attention-matching compaction of the kept K/V,
entropy coding with cross-head prediction (`methods/tcpa`), and about 90× at 100.5 on the dev set.

## References

- **KVzip:** J.-H. Kim et al., *KVzip: Query-Agnostic KV Cache Compression with Context Reconstruction*, NeurIPS 2025,
  arXiv:2505.23416. Source of the context-reconstruction importance score.
- **KVQuant:** C. Hooper et al., *KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization*,
  arXiv:2401.18079. Source of pre-RoPE key quantization.
- **StreamingLLM:** G. Xiao et al., *Efficient Streaming Language Models with Attention Sinks*, arXiv:2309.17453.
  Source of always keeping the first tokens.
- **RoFormer:** J. Su et al., *RoFormer: Enhanced Transformer with Rotary Position Embedding*, arXiv:2104.09864. RoPE
  removal and re-application.
- **Lloyd-Max quantizer:** S. P. Lloyd, *Least Squares Quantization in PCM*, IEEE Trans. IT 1982; J. Max, *Quantizing
  for Minimum Distortion*, IRE Trans. IT 1960.
- **Transform coding and bit allocation:** J. J. Y. Huang and P. M. Schultheiss, *Block Quantization of Correlated
  Gaussian Random Variables*, IEEE Trans. Commun. Syst. 1963. Reverse water-filling: T. Cover and J. Thomas,
  *Elements of Information Theory*, ch. 10.
