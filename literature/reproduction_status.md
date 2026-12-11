# Reproduction Status

Official repos cloned (shallow-pinned) under `methods/upstream/<name>/` via `scripts/fetch_upstream.sh` (gitignored; URL+commit tracked in `methods/upstream/repos.tsv` / `pins.tsv`).
URL provenance: *HF papers API* = repo linked from the paper's Hugging Face papers page; *git ls-remote*/*GitHub search* = author org / name match (not yet cross-checked against the paper PDF).
Classification per Agent.md 8.3. `Not started` = repo cloned, no adaptation yet. Own rewrites in `methods/lib` are **Adapted/Partial, not official** and are reported separately.

| name | paper | repo | commit | url provenance | classification |
|---|---|---|---|---|---|
| kivi | KIVI (arXiv 2402.02750) | https://github.com/jy-yuan/KIVI | `876b4d2d08` | HF papers API | Not started |
| kvquant | KVQuant (arXiv 2401.18079) | https://github.com/SqueezeAILab/KVQuant | `57a238357f` | git ls-remote (author org) | Not started |
| gear | GEAR (arXiv 2403.05527) | https://github.com/opengear-project/GEAR | `efe0bfe2b5` | git ls-remote (author org) | Not started |
| snapkv | SnapKV (arXiv 2404.14469) | https://github.com/FasterDecoding/SnapKV | `e216ddc84c` | HF papers API | Not started |
| kvcache-factory | PyramidKV (arXiv 2406.02069); also SnapKV/H2O/StreamingLLM/CAM impls | https://github.com/Zefan-Cai/KVCache-Factory | `68cd9551a6` | HF papers API | Not started |
| h2o | H2O (arXiv 2306.14048) | https://github.com/FMInference/H2O | `ac75c2a8a9` | HF papers API | Not started |
| streaming-llm | StreamingLLM (arXiv 2309.17453) | https://github.com/mit-han-lab/streaming-llm | `2e5042606d` | git ls-remote (author org) | Not started |
| tova | TOVA (arXiv 2401.06104) | https://github.com/schwartz-lab-nlp/tova | `9c7d09bfff` | HF papers API | Not started |
| quest | Quest (arXiv 2406.10774) | https://github.com/mit-han-lab/Quest | `01c1623bf9` | HF papers API | Not started |
| adakv | Ada-KV (arXiv 2407.11550) | https://github.com/FFY0/AdaKV | `04497abac4` | git ls-remote | Not started |
| keyformer | Keyformer (arXiv 2403.09054) | https://github.com/d-matrix-ai/keyformer-llm | `f327831056` | HF papers API | Not started |
| kvzip | KVzip (arXiv 2505.23416) | https://github.com/snu-mllab/KVzip | `5d8472975d` | HF papers API | Not started |
| fastkvzip | Fast KVzip (arXiv 2601.17668) | https://github.com/Janghyun1230/FastKVzip | `e04afaa600` | HF papers API | Not started |
| kvpress | NVIDIA KVPress (many presses incl. KVzip, SnapKV, StreamingLLM) | https://github.com/NVIDIA/kvpress | `0c91170274` | git ls-remote | Not started |
| duo-attention | DuoAttention (arXiv 2410.10819) | https://github.com/mit-han-lab/duo-attention | `fe93c314ae` | HF papers API | Not started |
| fastgen | FastGen (arXiv 2310.01801) | https://github.com/machilusz/fastgen | `fb707b6b88` | HF papers API | Not started |
| lckv | LCKV (arXiv 2405.10637) | https://github.com/whyNLP/LCKV | `dd21716b92` | HF papers API | Not started |
| intactkv | IntactKV (arXiv 2403.01241) | https://github.com/ruikangliu/IntactKV | `e9b841e935` | GitHub search | Not started |
| atom | Atom (arXiv 2310.19102 / MLSys24) | https://github.com/efeslab/Atom | `7e3618b1a7` | GitHub search | Not started |
| cam | CaM (ICML 2024) | https://github.com/zyxxmu/cam | `fc80e64f46` | GitHub search | Not started |
| shadowkv | ShadowKV (arXiv 2410.21465) | https://github.com/bytedance/ShadowKV | `e51904cdea` | HF papers API | Not started |
| infinigen | InfiniGen (arXiv 2406.19707) | https://github.com/snu-comparch/infinigen | `3754f52d13` | HF papers API | Not started |
| cachegen | CacheGen (arXiv 2310.07240) | https://github.com/UChi-JCL/CacheGen | `6bed34ca9d` | HF papers API | Not started |
| flexgen | FlexGen (arXiv 2303.06865) | https://github.com/FMInference/FlexGen | `004ffef82b` | git ls-remote | Not started |
| pitfalls-kv | The Pitfalls of KV Cache Compression (arXiv 2510.00231) | https://github.com/Itisalex2/pitfalls-of-kv-cache-compression | `73079e1b3b` | HF papers API | Not started |

Papers without a located official repo: MiniCache (only a third-party clean-room repo found), Scissorhands, KV-Compress, WKVQuant, MiKV,
PolarQuant, TurboQuant, KVMerger, RazorAttention (searched via HF papers API and GitHub search; none returned an official repo).

## Priority (decided 2026-12-11 with the user: focus on SOTA; skip methods that are older/dominated or out of scope)

Use the **official** implementation wherever one exists (adapted to `compress(kv, queries, info)`; upstream never edited).

| priority | method | official source | note |
|---|---|---|---|
| 1 | SnapKV, PyramidKV | `kvcache-factory` (`SnapKVCluster`, `PyramidKVCluster`) | pure-torch `update_kv`; fits our (kv, last-window queries) input |
| 1 | KIVI | `kivi` | quantisation SOTA baseline |
| 1 | GEAR | `gear` | quant + low-rank residual |
| 2 | Ada-KV | `adakv` / `kvcache-factory` | head-wise budgets |
| 2 | KVzip (and Fast KVzip) | `kvzip`, `kvpress` | needs model forward -> check 60 s budget |
| 2 | KVQuant | `kvquant` | needs calibration -> `assets.pt` |
| 3 | TurboQuant, PolarQuant | **no official repo found** -> faithful reimplementation from paper | quantisation-side SOTA claims |
| skip | H2O, StreamingLLM, Scissorhands, TOVA, Keyformer, FastGen, CaM, L2Norm | - | older / dominated by the above in published comparisons; StreamingLLM kept only as a trivial reference baseline |
| skip | FlexGen, PagedAttention, InfiniGen, ShadowKV, CacheGen, Atom, LCKV, DuoAttention | - | offloading/system/training-based: no serialized-size benefit or needs training / model changes |

## Findings from checking papers' own RULER / Qwen3-8B evidence (2026-12-11)

| method | evidence in paper (full text) | feasibility here | decision |
|---|---|---|---|
| SealKV (2026-12) | Qwen3-8B, RULER-64K five-task mean: K2V2 85.6 vs BF16 86.5 (~6.6x KV cut, no calibration) | **Failed to reproduce here**: the encoder is a CUDA kernel for sm_90a (H100); the pure-PyTorch reference Viterbi allocates T*N*2^(2L) int64 (137 GB for N=256) | not usable on 4090/5090 within 60 s; classification: Failed Reproduction (environment) |
| KVTC (NVIDIA, 2025-11) | RULER-VT 98.2 at 16-22x CR (Llama-3.1-8B), PCA + adaptive quantisation + entropy coding, needs brief calibration | no official code found (paper only) | faithful reimplementation candidate, needs assets.pt |
| KVzap (NVIDIA, 2026-01) | Qwen3-8B RULER-4K 95.32 -> 95.09 (74% pruned), SOTA on KVPress leaderboard | official in kvpress; needs per-layer hidden states + trained scorer; our compress() gets only KV + last-64 queries | compatibility to check |
| TurboQuant (2025) | in SealKV's Qwen3-8B tables K3V3 (3.25 bit) collapses (RULER-NIAH-MK 0 vs 95 BF16, LongBench 13.3 vs 52.3) | no official repo | deprioritised |
| OSCAR (2026-05) | 2-bit; in SealKV's Qwen3-8B RULER-64K table 73.1 at 3.0 bit vs 86.5 BF16 | official repo cloned | lower priority |
| KVarN, TriAttention, BeaconKV (2026) | evaluated on long-reasoning decoding (MATH/AIME), not prefill-KV retrieval | - | different scenario, deferred |
| RestoreKV, TrimKV, Fast KVzip | need trained LoRA / retention gates per model | - | deferred |

## New-direction evidence (2026-12-11, RULER 4K, seed 3, ~22-25 samples/method, local stand-in scorer; NOT official)
| method | CR | Performance | note |
|---|---|---|---|
| snapkv_r40_kivi2 (zero-fill) | 10.84 | 92.5 | v1 family |
| snapkv_r40_kivi2_ex (real eviction, variable L) | 10.84 | 93.7 | removes zero-vector dilution; +1.2 |
| snapkv_r30_kivi2_ex | 13.66 | 89.1 | |
| snapkv_r25/r20_kivi2_ex | 15.66 / 18.34 | 73.3 / 65.2 | below 95 |
| xKV-style (G=4 layers, rank 384/576, fp16 latents) | 4.22 | 100.6 | own implementation of the official fake_svd algorithm |
| xKV-style + 8-bit latents | 8.40 | 99.1 | competitive with SnapKV+KIVI2 at similar CR, does not clearly dominate |
| xKV-style + 4-bit latents | 16.71 | 72.2 | too lossy |
| xKV-style rank 256/384 (fp16 / 4-bit) | 6.33 / 24.97 | 70.7 / 42.4 | rank too low for Qwen3-8B at 4K |
Caveat: sample counts are small (Performance noise ~ +-5). Next: more samples, 8K/16K, xKV rank/latent-bit sweep (e.g. 6-bit), SnapKV+xKV hybrid.

## Implementation status of every paper in the SOTA review (2026-12-11)
Legend: **Official** = upstream code imported unmodified (+adapter); **Adapted** = official building blocks + our packing; **Reimpl** = written from the paper (no official code found); **Not done** = reason given.

| paper | status | where | note |
|---|---|---|---|
| KIVI | Reimpl (official repo cloned, not adapted) | methods/lib/kvcodec.py | `kivi_b{2,4,8}`; same grid as paper |
| GEAR | Reimpl (no sparse outlier part) | methods/lib/kvcodec.py | `gear_b2_r{4,16}` |
| SnapKV / PyramidKV | **Official** (KVCache-Factory) + own | methods/adapters/kvfactory.py | verified identical kept-token sets |
| StreamingLLM, H2O family | Reimpl (StreamingLLM only) | methods/lib/evict.py | H2O/TOVA need full attention stats (`observe_prefill`) - not done |
| Ada-KV | Reimpl of the official allocation (`update_kv_gqa` logic) | methods/lib/evict.py::adakv_indices | variable-length output + mask |
| OScaR | **Adapted** (official transforms, own packing) | methods/adapters/oscar.py | |
| KVTC | **Reimpl** (no official code) | methods/kvtc/ | best method so far |
| xKV | Reimpl of official `fake_svd` algorithm | methods/lib/xkv.py | repo cloned (xkv) |
| STAR-KV | Reimpl-approximation (energy-threshold rank instead of learned soft threshold) | methods/lib/xkv.py (`energy`) | |
| TurboQuant | Reimpl (MSE variant, no QJL) | methods/lib/turbo.py | collapses at 2 bit on Qwen3-8B |
| PolarQuant | Reimpl-approximation (RoPE-pair polar quantisation, from description) | methods/lib/turbo.py | poor |
| zlib entropy stage | own | methods/lib/entropy.py | +11% CR on KIVI 2-bit |
| LKV | **Not done** | - | no public code; needs training of 9.6M-param head/budget predictors on ~Loom data |
| KVzip / Fast KVzip / KVzap | **Not done** | repos cloned | scoring needs running the model on the context inside compress(); also token-eviction family (collapsed on leaderboard) |
| RazorAttention / DuoAttention / CompressKV | **Not done** | duo-attention cloned; CompressKV repo disabled on GitHub | head classification needs offline retrieval-head profiling; eviction family |
| PuzzleKV, PRKV, EntroKV, ChunkKV, ThinK, RocketKV, MixKVQ | **Not done** | ThinK repo exists (SalesforceAIResearch/ThinK) | PDFs/papers not yet reviewed; priority lowered after eviction collapsed on the leaderboard |

## Validation across lengths / benchmarks (local, stand-in scorer, NOT official) - 2026-12-11
| method | RULER 4K (25 q) CR / Perf | RULER 8K (20 q) | RULER 16K (10 q, GPU offload) | LongBench <=9K (15 q) |
|---|---|---|---|---|
| kvtc_a1.0 | 13.20 / 101.6 | 17.03 / 97.9 | 20.46 / 100.0 | 15.17 / 100.0 |
| kvtc_a1.5 | 10.24 / 101.9 | 12.49 / 100.0 | 14.36 / 100.0 | 11.26 / 100.0 |
| kivi_b2_z | 5.47 / 101.3 | 5.77 / 93.8 | 5.95 / 100.0 | 5.48 / 100.0 |
| snapkv_r60_kivi2 | 7.63 / 98.1 | - | - | 7.99 / 120.0 |
Also at 4K: chunkkv_r60_kivi2 7.63 / 98.1 (same as SnapKV), mixkvq_25_4_2_v2 4.55 / 105.6, duo-like head classification (no offline profiling) 9.05 / 35.5 (fails), think_p40_kivi2 6.12 / 96.0.
Caveat: the same local protocol said snapkv_r40_kivi2 was fine (RULER 94-100) while the real leaderboard gave CR 12.00 / Perf 22.67, so these numbers are optimistic for any method until the leaderboard confirms.

## Still not implemented (reason)
LKV (no code, needs training), KVzip/Fast KVzip/KVzap (scoring needs a model forward inside compress(); eviction family), RocketKV (stage 1 = SnapKV-like, stage 2 is decode-time sparse attention which cannot be expressed as compress/decompress),
PRKV (needs the full token-token attention graph = `observe_prefill`, not supported by the local harness yet), PuzzleKV / EntroKV (papers not reviewed, no PDFs), true RazorAttention/DuoAttention (need offline retrieval-head profiling; the unprofiled approximation failed).

## Update (observe_prefill methods, RULER 4K, 25 q, local stand-in scorer)
h2o_r60_kivi2 7.63 / 63.7 (fail), prkv_r60_kivi2 (PageRank-style, adapted) 7.63 / 84.0 (fail), tova_r60_kivi2 7.63 / 98.1, entrokv_r60_kivi2 (adapted) 6.25 / 99.7,
kvzap_r60_kivi2 (official NVIDIA KVzap-Linear weights, 1.2 MB in methods/kvzap/assets.pt, scores from observe_prefill hidden states) 7.63 / 99.1.
KVzap-MLP: 302 MB fp32 -> W1 int8 per-row, 72 MiB assets (methods/kvzap_mlp/assets.pt, git-ignored; rebuild from nvidia/KVzap-mlp-Qwen3-8B): kvzapmlp_r60_kivi2 7.63 / 101.3.

## KVzip (re-implemented, methods/lib/kvzip.py) - 2026-12-11
compress() DOES receive the model (KVCompressor.__init__(model, tokenizer)); token ids are not passed, so they are recovered exactly from layer-0 observe_prefill hidden states
(nearest neighbour over RMSNorm(embedding); cosine 0.99999, ids identical in test). Repeat-context pass (chunked prefill, max attention over repeat queries and GQA group) costs ~3.8 s at 4K.
Local RULER 4K (25 q): kvzip_r60_kivi2 CR 7.63 / Perf 88.4 (not eligible), kvzip_r40_kivi2 10.83 / 57.4. Worse than SnapKV here because RULER's question is at the end: a query-agnostic score drops tokens the question needs.
FLATTENABLE: kvzip.py now runs the repeat pass with a hand-written layer loop over the model's own modules (no transformers import, no HF cache); build_submission.py kvzip_r60_kivi2 <dir> gives a compress.py that passes the local policy lint and runs end-to-end (CR 7.63 / Perf 73.1 vs 88.4 for the earlier HF-forward version; scores correlate 0.999, the gap is borderline-token selection noise on 25 questions - neither is eligible).

## PuzzleKV (arXiv 2608.23843, paper found by web search, PDF in literature/papers/) - implemented from the paper, methods/lib/puzzle.py
Page-wise (P=32) truncated SVD per layer/head, ranks (rK,rV)=(16,14) = paper default, sink 32 + window 128 dense, optional int4 factors + zlib; no code released by the authors.
RULER 4K (25 q): puzzlekv_r16_14 CR 1.65 / 100.0; puzzlekv_r16_14_q4_z 5.90 / 100.3 (eligible); puzzlekv_r8_6_q4_z 9.56 / 25.5 (fail). Well below KVTC (CR 10-13 at ~100). Post-RoPE keys, decompress-to-dense (no mixed-attention kernel).

## Harder local test (RULER 8K, vt/cwe/fwe/qa_1/qa_2/niah_multikey_3/multivalue/multiquery, cap 128 new tokens, ~17 q) - 2026-12-11
kvtc_a1.0 17.22 / 100.8, kvtc_a1.5 12.45 / 100.7, snapkv_r40_kivi2 11.92 / 100.0, snapkv_r60_kivi2 8.18 / 87.2, kivi_b2_z 5.71 / 98.4.
SnapKV r40 still does NOT collapse locally (leaderboard: 22.67) -> the gap is not explained by task difficulty/length alone; suspects: question position / multi-question contexts / chat template / long reasoning generation in the hidden set (unverified).

## Fast KVzip (official Qwen3-8B gate weights, int8 q/k projections, methods/fastkvzip/assets.pt 90 MiB) - 2026-12-11
Gate scoring verified against a verbatim copy of the official `Weight.forward` on the real weights: correlation 0.9999 / 0.9946 / 0.9986 at layers 0 / 7 / 35 (differences = int8 weights + bf16).
RULER 4K (25 q): fastkvzip_r60_kivi2 7.63 / 63.7, fastkvzip_r40_kivi2 10.83 / 44.6 -> the weak result is not a scoring bug. Differences from the official eval left undone: global non-uniform head budgets across layers (we use uniform per-head top-k), no query-aware tokens.
Leaderboard (user-reported): v2 = kvtc_a1.5 -> CR 12.41 / Perf 99.91 (eligible). Local KVTC predictions were accurate; local eviction numbers were not (snapkv_r40_kivi2: leaderboard 22.67).

## KVTC constrained optimisation (maximise CR subject to Perf >= 95) - 2026-12-11
Knobs: bit budget (existing seed-100 assets, budgets a0.5..a3.0) and number of bf16 recent/sink tokens (`kvtc_a<budget>_w<recent>_s<sink>`).
At 4K the bf16 tail (4 sink + 128 recent) was ~30 % of the compressed bytes. Local RULER 4K (25 q) / 8K (~18 q):
a1.5_w128 (=v2) 10.24/101.9 | a1.5_w32 13.29/98.7 | a1.0_w32 18.92/98.7 (8K 21.68/100) | a0.75_w32 23.97/99.4 (8K 28.05/100) | a0.75_w16 26.41/100.3 (8K 29.59/100) |
a0.5_w64 25.98/98.1 | a0.5_w32 32.58/98.1 (8K 39.92/97.5) | a1.5_w0_s0 15.04/88.6 (fails: question tokens at the end need the recent window).
Lowering the PCA rank is largely redundant with the DP allocation (trailing groups already get 0 bits). Not yet done: layer-specific rank, re-running the DP below 0.5 bit, quantising the tail instead of keeping it bf16.
Local RULER 16K (10 q, GPU offload): kvtc_a0.75_w32 30.72 / 100.0, kvtc_a0.5_w32 44.75 / 100.0.
