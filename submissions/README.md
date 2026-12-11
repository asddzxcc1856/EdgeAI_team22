# Submissions

KV-cache compression for **Qwen3-8B (BF16)** — contexts 4K–16K, eval GPU RTX 5090.
Score = **CR** (Σ original KV bytes / Σ `torch.save` bytes) with **Performance ≥ 95** required; ranked by CR.

| Version | Method | Files | Leaderboard (CR / Perf) | Status |
|---|---|---|---|---|
| **v1** | KIVI 2-bit (`kivi_b2`), no eviction | `compress.py` | _not reported yet_ | diagnostic baseline |
| **v2** | KVTC, budget 1.5 bit/coord (`kvtc_a1.5`) | `compress.py` + `assets.pt` (72 MiB) | **12.41× / 99.91** | eligible ✅ |
| **v3** | KVTC, 0.75 bit/coord, 32 bf16 recent tokens (`kvtc_a0.75_w32`) | `compress.py` + `assets.pt` (72 MiB) | _to be uploaded_ | prepared (local 4K 23.97× / 99.4, 8K 28.05× / 100.0) |
| **v4** | KVTC, 0.5 bit/coord, 32 recent (`kvtc_a0.5_w32`) | same | **38.59× / 83.12** | ❌ 未達 95（leaderboard 2026-12-11 19:29）。local 高估約 15 分 (local 4K 32.58× / 98.1, 8K 39.92× / 97.5) |

Local (stand-in scorer, not official) numbers are in `experiments/reports/final_report.md`. Lesson from the leaderboard:
KVTC's local prediction (CR ≈ 10–12.5 / Perf ≈ 100) matched reality, while token-eviction methods did not
(`snapkv_r40_kivi2`: local 94–100, leaderboard **22.67**). Trust local numbers for non-eviction methods only.

## Paper list

| Version | Paper | Role in the submission |
|---|---|---|
| v1 | **KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache** — Liu et al., ICML 2024, [arXiv 2402.02750](https://arxiv.org/abs/2402.02750) | per-channel key / per-token value 2-bit quantisation, group 32, fp16 residual window |
| v2, v3 | **KV Cache Transform Coding for Compact Storage in LLM Inference (KVTC)** — Staniszewski & Łańcucki, ICLR 2026 (PDF in `literature/papers/19321_KV_Cache_Transform_Codin.pdf`; arXiv id 2511.01815 taken from a search result, not checked against the PDF) | de-RoPE + PCA + DP bit allocation + entropy coding (the whole pipeline) |
| v2, v3 | RoFormer (Su et al., 2021) | rotary embedding that is undone on keys before PCA |
| v2, v3 | DEFLATE / zlib (RFC 1951) | lossless stage on the packed bytes (paper uses nvCOMP DEFLATE on GPU) |

No official KVTC code exists; v2/v3 are a re-implementation from the paper with documented deviations (see `methods/kvtc/kvtc.py`).

## Reproduce

```bash
python submissions/build_submission.py kvtc_a1.5  submissions/v2   # compress.py (+ assets.pt for KVTC)
python -m methods.kvtc.calibrate                                   # regenerate assets.pt (~4 min on GPU)
python -m framework.benchmark.real_runner --methods submissions/v2/compress.py --source ruler --lengths 4096 --device cuda
```
