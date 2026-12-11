# v1 — KIVI 2-bit (`kivi_b2`), diagnostic baseline

> **Leaderboard: not reported yet.**

Replaced `snapkv_r60_kivi2` after the leaderboard showed `snapkv_r40_kivi2` at CR 12.00 / Performance 22.67
(token eviction collapses on the hidden set). Pure quantisation, no eviction, no `assets.pt`.

| Item | Setting |
|---|---|
| Keys | per-channel 2-bit, group 32 |
| Values | per-token 2-bit, group 32 |
| Residual | last 64 tokens kept fp16 |
| Local RULER 4K | CR ≈ 4.9 / Performance ≈ 100–104 (stand-in scorer) |

Paper: KIVI (Liu et al., ICML 2024, [arXiv 2402.02750](https://arxiv.org/abs/2402.02750)) — see [`../README.md`](../README.md#paper-list).
