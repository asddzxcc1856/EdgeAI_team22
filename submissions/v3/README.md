# v3 — KVTC, 0.75 bit / coordinate, 32 bf16 recent tokens (`kvtc_a0.75_w32`)

> **Leaderboard: not uploaded yet.** Same pipeline and `assets.pt` as v2 ([details](../v2/README.md)); two knobs changed.

Why: v2 reached Performance 99.91, so ~5 points of headroom above the 95 threshold can be traded for compression
(constrained rate–distortion: maximise CR subject to Performance ≥ 95). At 4K the bf16 sink+recent tokens were ~30 % of the output size,
so the recent window is the cheapest place to save bytes.

| Knob | v2 | **v3** |
|---|---|---|
| bit budget (bits / original coordinate) | 1.5 | **0.75** |
| recent tokens kept bf16 | 128 | **32** |
| sink tokens kept bf16 | 4 | 4 |

| Local result | CR | Performance |
|---|---|---|
| RULER 4K (25 q) | 23.97 | 99.4 |
| RULER 8K (18 q) | 28.05 | 100.0 |
| v2 for reference, leaderboard | 12.41 | 99.91 |

Local numbers are optimistic by ~2 Performance points for KVTC (v2: local 101.9 → leaderboard 99.91) and local CR was lower than the leaderboard CR (10.24 → 12.41, leaderboard contexts are longer).
Fallbacks if v3 is below 95: `kvtc_a1.0_w32` (4K 18.92 / 98.7). If it passes with margin, v4 = `kvtc_a0.5_w32` (4K 32.58 / 98.1, 8K 39.92 / 97.5).
