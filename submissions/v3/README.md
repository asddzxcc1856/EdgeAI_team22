# v3 — KVTC, 1.25 bit / coordinate (`kvtc_a1.25`)

> **Leaderboard: not uploaded yet.** Same pipeline and `assets.pt` family as v2 ([details](../v2/README.md)), tighter bit budget.

| | v2 (`a1.5`) | **v3 (`a1.25`)** |
|---|---|---|
| Leaderboard CR / Perf | 12.41 / 99.91 | _pending_ |
| Local RULER 4K (25 q) | 10.24 / 101.9 | 11.54 / 101.6 |

Expectation: CR a bit above v2 with Performance still comfortably above the 95 threshold (v2 has 4.9 points of headroom).
Next candidate if v3 is eligible: `kvtc_a1.0` (local 4K 13.20 / 101.6, 16K ≈ 20).

Paper: [`../README.md`](../README.md#paper-list). Regenerate: `python submissions/build_submission.py kvtc_a1.25 submissions/v3`.
