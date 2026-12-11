# v2 — KVTC, 1.5 bit / coordinate (`kvtc_a1.5`)

> **Leaderboard: CR 12.41× · Performance 99.91 · eligible ✅** (2026/12/11 14:47)

## Pipeline

```
K,V ──► undo RoPE on K ──► per-layer PCA (8 heads concat, 1024 → rank 512)
    ──► DP bit allocation over groups of 16 coords, bits ∈ {0,1,2,4,8}, budget 1.5 bit/orig. coordinate
    ──► per-(layer,group) fp16 shift/scale from the prompt ──► pack ──► zlib
        first 4 (sink) and last 128 tokens stay bf16
```

| Component | Choice |
|---|---|
| Token eviction | **none** — every token is kept |
| `assets.pt` (72.2 MiB) | per-layer PCA bases (fp16), means, bit allocations; calibrated on RULER/LongBench seed 100 (not the evaluation seeds) |
| Decompress | no model run; inverse of the steps above, then re-apply RoPE |

## Results

| Setting | CR | Performance | Note |
|---|---|---|---|
| **Leaderboard (30 questions)** | **12.41** | **99.91** | official |
| Local RULER 4K (25 q) | 10.24 | 101.9 | stand-in scorer |
| Local RULER 8K (20 q) | 12.49 | 100.0 | |
| Local RULER 16K (10 q) | 14.36 | 100.0 | CR grows with length (fixed sink/recent overhead) |
| Local LongBench ≤ 9K (15 q) | 11.26 | 100.0 | |

## Neighbouring budgets (local RULER 4K)

| Variant | CR | Performance |
|---|---|---|
| `kvtc_a1.0` | 13.20 | 101.6 |
| `kvtc_a1.25` (→ **v3**) | 11.54 | 101.6 |
| `kvtc_a1.75` | 9.20 | 101.9 |

## Files / regenerate

`compress.py` (static `class KVCompressor`) · `assets.pt` · `python -m methods.kvtc.calibrate` regenerates the assets.
Paper: see [`../README.md`](../README.md#paper-list).
