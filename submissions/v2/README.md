# v2 = kvtc_a1.5 (KVTC reimplementation: de-RoPE + PCA + DP bit allocation + zlib), files: compress.py + assets.pt (72.2 MiB)
Local RULER-4K (25 samples, seed 11): CR 10.23, Performance 102.5 (stand-in scorer). 8K: CR 13.2 (few samples).
No token eviction. assets.pt = per-layer PCA bases (rank 512), means, bit allocations; calibrated on RULER/LongBench seed 100
(not the evaluation seeds). Regenerate: python -m methods.kvtc.calibrate. Alternatives: kvtc_a1.0 (CR 13.2, Perf 95.0 - edge), kvtc_a2.0 (CR 8.35, Perf 101.3).
