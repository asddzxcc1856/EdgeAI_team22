# v1 = snapkv_r60_kivi2
SnapKV selection (keep 60% tokens, last-64-query window, avgpool 7) + KIVI 2-bit (K per-channel, V per-token, group 32, 64-token fp16 residual). No assets.pt (calibration-free).
Local RULER-4K (37 samples, Qwen3-8B): CR 7.65, Performance 100.3 (local stand-in scorer). 8K/16K validation: experiments/results/*val2-* (pending).
Alternative with higher CR but thinner margin: snapkv_r40_kivi2 (CR 10.84, Perf ~94-95).
