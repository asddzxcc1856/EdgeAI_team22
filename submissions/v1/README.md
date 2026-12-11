# v1 = kivi_b2 (pure KIVI 2-bit, no token eviction)
Replaced snapkv_r60_kivi2 after the leaderboard showed snapkv_r40_kivi2 at CR 12.00 / Performance 22.67
(token eviction hurts the hidden test set). K per-channel / V per-token, group 32, 64-token fp16 residual window.
No assets.pt. Local RULER-4K: CR ~4.9, Performance ~100-104 (stand-in scorer).
