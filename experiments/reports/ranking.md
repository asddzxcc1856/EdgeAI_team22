# Local ranking (real Qwen3-8B KV, local protocol -- NOT official)

## Eligible (Performance >= 95), ranked by compression ratio

| # | method | CR | Performance | key rel err | value rel err | attn out rel err | attn KL | top1 agree | compress s | max e2e s | n(fail) |
|---|---|---|---|---|---|---|---|---|---|---|

## Not eligible (Performance < 95 or violations), by Performance

| method | CR | Performance | key rel err | value rel err | attn out rel err | attn KL | top1 agree | compress s | max e2e s | n(fail) |
|---|---|---|---|---|---|---|---|---|---|
| identity | 1.00 | 56.1 | 0 | 0 | 0 | 0 | 1 | 0.002847 | 3.782 | 106(39) |
| snapkv_r40_kivi2 | 11.14 | 35.8 | 0.7876 | 0.813 | 0.3106 | 0.3659 | 1 | 0.03282 | 2.84 | 106(58) |
| official_snapkv_r40_kivi2 | 11.07 | 32.8 | 0.7877 | 0.8128 | 0.3106 | 0.3674 | 1 | 0.04817 | 2.815 | 106(61) |
| snapkv_r50_kivi2 | 9.11 | 32.7 | 0.7244 | 0.7607 | 0.3011 | 0.3022 | 1 | 0.03202 | 2.888 | 106(61) |
| snapkv_r60_kivi2 | 7.71 | 30.1 | 0.655 | 0.7047 | 0.2938 | 0.25 | 1 | 0.03147 | 2.899 | 106(65) |
| gear_b2_r4 | 4.80 | 29.6 | 0.2023 | 0.4045 | 0.2593 | 0.1012 | 1 | 0.1011 | 3.017 | 106(67) |
| official_snapkv_r50_kivi2 | 9.08 | 29.5 | 0.7244 | 0.7606 | 0.3016 | 0.302 | 1 | 0.05051 | 2.895 | 106(63) |
| kivi_b2 | 4.92 | 29.0 | 0.207 | 0.4152 | 0.2696 | 0.106 | 1 | 0.01763 | 2.932 | 106(67) |
| kivi_b4 | 3.07 | 28.3 | 0.04098 | 0.08282 | 0.04499 | 0.003769 | 1 | 0.01725 | 3.311 | 106(67) |
| official_snapkv_r60_kivi2 | 7.67 | 26.7 | 0.655 | 0.7046 | 0.2943 | 0.2495 | 1 | 0.04615 | 2.84 | 106(67) |
| official_snapkv_r50_kivi4 | 5.84 | 26.6 | 0.709 | 0.7035 | 0.1186 | 0.2021 | 1 | 0.04756 | 2.901 | 106(67) |
| snapkv_r50_kivi4 | 5.84 | 26.6 | 0.709 | 0.7036 | 0.1187 | 0.2021 | 1 | 0.02931 | 2.863 | 106(67) |
| official_pyramidkv_r50_kivi2 | 8.97 | 26.1 | 0.691 | 0.7459 | 0.3057 | 0.3061 | 1 | 0.04736 | 2.916 | 106(66) |
| kivi_b2_g128 | 6.00 | 25.0 | 0.2739 | 0.5699 | 0.4201 | 0.2005 | 1 | 0.01608 | 2.829 | 106(67) |
