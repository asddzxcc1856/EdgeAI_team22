# Reproduced methods — what exactly was implemented

KV-cache compression for **Qwen3-8B (BF16)**, interface `KVCompressor(model, tokenizer).compress(kv, queries, info) / .decompress(c)`.
All numbers: local stand-in benchmark (RULER 4K, 25 questions, seed 21, ≤64 new tokens) — **not official**.
Only the two leaderboard facts below are official: `kvtc_a1.5` = CR **12.41** / Perf **99.91**; `snapkv_r40_kivi2` = CR 12.00 / Perf **22.67** (local eviction numbers over-estimate).
Evaluated questions are listed in [`experiments/reports/eval_sets.md`](experiments/reports/eval_sets.md); full ranking in [`experiments/reports/final_report.md`](experiments/reports/final_report.md); per-paper status in [`literature/reproduction_status.md`](literature/reproduction_status.md).

Legend — **Official**: authors' code/weights used · **Re-impl.**: written from the paper/description (deviations listed) · **Approx.**: inspired by the idea, not faithful.

## 1. Quantisation

| Method | Source | Implementation details | Local CR / Perf |
|---|---|---|---|
| **KIVI** (`kivi_b2`, `kivi_b4`, `*_z`) — **v1** | Re-impl. of KIVI (Liu et al., ICML 2024) in `methods/lib/{quant,kvcodec}.py` | K quantised per-channel, V per-token, asymmetric min/max, group 32 tokens/dims, last 64 tokens kept fp16 (residual window), codes bit-packed; `_z` adds zlib on packed bytes | b2_z 5.47 / 101.3, b4 3.06 / 105.6 |
| **OScaR** (`official_oscar_k2v2_z`) | **Official** repo through adapter `methods/adapters/oscar.py` | head-dim Hadamard, block token-dim Hadamard (128), per-token norm factoring, per-channel 32-token groups for K, per-token 32-dim groups for V, bf16 tail (128); `.clone()` on tails so `torch.save` does not drag whole storages | 5.52 / 88.4 (not eligible) |
| **TurboQuant-MSE** (`turbo_k{2,3,4}v*`) | Re-impl. (no official code) `methods/lib/turbo.py` | randomised Hadamard rotation + Lloyd-Max codebook, fp16 norm; 3-bit via 2-bit+1-bit planes | k2v2 6.81 / 65.2, k3v3 4.80 / 98.4, k4v4 3.71 / 100.6 |
| **PolarQuant-style** (`polar_k3_3v3`) | Approx. key codec in `turbo.py` | polar-coordinate angle/radius quantisation of key pairs | 3.94 / 45.4 (fails) |
| **MixKVQ-style** (`mixkvq_25_4_2_*`) | Re-impl. from description | query-aware key-channel importance (‖q_c‖·‖k_c‖); top 25 % channels 4-bit, rest 2-bit | 4.55 / 105.6 |
| **Entropy stage** (`methods/lib/entropy.py`) | own | zlib level 3 on uint8 tensors ≥4096 B, payload kept on the original device; ≈ +11 % CR | — |

## 2. Transform coding (best family)

| Method | Source | Implementation details | Local CR / Perf |
|---|---|---|---|
| **KVTC** (`kvtc_a1.0 … a3.0`) — **v2 = a1.5, v3 = a1.25** | Re-impl. of KVTC (Staniszewski & Łańcucki, ICLR 2026), `methods/kvtc/{kvtc,calibrate}.py`; no official code | (1) undo RoPE on K (rotate-half, θ=1e6, head_dim 128); (2) per-layer PCA over the 8 KV heads concatenated (1024 dims → rank 512), basis from calibration; (3) DP bit allocation over groups of 16 PCA coords, bits ∈ {0,1,2,4,8}, budget in bits per original coordinate; (4) per-(layer, group) fp16 shift/scale from the prompt's min/max; (5) zlib; first 4 (sink) and last 128 tokens stay bf16. `assets.pt` (72 MiB) = V bases fp16 + means + bit allocations. Deviations from paper: fixed group size 16 (paper 1..1024), zlib instead of GPU nvCOMP DEFLATE, one PCA per layer not across layers | a1.0 13.20 / 101.6 · a1.25 11.54 / 101.6 · **a1.5 10.24 / 101.9 (leaderboard 12.41 / 99.91)** · a1.75 9.20 / 101.9. Longer contexts: a1.0 16K 20.5 / 100 |

## 3. Low-rank

| Method | Source | Implementation details | Local CR / Perf |
|---|---|---|---|
| **xKV-style** (`xkv_g4_r384_576_q8_z`) | Re-impl. (`methods/lib/xkv.py`, upstream clone in `methods/upstream/xkv` not used for scoring) | layers grouped by 4; K/V of the group concatenated along heads (not tokens), shared SVD via `torch.svd_lowrank` (rank K 384 / V 576), latents int8, zlib | 9.70 / 98.1 |
| **STAR-KV-style** (`starkv_e99_q8_z`, `e97`) | Approx. | same as xKV but rank chosen per group by an energy threshold (99 % / 97 %) | e99 9.82 / 95.5; e97 14.49 / 78.3 (fail) |
| **GEAR-style residual** | Option `rank` in `compressor.py` | low-rank correction of the quantisation error | not on the final table |
| **PuzzleKV** (`puzzlekv_r16_14_q4_z`) | Re-impl. from the paper (arXiv 2608.23843, PDF in `literature/papers/`), `methods/lib/puzzle.py` | pages of 32 tokens per head; truncated SVD via Gram-matrix eigenvectors, ranks (K,V) = (16,14); first 32 and last 128 tokens dense; factors int4 per-row + zlib. Deviations: post-RoPE keys, decompress to dense (no mixed-attention kernel) | 5.90 / 100.3 (rank 8/6: 9.56 / 25.5 fails) |

## 4. Token eviction (all unreliable on the hidden set — see leaderboard fact above)

All eviction methods return the kept tokens only (variable length `L`, optional mask `[1,8,L]`) and are combined with 2-bit KIVI on the kept tokens.

| Method | Source | Implementation details | Local CR / Perf |
|---|---|---|---|
| **SnapKV / PyramidKV** (`snapkv_r*_kivi2`, official adapters) | **Official** KVCache-Factory (`methods/adapters/kvfactory.py`); own copy in `evict.py` | last-64-query window attention, avg-pool 7, keep ratio r, 4 sink tokens | r60 7.63 / 98.1; r40 (leaderboard collapse) |
| **Ada-KV** (`adakv_r*`) | Re-impl. `evict.adakv_indices` | per-head budgets from a global top-k over heads (floor α=0.2), padded idx + per-head count, mask on decompress | r60 5.60 / 100.0; r40 7.08 / 93.1 |
| **ChunkKV-style** | Re-impl. from description | chunk score = mean token score, whole chunks of 10 kept | 7.63 / 98.1 |
| **H2O**, **TOVA** (observe_prefill) | Re-impl. | H2O cumulative attention over all queries; TOVA last query only | H2O 7.63 / 63.7; TOVA 7.63 / 98.1 |
| **PRKV-style** | Approx. | personalised PageRank (α=0.15, 8 iters) on head-averaged causal attention graph | 7.63 / 84.0 |
| **EntroKV-style** | Approx. | per-head budgets weighted by attention entropy | 6.25 / 99.7 |
| **ThinK** (`think_p*`) | Re-impl. | prune K channels by ‖Q_obs[:,c]‖·‖K[:,c]‖, keep top (1-p) | p40+kivi2 6.12 / 96.0 |
| **KVzap** (`kvzap_r60_kivi2`, `kvzapmlp_r60_kivi2`) | **Official NVIDIA weights** (Linear 1.2 MB; MLP 302 MB → W1 int8 per-row = 72 MiB), own scorer | `observe_prefill` hidden states → per-KV-head score (linear / 2-layer GELU MLP) | 7.63 / 99.1; MLP 7.63 / 101.3 |
| **KVzip** (`kvzip_r60_kivi2`) | Re-impl. `methods/lib/kvzip.py` (official repo not used for scoring) | token ids recovered exactly from layer-0 hidden states (cos 0.99999); hand-written repeat-pass layer loop over the model's modules ("Repeat the previous context exactly:" + context), score = max attention over repeat queries and GQA group; no `transformers` import | 7.63 / 73.1 (r40 10.83 / 57.4) |
| **Fast KVzip** (`fastkvzip_r*`) | **Official** Qwen3-8B gate weights (`Jang-Hyun/Fast-KVzip`, q4_dim16_sink16), q/k projections int8 (90 MiB) | gate scoring checked against a verbatim copy of the official forward: correlation 0.9999 / 0.9946 / 0.9986 (layers 0 / 7 / 35); uniform per-head top-k instead of global budgets | r60 7.63 / 63.7; r40 10.83 / 44.6 |
| **RocketKV** (stage 1 only, `rocketkv_s1_*`) | Approx. | SnapKV with a pooling kernel that grows with length; stage 2 (decode-time sparse attention) cannot be expressed as compress/decompress | r60 7.63 / 98.1 (same as SnapKV) |
| **Duo/Razor-like heads** (`duolike_*`) | Approx. (no offline profiling) | head classified "streaming" when ≥ 50 % of window-attention mass is on sink+recent; only sink+124 recent kept for those heads | 9.05 / 35.5 (fails) |

## 5. Not implemented

| Method | Reason |
|---|---|
| LKV (arXiv 2605.06676) | needs training, no public code — skipped on the user's instruction |
| RazorAttention / DuoAttention (formal) | need offline retrieval-head profiling, no Qwen3-8B patterns — skipped on the user's instruction |
| RocketKV stage 2 | decode-time sparse attention is outside the compress/decompress interface |
| SealKV, CompressKV | SealKV needs an H100 kernel; CompressKV's GitHub repo is disabled |

## Framework additions made while reproducing

- `observe_prefill` emulation in the local harness (`kv_loader.run_observed_prefill`), model/tokenizer passed to `KVCompressor.__init__`.
- Variable-length decompress (L < seq_len, optional mask) via a registered `kvmask` attention in `generate_from_compressed`.
- `submissions/build_submission.py` flattens a registry method into one self-contained `compress.py` (policy-lint clean); `make_candidates.py` writes per-method folders with `{CR}_{Perf}` markers.
- `framework/benchmark/export_eval_sets.py` publishes the exact dataset rows used by every local evaluation.
