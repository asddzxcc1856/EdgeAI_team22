# kvc_tc: SnapKV-style eviction + transform-coded keys, plain (k, v) output

Same eviction and output format as `kvc_std`, with the kept keys coded much more efficiently.
Upload `compress.py` and `assets.pt` (36.4 MiB, Qwen3-8B). `compress()` never runs the model.

## What changed from kvc_std

The team's KVTC submission (v2, official 12.41 / 99.91) showed that PCA plus bit allocation works on the
official decoder. Here the same idea is applied to the kept tokens, **keys only**:

1. Keys are pre-RoPE with the per-head mean removed, as before.
2. Each (layer, KV head) has a PCA basis in a query-weighted space. The weight of each RoPE dimension pair (d, d+64) is
   the energy of the question-window queries in that pair, which RoPE rotation does not change. The bases come from calibration text (16 prompts, disjoint from
   our dev/heldout sets) and are stored in `assets.pt`.
3. Per sample, the variance of every PCA coordinate is measured and stored (bf16). Integer bits are allocated
   greedily from these variances (reverse water-filling with Lloyd-Max errors), 1.5 bits per coordinate on average.
   This adapts the allocation to a sample that differs from the calibration text.
4. Lloyd-Max quantization per coordinate, one least-squares scale per vector (8-bit log code).
5. Recent window (last 128 tokens): keys use the same coding at 3 bits. Values are unchanged everywhere
   (Hadamard + Lloyd-Max: 2-bit middle, 4-bit recent).

If `assets.pt` has no transform-coding data, or belongs to another model, the code falls back to the
kvc_std codec (K 3-bit). Results stay correct, only less compressed.

## Results

**Official leaderboard:** `kvc_tc_k20` scored **41.19× / 30.08** (not eligible). The official grader feeds the
question only after `decompress()`, so the window queries this method ranks tokens with do not contain the question.
**Do not submit kvc_std or kvc_tc\*.** Use `submissions/kvtc2_e30` (official 28.51× / 99.61), which ranks tokens
without the question.

**Local runs (NOT official).** Two processes, LZMA on. Qwen3-8B is offloaded on an RTX 5070 Ti. CR / Perf:

| Benchmark | kvc_std | kvc_tc |
|---|---|---|
| Qwen3-8B, team RULER-4K (13 items, cap 64, A1) | 23.5 / 102.5 | **30.9 / 97.5** (only cwe 0.2 → 0) |
| Qwen3-4B, own heldout (96 items, 4k–16k), C / A1 / A2 | 28.6 / 103.0 / 103.7 / 104.2 | **38.1 / 98.9 / 101.4 / 99.0** |

Max compress time: 8.0 s (8B, 4K) and 12.6 s (4B, 16K) on the RTX 5070 Ti.

**Lower keep ratios (NOT official).** `kvc_tc_k20` and `kvc_tc_k15` are the same code with only the default
`KVS_KEEP` changed, and the same `assets.pt`. CR / Perf:

| Version | keep | Qwen3-8B team RULER-4K | Qwen3-4B heldout, C / A1 / A2 | dNLL (4B dev) |
|---|---|---|---|---|
| kvc_tc | 0.25 | 30.9 / 97.5 | 38.1 / 98.9 / 101.4 / 99.0 | 0.094 |
| kvc_tc_k20 | 0.2 | 36.4 / 97.5 | 45.8 / 101.4 / 101.2 / 101.0 | 0.136 |
| kvc_tc_k15 | 0.15 | 44.1 / 100.0 | 57.6 / 97.3 / 97.0 / 98.3 | 0.229 |

Generation scores move by about ±3 points from single items flipping. The dNLL shows quality going down
steadily with the keep ratio. At keep 0.15 the heldout run starts losing needles (niah_uuid 6 → 5,
niah_multivalue 6 → 5.25), which leaves about one item of margin above 95. CR depends on length. The fixed cost of sinks and the
recent window weighs more on short prompts, so the 4K benchmark shows lower CR than the 4k–16k heldout.

Teacher-forced NLL increase of the uncompressed answer (dNLL, Qwen3-4B, dev, 96 items; lower is better). The
codec is the only difference between rows:

| Setting | CR (no LZMA) | dNLL |
|---|---|---|
| kvc_std: keep 25%, Hadamard K3 / V2 | 22.1 | 0.095 |
| keep 25%, K TC 2 | 26.9 | 0.086 |
| **keep 25%, K TC 1.5, recent K TC 3 (this version)** | **30.4** | **0.094** |
| keep 25%, K TC 1.25 | 31.8 | 0.122 |
| keep 20%, K TC 1.5 | 36.4 | 0.136 |
| keep 15%, K TC 1.5 | 46.3 | 0.229 |

## Findings that may help other methods

- **Do not transform-code values.** At 2 bits, TC values were much worse than Hadamard values. On 6 needle items the dNLL was
  0.036 for TC and 0.009 for Hadamard. Keys behave the other way: TC at 3 bits matches Hadamard at 3 bits and
  can go down to 1.5 bits.
- In the middle tokens, K at 3 bits was as good as K at 8 bits. The remaining error comes mostly from V at 2 bits.
- **The team's snapkv_r40_kivi2 leaderboard collapse (22.67) is explained by its output format.** Its
  `decompress()` writes zeros at evicted positions and returns full length without a mask. A zero key gets
  logit 0, not −inf, so the evicted positions still take attention weight. Eviction needs either
  a correct mask or shorter, equal-length heads (this version).
- Variances of query-weighted keys reach 1e8 and overflow fp16, which gives NaN on decode. Store them in bf16.

Full write-up (Traditional Chinese): `experiments/fwnt_harness/METHOD.md` §4.7. Scripts:
`experiments/fwnt_harness/harness/` (`tc_probe.py` statistics, `make_tc_assets.py` assets, `sweep_std.py` sweeps).
