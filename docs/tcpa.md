# tcpa: attention-matching compaction + predictive ECSQ coding (submission candidate)

`methods/tcpa` = `methods/tcp` (KVzip selection, tc PCA basis, closed-loop cross-head/V-from-K prediction, ECSQ + rANS)
plus the attention-matching (AM) machinery from `methods/tc`. AM runs after selection and before encoding, in place on
`kv`, exactly as in tc. The codec then un-RoPEs the (AM-modified) kept K and codes it as in tcp.

## Port details

- Copied verbatim from `methods/tc/compress.py`:
  - **Config:** `AM`, `AM_NQ`, `AM_IT`, `AM_LR`, `AM_LAM`, `AM_POSJIT`, `AM_MAXT`, `AM_SELFQ`, `SELFQ_GEN`, `SELFQ_W`,
    `SELFQ_TEXT`, `AM_KEYS`.
  - **Methods:** `_selfstudy`, `_am`.
  - **`compress()`:** the score/self-study/AM section (`N_QCOMP = AM_NQ` probes from the reconstruction feed; the
    `AM_SELFQ` prefill queries; self-study queries; the AM call on the final kept mask).
  - **Class attribute:** `query_window = AM_SELFQ if (AM and AM_SELFQ) else 64`.
- Not ported: tc's `MASS_DUP`, Lloyd/bit-packing, and the `_lnv` stats. These are not used by tcp.
- Added the `t_am` stat in `last_stats`.
- `_score` is byte-identical in tc, tcp, and tcpa.
- With `AM=False` and the same settings, tcpa produces exactly tcp's streams. A CPU test showed identical
  `w`/`n`/`m`/`c`/`d` tensors, with every symbol consumed at decode.

## Single assets file

- `methods/tcpa/assets.pt` = tc basis (`Fk`, `Fv`, `mk`, `mv`; fp32) + predictor (`pc_U` fp16 [36, 2048, 384], `pc_ev`,
  `pc_d`).
- Size: **95,019,716 B = 90.6 MiB**, within the 100 MiB limit.
- The loader reads `assets.pt` from the method's own directory. Variants made by `harness/variant.py` fall back to
  `../tcpa/assets.pt`. `TC_ASSETS` is still honoured.
- No other files are read.

## Speed changes vs tcp (same output bits)

- Per-input-block predictor terms (U_b/D_b and U_bᵀD_b⁻¹U_b) are computed once per block (`_pc_blk`) and reused by
  later heads and by the V chain. Before, they were recomputed per target head: 16 instead of about 120 R×128×R
  products per layer.
- Per-head `mt[a].any()` syncs are hoisted.
- Pattern solves use `cholesky_solve` against the 128 target columns (already in tcp).

## Timing (worst case)

The 4 longest hard samples (S ≈ 16.0k, `niah_multivalue`), `tcpa__am16b136`, on an **RTX 4090**, timed by
`tools/tcpa_time.py` (sync-timed sections). There is no 5090 on the cluster. A 5090 should be faster than a 4090, but
its time was not measured.

| part | time |
|---|---|
| KVzip scoring (`_score`, same as tc) | 11.0 s |
| AM (36 layers, 1024 probe queries × 4 heads, 50 Adam iterations) | 5.6–5.8 s |
| encode (predictive chain + ECSQ + rANS) | 5.9 s, of which prediction 2.7 s |
| compress total (incl. `torch.save`) | 22.7–23.2 s |
| decompress | 5.9–6.0 s: rANS 2.4 s, prediction 2.7 s, rest is transforms and gather |
| **worst compress + decompress** | **29.0 s** |

- Peak GPU memory is 21.7 GiB including the 16.4 GB model. That is the same order as tc+AM; on a 24 GB card it is
  tight but fine.
- Decode is not the bottleneck. Scoring is, and it is shared with every KVzip-based method. At 16k tokens the codec
  adds about 6 s of encode and about 3.5 s of decode over tce.

## Hard set (110 samples, `--qa-split`)

**Pending.** The run is queued as `queue/03_tcpa_am16b136.job` and will write `results/hard_tcpa_am16b136.jsonl`.
At 06:48 it had 9 jobs ahead of it and only 3 workers alive.

When it finishes, compare with:

```
.venv/bin/python harness/cmp.py results/hard_baseline.jsonl results/hard_sub8.jsonl \
    results/hard_tc_am16b192.jsonl results/hard_tcpa_am16b136.jsonl
```

Expected ratio is about 93 (measured on the longest samples). For reference, tc+AM at KEEP 0.16 with the 1.5-bit
budget 192 ran at ratio 63.3 and perf 82.7 on its first 49 samples, against sub8 at 63.3 and 83.9.

## Files

- `methods/tcpa/compress.py`
- `methods/tcpa/assets.pt` (single merged assets file)
- `methods/tcpa__am16b136/`: `AM=True AM_NQ=1024 AM_IT=50 AM_LR=0.04 KEEP=0.16 K_BUDGET=V_BUDGET=136`
- `tools/tcpa_time.py`: worst-case timing with breakdown. Script job:
  `--script-args "methods/<m>/compress.py <n_longest> [KEY=VAL,...]"`.
