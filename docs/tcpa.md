# tcpa: attention-matching compaction + predictive ECSQ coding (submission candidate)

`methods/tcpa` = `methods/tcp` (KVzip selection, or optionally chunked KVzip scoring ported from tc: `SCORER`,
`CHUNK_SZ`, `CHUNK_PREV`, `AGG`, `REPEAT_TEXT2`, default off; tc PCA basis, closed-loop cross-head/V-from-K prediction, ECSQ + rANS)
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

Common samples from `harness/cmp.py`:

| run | ratio | perf |
|---|---|---|
| sub8 | 63.98 | 78.14 |
| tc_chm64am16b192 (tc 1.5 bit, chunk selection + AM, KEEP 0.16) | 61.98 | 81.54 |
| **tcpa_am16b136** (KVzip selection + AM + predictive ECSQ, KEEP 0.16) | **91.57** | **84.42** |
| tcpa_c64am16b136 (chunk selection, N_SINK 64, AGG mean) | 88.80 | 81.73 |
| tcpa_am14b136 | 103.88 | 82.21 |
| tcpa_am20b136 | 73.98 | 92.44 |

Per-task sums (`harness/bytask.py`):

| task (n) | sub8 | tc_chm64am16b192 | tcpa_am16b136 | tcpa_c64am16b136 |
|---|---|---|---|---|
| lb_2wikimqa_e (8) | 5 | 4 | 6 | 5 |
| lb_hotpotqa_e (8) | 0 | 2 | 0 | 1 |
| lb_passage_retrieval_en_e (8) | 5 | 8 | 5 | 8 |
| lb_triviaqa_e (8) | 8 | 8 | 8 | 8 |
| ruler_cwe (12) | 3.7 | 1.4 | 6.5 | 5.9 |
| ruler_fwe (18) | 16.0 | 16.67 | 16.0 | 16.33 |
| ruler_niah_multikey_3 (6) | 6 | 6 | 6 | 2 |
| ruler_niah_multivalue (12) | 11.25 | 10.75 | 11.75 | 9.75 |
| ruler_qa_1 (12) | 5 | 7 | 6 | 7 |
| ruler_qa_2 (18) | 6 | 5 | 6 | 6 |
| **total** | 65.95 | 68.82 | **71.25** | 68.98 |

- **Chunk selection does not help tcpa.** On top of AM + predictive coding, `c64` loses 2.7 points against KVzip
  single-pass selection (81.7 vs 84.4) and gets a 3% lower ratio, because N_SINK 64 forces more entries.
  - It gains on passage_retrieval and qa_1.
  - It loses on multikey_3 (2 vs 6) and multivalue.
  - It does give faster scoring; see Timing below.
- `tcpa_c64am12b136` was 54/110 at the time of writing, still running on the old code. On the 55 samples it shares with
  the runs below:

  | run | ratio | perf |
  |---|---|---|
  | c64am12 | 111.9 | 65.1 |
  | c64am16 | 86.8 | 81.7 |
  | am16b136 | 90.4 | 93.0 |
  | am16k144v112 (coordinator's K-heavy split) | 95.9 | 92.1 |

  So the K-heavy split gives +6% ratio for −0.9 perf against equal budgets. I did not make a chunk-scorer K-heavy
  variant, because chunk selection is already behind.

## MAGMA abort fix (commit f6d678c)

- **Symptom:** the worker process died with `magma_queue::setup_ptrArray(): Assertion 'ptrArray__ != NULL'` (exit
  134) on long samples on 24 GB cards. It happened 5 times on the test, dev, and hard runs.
- **Cause:** MAGMA's batched Cholesky/solve allocate pointer arrays with raw `cudaMalloc`. They assert-abort instead
  of raising when PyTorch's caching allocator holds the free memory.
- **Fix:** every CUDA linalg call in tcpa runs inside a scoped `_Cusolver()` context:
  - `torch.backends.cuda.preferred_linalg_library("cusolver")`, restored on exit;
  - covers `inv(F)` at init, the predictor `cholesky` / `cholesky_solve` in both compress and decompress, and the
    `refit_v` Cholesky.

  cuSOLVER takes its workspaces through PyTorch's allocator, so a shortage is an ordinary, catchable OOM.
- **Pattern solves** are batched in fixed chunks of `PC_PCHUNK = 32`, and the per-row gather in chunks of 256 rows
  (48 MiB instead of 192 MiB). Chunk boundaries are the same on both sides.
- **Verified:**
  - CPU roundtrip: encoder reconstruction equals decoder reconstruction, and every symbol is consumed.
  - `tools/tcpa_time.py` with PyTorch's allocator capped at 22.5 GiB to emulate a 24 GB card:
    - all 72 of 72 chains bit-exact, on the 6 longest 16k test samples back-to-back (PRO 6000, capped) and on 2 of
      the longest hard samples with the chunk scorer (real 4090, capped);
    - per-section peak allocated memory, model included: score 20.3 GiB (chunk scorer 19.4), AM 19.7, encode
      20.9–21.0, decode 18.1–18.3.
  - kvbench stress on the 10 longest test samples, including the two that follow the crash point: all OK.

## Timing (worst case, 16k tokens)

| setup | scoring | AM | encode | decompress | compress + decompress |
|---|---|---|---|---|---|
| `tools/tcpa_time.py`, KVzip scorer, 4090 | 11.0 s | 5.7 s | 5.9 s | 6.0 s | 29.0 s worst |
| `tools/tcpa_time.py`, chunk scorer, 4090 | 6.6 s (first, cold call 10 s) | 6.4–6.9 s | 5.5 s | 5.1–6.5 s | about 25 s steady, 40.5 s on the first (cold) call |

The chunk scorer is about 4.4 s faster than the single KVzip pass.

Hard runs (harness `t_compress + t_decompress`, 16k samples):

| run | GPU | median | max |
|---|---|---|---|
| tcpa_am16b136 | 4090 on cp14 (node shared with a second worker) | 43.5 s | 55.7 s (decode up to 13–15 s) |
| tcpa_c64am16b136 | 3090 on cp09 | 31.6 s | 33.2 s (decode 3.2 s) |

- The cp14 numbers are inflated by host contention: the same code decodes 16k in 6 s on an unshared 4090. The
  per-layer predictive chain launches many small kernels, so it is sensitive to CPU and launch speed.
- An RTX 5090 with a free host should be at or below the 4090 steady-state numbers, about 25–30 s. Not measured.

## Files

- `methods/tcpa/compress.py`
- `methods/tcpa/assets.pt` (single merged assets file)
- `methods/tcpa__*`: variants generated with `harness/variant.py`, including `c64am16b136` and `c64am12b136`
  (`SCORER="chunk" AGG="mean" N_SINK=64 AM=True AM_NQ=1024 AM_IT=50 AM_LR=0.04 K/V 136`, KEEP 0.16 / 0.12).
- `tools/tcpa_time.py`: worst-case timing with breakdown, the encoder/decoder bit-exact check, per-section peak memory,
  and an optional allocator cap. Script job:
  `--script-args "methods/<m>/compress.py <n_longest> <KEY=VAL,...|-> <hard|test|dev> <cap GiB>"`.
