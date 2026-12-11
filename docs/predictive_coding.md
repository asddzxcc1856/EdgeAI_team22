# Predictive (conditional) coding on top of tce -> methods/tcp

## Summary

- Closed-loop linear MMSE prediction cuts the rate at equal y-space distortion, measured offline at KEEP 0.22 over 4 dev
  samples and tce budgets 96–160:
  - **K, cross-head:** 10–15%.
  - **V, from the decoded K of every head that kept the token plus decoded V of earlier heads:** 18–25%.
- Measured as a ratio gain at equal y-distortion (3 dev samples), `tcp` at budget 136 already beats `tce` at 160 on V,
  and is slightly behind on K:

  | config | ratio | relMSE K | relMSE V |
  |---|---|---|---|
  | tce b160 | 57.7 | 0.0257 | 0.198 |
  | tcp b136 | 68.0 | 0.0282 | 0.193 |

  So about **+18% ratio at matched distortion**.
- **Hard set (interim; the runs were killed at the worker time limit and requeued; they resume and append):**
  - On the 38 samples finished so far, `tcp__k22b136` has ratio 66.69 and perf 87.47, against `tce__k22b160` with
    56.79 and 85.40 on the same samples. That is **+17% ratio at equal-or-better score**.
  - `tcp__k22b120` (75.36) drops to perf 58.0 on the same 38 samples, mainly on cwe and multikey_3. Too far.
- Assets: `methods/tcp/pc_assets.pt` is 57.0 MB. With tc's basis (38.0 MB) the total is 95.0 MB = 90.6 MiB, within the
  100 MiB limit.
- Cost: compress and decompress are slower. See Timing.

## Method

### Space and target

Everything happens in tc's per-head y-space, y = F(x − mu): pre-RoPE K, or V. The same tce selection is used: KVzip
scores, KEEP fraction, and the per-(layer, head) kept masks.

### Coding order and predictor inputs

Within a layer, the order is:

1. K heads 0..7. Head h is predicted from the decoded K of the same token in heads a < h, using only those heads that
   kept the token.
2. V heads 0..7. Head h is predicted from:
   - the decoded K of all 8 heads that kept the token (K is fully decoded first), and
   - the decoded V of heads a < h that kept it.

### Predictor model

The predictor is the posterior mean of a **rank-R factor model** of the joint 2048-d (8 K heads + 8 V heads)
y-covariance:

- C = diag(d) (U diag(ev) Uᵀ + diag(psi)) diag(d), fitted on the correlation scale (exact diagonal).
- Calibration covariance: 16 calib contexts of about 10k tokens (disjoint from dev and hard), restricted to tokens kept
  by at least one head at KEEP 0.22 (`tools/pc_calib.py`).
- The predictor is

  ```
  pred_t = d_t U_t M⁻¹ Σ_b U_bᵀ D_b⁻¹ x_b,   M = diag(1/ev) + Σ_b U_bᵀ D_b⁻¹ U_b
  D_b = psi_b + noise_b / d_b²
  ```

  - x_b is the decoded input minus its decoded group mean.
  - noise_b is the ECSQ model quantization MSE of that input's group. It is known to the decoder from the integer
    scale/step codes, so the predictor accounts for quantized inputs (closed loop).
- One M per availability pattern (≤ 128 per head). Patterns are solved batched with Cholesky.

### Residual coding and side info

- The residual y − pred is coded exactly as tce codes y: an fp16 group mean, an int16 scale code, an int16 step code,
  ECSQ + rANS, and per-group budget allocation.
- Side info is identical to tce, and there are no extra bytes.
- Decoded value = pred + mean + dequantised residual.
- Encoder and decoder run the same routine (`_chain`), so the predictions match bit-exactly.
  - A CPU roundtrip test showed 0.0 max reconstruction difference and every symbol consumed.
  - The hard-set runs decode correctly.

## Offline study (closed loop, `tools/pc_eval.py`)

### Setup and metric

- Dev samples (S = 4k–16k): `niah_multikey_3`, `lb_hotpotqa_e`, `ruler_qa_1`, `ruler_vt`, all at KEEP 0.22.
- Every scheme runs the real tce ECSQ on the residuals.
- Rate = stream bits per vector. Side info is equal across schemes.
- D = mean relative MSE over (layer, head) groups with n ≥ 16.
- Saving = rate reduction at equal D versus independent tce coding (log-D interpolation over B = 96/128/160).

### First run: 1 sample, full-rank predictor restricted to the top-r y components

r = 128 is all components, r = 32 the top 32 only.

| scheme | B96 | B128 | B160 |
|---|---|---|---|
| Kx r32 (cross-head K) | 9.2% | 7.2% | 5.6% |
| Kx r128 | 13.5% | 11.9% | 10.0% |
| Vk r32 (V from own K) | 1.4% | 0.9% | 1.1% |
| Vk r128 | 7.3% | 6.6% | 6.5% |
| Vx r32 (cross-head V) | 3.0% | 2.4% | 1.9% |
| Vx r128 | 9.3% | 7.7% | 6.7% |
| **Vkx r128 (all K + earlier V)** | **18.7%** | **16.5%** | **15.2%** |

Restricting to the top PCA components loses most of the gain: the predictable part is spread over many components.
V benefits mostly from the *other* heads' K, not from its own K alone. So the full 2048-d joint model is needed, and a
low-rank factor model is the way to fit it in the asset budget.

### Second run: factor model rank (3 samples; mean of the two runs, 2 + 1 samples, weighted)

| scheme | B96 | B128 | B160 |
|---|---|---|---|
| Kx rank 128 | 12.5% | 10.3% | 8.5% |
| Kx rank 256 | 13.7% | 11.5% | 9.7% |
| **Kx rank 384** | **14.1%** | **11.9%** | **10.1%** |
| Kx full cov | 14.2% | 12.2% | 10.3% |
| Vkx rank 128 | 16.9% | 14.0% | 12.2% |
| Vkx rank 256 | 21.6% | 18.4% | 16.4% |
| **Vkx rank 384** | **23.2%** | **20.2%** | **18.3%** |
| Vkx full cov | 25.2% | 22.3% | 20.7% |

- Rank 384 gets 95% of the full-covariance gain on K and about 90% on V.
- Assets: U is fp16 [36, 2048, 384] = 57 MB. A full covariance would be 302 MB fp16, which does not fit.
- The relative saving is smaller at higher rate (B160 < B96). That fits a roughly constant gain in dB becoming a
  smaller fraction of a larger rate.

### y-space check of the real codec (`tools/tcp_validate.py`, 3 dev samples, RTX 4090, KEEP 0.22)

| config | ratio | relMSE K | relMSE V | t_comp | t_dec |
|---|---|---|---|---|---|
| tce b160 | 57.73 | 0.0257 | 0.1978 | 13.6 s | 2.9 s |
| tce b136 | 67.93 | 0.0342 | 0.2500 | 13.9 s | 2.9 s |
| tcp b160 | 57.70 | 0.0211 | 0.1491 | 21.0 s | 9.6 s |
| tcp b136 | 67.99 | 0.0282 | 0.1933 | 20.8 s | 10.5 s |
| tcp b120 | 76.97 | 0.0345 | 0.2276 | 23.3 s | 12.3 s |

- At equal ratio, tcp cuts relMSE by 18% (K) and 25% (V).
- tcp b120 matches tce b136 on K and is clearly better on V, at a 13% higher ratio.
- These timings are from the first version, which looped over availability patterns. The batched version is used in the
  hard runs.

## Results on the hard set (110 samples, KEEP 0.22)

These results are **interim**. Both runs were killed by the worker Slurm time limit at 05:28 after 38 and 45
samples. The job files are requeued as `queue/03_tcp_k22b136.job` and `queue/03_tcp_k22b120.job`. kvbench resumes and
appends to the same result files.

The remaining samples use the faster `cholesky_solve` version of the code. It is mathematically the same predictor;
results differ only at the level of float rounding.

Common samples with `results/hard_tce_k22b160.jsonl` (`harness/cmp.py`):

| run | n | ratio | perf |
|---|---|---|---|
| tce__k22b160 (same samples) | 38 | 56.79 | 85.40 |
| **tcp__k22b136** | 38 | **66.69** | **87.47** |
| tcp__k22b120 | 38 | 75.36 | 58.03 |

Per-task sums for the 38–45 samples run so far (`harness/bytask.py`):

| task | tce k22b160 | tcp k22b136 | tcp k22b120 |
|---|---|---|---|
| ruler_cwe | 3.4 | 4.3 | 0.9 |
| ruler_fwe | 11.0 | 10.7 | 10.0 |
| ruler_niah_multikey_3 | 5 | 6 | 2 |
| ruler_qa_2 | 2 | 1 | 1 |

- b136 is +17% ratio at equal or better score so far.
- b120 is +31% ratio but breaks cwe and multikey_3, even though its y-space distortion is about that of tce b136.
- Equal-score point: between 120 and 136, probably about 130–136.

## Timing

Hard-set runs on the PRO 6000, first-version code (per-pattern loop / `cholesky_inverse`), samples ≤ 11k tokens:

| codec | compress | decompress |
|---|---|---|
| tce | 4.2 s | 2.0 s |
| tcp | 10.7 s | 8.2 s |

- The maximum end-to-end time per sample was 31 s, against the 60 s per sample limit.
- The cost is many small GPU ops: 576 head steps, each with up to 15 source blocks and a batched Cholesky over ≤ 128
  availability patterns.
- A CPU profile showed the batched `cholesky_inverse` dominated. It was replaced by `cholesky_solve` against the 128
  target columns: 5× faster on CPU, and the roundtrip test still gives 0.0 max reconstruction difference. GPU timing
  of the new code will show in the resumed hard runs.
- If time becomes an issue, `PC_RANK = 256` costs about 2 points of V saving and should roughly halve the Cholesky
  cost.

## Notes, limits, and next steps

- The **K budget split** is still to do. The saving is larger for V than for K, so moving bits from V to K (e.g. K 144 /
  V 120) is probably better than equal budgets at the same total. The asymmetric tce runs showed K errors hurt more
  (k96v160 was worse than k160v96).
- **Head order.** Natural order 0..7 was used. A greedy order would add a little on K only; it was not tested.
- **Calibration** used tokens kept by at least one head (`cov_u`). The all-token covariance (`cov_all`) is also
  available in `calib_cov.pt`, but that file has been deleted. To reproduce: `tools/pc_calib.py "0.22 16"`.
- KEEP: the calibration used KEEP 0.22. The factor model is not specific to KEEP, but the noise model is adaptive, so
  0.20–0.25 should behave the same. Only 0.22 was tested.
- **Determinism.** Prediction uses fp32 GPU matmuls and Cholesky in identical order in the encoder and decoder of the
  same process and device. A different GPU or library version between compress and decompress could break bit-exactness
  of the prediction. This is a mismatch-drift risk of the same kind tc already has for its float decode, but here it
  feeds back into the prediction chain.

## Files

- `tools/pc_calib.py`: joint 2048-d K/V calibration covariance (script job).
- `tools/pc_eval.py`: closed-loop offline study (script job). Arguments: `KEEP nsamp budgets variants covset offset`.
- `tools/build_pc_assets.py`: rank-R factor-model assets (script job). Built with `methods/tcp/pc_assets.pt` R=384, `u`.
- `tools/tcp_validate.py`: y-space validation, tce vs tcp.
- `methods/tcp/`: the codec.
  - `PC_RANK`, `PC_KX`, `PC_V` switches.
  - Fallbacks: `assets.pt` falls back to `../tc`, `pc_assets.pt` to `../tcp`.
  - Variants: `tcp__k22b136`, `tcp__k22b120`.
