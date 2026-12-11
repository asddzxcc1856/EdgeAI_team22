# VQ prototype: learned vector quantization vs tc scalar quantization (2026-12-12)

Question: does learned VQ of tc's transformed KV coefficients beat tc's scalar quantizer by enough at
0.5–1.5 bits/dim to justify building a VQ codec, with the goal of moving from about 64x toward 200x?

**Answer: no.** At equal distortion, the best VQ saves about 6% of bits on K and 14% on V (at 1 bit/dim).
Even an ideal coder for Gaussian sources would save only about 26% (K) and 33% (V). Getting from 64x to
200x needs about 3x fewer bits, and changing the quantizer cannot deliver that. Entropy-coded scalar
quantization does better than any VQ tried here and needs no codebooks.

## Setup

- Code: `tools/vq_proto_collect.py` (GPU, taps `methods/tc` `_encode`) and `tools/vq_proto.py` (modes train / eval / stage1 /
  rvq / diag). Results are in `scratch_vq/` (`pq_{k,v}.pt` codebooks, `res_*.pt`). To save space, the calibration tensors
  were deleted afterwards and `dev_L<li>.pt` now holds only dev sample 0, which the ECSQ self-test uses. Rerun the
  collect jobs to reproduce the full study.
- Entries: only the entries tc actually codes. tc ran with KEEP=0.16 (16.1% kept, the first token is raw), and y = F(x − mu)
  comes from `methods/tc/assets.pt`. K has RoPE removed, as in tc.
- Training data: 16 contexts of about 9.5k tokens each built from `calib/texts.json`. 14 contexts are used for training and 2 are held out to
  fit the D(b) tables. Evaluation data: 8 dev samples, the first sample of each of 8 tasks. All of them are RULER 16k
  (fwe, niah ×6, qa_1). There is no LongBench in the eval set. Training and evaluation data are disjoint.
- Metric: relative MSE in y-space = Σerr² / Σ(y − group mean)², computed per (sample, layer, head) group and then averaged
  over 2304 groups (groups with fewer than 16 vectors are skipped). Every method uses tc's per-group fp16 mean/std as side
  information, so the side information cancels out of the comparison.
- Rates: 64/96/128/160/192 bits per 128-d vector = 0.5/0.75/1.0/1.25/1.5 bits/dim.

Methods compared:
- **scalar**: an exact reimplementation of tc (Gaussian gains, integer water-filling, Gaussian Lloyd-Max).
- **PQ[layout]**: universal product-VQ codebooks trained with k-means on normalized z = (y − m)/s, after sorting each group's
  dimensions by s. The layout gives the block sizes in that order (for example `4x32` = 32 blocks of 4 dims). Each block size has a
  ladder of 2^1..2^16 codewords. Bits per block come from greedy water-filling with operational D(b) from the holdout, and
  the nearest-neighbour search uses the weighted (s²) metric.
- **ECSQ**: a uniform scalar quantizer with one step per group. The rate is the ideal arithmetic-coding length under a
  per-component N(0, s²) model, so it needs no tables and no codebooks. Reconstruction uses Gaussian bin centroids.
- **RDgauss**: the Gaussian reverse water-filling bound on the per-group variances. No coder that only uses second-order
  statistics can beat it.

## Main result (mean relative MSE; [dB gain over scalar | scalar rate in bits/dim that gives the same distortion])

K:

| method | 0.5 | 0.75 | 1.0 | 1.25 | 1.5 |
|---|---|---|---|---|---|
| scalar (tc) | 0.0938 | 0.0596 | 0.0408 | 0.0291 | 0.0212 |
| best PQ `4x32` | 0.0873 [+0.31 \| 0.54] | 0.0550 [+0.35 \| 0.80] | 0.0378 [+0.33 \| 1.06] | 0.0274 [+0.27 \| 1.30] | 0.0206 [+0.13 \| 1.52] |
| ECSQ | 0.0844 [+0.46 \| 0.56] | 0.0516 [+0.63 \| 0.85] | 0.0337 [+0.83 \| 1.14] | 0.0227 [+1.07 \| 1.44] | 0.0155 [+1.35 \| 1.75] |
| RDgauss bound | 0.0670 [+1.46 \| 0.69] | 0.0398 [+1.75 \| 1.02] | 0.0254 [+2.07 \| 1.36] | 0.0167 [+2.40 \| 1.69] | 0.0113 [+2.75 \| 2.00] |

V:

| method | 0.5 | 0.75 | 1.0 | 1.25 | 1.5 |
|---|---|---|---|---|---|
| scalar (tc) | 0.5098 | 0.4000 | 0.3143 | 0.2454 | 0.1905 |
| best PQ `8x16` | 0.4719 [+0.34 \| 0.58] | 0.3567 [+0.50 \| 0.87] | 0.2689 [+0.68 \| 1.16] | 0.2021 [+0.84 \| 1.44] | 0.1527 [+0.96 \| 1.72] |
| ECSQ | 0.4536 [+0.51 \| 0.62] | 0.3377 [+0.74 \| 0.93] | 0.2500 [+0.99 \| 1.23] | 0.1830 [+1.27 \| 1.54] | 0.1323 [+1.59 \| 1.86] |
| RDgauss bound | 0.3857 [+1.21 \| 0.79] | 0.2711 [+1.69 \| 1.15] | 0.1913 [+2.16 \| 1.50] | 0.1352 [+2.59 \| 1.84] | 0.0956 [+3.00 \| 2.18] |

How to read the tables: PQ at 1.0 bits/dim matches scalar at 1.06 (K) and 1.16 (V) bits/dim. ECSQ at 1.0 matches scalar at 1.14 (K)
and 1.23 (V). Using the bound in reverse, the ideal Gaussian coder at 1.0 matches scalar at 1.36 (K) and 1.50 (V).

Other PQ layouts were worse:
- K: `4x8,8x12` gained +0.21 dB, `2x64` +0.20 dB and `4x16,8x8` +0.17 dB at 1.0 bits/dim. `1x128` (data-trained scalar levels) lost 0.17 dB
  and `2x8,4x8,8x6,16x2` lost 0.31 dB.
- V: `4x32` gained +0.46 dB, `4x8,8x12` +0.38 dB, `4x16,8x8` +0.25 dB, `4x8,16x6` +0.20 dB, `2x64` +0.16 dB and `1x128` +0.02 dB.
- Mixed block-size layouts allocate badly at low rates. On V they lose 0.55–0.91 dB at 0.5 bits/dim (K: −0.04 to −0.17 dB).

The worst layers at 1 bit/dim (scalar / best PQ / ECSQ / bound) are:
- K: L07 0.094/0.087/0.082/0.062, L15 0.064/0.058/0.056/0.042, L13 0.063/0.059/0.055/0.041.
- V: L31 0.380/0.335/0.275/0.219, L33 0.380/0.337/0.282/0.222, L30 0.374/0.336/0.285/0.222.

The gains are about the same in every layer. No layer has a large gain that the averages hide.

## Why VQ cannot do much better here

1. **The coefficients have no structure beyond second order.** Two tests show this.
   - *Head-specific codebooks.* We trained 8-d codebooks with 2^8 codewords for each (layer, head) and each block of the natural PCA
     order, and compared them on dev with the universal codebook (112 heads). For K they gain +0.21 dB on dims 0–7 and
     0.00±0.05 dB everywhere else. For V they gain +0.71/+0.35/+0.24 dB on the top 3 blocks and below 0.1 dB on the rest.
   - *Learned 128-d VQ first stage plus scalar coding of the residual, at equal total rate.* The first stage was shared per layer
     (2^8, 2^10 or 2^12 codewords) or per (layer, head) (2^8 codewords). For K it gains −0.16 to +0.06 dB and for V +0.05 to +0.25 dB.
     The 2^12 per-layer codebook costs 36 MiB per K or V, so V's best case (+0.25 dB) is not worth that memory.
2. **Space-filling gain is small with practical codebooks.** On unit-variance z at 1 bit/dim (holdout):
   - Scalar Lloyd: −4.26 dB
   - PQ: 4-d −4.54 dB, 8-d −4.75 dB, 16-d with 2^16 codewords −5.04 dB
   - RVQ: 16-d 2×2^8 −4.6 dB, 32-d 2×2^16 −4.9 dB, 32-d 4×2^8 −4.5 dB, 64-d 4×2^16 −4.5 dB (K; V is about 0.1–0.2 dB worse)
   - Shannon bound: −6.02 dB

   RVQ is never better than single-stage PQ of the same rate. About 1 dB of the gap stays out of reach of fixed-rate VQ at
   these codebook sizes.
3. **The geometry works against VQ for K.** K's spectrum is steep. The dimensions that carry most of the distortion get
   3–6 bits each, where 4-d VQ barely beats Lloyd-Max. Within a block the variances are unequal, and a universal codebook
   for equal-variance inputs does not fit that. This is why K gains less than V, which has a flat spectrum and many
   dimensions near 1 bit.
4. **The largest part of the scalar→bound gap is the fixed-rate restriction, not the scalar shape.** ECSQ removes
   that restriction and gains 0.8–1.0 dB at 1 bit/dim, which is 2–3x what PQ gains. The remaining ~1.2 dB to the bound
   would need high-dimensional lattice or trellis coding plus entropy coding.

## Cost

- **Codebook memory.** The ladder for one block size is Σ_b 2^b·d·2 B. That is 1 MiB for d=4 and 2 MiB for d=8 (fp16), so the
  best layouts need 1–2 MiB per K or V, far below the ~60 MiB budget. Per-(layer, head) codebooks are the expensive option:
  a 2^8 codebook per head costs 18 MiB per K or V, and a 2^12 per-layer stage costs 36 MiB. Neither one helps.
- **Encode time.** We timed brute-force chunked NN search in pure torch, unoptimized, over 5.8M vectors at 1 bit/dim and extrapolated to 16k tokens × 36 × 8 × 16% for
  K+V. On the RTX PRO 6000 it takes about 0.6–0.7 s. On the RTX 3090 it takes about 6.5–6.8 s, most likely dominated by the 2^15–2^16
  codebooks. Capping the codebooks at 2^12 should be much faster, but we did not measure its speed or its quality cost.
- **Decode time.** Decoding is a table gather, which should take well under 0.1 s (estimated, not timed).
- **ECSQ.** ECSQ needs no assets. Its encode is elementwise. A real implementation needs an arithmetic or rANS coder with
  Gaussian CDFs, and an interleaved GPU rANS decoder is extra engineering work.

## Recommendation

**Do not build a VQ codec to reach 200x.** At equal distortion it saves about 6% (K) and 14% (V) of bits, which is only about
10% overall, for example 64x → about 70x. If quantizer work is still wanted, **entropy-coded scalar quantization** (a uniform
step per group, Gaussian-model rANS) is a better choice than VQ. It saves about 12% (K) and 19% (V) at 1 bit/dim and more at 1.5
bits/dim, and needs no codebooks. Even so, quantizer changes are capped at about 26–33% (the Gaussian bound), so they cannot
reach 3x.

The larger levers are elsewhere:
- Keeping fewer entries.
- Allocating rate across layers and heads by sensitivity.
- Cross-head decorrelation, estimated at about 3.6 dB (K) / 3 dB (V). That is more than PQ and ECSQ together, but it needs
  shared token sets.
- Hybrid: if V's top dimensions turn out to matter, a per-head codebook for V's top 24 dims gives at most about 0.2 dB overall.
