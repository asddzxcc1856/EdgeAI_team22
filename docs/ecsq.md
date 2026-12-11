# ECSQ codec (tce): entropy-coded scalar quantization with GPU rANS (2026-12-12)

`methods/tce` is `methods/tc` with one part replaced. tc used Gaussian Lloyd-Max levels, integer water-filling and
bit packing. tce uses a uniform scalar quantizer with one step per (layer, head) and an exact rANS entropy coder.
Token selection (KVzip, KEEP), the PCA transforms (`assets.pt`, a symlink to `../tc/assets.pt`; copies made by
`variant.py` fall back to `../tc/assets.pt`), RoPE handling and decompress layout are all unchanged.
The codec is pure torch: no extra packages and no triton.

## Codec (tools/ecsq.py; the same class is inlined in methods/tce/compress.py as `_ECSQ`)

- **Side information per (layer, head).** Stored per component: the mean (fp16, as in tc) and a scale code
  cs = round(16·log2 σ) (int16; replaces tc's fp16 std and uint8 bit table). Stored once per group: a step code cd (int16),
  step Δ = 2^(cd/16). The side information is about 1.6 bits per vector at 16k tokens, slightly less than tc's.
- **Quantizer.** v = (y − mean)/Δ and q = sign(v)·⌊|v| + ½ − θ⌋, with θ = 0. A dead-zone of θ = 0.15 changed distortion by
  less than 1%, so it is not used.
- **Models.** There are 153 static tables, one per integer index k = cs − cd − K_LO. Table k is the pmf of N(0, r²) with
  r = 2^((k+K_LO)/16) after quantization. Its support is |q| ≤ ⌈16r + ½⌉; the outer bins absorb the tails, and every symbol
  gets frequency ≥ 1, so outliers of 60σ still roundtrip exactly. Probabilities use 16-bit precision.
  - Components with r < 2^-3 (k < 0) are not coded; they are reconstructed at the mean.
  - Reconstruction uses the model's bin centroid times Δ.
  - Both sides compute the table index from stored integers, so the model choice is exact.
  - The tables are built on the CPU in float64 at `__init__`. The slot→symbol lookup table takes 19 MiB of GPU memory.
- **Rate allocation.** For each group, cd is the finest step whose model rate Σ_c H(k_c) is at most the budget
  (`K_BUDGET`/`V_BUDGET`, bits per vector). This gives continuous reverse water-filling: one step per group, and
  low-variance components get fractional or zero rate. The actual coded size comes within about 1–2% of the model rate.
- **rANS.**
  - 32-bit state, 16-bit renormalization (at most one word per symbol).
  - Symbol i goes to lane i mod L at step i div L, with L = ⌈N/4096⌉ lanes. Each of the 4096 steps is about 12 torch
    elementwise ops over all lanes (launch-bound, independent of context length).
  - Each lane's stream holds its final state and then its words in decode order. Per-lane word counts are stored as int16:
    6 bytes per 4096 symbols, about 0.3% overhead.
  - Measured overhead against the ideal code length (−log2 of quantized probabilities): 0.3%.

### Self-test (`--method script:tools/ecsq.py --script-args selftest`)

The test runs on 2M random symbols covering all tables with outliers, and on real tc coefficients from one 15.7k-token dev
sample (730k kept vectors per K or V, all 36 layers). Roundtrip was exact at every budget and the final states checked out.

| per K or V, 15.7k tokens | symbols | encode | decode |
|---|---|---|---|
| RTX 3090 | 52–93 M | 0.73–0.76 s | 0.93–1.01 s |
| RTX 4090 (first version, before the lane layout fix) | 52–93 M | 0.88 s | 1.22 s |
| RTX PRO 6000 Blackwell | 52–80 M (K) | 0.77–0.79 s | 0.99–1.00 s |

Coded stream vs budget (bits per vector): K 63.4 / 126.6 / 190.0 and V 62.9 / 124.0 / 189.1 at budgets 64 / 128 / 192.
The relative MSE in y-space on this sample: K 0.089 / 0.0365 / 0.0170 and V 0.471 / 0.271 / 0.143.

## Validation (a): y-space distortion vs size, same token selection (tools/tce_validate.py, RTX 3090)

The test used 3 dev samples (ruler16384_fwe, lb_hotpotqa_e, ruler16384_vt) with KEEP = 0.16 for all methods. Relative MSE
is computed in y-space over the kept entries for each (layer, head) and averaged. The ratio comes from the `torch.save`
size of the full compressed object (masks, raw tokens and side information included).

| method | ratio | rel MSE K | rel MSE V | compress | decompress |
|---|---|---|---|---|---|
| tc b192 (= sub8) | 64.8 | 0.0241 | 0.1962 | 18.3 s | 0.49 s |
| tc b160 | 77.4 | 0.0326 | 0.2508 | 18.1 s | 0.47 s |
| **tce b160** | **78.9** | 0.0252 | 0.1976 | 19.5 s | 2.13 s |
| tce b144 | 87.7 | 0.0304 | 0.2309 | 19.6 s | 2.14 s |
| tce b128 | 98.4 | 0.0370 | 0.2689 | 19.5 s | 2.13 s |
| tce b96 | 130.0 | 0.0561 | 0.3576 | 19.7 s | 2.14 s |

- **Equal distortion.** tce b160 (78.9x) matches tc b192 (64.8x), a ratio gain of +22%. tce b144 (87.7x) is already better
  than tc b160 (77.4x) on both K and V; interpolating, the equal-distortion point is about b136, roughly 92x, a gain of about
  +19%. These gains agree with the prototype's prediction (docs/vq_prototype.md: about 12% (K) / 19% (V) fewer bits).
- **Time.** Compress takes 1.4 s longer than tc; most of compress is still KVzip scoring. Decompress takes about 2.1 s per
  16k sample on a 3090, against tc's 0.5 s.
- **Memory.** Peak extra GPU memory in compress is +2.3 GiB, against tc's +1.6 GiB. The first version used int64 buffers and
  ran out of memory on a 24 GB card; that has been fixed.

## Validation (b): end-to-end on data/hard.jsonl (110 samples, all at KEEP 0.16)

The results files are `results/hard_tce_*.jsonl`; sub8 is `results/hard_sub8.jsonl`. Scores are from
`harness/cmp.py results/hard_baseline.jsonl ...` and cover all 110 samples.

| method | ratio | perf | Δ vs sub8 | niah_multikey_3 (n=6) | qa_1 (n=12) |
|---|---|---|---|---|---|
| tc b192 (sub8) | 63.98 | 78.14 | | 6 | 5 |
| **tce b160** | **77.92** | **80.55** | +2.4 | 5 | 5 |
| **tce b128** | **96.90** | **77.74** | −0.4 | 2 | 4 |
| tce K160 / V96 | 96.58 | 76.28 | −1.9 | 2 | 5 |
| tce K96 / V160 | 96.84 | 73.14 | −5.0 | 0 | 3 |
| tce b96 | 127.50 | 70.83 | −7.3 | 1 | 3 |

- **tce b160 (y-space distortion equal to sub8) scores at least as well as sub8 at 1.22x the ratio** (77.9x vs 64.0x).
- **tce b128 gives the same total score as sub8 (−0.4, within noise) at 1.51x the ratio** (96.9x vs 64.0x). The mix shifts,
  though: niah_multikey_3 (UUID key→value retrieval) drops from 6/6 to 2/6, while passage_retrieval (+2), qa_2 (+1) and
  cwe (+0.5) rise slightly. The multikey_3 loss looks real, because the task degrades monotonically with rate (6/5/2/1 at
  192/160/128/96). The other gains look like noise.
- Uneven K/V splits at about 97x are worse than the even split. Taking bits from V costs more than taking them from K.
  multikey_3 needs both K and V precision: K160/V96 gets 2/6 and K96/V160 gets 0/6.
- At b96 the ratio is 127.5x, but the score drops 7 points (multikey_3, qa_1 and 2wikimqa). Reaching 125x at sub8's score
  needs the eviction-side improvements the plan mentions; the codec alone is not enough.
- Timings per sample on data/hard.jsonl:
  - b128 on an RTX 3090: compress averages 11.5 s (22.1 s at 16k) and decompress averages 2.05 s (2.17 s at 16k).
  - b96 on an RTX 4090: decompress averages 2.7 s, with a maximum of 4.6 s.
  - K160/V96 on an RTX PRO 6000: compress averages 5.9 s (10.5 s at 16k) and decompress averages 2.06 s (maximum 2.25 s).
  - sub8 on an RTX PRO 6000: compress averages 4.4 s and decompress 0.22 s.
  - Compress is dominated by KVzip scoring, which tc has too.

## Caveats

- The budget is a model rate. The actual coded size is within about −1% to +2% of it; ratios above are measured from bytes.
- Decode is launch-bound, at about 4096 steps × 13 small kernels per K or V and tier. The time is almost independent of
  context length, so it costs the same on 4k samples. CUDA graphs could cut it several-fold if ever needed.
- Encode and decode can run on different devices. The symbol stream depends only on the stored integer codes and on
  integer frequency tables built deterministically on the CPU, so it decodes exactly anywhere. Only `exp2` and the centroid
  table are float, and those affect only the reconstruction values.
- `TIERS` works because every tier is encoded separately. DENSE_* and LEN_ALPHA pass budgets through unchanged.

## Files

- tools/ecsq.py: the codec and its self-test.
- tools/tce_validate.py: the y-space validation script job.
- methods/tce: the defaults are KEEP 0.16 and K/V 160 bits.
- Variants: methods/tce__{b80, b96, b128, b160, k160v96, k96v160}.
- Results: results/hard_tce_{b96, b128, b160, k160v96, k96v160}.jsonl and results/smoke_tce_b128.jsonl.
- b80 was created but never run.
