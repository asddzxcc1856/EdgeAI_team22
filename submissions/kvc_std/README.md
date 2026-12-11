# kvc_std: SnapKV-style eviction + 3:2-bit quantization, plain (k, v) output

`compress()` never runs the model. It uses only the KV cache and the 128 question-window queries. Upload `compress.py` and `assets.pt` (per-head key/value means of Qwen3-8B, 146 KB).

## Method

1. **Scores (SnapKV).** Attention of the window queries over all prompt keys: causal inside the window, fp32 softmax, mean over the window, max over the 4 query heads of each KV head (GQA).
2. **Spreading.** Each token takes the max score within 15 tokens on either side. Tokens up to 48 positions after a token also take 0.3 × its score, so a long answer after a strongly matched key (UUIDs) is kept whole.
3. **Selection.** Always keep the first 4 tokens (sinks, 8-bit) and the last 128 tokens (question + template, 4:4). Keep 25% of the remaining tokens, **the same number in every head**.
4. **Quantization.** Keys go back to pre-RoPE space. The per-head mean (`assets.pt`) is subtracted, a randomized Hadamard rotation is applied, and a Lloyd-Max codebook with one least-squares fp16 scale per vector is used. Kept middle tokens: K 3-bit, V 2-bit. Key precision matters much more than value precision (see below).
5. **Serialization.** One uint8 tensor (header, delta-coded positions, packed codes), LZMA over the body.

`decompress()` rebuilds `[1, 8, L, 128]` per layer with the same L in all layers, in original token order. It returns plain `(k, v)` with **no mask**. New tokens continue the original position numbering, as the spec says.

## Results

Do not mix the two kinds of numbers below: the official leaderboard and our local runs use different data and decoders.

**Official leaderboard.**

| Version | CR | Performance |
|---|---|---|
| First upload (25%, 3:2, head-adaptive budgets, returned `(k, v, mask)`) | 24.71 | **33.06** |
| This version (same budget, equal per-head counts, no mask) | not submitted yet | — |

**Local runs (NOT official).** All local runs use two processes (compress and decompress separate), with LZMA. Qwen3-8B is offloaded on an RTX 5070 Ti.

| Version | Benchmark | CR | Perf |
|---|---|---|---|
| First upload | Qwen3-8B, team RULER-4K (13 items, cap 64, A1) | 23.6 | 97.5 |
| First upload | Qwen3-4B, own heldout (96 items, 4k–16k), C / A1 / A2 | 28.7 | 99.9 / 99.8 / 102.3 |
| This version | Qwen3-8B, team RULER-4K | 23.5 | 102.5 (no item lost; cwe 0.2 → 0.4) |
| This version | Qwen3-4B, own heldout, C / A1 / A2 | 28.6 | 103.0 / 103.7 / 104.2 (niah_uuid 6/6, was 5/6) |

## Why the first upload scored 33

The compressed size matched (24.71 official vs 23.6 local), but the performance did not. The first upload returned `(k, v, mask)`, with different token counts per head and different L per layer. The spec allows that form, but we cannot see how the official decoder handles it.

We emulated several decoder behaviours locally. The metric is teacher-forced NLL increase of the uncompressed answer (dNLL), on 48 dev items:

| Emulated decoder | First upload (masks) | This version (no mask) |
|---|---|---|
| Masks applied correctly (spec) | 0.074 | 0.087 |
| Masks ignored | 0.115 | 0.087 |
| Masks expanded to the 32 query heads with `repeat` (wrong head mapping) | **0.959** (6% identical answers) | 0.087 |
| New tokens numbered from the cache length (not the spec) | 8.17 | 12.7 |

The wrong-head-mapping case gives moderate breakage, which fits a score of 33. Cache-length numbering would break both versions completely, so it does not fit. This is an inference, not a confirmed cause. The no-mask output removes the whole class of mask and per-layer-length issues at a small quality cost. **Recommendation for everyone: if a method keeps different counts per head, test a no-mask variant before relying on masks.**

## Settings evidence (Qwen3-4B, local)

Generation scores are noisy: 1–3 point differences between settings come from the same 3–4 items flipping. Settings were chosen with the teacher-forced dNLL instead. Lower dNLL is better.

| Kept share, middle K:V | CR (no LZMA) | dNLL |
|---|---|---|
| all tokens, 2:2 | 7.2 | 0.168 |
| 30%, 2:2 | 22.6 | 0.231 |
| 30%, 2:4 | 15.9 | 0.191 |
| 30%, 4:2 | 15.9 | 0.053 |
| **25%, 3:2** | **22.1** | **0.089** |
| 20%, 3:2 | 27.0 | 0.122 |

At 2 bits the key error makes attention land on neighbouring tokens. 30% at 2:2 scored 97–99 on Qwen3-4B but miscopied UUID characters on Qwen3-8B (`9f0fda8d` → `9f0d8d8d`).

Full write-up (Traditional Chinese), all tables and references: `experiments/fwnt_harness/METHOD.md` §4.5–4.6. Scripts: `experiments/fwnt_harness/`.
