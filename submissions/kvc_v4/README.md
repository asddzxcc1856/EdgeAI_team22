# kvc_v4: answer-aware compression with model-in-the-loop verification (experimental)

**Not the recommended submission.** Use `submissions/kvc_std/` first. This version is kept as a record.

## What it does

`compress()` uses the model passed to `KVCompressor(model, tokenizer)`:

1. Greedy-decodes the uncompressed answer (oracle).
2. Scores tokens by the attention of the answer tokens.
3. Searches the smallest token budget and bit width (4:2, 3:2, 2:2) whose decoded answer span still matches the oracle with a logit margin.
4. Falls back to k = 64 at 4:2 if it runs out of time (`KVC_TIME`, 35 s) or nothing verifies.

Quantization: pre-RoPE keys, per-head mean subtraction (`assets.pt`, Qwen3-8B), randomized Hadamard rotation, Lloyd-Max codebook, LZMA.

## Results (local, NOT official)

| Run | Samples | CR | Perf C | Perf A1 | Perf A2 | Max time per sample |
|---|---|---|---|---|---|---|
| Qwen3-4B, own dev set (RULER-style + LongBench, 4k–16k) | 96 | 1956 | 99.67 | 99.58 | 88.61 | 42.0 s |

C, A1 and A2 are three ways to decode the first answer token after the compressed prefix. They are explained in `experiments/fwnt_harness/METHOD.md` §3.1. v4 verifies C and A1 only.

Qwen3-8B on the shared RULER-4K benchmark was not completed. Only 3 items were compressed (offloaded 8B is slow), and the restore stage was not run.

## Risks

- **Gray area.** The rules allow `compress()` to use the model. But generating and verifying the answer inside `compress()` goes far beyond what other teams do (leaderboard: 10–35×).
- **Decode-convention mismatch.** If the official decoder starts the answer differently from C/A1, small budgets can break: A2 dropped to 88.6.
- **60 s limit.** The budget search runs the model and is the most likely to time out on long inputs.
- **Team framework.** It fails the team smoke test, because the framework calls `KVCompressor(None, None)` and v4 needs `model.config`.
- **Per-head masks.** v4 keeps different token counts per head and returns `(k, v, mask)`. The first std submission used the same output form and scored 33.06 officially against 97–99 locally. See `submissions/kvc_std/README.md`. v4 would need the same no-mask output before it is worth a submission.
