# fwnt harness: local evaluation used for kvc_std, kvc_v4 and kvtc2_e30

This is a standalone copy of the scripts that produced the numbers in `submissions/kvc_std/README.md`, `submissions/kvc_v4/README.md` and `submissions/kvtc2_e30/README.md`. It does not import or change anything under `framework/`.

**Latest passing submission:** `submissions/kvtc2_e30` (official 28.51× / 99.61). Its README explains the method (Traditional Chinese).

**Latest failed submission:** `submissions/kvtc3_cu60b35` (official 73.45× / 85.57). It is e30 plus an ECSQ/rANS quantizer, keeping 60% of tokens at 0.35 bit. Its README lists local versus official scores. Local held30 generation Perf mispredicted both cu60b35 and kvtc6_t20b10 (official 51.91× / 87.09), so held30 is no longer used to pick settings. The official grader feeds the question only after `decompress()`, so evaluate with `harness/qa_eval.py` (qa-split). The question-in-prefill results of `run_eval.py` / `team_bench.py` over-rate every question-window eviction method.

All results are **local**: an independent decoder and our own data. They are not official scores.

## Contents

| Path | Purpose |
|---|---|
| `METHOD.md` | Full write-up (Traditional Chinese): v4 design, the standard version (§4.5), all experiment tables, references |
| `harness/common.py` | Model loading, prefill with window-query capture, an independent greedy decoder (conventions C, A1, A2), rule checks (import whitelist, hooks, weight references, model trap during `decompress`) |
| `harness/run_eval.py` | Two-process evaluation: process 1 compresses and `torch.save`s each blob, process 2 reloads, decompresses under the model trap, decodes and scores |
| `harness/team_bench.py` | Runs a submission through the **official interface** (`KVCompressor(model, tokenizer)`, `info` with `input_ids`) on the team's shared benchmark items, scoring and baseline, in two processes. Items, prompts, KV collection, baseline and scoring come from the team's `framework/` code, imported unchanged; only the decode from the restored cache uses `harness/common.py` (it reproduces the team baseline on all 13 items) |
| `harness/export_team_items.py` | Exports the team benchmark items (`benchmark_config.CURRENT`) to JSON with the team code, for `team_bench.py` |
| `harness/sweep_std.py` | Compares several settings of a std-style compressor with one prefill per sample; `--tf` uses a teacher-forced proxy (NLL increase of the uncompressed answer), which is fast and much less noisy than generation |
| `harness/test_std.py`, `harness/test_codec.py` | Model-free unit tests |
| `harness/make_data.py`, `harness/make_assets.py` | Build the dev/heldout sets (RULER-style + LongBench, 4k–16k tokens) and `assets.pt` (per-head key/value means) |
| `harness/make_qa_data.py` | Splits items into context and question (`--from data/heldout.jsonl`) for the qa-split protocol |
| `harness/qa_eval.py` | qa-split evaluation, the official protocol: only the context is prefilled and compressed; the question and the uncompressed answer are teacher-forced after `decompress()` (dNLL, argmax disagreements), `--gen` also generates and scores. Several codecs share one prefill per sample |
| `kvtc2/compress.py` | Development version of kvtc2_e30, every setting read from `KVT2_*` environment variables (needs `kvtc2/assets.pt` = `submissions/kvtc2_e30/assets.pt`) |
| `kvtc3/compress.py` | Development version of kvtc3 (ECSQ + rANS quantizer, same `KVT2_*` settings plus `KVT2_EC`). Needs `kvtc3/assets.pt`, which is the same file as `submissions/kvtc2_e30/assets.pt` |
| `harness/make_kvtc2_sub.py` | Builds a submission folder from `kvtc2/compress.py` (or `src=kvtc3`) with the settings baked in, and checks the imports |
| `harness/parse_gen.py` | Computes Perf from `qa_eval --gen` logs with the official formula (100 × Σ score / Σ uncompressed score) and lists the items each codec lost |
| `harness/make_kvtc2_wv.py` | Optional V-component weights from `W_o` (not used by kvtc2_e30) |

## Usage

Run from this directory, with the competition environment (`setup_env.sh` and `requirements-eval.txt` are for the venv):

```bash
python -m harness.make_data --out data
python -m harness.test_std
KVS_ASSETS=<Qwen3-4B assets.pt> python -m harness.run_eval --data data/heldout.jsonl \
    --submission ../../submissions/kvc_std/compress.py --out runs/std_heldout --modes C,A1,A2
(cd ../.. && PYTHONPATH=. .venv/bin/python experiments/fwnt_harness/harness/export_team_items.py /tmp/items.json)
python -m harness.team_bench --team ../.. --items /tmp/items.json \
    --submission ../../submissions/kvc_std/compress.py --out runs/team_std --gpu-mem 9
```
