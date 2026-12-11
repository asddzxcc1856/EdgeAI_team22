# fwnt harness: local evaluation used for kvc_std and kvc_v4

This is a standalone copy of the scripts that produced the numbers in `submissions/kvc_std/README.md` and `submissions/kvc_v4/README.md`. It does not import or change anything under `framework/`.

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
