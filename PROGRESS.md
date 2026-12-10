# EdgeAI KV-Cache Compression Hackathon — team progress log (branch `Jerry`)

**Goal:** compression ratio ≥ 100× with performance ≥ 95 (hard requirement — below 95 a submission is not ranked).
Contest: Qwen3-8B, 2026-12-11 00:00 → 2026-12-13 23:59 (CST). 3 submissions per 8 h window (resets 00:00 / 08:00 / 16:00).

## Status at a glance
| Time (CST) | Milestone |
|---|---|
| 12-11 02:30 | Project set up, grader-identical venv, Qwen3-8B downloaded, proxy datasets built |
| 12-11 03:00 | Local harness that mirrors the grader written (`harness/kvbench.py`) |

## Key facts learned
- Public leaderboard API: `http://edgeai.hackathon.cs.nycu.edu.tw/api/leaderboard` (snapshots in `results/`).
  At 02:30 the organizer **reference baseline is 10× @ 95.0**; best team 5.6× @ 99.4. Target 100× is 10× beyond baseline.
- Grader env (`/api/info`): Python 3.13.5, torch 2.11.0+cu128, triton 3.6.0, transformers 4.57.6, 60 s/sample, RTX 5090.
- Scoring ("case-insensitive string match, 0–1 per question", 4k–16k tokens, fractional leaderboard values) matches
  **RULER** `string_match_all` / `string_match_part`. So RULER is our main proxy; LongBench QA is a secondary check.
- Compression ratio is exactly computable locally (Σ orig bytes / Σ `torch.save` bytes). Orig = 147,456 B per token.
  100× ⇒ ≈ 1.47 KB per prompt token across 36 layers × 8 kv-heads (K+V).
- Performance can only be estimated: it is relative to the *uncompressed* run, so we compare against our own
  uncompressed outputs on proxy data — no gold answers of the hidden set needed.

## Cluster notes
- Use login02 (fast NFS). Compute: cp14 (4090, fast NFS), cp18 (RTX PRO 6000 Blackwell = same arch as 5090, + 3090s; slow NFS),
  cp16 (2×4090, model staged to `/var/tmp/mctsai/EdgeAI_teman22/models`).
- Model load over NFS takes 10–25 min, so experiments run through long-lived workers (`harness/worker.py`)
  that load once and execute jobs from `queue/*.job`.

## Layout
- `harness/prep_data.py` — builds `data/dev.jsonl` (108) and `data/test.jsonl` (106): RULER 13 tasks × {4k,8k,16k} + LongBench QA.
- `harness/kvbench.py` — grader re-implementation: prefill (+observe_prefill, last-W queries) → compress → torch.save size →
  torch.load → decompress on a fresh instance → greedy decode → RULER scoring. Conservative convention: the last prompt
  token is decoded on top of the compressed cache (first answer token already depends on compression).
- `harness/report.py` — ratio / relative performance / per-task table vs baseline.
- `methods/<name>/compress.py` — candidate submissions.

## Experiment log
(newest last)
