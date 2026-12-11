"""Export the team's shared-benchmark items (benchmark_config.CURRENT) to JSON, using the team code unchanged.
Run from the team repo with its venv:  PYTHONPATH=. .venv/bin/python <this> <out.json>"""
import json
import sys

from transformers import AutoTokenizer

from framework.data_loader.dataset_adapters import ruler_items
from framework.data_loader.kv_loader import MODEL_ID
from framework.submission.benchmark_config import CURRENT, bench_key

tok = AutoTokenizer.from_pretrained(MODEL_ID)
items = ruler_items(lengths=CURRENT["lengths"], per_task=CURRENT["per_task"], seed=CURRENT["seed"], tok=tok)
with open(sys.argv[1], "w") as f:
    json.dump(items, f)
print(bench_key(), len(items), [it["category"] for it in items])
