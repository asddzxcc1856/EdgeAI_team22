"""Dataset serialisation.

Two forms:
  * manifest (JSON of SampleSpecs): tiny, regenerates identical data -> use for 10k-100k cases.
  * materialised (torch.save of one sample): for fixed on-disk fixtures / cross-process tests.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

from framework.data_generator.generator import KVSample, SampleSpec


def save_manifest(specs, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    body = [s.to_dict() for s in specs]
    digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    path.write_text(json.dumps({"version": 1, "sha256": digest, "specs": body}, indent=1))
    return digest


def load_manifest(path):
    d = json.loads(Path(path).read_text())
    specs = [SampleSpec.from_dict(s) for s in d["specs"]]
    digest = hashlib.sha256(json.dumps(d["specs"], sort_keys=True).encode()).hexdigest()
    if digest != d["sha256"]:
        raise ValueError(f"manifest checksum mismatch: {path}")
    return specs


def save_sample(sample: KVSample, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"spec": sample.spec.to_dict(), "layers": sample.layers,
                "keys": [t.cpu() for t in sample.keys],
                "values": [t.cpu() for t in sample.values],
                "queries": [t.cpu() for t in sample.queries]}, path)


def load_sample(path, device="cpu") -> KVSample:
    d = torch.load(path, map_location=device, weights_only=True)
    return KVSample(SampleSpec.from_dict(d["spec"]), d["layers"], d["keys"], d["values"], d["queries"])
