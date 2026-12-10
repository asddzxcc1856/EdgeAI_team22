"""Deterministic long-context prompts with known answers (offline, no external dataset).

These cover position-sensitive retrieval and key-value lookup. They are *coverage* tests, not the
official hidden distribution. External datasets (LongBench, RULER, ...) can be added as further
loaders returning the same dict schema: {id, category, prompt, answers, meta}.
"""
from __future__ import annotations

import random

_WORDS = ("river mountain lantern copper winter garden signal harbor violet engine orchard canyon "
          "meadow thunder marble compass window bridge falcon ember glacier lantern pepper quartz "
          "saddle timber velvet whisper yellow zephyr anchor beacon cobalt dune fabric granite").split()


def _filler_sentence(rng):
    n = rng.randint(8, 16)
    return " ".join(rng.choice(_WORDS) for _ in range(n)).capitalize() + "."


def _filler_to_tokens(tok, rng, n_tokens):
    parts, total = [], 0
    while total < n_tokens:
        s = _filler_sentence(rng)
        parts.append(s); total += len(tok(s + " ", add_special_tokens=False).input_ids)
    return parts


def passkey_prompt(tok, target_tokens: int, depth: float, seed: int) -> dict:
    """Needle (a 5-digit passkey) inserted at relative `depth` in [0,1] of the filler."""
    rng = random.Random(seed)
    key = f"{rng.randint(10000, 99999)}"
    parts = _filler_to_tokens(tok, rng, target_tokens - 120)
    pos = int(depth * len(parts))
    parts.insert(pos, f"The secret passkey is {key}. Remember it.")
    text = " ".join(parts) + "\n\nWhat is the secret passkey? Answer with the number only."
    return {"id": f"passkey-{target_tokens}-{depth:.2f}-{seed}", "category": "position_retrieval",
            "prompt": text, "answers": [key], "meta": {"target_tokens": target_tokens, "depth": depth, "seed": seed}}


def kv_lookup_prompt(tok, target_tokens: int, seed: int, n_pairs: int = 50) -> dict:
    """Many 'item_i has code X' facts mixed in filler; ask for one of them."""
    rng = random.Random(seed)
    pairs = {f"{rng.choice(_WORDS)}-{i}": f"{rng.randint(1000, 9999)}" for i in range(n_pairs)}
    parts = _filler_to_tokens(tok, rng, target_tokens - 200 - 12 * n_pairs)
    for name, code in pairs.items():
        parts.insert(rng.randint(0, len(parts)), f"The access code of {name} is {code}.")
    q = rng.choice(list(pairs))
    text = " ".join(parts) + f"\n\nWhat is the access code of {q}? Answer with the number only."
    return {"id": f"kvlookup-{target_tokens}-{seed}", "category": "information_retrieval",
            "prompt": text, "answers": [pairs[q]], "meta": {"target_tokens": target_tokens, "seed": seed, "n_pairs": n_pairs}}


def build_suite(tok, lengths=(4096, 8192, 16384), depths=(0.0, 0.25, 0.5, 0.75, 1.0), seed=0) -> list:
    out = []
    for L in lengths:
        for j, d in enumerate(depths):
            out.append(passkey_prompt(tok, L, d, seed * 1000 + j))
        out.append(kv_lookup_prompt(tok, L, seed * 1000 + 99))
    return out
