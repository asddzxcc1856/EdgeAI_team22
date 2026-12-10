"""Output-quality helpers (Level 3/4). No model loading here -- Task 4 supplies model outputs.

ASSUMPTION: the official per-question score is "case-insensitive string matching" in [0,1];
exact rule not given. Implemented as: fraction of reference answers (aliases) contained in the
prediction, case-insensitive. Replace `score_answer` once the official rule is known; the whole
framework uses this single function.
"""
from __future__ import annotations

import torch


def score_answer(prediction: str, references) -> float:
    refs = [references] if isinstance(references, str) else list(references)
    if not refs:
        return 0.0
    p = prediction.lower()
    return sum(1 for r in refs if r.lower() in p) / len(refs)


def official_performance(compressed_scores, baseline_scores) -> float:
    """100 * sum(compressed question scores) / sum(uncompressed baseline question scores)."""
    b = sum(baseline_scores)
    return float("nan") if b <= 0 else 100.0 * sum(compressed_scores) / b


def answer_agreement(a: str, b: str) -> bool:
    return a.strip().lower() == b.strip().lower()


def logits_divergence(ref_logits: torch.Tensor, test_logits: torch.Tensor) -> dict:
    r, t = ref_logits.float(), test_logits.float()
    lp, lq = torch.log_softmax(r, -1), torch.log_softmax(t, -1)
    kl = (lp.exp() * (lp - lq)).sum(-1).mean().item()
    return {"kl": kl, "max_abs_logit_diff": (r - t).abs().max().item(),
            "top1_agree": (r.argmax(-1) == t.argmax(-1)).float().mean().item()}
