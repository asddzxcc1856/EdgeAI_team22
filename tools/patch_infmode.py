"""Make attention-matching (AM) work when the grader runs compress() under torch.inference_mode().

Symptom on the grader (sub15): RuntimeError at `L.backward()` in _am. Under inference_mode, torch.enable_grad()
does not re-enable autograd, so the AM loss has no graph. Fix: run the AM optimisation inside
torch.inference_mode(False) + enable_grad on clones of its inputs (clones of inference tensors are normal tensors;
values are bit-identical, so the output does not change). The write-back into the cache stays outside, in the
caller's mode.

usage: python tools/patch_infmode.py FILE.py [FILE.py ...]   (idempotent)
"""
import sys

OLD_CREATE = """                dk = torch.zeros_like(Ck0, requires_grad=True)
                dv = torch.zeros_like(Cv0, requires_grad=True)
                opt = torch.optim.Adam([dk, dv] if AM_KEYS else [dv], lr=AM_LR)
"""
OLD_WITH = "                with torch.enable_grad():\n"
NEW_WITH = """                with torch.inference_mode(False), torch.enable_grad():   # INFMODE_FIX: grader may use inference_mode
                    q, O, lse, Ck0, Cv0, free, act, negm, sk, sv, on, onv, ti, vi = (
                        t.clone() for t in (q, O, lse, Ck0, Cv0, free, act, negm, sk, sv, on, onv, ti, vi))
                    dk = torch.zeros_like(Ck0, requires_grad=True)
                    dv = torch.zeros_like(Cv0, requires_grad=True)
                    opt = torch.optim.Adam([dk, dv] if AM_KEYS else [dv], lr=AM_LR)
"""

for p in sys.argv[1:]:
    s = open(p).read()
    if "INFMODE_FIX" in s:
        print(f"already patched {p}")
        continue
    if s.count(OLD_CREATE) != 1 or s.count(OLD_WITH) != 1:
        print(f"SKIP (pattern not found exactly once) {p}: create={s.count(OLD_CREATE)} with={s.count(OLD_WITH)}")
        continue
    s = s.replace(OLD_CREATE, "").replace(OLD_WITH, NEW_WITH)
    open(p, "w").write(s)
    print(f"patched {p}")
