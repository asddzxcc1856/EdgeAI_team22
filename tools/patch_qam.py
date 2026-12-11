"""Apply quantization-aware attention matching (AM_QAT) to a tc-family compress.py (in place).

usage: python tools/patch_qam.py methods/X/compress.py

AM_QAT: quantizer statistics (per-component mean/sd and bit allocation) are frozen from the pre-AM kept data; inside the
AM loop the candidate K (un-RoPE'd at its position) and V go through the exact tc quantizer (basis -> bucketize ->
Lloyd levels -> back) with a straight-through gradient, so Adam picks codes that reproduce attention outputs rather
than nearest-level codes. _encode reuses the frozen stats, so the coded values equal what the optimizer saw
(up to bf16 rounding of the stored continuous values)."""
import sys

p = sys.argv[1]
s = open(p).read()
assert "AM_QAT" not in s, "already patched"


def rep(old, new):
    global s
    assert s.count(old) == 1, old[:80]
    s = s.replace(old, new)


rep("""        self.G = {t: torch.linalg.inv(self.F[t].double()).float() for t in "kv"}""",
    """        self.F = {t: f.detach() for t, f in self.F.items()}               # assets may carry requires_grad
        self.G = {t: torch.linalg.inv(self.F[t].double()).float().detach() for t in "kv"}""")
rep("""        self.mu = {"k": a["mk"].float(), "v": a["mv"].float()}""",
    """        self.mu = {"k": a["mk"].float().detach(), "v": a["mv"].float().detach()}""")

rep("AM_KEYS = True ", "AM_QAT = False        # quantization-aware AM (straight-through through the tc quantizer)\nAM_KEYS = True ")

rep("    def _am(self, kv, Qc, keep, S, T, nraw, extra=None, qpos=None):",
    '''    def _qstats(self, which, li, X, m, budget):
        """exactly _encode's per-layer stats + _alloc bits for X [8, S, 128] (pre-RoPE), mask m [8, S]"""
        Y = torch.matmul(X - self.mu[which][li][:, None], self.F[which][li].transpose(1, 2))
        mf = m[..., None].float()
        n = mf.sum(1).clamp_min(1)
        mu = (Y * mf).sum(1) / n if STORE_MEAN else torch.zeros(N_KV, HD, device=X.device)
        var = (((Y - mu[:, None]) ** 2) * mf).sum(1) / n
        mean16 = mu.half()
        sd16 = var.sqrt().clamp_min(1e-6).half()
        g = ((sd16.float() ** 2)[..., None] * self.gain).flatten(1)           # [8, 128*MAXB]
        idx = g.topk(min(int(budget), g.shape[-1]), dim=-1).indices
        sel = torch.zeros_like(g, dtype=torch.bool)
        sel.scatter_(-1, idx, True)
        bits = sel.view(N_KV, HD, MAXB).sum(-1).to(torch.uint8)
        return mean16, sd16, bits

    def _fq(self, X, which, li, st):
        """fake-quantize X [8, T, 128] (pre-RoPE) with frozen stats; straight-through gradient"""
        mean16, sd16, bits = st
        mean, sd = mean16.float()[:, None], sd16.float()[:, None]
        Y = torch.matmul(X - self.mu[which][li][:, None], self.F[which][li].transpose(1, 2))
        Z = (Y - mean) / sd
        Zq = torch.zeros_like(Z)
        bl = bits.long()[:, None, :].expand_as(Z)
        with torch.no_grad():
            for b in range(1, MAXB + 1):
                if not bool((bits == b).any()):
                    continue
                Zq = torch.where(bl == b, self.lv[b][torch.bucketize(Z, self.mid[b])], Zq)
        Zs = torch.where(bl > 0, Z + (Zq - Z).detach(), Zq)
        return torch.matmul(Zs * sd + mean, self.G[which][li].transpose(1, 2)) + self.mu[which][li][:, None]

    def _am(self, kv, Qc, keep, S, T, nraw, extra=None, qpos=None, qb=None):''')

rep('''        l0s, l1s, v0s, v1s = [], [], [], []
        try:''', '''        l0s, l1s, v0s, v1s = [], [], [], []
        if AM_QAT:
            self._qst = {"k": {}, "v": {}}
            cosS, sinS = _rope_cs(torch.arange(S, device=dev), self.inv_freq)
        try:''')

rep('''                cnt = keep[li].sum(-1) * (keep[li].sum(-1) <= AM_MAXT)        # [8]; dense heads skipped (cnt 0)''',
    '''                if AM_QAT:                                                    # freeze quantizer stats (pre-AM)
                    with torch.no_grad():
                        mq = keep[li].clone()
                        mq[:, :nraw] = False
                        stk = self._qstats("k", li, K * cosS - _rot_half(K) * sinS, mq, qb[0])
                        stv = self._qstats("v", li, V, mq, qb[1])
                        self._qst["k"][li], self._qst["v"][li] = stk, stv
                cnt = keep[li].sum(-1) * (keep[li].sum(-1) <= AM_MAXT)        # [8]; dense heads skipped (cnt 0)''')

rep('''                    act = (cnt > 0).float()                                   # heads being optimized''',
    '''                    act = (cnt > 0).float()                                   # heads being optimized
                    if AM_QAT:
                        cP, sP = cosS[order], sinS[order]                         # [8, Tm, 128]
                        fb = free.bool()''')

rep('''                    Ck = Ck0 + sk * dk * free
                    Cv = Cv0 + sv * dv * free
                    lgc = torch.matmul(q[:, sel], Ck.transpose(1, 2)) * scale + negm''',
    '''                    Ck = Ck0 + sk * dk * free
                    Cv = Cv0 + sv * dv * free
                    if AM_QAT:
                        Kq = self._fq(Ck * cP - _rot_half(Ck) * sP, "k", li, stk)
                        Ck = torch.where(fb, Kq * cP + _rot_half(Kq) * sP, Ck)
                        Cv = torch.where(fb, self._fq(Cv, "v", li, stv), Cv)
                    lgc = torch.matmul(q[:, sel], Ck.transpose(1, 2)) * scale + negm''')

# K/V must be defined before the stats block: they are (K = kv[li][0][0].float() precedes cnt)
assert s.index("K = kv[li][0][0].float()") < s.index("if AM_QAT:                                                    # freeze")

rep('''            amst = self._am(kv, Qc, s >= top[ktot - 1], S, len(feed), nraw, extra, qpos)''',
    '''            if AM_QAT:
                assert len(tiers) == 1 and not ALLOC_GLOBAL and EMP_LB > MAXB and not VM_K and not VM_V
                assert DENSE_THR > 1.0 and LAYER_CAP >= 1.0
            amst = self._am(kv, Qc, s >= top[ktot - 1], S, len(feed), nraw, extra, qpos, qb=(tiers[0][1], tiers[0][2]))''')

rep('''        mean16 = mean.half()
        sd16 = var.sqrt().clamp_min(1e-6).half()
        if ALLOC_GLOBAL:
            b0 = budget if not isinstance(budget, (list, tuple)) else sum(budget) / len(budget)
            bits = self._alloc_global(sd16.float() ** 2, keep_tc.sum(-1), b0)
        else:
            bits = self._alloc(sd16.float() ** 2, budget)''',
    '''        mean16 = mean.half()
        sd16 = var.sqrt().clamp_min(1e-6).half()
        if ALLOC_GLOBAL:
            b0 = budget if not isinstance(budget, (list, tuple)) else sum(budget) / len(budget)
            bits = self._alloc_global(sd16.float() ** 2, keep_tc.sum(-1), b0)
        else:
            bits = self._alloc(sd16.float() ** 2, budget)
        qst = getattr(self, "_qst", None)
        if qst:                                                           # AM_QAT: frozen stats seen by the optimizer
            for li, (m16, s16, b8) in qst[which].items():
                mean16[li], sd16[li], bits[li] = m16, s16, b8''')

rep('''        dup, mstat = None, {}''', '''        self._qst = None
        dup, mstat = None, {}''')

open(p, "w").write(s)
print("patched", p)
