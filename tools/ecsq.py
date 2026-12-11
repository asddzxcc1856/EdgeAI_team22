"""ECSQ codec: uniform (dead-zone) scalar quantizer + exact interleaved rANS with static Gaussian models, pure torch.

Model. A coefficient u (y-space, per-group mean removed) of a component with scale s is quantized with the group step
D: v = u / D, q = sign(v) * floor(|v| + 1/2 - THETA). Scales and steps live on an integer log2 grid with NSUB codes per
octave (s = 2^(cs/NSUB), D = 2^(cd/NSUB)), so the model index k = cs - cd is an exact integer known to both sides:
table k is the quantized N(0, r^2) pmf of q with r = 2^(k/NSUB), support |q| <= Q_k = ceil(TAIL * r + 1/2) (outer bins
take the tails, every symbol gets freq >= 1), 16-bit precision. Components with k < K_LO are not coded (reconstructed at
the mean). Reconstruction = model bin centroid * D. Rate allocation: per group, the finest step whose model entropy
sum over components is <= the bit budget (continuous allocation across components follows from the common step).

rANS: 32-bit state, 16-bit renormalization, PB = 16. Symbol i goes to lane i % L, step i // L (L = ceil(N / T)); lanes are
encoded/decoded in parallel (one torch op per step over all lanes). Stream per lane: [state hi, state lo, words in
decode order]; per-lane word counts are stored (int16). Self-test (worker script job or CPU):
  --method script:tools/ecsq.py --script-args "selftest" --out /dev/null
"""
import math
import os
import sys
import time

import torch

NSUB = 16
RANS_PB = 16
RANS_M = 1 << RANS_PB
TAIL = 16.0
K_LO = -3 * NSUB          # r < 2^-3: component not coded
K_HI = 104                # r <= 2^6.5 (about 8.5 bits per component at most)
LANE_T = 4096
THETA = 0.0


class ECSQ:
    def __init__(self, dev, theta=THETA, nsub=NSUB, k_lo=K_LO, k_hi=K_HI, tail=TAIL, lane_t=LANE_T):
        self.dev, self.theta, self.nsub, self.k_lo, self.k_hi, self.T = dev, theta, nsub, k_lo, k_hi, lane_t
        ks = torch.arange(k_lo, k_hi + 1, dtype=torch.float64)
        r = 2.0 ** (ks / nsub)                                               # [NK]
        Q = torch.ceil(tail * r + 0.5).long()
        Qm = int(Q.max())
        A = 2 * Qm + 1
        q = torch.arange(-Qm, Qm + 1, dtype=torch.float64)                   # [A]
        aq = q.abs()
        lo = torch.where(aq == 0, torch.zeros_like(aq), aq - 0.5 + theta)    # |v| interval of each |q|
        hi = aq + 0.5 + theta
        sup = aq[None] <= Q[:, None].double()                                # [NK, A]
        last = aq[None] == Q[:, None].double()
        hi = torch.where(last, torch.full_like(hi[None].expand_as(sup), float("inf")), hi[None].expand_as(sup).clone())
        lo = lo[None].expand_as(sup)
        a, b = lo / r[:, None], hi / r[:, None]                              # in sigma units
        tail_ = lambda x: 0.5 * torch.erfc(x / math.sqrt(2))                 # P(Z > x)
        p = tail_(a) - tail_(b)                                              # one-sided bin mass
        p = torch.where(aq[None] == 0, 1 - 2 * tail_(b), p)                  # q = 0 bin is two-sided
        p = torch.where(sup, p.clamp_min(0), torch.zeros_like(p))
        p = p / p.sum(1, keepdim=True)
        phi = lambda x: torch.exp(-0.5 * x * x) / math.sqrt(2 * math.pi)
        pm = torch.where(aq[None] == 0, torch.ones_like(p), p)
        cen = r[:, None] * (phi(a) - phi(b)) / pm.clamp_min(1e-300)                # E[Z | a < Z < b] * r
        mid = torch.where(torch.isinf(hi), lo + 0.5, (lo + hi) / 2)
        cen = torch.where((p > 1e-12) & (aq[None] > 0), cen, mid)
        cen = torch.where(aq[None] == 0, torch.zeros_like(cen), cen) * torch.sign(q)[None]
        nsup = sup.sum(1, keepdim=True)
        f = torch.where(sup, torch.floor(p * (RANS_M - nsup).double()) + 1, torch.zeros_like(p)).long()
        f[torch.arange(len(ks)), p.argmax(1)] += RANS_M - f.sum(1)                # exact total M
        assert bool((f.sum(1) == RANS_M).all()) and bool((f[sup] >= 1).all())
        cum = torch.cumsum(f, 1) - f
        self.H = (-(p * torch.log2(f.clamp_min(1).double() / RANS_M)) * sup).sum(1).float()   # expected bits / symbol
        self.NK, self.A, self.Qm = len(ks), A, Qm
        lut = torch.repeat_interleave(torch.arange(A).repeat(len(ks)), f.flatten())      # [NK * M]
        self.freq = f.flatten().to(dev)
        self.cum = cum.flatten().to(dev)
        self.lut = lut.to(torch.int16).to(dev)
        self.rec = cen.float().flatten().to(dev)
        self.Q = Q.to(dev)
        self.Hd = self.H.to(dev)

    # ---------------------------------------------------------------- quantizer / allocation
    def scale_code(self, s):
        """float scale -> int code (log2 grid)"""
        return torch.round(torch.log2(s.clamp_min(2.0 ** -20)) * self.nsub).long()

    def alloc(self, cs, budget):
        """cs [G, C] long scale codes, budget bits per vector (float or [G]) -> cd [G] long step codes: the finest step
        whose model rate sum_c H(cs - cd) <= budget (components with k < K_LO cost 0)"""
        G = cs.shape[0]
        bud = torch.as_tensor(budget, dtype=torch.float32, device=cs.device).expand(G)
        cmin = cs.max(1).values - self.k_hi                                   # finest allowed (all k <= K_HI)
        cmax = cs.max(1).values - self.k_lo + 1                               # everything skipped
        nc = int((cmax - cmin).max()) + 1
        cand = cmin[:, None] + torch.arange(nc, device=cs.device)[None]      # [G, nc]
        out = torch.empty(G, dtype=torch.long, device=cs.device)
        for g0 in range(0, G, 64):
            kk = cs[g0:g0 + 64, :, None] - cand[g0:g0 + 64, None, :] - self.k_lo     # table index
            h = torch.where(kk >= 0, self.Hd[kk.clamp(0, self.NK - 1)], torch.zeros((), device=cs.device))
            R = h.sum(1)                                                     # [g, nc], decreasing in cd
            ok = R <= bud[g0:g0 + 64, None]
            first = torch.where(ok.any(1), ok.float().argmax(1), torch.full_like(ok[:, 0], nc - 1, dtype=torch.long))
            out[g0:g0 + 64] = cand[g0:g0 + 64].gather(1, first[:, None])[:, 0]
        return out

    def quantize(self, v, k):
        """v float (u / step), k long table index (>= 0) -> symbol ids (long)"""
        q = torch.floor(v.abs() + 0.5 - self.theta).clamp_min(0)
        q = torch.minimum(q, self.Q[k].to(q.dtype)) * torch.sign(v)
        return q.long() + self.Qm

    def dequant(self, sym, k):
        return self.rec[k * self.A + sym]

    def cost_bits(self, sym, k):
        return (RANS_PB - torch.log2(self.freq[k * self.A + sym].float())).sum()

    # ---------------------------------------------------------------- rANS
    def encode(self, sym, k):
        """sym, k [N] (int16 or long) -> (words int16, counts int16 [L]); N must be known to the decoder.
        Symbol i goes to lane i % L at step i // L (row t of a [T, L] layout = one parallel step)."""
        dev = sym.device
        N = sym.numel()
        T = self.T
        Ln = max(1, -(-N // T))
        flat = torch.full((T * Ln,), self.Qm, dtype=torch.int32, device=dev)  # pad: symbol 0 of table 0
        flat[:N] = k.to(torch.int32) * self.A + sym.to(torch.int32)
        flat = flat.view(T, Ln)
        x = torch.full((Ln,), 1 << 16, dtype=torch.long, device=dev)
        out = torch.zeros(Ln * (T + 1), dtype=torch.int32, device=dev)
        base = torch.arange(Ln, device=dev) * (T + 1)
        cnt = torch.zeros(Ln, dtype=torch.long, device=dev)
        for t in range(T - 1, -1, -1):
            fi = flat[t]
            f = self.freq[fi]
            emit = x >= (f << 16)
            out[base + cnt] = (x & 0xFFFF).to(torch.int32)                  # garbage when not emitting: overwritten later
            cnt += emit
            x = torch.where(emit, x >> 16, x)
            x = (x // f) * RANS_M + x % f + self.cum[fi]
        del flat
        out = out.view(Ln, T + 1)
        # per lane: [x >> 16, x & 0xFFFF, words reversed (= decode order)], assembled in lane chunks
        pieces = []
        j = torch.arange(T + 1, device=dev)[None]
        j3 = torch.arange(T + 3, device=dev)[None]
        for a in range(0, Ln, 2048):
            c = cnt[a:a + 2048]
            xx = x[a:a + 2048]
            w = out[a:a + 2048].gather(1, (c[:, None] - 1 - j).clamp_min(0)).long()
            w = torch.cat([(xx >> 16)[:, None], (xx & 0xFFFF)[:, None], w], 1)
            pieces.append((w[j3 < (c + 2)[:, None]] - 32768).to(torch.int16))
        return torch.cat(pieces), (cnt + 2 - 32768).to(torch.int16)

    def decode(self, stream, counts, k, N):
        dev = k.device
        T = self.T
        Ln = counts.numel()
        tot = counts.long() + 32768
        words = stream.long() + 32768
        off = torch.cumsum(tot, 0) - tot
        kp = torch.zeros(T * Ln, dtype=torch.int16, device=dev)
        kp[:N] = k.to(torch.int16)
        kp = kp.view(T, Ln)
        x = (words[off] << 16) | words[off + 1]
        ptr = off + 2
        last = words.numel() - 1
        out = torch.empty(T, Ln, dtype=torch.int16, device=dev)
        for t in range(T):
            kt = kp[t].long()
            slot = x & (RANS_M - 1)
            s = self.lut[kt * RANS_M + slot].long()
            fi = kt * self.A + s
            x = self.freq[fi] * (x >> 16) + slot - self.cum[fi]
            need = x < (1 << 16)
            w = words[ptr.clamp(max=last)]
            x = torch.where(need, (x << 16) | w, x)
            ptr += need
            out[t] = s.to(torch.int16)
        self.last_state_ok = bool((x == (1 << 16)).all())
        return out.flatten()[:N]


# =================================================================== self-test
def _selftest(dev, scratch):
    torch.manual_seed(0)
    E = ECSQ(dev)
    print(f"tables: NK={E.NK} A={E.A} lut={E.lut.numel() * 2 / 2**20:.1f} MiB  H(k_lo)={E.H[0]:.4f} "
          f"H(r=1)={E.H[-E.k_lo]:.3f} H(k_hi)={E.H[-1]:.2f} bits", flush=True)
    # 1) random: Gaussian data with random scales, all tables, exact roundtrip
    N = 2_000_000 if dev.type == "cuda" else 200_000
    k = torch.randint(0, E.NK, (N,), device=dev)
    r = 2.0 ** ((k + E.k_lo).float() / E.nsub)
    z = torch.randn(N, device=dev)
    z[::1000] *= 20                                                          # outliers
    sym = E.quantize(z * r, k)
    st, cn = E.encode(sym, k)
    dec = E.decode(st, cn, k, N)
    ok = bool((dec.long() == sym).all())
    bits = st.numel() * 16 + cn.numel() * 16
    print(f"random: N={N} roundtrip={'OK' if ok else 'FAIL'} final_state_ok={E.last_state_ok} "
          f"bits/sym={bits / N:.4f} ideal={float(E.cost_bits(sym, k)) / N:.4f} model={float(E.Hd[k].mean()):.4f}",
          flush=True)
    assert ok
    # 2) real coefficients: one dev sample (all 36 layers), budgets in bits per 128-d vector
    if scratch is None:
        return
    import json
    info = json.load(open(f"{scratch}/dev_info.json"))
    sid = 0
    print(f"real: dev sample {info[sid]['name']} S={info[sid]['S']}", flush=True)
    for which in "kv":
        data = []
        for li in range(36):
            d = torch.load(f"{scratch}/dev_L{li:02d}.pt")
            m = d["s"] == sid
            data.append((d[which][m].to(dev).float(), d["h"][m].to(dev).long()))
        for B in (64, 128, 192):
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
            syms, ks, err, den, side = [], [], 0.0, 0.0, 0
            rel = []
            for Y, h in data:
                n = torch.bincount(h, minlength=8).float().clamp_min(1)
                mean = (torch.zeros(8, 128, device=dev).index_add_(0, h, Y) / n[:, None]).half().float()
                u = Y - mean[h]
                sd = (torch.zeros(8, 128, device=dev).index_add_(0, h, u * u) / n[:, None]).sqrt()
                cs = E.scale_code(sd)
                cd = E.alloc(cs, B)
                kk = cs - cd[:, None] - E.k_lo                                # [8, 128]
                coded = kk >= 0
                kv_ = kk[h]
                sel = coded[h]
                step = 2.0 ** (cd.float() / E.nsub)
                v = u / step[h][:, None]
                s_ = E.quantize(v[sel], kv_[sel])
                syms.append(s_)
                ks.append(kv_[sel])
                uh = torch.zeros_like(u)
                uh[sel] = E.dequant(s_, kv_[sel]) * step[h][:, None].expand_as(u)[sel]
                e = torch.zeros(8, device=dev).index_add_(0, h, ((u - uh) ** 2).sum(1))
                dd = torch.zeros(8, device=dev).index_add_(0, h, (u * u).sum(1))
                rel.append((e / dd.clamp_min(1e-30))[torch.bincount(h, minlength=8) >= 16])
                side += 8 * 128 * 2 * 2 + 8 * 2                               # mean fp16 + scale code int16 + step
            sym = torch.cat(syms)
            kk = torch.cat(ks)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.time()
            st, cn = E.encode(sym, kk)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t2 = time.time()
            dec = E.decode(st, cn, kk, sym.numel())
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t3 = time.time()
            ok = bool((dec.long() == sym).all()) and E.last_state_ok
            nvec = sum(Y.shape[0] for Y, _ in data)
            bytes_ = st.numel() * 2 + cn.numel() * 2
            print(f"  {which} B={B:3d}: vectors={nvec} symbols={sym.numel()} ({sym.numel() / nvec:.1f}/vec) "
                  f"roundtrip={'OK' if ok else 'FAIL'}  stream {bytes_ / 2**20:.2f} MiB = {bytes_ * 8 / nvec:.1f} bits/vec "
                  f"(+side {side * 8 / nvec:.1f})  model {float(E.Hd[kk].sum()) / nvec:.1f}  "
                  f"rel MSE {float(torch.cat(rel).mean()):.4f}  t quant {t1 - t0:.2f}s enc {t2 - t1:.2f}s dec {t3 - t2:.2f}s",
                  flush=True)
            assert ok


if __name__ in ("__main__", "__job__"):
    argv = globals().get("JOB_ARGV", sys.argv)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        print("gpu:", torch.cuda.get_device_name(), flush=True)
    sc = "/mnt/bapve/thome/mctsai/edge_ai/hackathon/EdgeAI_team22/scratch_vq"
    _selftest(dev, sc if (len(argv) < 3 or argv[2] != "noreal") else None)
