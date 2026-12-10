"""Diagnostic (not a submission): for each sample run the oracle, then report which variants reproduce it."""
import importlib.util
import json
import time

import torch

spec = importlib.util.spec_from_file_location("oracle_base", "/mnt/bapve/thome/mctsai/EdgeAI_teman22/methods/oracle/compress.py")
O = importlib.util.module_from_spec(spec)
spec.loader.exec_module(O)


class KVCompressor(O.KVCompressor):
    @torch.no_grad()
    def compress(self, kv, queries, info):
        S = kv[0][0].shape[2]
        dev = kv[0][0].device
        ids = info["input_ids"][0]
        first = self._decode([(k[:, :, :S - 1], v[:, :, :S - 1], None) for k, v in kv], int(ids[-1]), S - 1, 1)[0]
        smax = torch.zeros(36, 8, S, device=dev)
        ssum = torch.zeros(36, 8, S, device=dev)

        def rec(li, p):
            torch.maximum(smax[li], p, out=smax[li])
            ssum[li] += p
        ref = self._decode([(k, v, None) for k, v in kv], first, S, O.GEN_MAX, record=rec)
        forced = torch.zeros(S, dtype=torch.bool, device=dev)
        forced[:1] = True
        forced[-4:] = True
        s = smax.masked_fill(forced, -1)

        def run(name, keep, kb, vb):
            keep = keep | forced
            lay = []
            for li in range(36):
                kk, vv = kv[li][0][0], kv[li][1][0]
                cnt = keep[li].sum(-1)
                L = int(cnt.max())
                mask = torch.arange(L, device=dev)[None] < cnt[:, None]
                K = torch.zeros(8, L, 128, device=dev)
                V = torch.zeros(8, L, 128, device=dev)
                K[mask] = O._dequant(O._quant(kk[keep[li]], kb), kb)
                V[mask] = O._dequant(O._quant(vv[keep[li]], vb), vb)
                lay.append((K[None].bfloat16(), V[None].bfloat16(), mask[None]))
            got = self._decode(lay, first, S, len(ref), ref=ref)
            n = int(keep.sum())
            match = 0
            while match < min(len(got), len(ref)) and got[match] == ref[match]:
                match += 1
            print(f"   DIAG {name:34s} kept/head={n / 288:8.1f} frac={n / (288 * S):.4f} match={match}/{len(ref)}", flush=True)
            return got == ref

        allk = torch.ones(36, 8, S, dtype=torch.bool, device=dev)
        print(f"  DIAGSAMPLE S={S} n_ref={len(ref)}", flush=True)
        run("full 16/16", allk, 16, 16)
        run("full 4/4", allk, 4, 4)
        run("full 2/2", allk, 2, 2)
        for thr in [0.01, 0.001, 0.0001]:
            run(f"thr{thr} 16/16", s >= thr, 16, 16)
        for nl in [1, 2, 4]:
            k = s >= 0.001
            k[:nl] = True
            run(f"thr0.001 + dense L0..{nl - 1} 16/16", k, 16, 16)
        # mass-coverage per layer
        for tau in [0.9, 0.99]:
            mass = ssum.masked_fill(forced, 0)
            order = s.argsort(-1, descending=True)
            cum = mass.gather(-1, order).cumsum(-1)
            need = (cum < tau * cum[..., -1:]).sum(-1) + 1
            keep = torch.zeros_like(allk)
            keep.scatter_(-1, order, torch.arange(S, device=dev)[None, None] < need[..., None])
            run(f"tau{tau} 16/16", keep, 16, 16)
        # which single layer, when made dense, fixes thr0.001? (coarse: blocks of 6)
        for b0 in range(0, 36, 6):
            k = s >= 0.001
            k[b0:b0 + 6] = True
            run(f"thr0.001 + dense L{b0}..{b0 + 5}", k, 16, 16)
        return [(k[:, :, :1].clone(), v[:, :, :1].clone()) for k, v in kv]

    def decompress(self, c):
        return c
