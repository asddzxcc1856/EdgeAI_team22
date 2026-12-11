"""Configurable KV compressor assembled from: optional token selection + KIVI-style quantisation
(+ optional low-rank residual). One class, config -> behaviour, so every method flows through the
same competition interface: KVCompressor(model, tokenizer).compress(kv, queries, info) / .decompress(obj)."""
from __future__ import annotations

import torch

from . import entropy, evict, kvcodec


def make_compressor(cfg: dict):
    sel = cfg.get("select")              # None | "streaming" | "snapkv"
    ratio = cfg.get("ratio", 1.0)        # fraction of tokens kept by selection
    pyramid = cfg.get("pyramid", 0.0)    # layer-budget slope alpha (PyramidKV-style), 0 = uniform
    kb, vb = cfg.get("k_bits", 16), cfg.get("v_bits", 16)
    G, R = cfg.get("group", 32), cfg.get("residual", 0)
    rank, key_mode = cfg.get("rank", 0), cfg.get("key_mode", "channel")
    zl = cfg.get("zlib", 0)               # >0: lossless zlib level on packed bytes (domain E)
    mixk = cfg.get("mixk")                # (frac_hi, hi_bits, lo_bits): query-aware key-channel mixed precision (MixKVQ-style)
    think = cfg.get("think", 0.0)         # fraction of K channels pruned (ThinK)
    exact = cfg.get("exact", False)      # True: return only the kept tokens (L < seq_len), no zero-fill

    class KVCompressor:
        config = dict(cfg)

        def __init__(self, model=None, tokenizer=None):
            self._model, self._tok = model, tokenizer

        if sel and sel.startswith("obs_"):
            def observe_prefill(self, layer_idx, hidden_states, queries, keys, values):
                if not hasattr(self, "_obs"):
                    self._obs = {}
                with torch.no_grad():
                    if sel == "obs_kvzip":
                        if layer_idx == 0:
                            from . import kvzip
                            self._ids, self._sim = kvzip.recover_ids(self._model, hidden_states)
                        return
                    if sel == "obs_fastkvzip":   # Fast KVzip gate (Kim et al. 2026, official Qwen3-8B weights; q/k proj int8)
                        if not hasattr(self, "_kz"):
                            import os
                            d_ = os.path.dirname(os.path.abspath(__file__))
                            self._kz = torch.load(os.path.join(d_, "assets.pt") if os.path.exists(os.path.join(d_, "assets.pt"))
                                                  else "methods/fastkvzip/assets.pt")
                        z, dv = self._kz, hidden_states.device
                        g = lambda n: z[n][layer_idx].to(dv).float()
                        x = hidden_states[0].float()                                   # [T, 4096]
                        nh, od = g("kb").shape[0], g("kb").shape[-1]
                        rms = lambda t, w: t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + 1e-6) * w
                        qp = x @ (g("Wq") * g("sq")).t() + g("bq")
                        kp = x @ (g("Wk") * g("sk")).t()
                        T_ = x.shape[0]
                        Q = rms(qp.view(T_, nh, -1, od), g("qn")).transpose(0, 1).transpose(-1, -2)    # [nh, od?]..
                        Kk = rms(kp.view(T_, nh, -1, od), g("kn")).transpose(0, 1)                      # [nh, T, 1, od]
                        logit = torch.matmul(Kk, Q) / od ** 0.5 + g("b").unsqueeze(2)                    # [nh, T, 1, grp]
                        base = torch.matmul(g("kb"), Q) / od ** 0.5                                      # [nh, 1, sink, grp]
                        sc = 1 / (1 + torch.exp(base - logit).sum(2, keepdim=True))
                        self._obs[layer_idx] = sc.mean(-1).squeeze(-1).cpu()                             # [nh, T]
                    elif sel == "obs_kvzapmlp":   # KVzap-MLP (NVIDIA), W1 int8 per-row to fit assets <= 100 MiB
                        if not hasattr(self, "_kz"):
                            import os
                            d_ = os.path.dirname(os.path.abspath(__file__))
                            self._kz = torch.load(os.path.join(d_, "assets.pt") if os.path.exists(os.path.join(d_, "assets.pt"))
                                                  else "methods/kvzap_mlp/assets.pt")
                        z, x = self._kz, hidden_states[0].float()
                        dv = x.device
                        W1 = z["W1q"][layer_idx].to(dv).float() * z["W1s"][layer_idx].to(dv).float()
                        hdn = torch.nn.functional.gelu(x @ W1.t() + z["b1"][layer_idx].to(dv).float())
                        self._obs[layer_idx] = (hdn @ z["W2"][layer_idx].to(dv).float().t() + z["b2"][layer_idx].to(dv).float()).t().cpu()
                    elif sel == "obs_kvzap":      # KVzap-Linear (NVIDIA): per-KV-head importance = linear(hidden_states)
                        if not hasattr(self, "_kz"):
                            import os
                            import os
                            d_ = os.path.dirname(os.path.abspath(__file__))
                            self._kz = torch.load(os.path.join(d_, "assets.pt") if os.path.exists(os.path.join(d_, "assets.pt"))
                                                  else "methods/kvzap/assets.pt")
                        W, b = self._kz["W"][layer_idx].to(hidden_states.device).float(), self._kz["b"][layer_idx].to(hidden_states.device).float()
                        self._obs[layer_idx] = (hidden_states[0].float() @ W.t() + b).t().cpu()
                    else:
                        self._obs[layer_idx] = evict.obs_scores(sel[4:], queries, keys).cpu()

        def _layer_ratio(self, l, L):
            if not pyramid or L == 1:
                return ratio
            return min(1.0, max(0.02, ratio * (1 + pyramid * (1 - 2 * l / (L - 1)))))

        def compress(self, kv, queries, info):
            L, layers = len(kv), []
            if sel == "obs_kvzip":
                from . import kvzip
                self._obs = kvzip.kvzip_scores(self._model, self._tok, self._ids, kv)
            for l, (k, v) in enumerate(kv):
                T = k.shape[2]
                entry = {"T": T}
                if sel:
                    keep = max(1, int(round(T * self._layer_ratio(l, L))))
                    if sel in ("adakv", "entrokv"):
                        idx, cnt = (evict.adakv_indices if sel == "adakv" else evict.entrokv_indices)(queries[l], k, keep)
                        entry["cnt"] = cnt.to(torch.int32)
                        entry["idx"] = idx.to(torch.int16)
                    elif sel.startswith("obs_"):
                        idx = (evict.indices_from_scores(self._obs[l].to(k.device), keep, window=128, pool=1) if sel == "obs_kvzip"
                               else evict.indices_from_scores(self._obs[l].to(k.device), keep)).to(k.device)
                        entry["idx"] = idx.to(torch.int16)
                    elif sel == "chunkkv":
                        idx = evict.chunkkv_indices(queries[l], k, keep).to(k.device)
                        entry["idx"] = idx.to(torch.int16)
                    elif sel == "duo":
                        stream = evict.duo_like_heads(queries[l], k)
                        Tq_ = min(queries[l].shape[2], T)
                        n_loc = min(T, 4 + 124)                       # sink + recent for streaming heads
                        idx = torch.zeros(k.shape[1], T, dtype=torch.long, device=k.device)
                        cnt = torch.full((k.shape[1],), T, device=k.device, dtype=torch.long)
                        ar = torch.arange(T, device=k.device)
                        for h in range(k.shape[1]):
                            if bool(stream[h]):
                                sel_i = torch.cat([ar[:4], ar[T - (n_loc - 4):]])
                                idx[h, :n_loc] = sel_i
                                cnt[h] = n_loc
                            else:
                                idx[h] = ar
                        Lm = int(cnt.max())
                        idx = idx[:, :Lm]
                        entry["cnt"] = cnt.to(torch.int32)
                        entry["idx"] = idx.to(torch.int16)
                    elif sel == "streaming":
                        base = evict.streaming_indices(T, keep)
                        idx = base.unsqueeze(0).expand(k.shape[1], -1).to(k.device)
                        entry["span"] = (int(base[0]), keep)     # contiguous parts; idx rebuilt on decode
                    elif sel == "rocketkv_s1":     # RocketKV stage 1 only (SnapKV++-style: pooling kernel grows with length); stage 2 (decode-time sparse attention) is impossible here
                        pk = max(7, (T // 512) | 1)
                        idx = evict.snapkv_indices(queries[l], k, keep, pool=pk).to(k.device)
                        entry["idx"] = idx.to(torch.int16)
                    else:
                        idx = evict.snapkv_indices(queries[l], k, keep).to(k.device)
                        entry["idx"] = idx.to(torch.int16)
                    k, v = evict.gather(k, idx), evict.gather(v, idx)
                    if sel in ("adakv", "duo", "entrokv"):     # zero the padding rows (masked out at decompress)
                        padm = (torch.arange(idx.shape[1], device=k.device)[None, :] < cnt[:, None]).view(1, -1, idx.shape[1], 1)
                        k, v = k * padm, v * padm
                if think:
                    ci = evict.think_channels(queries[l], k, think).to(k.device)
                    entry["ci"] = ci.to(torch.uint8)
                    k = torch.gather(k, 3, ci.view(1, *ci.shape)[:, :, None, :].expand(1, -1, k.shape[2], -1))
                if mixk:
                    fh, hb, lb = mixk
                    order = evict.think_channels(queries[l], k, 0.0)           # all channels, we need the ranking
                    D_ = k.shape[3]
                    qn = queries[l].float().norm(dim=2).view(1, k.shape[1], -1, D_).sum(2)[0]
                    sc = qn * k.float().norm(dim=2)[0]
                    nh = max(1, int(round(D_ * fh)))
                    hi_i = sc.topk(nh, dim=-1).indices.sort(dim=-1).values
                    msk = torch.ones(k.shape[1], D_, dtype=torch.bool, device=k.device)
                    msk.scatter_(1, hi_i, False)
                    lo_i = msk.nonzero()[:, 1].view(k.shape[1], D_ - nh)
                    ex = lambda ii: ii.view(1, *ii.shape)[:, :, None, :].expand(1, -1, k.shape[2], -1)
                    entry["hi"], entry["lo"] = hi_i.to(torch.uint8), lo_i.to(torch.uint8)
                    entry["kh"] = kvcodec.encode(torch.gather(k, 3, ex(hi_i)), "key", hb, G, R, rank, key_mode)
                    entry["kl"] = kvcodec.encode(torch.gather(k, 3, ex(lo_i)), "key", lb, G, R, rank, key_mode)
                    entry["v"] = kvcodec.encode(v, "value", vb, G, R, rank)
                    layers.append(entry)
                    continue
                entry["k"] = kvcodec.encode(k, "key", kb, G, R, rank, key_mode)
                entry["v"] = kvcodec.encode(v, "value", vb, G, R, rank)
                layers.append(entry)
            res = {"cfg": 1, "layers": layers, "H": kv[0][0].shape[1]}
            return entropy.wrap(res, zl) if zl else res

        def decompress(self, c):
            c = entropy.unwrap(c) if zl else c
            out = []
            for e in c["layers"]:
                if "hi" in e:
                    kh, kl, v = kvcodec.decode(e["kh"]), kvcodec.decode(e["kl"]), kvcodec.decode(e["v"])
                    k = kh.new_zeros(kh.shape[0], kh.shape[1], kh.shape[2], 128)
                    ex = lambda ii: ii.long().view(1, *ii.shape)[:, :, None, :].expand(1, -1, kh.shape[2], -1)
                    k.scatter_(3, ex(e["hi"]), kh)
                    k.scatter_(3, ex(e["lo"]), kl)
                    out.append((k, v))
                    continue
                k, v = kvcodec.decode(e["k"]), kvcodec.decode(e["v"])
                if "ci" in e:
                    full = k.new_zeros(k.shape[0], k.shape[1], k.shape[2], 128)
                    full.scatter_(3, e["ci"].long().view(1, *e["ci"].shape)[:, :, None, :].expand(1, -1, k.shape[2], -1), k)
                    k = full
                T = e["T"]
                if sel in ("adakv", "duo", "entrokv"):
                    cnt = e["cnt"].long()
                    m = (torch.arange(k.shape[2], device=k.device)[None, :] < cnt[:, None]).unsqueeze(0)
                    out.append((k, v, m))
                    continue
                if sel:
                    if "idx" in e:
                        idx = e["idx"].long()
                    else:
                        idx = evict.streaming_indices(T, e["span"][1]).unsqueeze(0).expand(c["H"], -1).to(k.device)
                    if not exact:
                        k, v = evict.scatter_zero(k, idx, T), evict.scatter_zero(v, idx, T)
                out.append((k, v))
            return out

    return KVCompressor
