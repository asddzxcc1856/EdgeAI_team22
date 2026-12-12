"""qa-split evaluation: the protocol the official grader appears to use (kvpress-style).

Only the context (chat-template prefix + context text) is prefilled and handed to compress(); the question and the
template tail are fed after decompress(), at positions S.., then the answer is generated greedily. Evidence: every
question-window eviction method collapsed on the leaderboard (Perf 22-33) while scoring ~95-100 with the question
prefilled; Jerry's --qa-split harness reproduces those collapses.

Per sample: one prefill; the uncompressed reference answer (cached); for every codec compress -> torch.save size ->
torch.load -> decompress under ModelTrap -> teacher-forced question + reference answer (dNLL, argmax
disagreements), and with --gen a greedy answer that is scored against the gold answers.

  .venv/bin/python -m harness.qa_eval --name cal1 --data data/qa_cal.jsonl --model Qwen/Qwen3-8B --gpu-mem 9 \
      --codec v2=ref/v2/compress.py --codec v4=ref/v4/compress.py --codec a10=ref/v5/compress.py@a1.0,recent=128
Codec spec: name=path (KVCompressor(model, tok)); name=path@budget[,recent=N,sink=N] (make_compressor of the
KVTC reference code); name=path#attr=val,attr=val (attributes set on the instance after __init__).
"""

import argparse
import io
import json
import os
import time

import torch
import torch.nn.functional as F

from harness.common import ModelTrap, _rope, eos_ids, load_model, load_submission, prefill, read_jsonl, score, \
    validate_layers

BASE_CACHE = os.path.join("runs", "qa_base_cache.json")


def split_ids(tok, ctx, q):
    text = tok.apply_chat_template([{"role": "user", "content": ctx + q}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
    cut = text.index(ctx) + len(ctx)
    c_ids = tok(text[:cut], return_tensors="pt", add_special_tokens=False).input_ids
    q_ids = tok(text[cut:], add_special_tokens=False).input_ids
    return c_ids, q_ids


def _val(v):
    for f in (int, float):
        try:
            return f(v)
        except ValueError:
            pass
    return v


def make_codec(spec, model, tok):
    name, _, rest = spec.partition("=")
    if "@" in rest:
        path, _, arg = rest.partition("@")
        parts = arg.split(",")
        kw = {k: _val(v) for k, v in (x.split("=", 1) for x in parts[1:])}
        mod = load_submission(path)
        cls = mod.make_compressor(parts[0], assets_path=os.path.join(os.path.dirname(os.path.abspath(path)),
                                                                     "assets.pt"), **kw)
        return name, cls(model, tok)
    path, _, attrs = rest.partition("#")
    mod = load_submission(path)
    c = mod.KVCompressor(model, tok)
    for kv in filter(None, attrs.split(",")):
        k, v = kv.split("=", 1)
        setattr(c, k, _val(v))
    return name, c


class Runner:
    """New tokens on top of a (decompressed) cache: SDPA with repeat_interleave over GQA groups, per-head masks
    for the cache part, causal among the new tokens. Positions continue from the original length S."""

    def __init__(self, model):
        self.model = model
        c = model.config
        self.Hq, self.Hkv, self.D = c.num_attention_heads, c.num_key_value_heads, c.head_dim

    @torch.no_grad()
    def forward(self, layers, new_kv, toks, S):
        m = self.model.model
        G = self.Hq // self.Hkv
        dev = layers[0][0].device
        T = len(toks)
        n_prev = 0 if new_kv is None else new_kv[0][0].shape[2]
        x = m.embed_tokens(torch.tensor([toks], device=dev))
        cos, sin = m.rotary_emb(x, torch.arange(S + n_prev, S + n_prev + T, device=dev)[None])
        causal = torch.ones(T, T, dtype=torch.bool, device=dev).tril()
        out_kv = []
        for li, layer in enumerate(m.layers):
            item = layers[li]
            ck, cv = item[0].to(dev, torch.bfloat16), item[1].to(dev, torch.bfloat16)
            Lc = ck.shape[2]
            cm = item[2].to(dev, torch.bool) if len(item) == 3 and item[2] is not None else None
            a = layer.input_layernorm(x)
            at = layer.self_attn
            q = at.q_norm(at.q_proj(a).view(1, T, self.Hq, self.D)).transpose(1, 2)
            k = at.k_norm(at.k_proj(a).view(1, T, self.Hkv, self.D)).transpose(1, 2)
            v = at.v_proj(a).view(1, T, self.Hkv, self.D).transpose(1, 2)
            q, k = _rope(q, cos, sin), _rope(k, cos, sin)
            if new_kv is not None:
                k = torch.cat([new_kv[li][0], k], 2)
                v = torch.cat([new_kv[li][1], v], 2)
            out_kv.append((k, v))
            K = torch.cat([ck, k], 2).repeat_interleave(G, dim=1)
            V = torch.cat([cv, v], 2).repeat_interleave(G, dim=1)
            if cm is None:
                cmask = torch.ones(1, self.Hkv, T, Lc, dtype=torch.bool, device=dev)
            else:
                cmask = cm[:, :, None, :].expand(1, self.Hkv, T, Lc)
            pmask = torch.ones(1, self.Hkv, T, n_prev, dtype=torch.bool, device=dev)
            mask = torch.cat([cmask, pmask, causal[None, None].expand(1, self.Hkv, T, T)], -1)
            mask = mask.repeat_interleave(G, dim=1)
            o = F.scaled_dot_product_attention(q, K, V, attn_mask=mask, scale=self.D ** -0.5)
            x = x + at.o_proj(o.transpose(1, 2).reshape(1, T, self.Hq * self.D))
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        return self.model.lm_head(m.norm(x))[0].float(), out_kv

    def generate(self, layers, q_ids, S, max_new, eos):
        logits, nk = self.forward(layers, None, q_ids, S)
        out = [int(logits[-1].argmax())]
        while len(out) < max_new and out[-1] not in eos:
            logits, nk = self.forward(layers, nk, [out[-1]], S)
            out.append(int(logits[-1].argmax()))
        return out

    def teacher(self, layers, q_ids, ref, S):
        logits, _ = self.forward(layers, None, q_ids + ref[:-1], S)
        lg = logits[len(q_ids) - 1:]
        tgt = torch.tensor(ref, device=lg.device)
        lp = lg.log_softmax(-1)
        dis = (lg.argmax(-1) != tgt).nonzero().flatten().tolist()
        return dict(n_dis=len(dis), first=dis[0] if dis else -1,
                    nll=float(-lp[torch.arange(len(ref)), tgt].mean()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--data", default="data/qa_cal.jsonl")
    p.add_argument("--model", default="Qwen/Qwen3-8B")
    p.add_argument("--gpu-mem", type=float, default=9)
    p.add_argument("--codec", action="append", required=True)
    p.add_argument("--max-new", type=int, default=64)
    p.add_argument("--gen", action="store_true", help="also generate with each codec and score it")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--skip", type=int, default=0)
    p.add_argument("--max-ctx", type=int, default=16384)
    a = p.parse_args()
    model, tok = load_model(a.model, a.gpu_mem or None)
    eos = eos_ids(model, tok)
    codecs = [make_codec(s, model, tok) for s in a.codec]
    run = Runner(model)
    base = json.load(open(BASE_CACHE)) if os.path.exists(BASE_CACHE) else {}
    data = read_jsonl(a.data)[a.skip:]
    data = data[: a.limit or None]
    out_dir = os.path.join("runs", a.name)
    os.makedirs(out_dir, exist_ok=True)
    recs = []
    for i, ex in enumerate(data):
        c_ids, q_ids = split_ids(tok, ex["context"], ex["question"])
        S = c_ids.shape[1]
        if S > a.max_ctx:
            print(f"skip {ex['id']} S={S}")
            continue
        t0 = time.time()
        probe = codecs[0][1]
        kv, queries, _, _ = prefill(model, c_ids, probe)
        orig = sum(k.numel() * k.element_size() + v.numel() * v.element_size() for k, v in kv)
        key = f"{a.model}|{ex['id']}|qa|{a.max_new}"
        full = [(k, v) for k, v in kv]
        if key not in base:
            ref = run.generate(full, q_ids, S, min(a.max_new, ex["max_new_tokens"]), eos)
            base[key] = ref
            json.dump(base, open(BASE_CACHE + ".tmp", "w"))
            os.replace(BASE_CACHE + ".tmp", BASE_CACHE)
        ref = base[key]
        ref_txt = tok.decode(ref, skip_special_tokens=True)
        rec = dict(i=i, id=ex["id"], task=ex["task"], S=S, orig=orig, ref=ref_txt[:100],
                   base_score=score(ref_txt, ex["answers"], ex["metric"]), full=run.teacher(full, q_ids, ref, S),
                   cfg={})
        line = []
        for name, comp in codecs:
            info = {"input_ids": c_ids.clone(), "context_length": S, "query_window": getattr(comp, "query_window", 64)}
            t = time.time()
            obj = comp.compress(kv, queries, info)
            torch.cuda.synchronize()
            tc = time.time() - t
            buf = io.BytesIO()
            torch.save(obj, buf)
            size = buf.tell()
            del obj
            obj = torch.load(io.BytesIO(buf.getvalue()), map_location="cuda", weights_only=False)
            t = time.time()
            with ModelTrap():
                layers = comp.decompress(obj)
            td = time.time() - t
            validate_layers(layers, model.config.num_hidden_layers, model.config.num_key_value_heads,
                            model.config.head_dim, S)
            r = dict(size=size, t_compress=tc, t_decompress=td, tf=run.teacher(layers, q_ids, ref, S))
            r["dnll"] = r["tf"]["nll"] - rec["full"]["nll"]
            if a.gen:
                g = run.generate(layers, q_ids, S, min(a.max_new, ex["max_new_tokens"]), eos)
                gt = tok.decode(g, skip_special_tokens=True)
                r.update(score=score(gt, ex["answers"], ex["metric"]), same=g == ref, pred=gt[:100])
            rec["cfg"][name] = r
            line.append(f"{name}={orig / size:.1f}x d={r['dnll']:.3f}/{r['tf']['n_dis']}"
                        + (f" s={r['score']:.2f}" if a.gen else ""))
            del layers, obj
        recs.append(rec)
        print(f"[{i + 1}/{len(data)}] {ex['task']:<20} S={S:5d} base={rec['base_score']:.2f} "
              f"({time.time() - t0:.0f}s) " + "  ".join(line), flush=True)
        del kv, queries, full
        torch.cuda.empty_cache()
        json.dump({"args": vars(a), "records": recs}, open(os.path.join(out_dir, "results.json"), "w"), indent=1)
    report(a, codecs, recs, out_dir)


def report(a, codecs, recs, out_dir):
    n = len(recs)
    md = f"qa-split, {n} samples, model {a.model}. Full-cache mean NLL {sum(r['full']['nll'] for r in recs) / n:.4f}, " \
         f"full disagreements {sum(r['full']['n_dis'] for r in recs)}.\n\n"
    md += "| codec | CR | mean dNLL | median | n(d>0.1) | n(d>0.3) | same | disagreements | max t_c | " + (
        "perf | " if a.gen else "") + "dNLL by task (top) |\n"
    md += "|---|---|---|---|---|---|---|---|---|" + ("---|" if a.gen else "") + "---|\n"
    for name, _ in codecs:
        rs = [r["cfg"][name] for r in recs]
        cr = sum(r["orig"] for r in recs) / sum(x["size"] for x in rs)
        dn = sum(x["dnll"] for x in rs) / n
        same = sum(x["tf"]["n_dis"] == 0 for x in rs) / n
        dis = sum(x["tf"]["n_dis"] for x in rs)
        by = {}
        for r, x in zip(recs, rs):
            by[r["task"]] = by.get(r["task"], 0) + x["dnll"]
        top = dict(sorted(((k, round(v, 2)) for k, v in by.items()), key=lambda kv: -kv[1])[:4])
        perf = ""
        if a.gen:
            bs = sum(r["base_score"] for r in recs)
            perf = f"{100 * sum(x['score'] for x in rs) / bs:.1f} | " if bs else "nan | "
        ds = sorted(x["dnll"] for x in rs)
        med = ds[len(ds) // 2]
        n1, n3 = sum(d > 0.1 for d in ds), sum(d > 0.3 for d in ds)
        md += (f"| {name} | {cr:.2f} | {dn:.4f} | {med:.4f} | {n1} | {n3} | {same:.2f} | {dis} | "
               f"{max(x['t_compress'] for x in rs):.1f} | {perf}{top} |\n")
    open(os.path.join(out_dir, "table.md"), "w").write(md)
    print(md)


if __name__ == "__main__":
    main()
