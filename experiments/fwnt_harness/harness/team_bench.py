"""Run a compress.py on the TEAM's shared benchmark (EdgeAI_team22 benchmark_config.CURRENT:
RULER 4K, per_task=1, seed=0, cap 64 new tokens) but with the OFFICIAL interface of hack.pdf 2.1:

  * KVCompressor(model, tokenizer) gets the real model and tokenizer (the team runner passes None, None);
  * info carries input_ids / context_length / query_window (the team runner passes none of them);
  * decompress() may return per-layer L <= seq_len and (k, v, mask), decoding continues at the original
    position numbering (the team runner only accepts full-shape (k, v) pairs).

Everything that defines the benchmark comes from the team repo, imported unchanged:
  items      framework.data_loader.dataset_adapters.ruler_items   (exported to JSON with the team venv)
  prompt/KV  framework.data_loader.kv_loader.build_input_ids / collect_kv   (KV = prefill of ids[:-1])
  baseline   framework.data_loader.kv_loader.generate_from_kv   (HF generate, uncompressed KV)
  scoring    framework.evaluation.generation.score_answer
Only the decode from the RESTORED cache differs: harness.common.Decoder feeds ids[-1] at position S and
decodes greedily (the team's generate_from_kv cannot take a cache shorter than seq_len). The same
Decoder is also run on the uncompressed KV, to show it reproduces the team baseline.

Two processes, as in the competition: stage "compress" (model, prefill, compress, torch.save) and
stage "restore" (fresh process, decompress under a model-call trap, decode, score).

  python -m harness.team_bench --team ~/projects/edgeai/EdgeAI_team22 --items runs/team_bench/items.json \
      --submission path/compress.py --out runs/team_bench/v4 [--gpu-mem 9.5] [--limit N]
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import time

import torch

from harness.common import (Decoder, ModelTrap, eos_ids, hook_snapshot, kv_bytes, load_submission,
                            validate_layers, weight_refs)


def _team(a):
    sys.path.insert(0, os.path.expanduser(a.team))
    from framework.data_loader import kv_loader
    from framework.evaluation.generation import score_answer
    return kv_loader, score_answer


def _load(a, kv_loader):
    gib = a.gpu_mem if a.gpu_mem > 0 else None
    return kv_loader.load_model(max_gpu_gib=gib)


def stage_compress(a):
    kv_loader, score_answer = _team(a)
    model, tok = _load(a, kv_loader)
    items = json.load(open(a.items))[: a.limit or None]
    mod = load_submission(a.submission)
    h0 = hook_snapshot(model)
    t = time.time()
    comp = mod.KVCompressor(model, tok)
    t_init = time.time() - t
    assert hook_snapshot(model) == h0, "hook left on the model after __init__"
    refs = weight_refs(comp, model)
    assert not refs, f"compressor keeps references to model weights: {refs}"
    W = int(getattr(comp, "query_window", 64))
    eos = eos_ids(model, tok)
    dec = Decoder(model)
    blob_dir = os.path.join(a.out, "blobs")
    os.makedirs(blob_dir, exist_ok=True)
    recs = []
    for i, it in enumerate(items):
        ids = kv_loader.build_input_ids(tok, it["prompt"])
        mnt = min(int(it.get("max_new_tokens", a.cap)), a.cap)
        match = it.get("match", "all")
        torch.cuda.synchronize()
        t = time.time()
        d = kv_loader.collect_kv(model, ids, W if W > 0 else ids.shape[1])
        torch.cuda.synchronize()
        t_pre = time.time() - t
        S = d["info"]["seq_len"]
        # Baseline exactly as the team runner computes it.
        b = kv_loader.generate_from_kv(model, tok, ids, d["kv"], mnt)
        base_score = score_answer(b["text"], it["answers"], match)
        kv = [(k.cuda(), v.cuda()) for k, v in d["kv"]]
        # The decoder used for the restored cache, run on the uncompressed cache.
        dt = dec.run(kv, ids, S, "A1", None, mnt, eos)
        dtext = tok.decode(dt, skip_special_tokens=True)
        info = dict(d["info"], input_ids=ids.clone(), context_length=S, query_window=W)
        qs = [q.cuda() for q in d["queries"]]
        orig = kv_bytes(kv)
        torch.cuda.synchronize()
        t = time.time()
        obj = comp.compress(kv, qs, info)
        torch.cuda.synchronize()
        t_c = time.time() - t
        assert hook_snapshot(model) == h0, f"item {i}: hook left on the model after compress()"
        path = os.path.join(blob_dir, f"{i}.pt")
        t = time.time()
        torch.save(obj, path)
        t_s = time.time() - t
        size = os.path.getsize(path)
        st = comp.stats[-1] if getattr(comp, "stats", None) else {}
        rec = dict(i=i, id=it["id"], task=it["category"], S=S, mnt=mnt, match=match, orig=orig, size=size,
                   t_prefill=t_pre, t_compress=t_c, t_save=t_s, too_big=size > 2 * orig,
                   base_text=b["text"], base_score=base_score, dec_base_text=dtext,
                   dec_base_score=score_answer(dtext, it["answers"], match),
                   dec_matches_base=dtext.strip().lower() == b["text"].strip().lower(),
                   stats={k: v for k, v in st.items() if isinstance(v, (int, float, str, list))})
        recs.append(rec)
        print(f"[c {i+1}/{len(items)}] {it['category']:<22} S={S:5d} CR={orig/size:8.1f} t_pre={t_pre:5.1f}s "
              f"t_comp={t_c:6.1f}s k={st.get('k_avg', 0):6.1f} bits={st.get('bits', '')} "
              f"base={base_score:.2f} dec_same={rec['dec_matches_base']}", flush=True)
        del kv, qs, obj, d
        torch.cuda.empty_cache()
        with open(os.path.join(a.out, "compress.json"), "w") as f:
            json.dump({"t_init": t_init, "query_window": W, "records": recs}, f, indent=1)


def stage_restore(a):
    kv_loader, score_answer = _team(a)
    model, tok = _load(a, kv_loader)
    cfg = model.config
    items = json.load(open(a.items))
    mod = load_submission(a.submission)
    t = time.time()
    comp = mod.KVCompressor(model, tok)
    t_init = time.time() - t
    eos = eos_ids(model, tok)
    dec = Decoder(model)
    h0 = hook_snapshot(model)
    with open(os.path.join(a.out, "compress.json")) as f:
        cj = json.load(f)
    recs = cj["records"]
    for rec in recs:
        it = items[rec["i"]]
        ids = kv_loader.build_input_ids(tok, it["prompt"])
        S = rec["S"]
        t = time.time()
        obj = torch.load(os.path.join(a.out, "blobs", f"{rec['i']}.pt"), map_location="cuda", weights_only=False)
        t_load = time.time() - t
        torch.cuda.synchronize()
        t = time.time()
        with ModelTrap():
            layers = comp.decompress(obj)
        torch.cuda.synchronize()
        rec["t_load"], rec["t_decompress"] = t_load, time.time() - t
        assert hook_snapshot(model) == h0, "hook left on the model after decompress()"
        validate_layers(layers, cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.head_dim, S)
        rec["kept"] = sum(int(x[2].sum()) if len(x) == 3 else x[0].shape[1] * x[0].shape[2] for x in layers)
        t = time.time()
        toks = dec.run(layers, ids, S, "A1", None, rec["mnt"], eos)
        rec["t_decode"] = time.time() - t
        rec["text"] = tok.decode(toks, skip_special_tokens=True)
        rec["score"] = score_answer(rec["text"], it["answers"], rec["match"])
        rec["same_as_base"] = rec["text"].strip().lower() == rec["base_text"].strip().lower()
        rec["e2e"] = rec["t_prefill"] + rec["t_compress"] + rec["t_save"] + rec["t_load"] + rec["t_decompress"] + rec["t_decode"]
        print(f"[r {rec['i']+1}/{len(recs)}] {rec['task']:<22} score={rec['score']:.2f}/{rec['base_score']:.2f} "
              f"same={rec['same_as_base']!s:5} pred={rec['text'][:60]!r}", flush=True)
        del layers, obj
        torch.cuda.empty_cache()
    s = summarize(recs)
    s.update(t_init_compress=cj["t_init"], t_init_restore=t_init, query_window=cj["query_window"],
             gpu=torch.cuda.get_device_name(0), gpu_mem_gib=a.gpu_mem, submission=os.path.abspath(a.submission),
             env={k: v for k, v in os.environ.items() if k.startswith("KVC_")})
    with open(os.path.join(a.out, "results.json"), "w") as f:
        json.dump({"args": vars(a), "summary": s, "records": recs}, f, indent=1)
    print(json.dumps(s, indent=1))


def summarize(recs):
    n = len(recs)
    sc = sum(r["score"] for r in recs)
    bs = sum(r["base_score"] for r in recs)
    dbs = sum(r["dec_base_score"] for r in recs)
    viol = sum(1 for r in recs if r["too_big"])
    perf = 100 * sc / bs if bs else float("nan")
    return dict(
        bench="ruler-L4096-p1-s0-c64", protocol="official interface (hack/harness/team_bench.py)", n=n,
        cr=sum(r["orig"] for r in recs) / sum(r["size"] for r in recs),
        perf=perf, perf_vs_decoder_baseline=100 * sc / dbs if dbs else float("nan"),
        eligible=bool(perf >= 95 and viol == 0), size_violations=viol,
        base_acc=bs / n, decoder_base_acc=dbs / n,
        decoder_matches_team_baseline=sum(r["dec_matches_base"] for r in recs),
        same_as_baseline=sum(r["same_as_base"] for r in recs),
        t_compress_max=max(r["t_compress"] for r in recs), t_compress_mean=statistics.mean(r["t_compress"] for r in recs),
        e2e_max=max(r["e2e"] for r in recs),
        per_item={r["id"]: dict(cr=round(r["orig"] / r["size"], 1), score=r["score"], base=r["base_score"],
                                k=r["stats"].get("k_avg"), bits=r["stats"].get("bits")) for r in recs})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--team", default="~/projects/edgeai/EdgeAI_team22")
    p.add_argument("--items", required=True)
    p.add_argument("--submission", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--cap", type=int, default=64)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--gpu-mem", type=float, default=0, help="GiB of GPU for the model; >0 offloads the rest to CPU")
    p.add_argument("--stage", default="all", choices=["all", "compress", "restore"])
    a = p.parse_args()
    if a.stage == "compress":
        return stage_compress(a)
    if a.stage == "restore":
        return stage_restore(a)
    os.makedirs(a.out, exist_ok=True)
    argv = sys.argv[1:]
    if "--stage" in argv:
        j = argv.index("--stage")
        argv = argv[:j] + argv[j + 2:]
    for stage in ("compress", "restore"):
        r = subprocess.run([sys.executable, "-m", "harness.team_bench"] + argv + ["--stage", stage])
        if r.returncode:
            sys.exit(r.returncode)


if __name__ == "__main__":
    main()
