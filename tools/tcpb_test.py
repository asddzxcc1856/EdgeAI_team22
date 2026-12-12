"""tcpb vs tcpa on the longest samples: rANS kernel equality, tcpb encoder == decoder (bit-exact), payload size,
decoded difference vs tcpa, timing and per-phase peak memory.
Worker script job: --method script:tools/tcpb_test.py --script-args "methods/tcpa__am20b136/compress.py methods/tcpb__am20b136/compress.py 3 test [cap GiB]" --out /dev/null
"""
import importlib.util, io, json, sys, time
import torch
from transformers.cache_utils import DynamicCache

ROOT = "/mnt/bapve/thome/mctsai/edge_ai/hackathon/EdgeAI_team22"
argv = globals().get("JOB_ARGV", sys.argv)
pa, pb, nsamp, data = argv[1], argv[2], int(argv[3]), argv[4]
CAP = float(argv[5]) if len(argv) > 5 else 0.0
torch.cuda.set_per_process_memory_fraction(1.0)                   # the worker process is reused: undo earlier caps


def load(p, name):
    spec = importlib.util.spec_from_file_location(name, f"{ROOT}/{p}")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    if CAP:
        torch.cuda.set_per_process_memory_fraction(CAP * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    MA, MB = load(pa, "m_a"), load(pb, "m_b")
    print(torch.cuda.get_device_name(), "cap", CAP, flush=True)
    dev = torch.device("cuda")
    ea, eb = MA._ECSQ(dev), MB._ECSQ(dev)
    g = torch.Generator(device=dev).manual_seed(0)
    for N in (1, 5000, 4096 * 3 + 7, 3_000_000):
        k = torch.randint(0, ea.NK, (N,), device=dev, generator=g)
        sd = 2.0 ** ((k.float() + ea.k_lo) / ea.nsub)
        sym = ea.quantize(torch.randn(N, device=dev, generator=g) * sd, k)
        wa, na = ea.encode(sym, k)
        torch.cuda.synchronize()
        t0 = time.time()
        wb, nb = eb.encode(sym.to(torch.int16), k.to(torch.int16))
        torch.cuda.synchronize()
        t1 = time.time()
        db = eb.decode(wb, nb, k, N)
        torch.cuda.synchronize()
        t2 = time.time()
        print(f"rANS N={N}: stream == tcpa {torch.equal(wa, wb) and torch.equal(na, nb)}  roundtrip "
              f"{torch.equal(db.long(), sym)} state_ok {eb.last_state_ok}  graph enc {t1 - t0:.3f}s dec {t2 - t1:.3f}s",
              flush=True)
    del ea, eb

    rows = [json.loads(l) for l in open(f"{ROOT}/data/{data}.jsonl")]
    rows.sort(key=lambda r: -len(r["prompt_text"][:r["q_cut"]]))
    rows = rows[:nsamp]
    REC, DIFF = {}, []
    res = {"a": [], "b": []}
    worst = {"a": 0.0, "b": 0.0}
    for tag, MM in (("a", MA), ("b", MB)):                                  # one method at a time, one instance
        cc = MM.KVCompressor(model, tok)
        if tag == "b":
            f0 = cc._chain

            def wch(li, w, mt, dk, *a, Y=None, **k):
                r = f0(li, w, mt, dk, *a, Y=Y, **k)
                if Y is not None:
                    REC[(li, w)] = r[0].cpu()
                else:
                    DIFF.append(float((REC.pop((li, w)) - r[0].cpu()).abs().max()))
                return r
            cc._chain = wch
        for r in rows:
            ids = tok(r["prompt_text"][:r["q_cut"]], return_tensors="pt")["input_ids"].cuda()
            S = ids.shape[1]
            cache = DynamicCache()
            with torch.no_grad():
                model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
            kv = [(cache.layers[i].keys, cache.layers[i].values) for i in range(36)]
            DIFF.clear()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            out = cc.compress(kv, None, {"input_ids": ids, "context_length": S, "query_window": 64})
            buf = io.BytesIO()
            torch.save(out, buf)
            torch.cuda.synchronize()
            pk_c = torch.cuda.max_memory_allocated() / 2**30
            t1 = time.time()
            del out, kv, cache                                               # as the harness: cache freed before decode
            torch.cuda.reset_peak_memory_stats()
            buf.seek(0)
            dec = cc.decompress(torch.load(buf, weights_only=False))
            torch.cuda.synchronize()
            pk_d = torch.cuda.max_memory_allocated() / 2**30
            t2 = time.time()
            worst[tag] = max(worst[tag], t2 - t0)
            res[tag].append(([tuple(x.float().cpu() for x in d[:2]) for d in dec], buf.tell(), t1 - t0, t2 - t1,
                             dict(cc.last_stats), pk_c, pk_d, list(DIFF), r["id"], S))
            del dec
            torch.cuda.empty_cache()
        del cc
        torch.cuda.empty_cache()
    for ra, rb in zip(res["a"], res["b"]):
        num = sum(float(((xa[i] - xb[i]) ** 2).sum()) for xa, xb in zip(ra[0], rb[0]) for i in (0, 1))
        den = sum(float((xa[i] ** 2).sum()) for xa in ra[0] for i in (0, 1))
        diffs = rb[7]
        print(f"{ra[8]} S={ra[9]} bytes tcpa {ra[1]} tcpb {rb[1]} ({100 * (rb[1] / ra[1] - 1):+.3f}%) "
              f"| tcpb enc==dec {sum(d == 0.0 for d in diffs)}/{len(diffs)} chains | decoded tcpb vs tcpa rel-diff "
              f"{num / max(den, 1e-30):.2e} | tcpa comp {ra[2]:.2f}s dec {ra[3]:.2f}s peak {ra[5]:.1f}/{ra[6]:.1f} GiB "
              f"| tcpb comp {rb[2]:.2f}s dec {rb[3]:.2f}s peak {rb[5]:.1f}/{rb[6]:.1f} GiB | tcpb t_score "
              f"{rb[4].get('t_score')} t_am {rb[4].get('t_am')} t_quant {rb[4].get('t_quant')} | graph_err "
              f"{MB._ECSQ.graph_err!r}", flush=True)
    print(f"worst compress+decompress: tcpa {worst['a']:.2f}s  tcpb {worst['b']:.2f}s "
          f"(tcpb includes the enc==dec check: ~2 s of GPU->CPU copies)")


try:
    main()
finally:
    torch.cuda.set_per_process_memory_fraction(1.0)
