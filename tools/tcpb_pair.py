"""Before/after timing on the SAME host: for each of the n longest samples, run every method (fresh instance, one at a
time, kv cache freed before decompress as in the harness) and report compress / decompress time and peak memory.
Optional host filter: if the worker's hostname does not start with HOST, the job re-queues itself 10 s later (<= 300x).
Worker script job: --method script:tools/tcpb_pair.py
  --script-args "HOST|- TAG BOUNCE n data KEY=VAL,...|- methods/a/compress.py methods/b/compress.py ..." --out /dev/null
"""
import importlib.util, io, json, os, socket, subprocess, sys, time
import torch
from transformers.cache_utils import DynamicCache

ROOT = "/mnt/bapve/thome/mctsai/edge_ai/hackathon/EdgeAI_team22"
argv = globals().get("JOB_ARGV", sys.argv)
host, tag, bounce, nsamp, data, over, paths = argv[1], argv[2], int(argv[3]), int(argv[4]), argv[5], argv[6], argv[7:]
over = dict(kv.split("=") for kv in over.split(",")) if over not in ("", "-") else {}
hn = socket.gethostname()


def main():
    if host != "-" and not hn.startswith(host):
        if bounce >= 300:
            print(f"host {hn} != {host}*: giving up after {bounce} bounces", flush=True)
            return
        args = " ".join([host, tag, str(bounce + 1), str(nsamp), data, argv[6]] + paths)
        tmp = f"{ROOT}/queue/{tag}_b{bounce + 1}.tmp"
        with open(tmp, "w") as f:
            f.write(f'--method script:tools/tcpb_pair.py --script-args "{args}" --out /dev/null\n')
        # re-appear in the queue (front) after 45 s, from a detached process: this worker moves on to other jobs
        subprocess.Popen(["bash", "-c", f"sleep 10; mv {tmp} {ROOT}/queue/00_{tag}_b{bounce + 1}.job"],
                         start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print(f"host {hn} != {host}*: re-queued (bounce {bounce + 1})", flush=True)
        t_end = time.time() + 150                                         # queue otherwise empty: stay busy a while
        while time.time() < t_end and not [j for j in os.listdir(f"{ROOT}/queue") if j.endswith(".job")
                                           and not j.startswith(f"00_{tag}_")]:
            time.sleep(5)                                                 # so the target host's worker can take it
        return
    torch.cuda.set_per_process_memory_fraction(1.0)
    mods = []
    for i, p in enumerate(paths):
        spec = importlib.util.spec_from_file_location(f"m_pair{i}", f"{ROOT}/{p}")
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        for k, v in over.items():
            setattr(m, k, eval(v))
        mods.append(m)
    print(f"host {hn} {torch.cuda.get_device_name()} overrides {over}", flush=True)
    os.system("nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; "
              "nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | wc -l")
    rows = [json.loads(l) for l in open(f"{ROOT}/data/{data}.jsonl")]
    rows.sort(key=lambda r: -len(r["prompt_text"][:r["q_cut"]]))
    worst = [0.0] * len(paths)
    pk = [[0.0, 0.0] for _ in paths]
    for r in rows[:nsamp]:
        ids = tok(r["prompt_text"][:r["q_cut"]], return_tensors="pt")["input_ids"].cuda()
        S = ids.shape[1]
        line = [f"{r['id']} S={S}"]
        for i, (p, M) in enumerate(zip(paths, mods)):
            cc = M.KVCompressor(model, tok)
            cache = DynamicCache()
            with torch.no_grad():
                model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
            kv = [(cache.layers[j].keys, cache.layers[j].values) for j in range(36)]
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            out = cc.compress(kv, None, {"input_ids": ids, "context_length": S, "query_window": 64})
            buf = io.BytesIO()
            torch.save(out, buf)
            torch.cuda.synchronize()
            t1 = time.time()
            pc = torch.cuda.max_memory_allocated() / 2**30
            del out, kv, cache
            torch.cuda.reset_peak_memory_stats()
            buf.seek(0)
            dec = cc.decompress(torch.load(buf, weights_only=False))
            torch.cuda.synchronize()
            t2 = time.time()
            pd = torch.cuda.max_memory_allocated() / 2**30
            st = cc.last_stats
            worst[i] = max(worst[i], t2 - t0)
            pk[i] = [max(pk[i][0], pc), max(pk[i][1], pd)]
            line.append(f"{p.split('/')[1]}: comp {t1 - t0:.2f}s (score {st.get('t_score')} am {st.get('t_am')} "
                        f"code {st.get('t_quant')}) dec {t2 - t1:.2f}s bytes {buf.tell()} peak {pc:.1f}/{pd:.1f} GiB")
            del dec, cc, buf
            torch.cuda.empty_cache()
        print(" | ".join(line), flush=True)
    for p, w, k in zip(paths, worst, pk):
        print(f"WORST {p.split('/')[1]}: compress+decompress {w:.2f}s  peak compress {k[0]:.1f} GiB "
              f"decompress {k[1]:.1f} GiB  ({hn})", flush=True)


try:
    main()
finally:
    torch.cuda.set_per_process_memory_fraction(1.0)
