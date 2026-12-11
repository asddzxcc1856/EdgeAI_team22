"""usage: python -m framework.benchmark.quick_table <tag> [--max-len 6000]  -> CR / Performance per method (success rows only)."""
import glob, json, sys
tag = sys.argv[1]
lo = int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[2] == "--min-len" else 0
rows_out = []
for d in glob.glob(f"experiments/results/*{tag}*"):
    n = d.split(tag)[1]
    rows = [json.loads(l) for l in open(d + "/raw_results.jsonl")]
    s = [r for r in rows if r["status"] == "success" and r["seq_len"] >= lo]
    f = len(rows) - len([r for r in rows if r["status"] == "success"])
    if s:
        rows_out.append((sum(r["original_bytes"] for r in s) / sum(r["serialized_bytes"] for r in s),
                         100 * sum(r["score"] for r in s) / max(1e-9, sum(r["baseline_score"] for r in s)),
                         n, len(s), f, max(r["compress_s"] for r in s), max(r["end_to_end_s"] for r in s)))
print("%-28s %6s %6s %4s %4s %7s %7s" % ("method", "CR", "Perf", "n", "fail", "comp_s", "e2e_s"))
for cr, p, n, k, f, cs, e2e in sorted(rows_out, reverse=True):
    print("%-28s %6.2f %6.1f %4d %4d %7.1f %7.1f %s" % (n, cr, p, k, f, cs, e2e, "OK" if p >= 95 else ""))
