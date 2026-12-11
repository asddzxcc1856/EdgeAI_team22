"""Per-sample view of a run_eval result: where bytes go and where score is lost.

  .venv/bin/python -m harness.analyze runs/v2_dev
"""

import json
import os
import sys


def main(run_dir):
    res = json.load(open(os.path.join(run_dir, "results.json")))
    recs = res["records"]
    modes = res["args"]["modes"].split(",")
    tot_orig = sum(r["orig"] for r in recs)
    tot_size = sum(r["size"] for r in recs)
    print(f"n={len(recs)} ratio={tot_orig / tot_size:.1f}  total MB={tot_size / 2**20:.1f}")
    print("\nLargest blobs (share of all bytes):")
    for r in sorted(recs, key=lambda r: -r["size"])[:15]:
        st = r["stats"]
        print(f"  #{r['i']:<3d} {r['task']:<20} S={r['S']:5d} {100 * r['size'] / tot_size:5.1f}% k={st.get('k_avg', 0):8.1f} "
              f"fb={st.get('fallback') or '':8s} base=" + " ".join(f"{m}:{r['modes'][m]['base_score']:.2f}" for m in modes))
    print("\nScore changes vs the full-cache baseline:")
    for r in recs:
        d = {m: r["modes"][m]["score"] - r["modes"][m]["base_score"] for m in modes}
        if any(abs(v) > 1e-9 for v in d.values()):
            st = r["stats"]
            print(f"  #{r['i']:<3d} {r['task']:<20} k={st.get('k_avg', 0):7.1f} fb={st.get('fallback') or '':8s} "
                  + " ".join(f"{m}:{d[m]:+.2f}" for m in modes))
            for m in modes:
                if abs(d[m]) > 1e-9:
                    print(f"      {m} base={r['modes'][m]['base'][:90]!r}")
                    print(f"      {m} pred={r['modes'][m]['pred'][:90]!r}")
    s = res["summary"]
    print("\n" + " ".join(f"perf_{m}={s[f'perf_{m}']:.2f}" for m in modes))
    without = [r for r in recs if not r["stats"].get("fallback")]
    if without:
        print(f"ratio without fallbacks ({len(without)}): "
              f"{sum(r['orig'] for r in without) / sum(r['size'] for r in without):.1f}")


if __name__ == "__main__":
    main(sys.argv[1])
