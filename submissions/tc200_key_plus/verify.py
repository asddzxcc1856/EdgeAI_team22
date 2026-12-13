"""Offline aggregate checks, plus optional retrieval of the team's pinned asset."""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
CODE = "03cec8e788449b72e4c2d0ea36723518e4f5d8bdca062de9858a0c4ce524fc03"
ASSET = "cfde6745c9adcb8877b3a69c283e7e919e9b36f7079bac56f044990355b3a779"
ASSET_BYTES = 95_021_055
REV = "ec184219e54abc730baf5eddb444e4df6d684115"
URL = f"https://raw.githubusercontent.com/asddzxcc1856/EdgeAI_team22/{REV}/methods/tcpc/assets.pt"
VERSIONS = ("precision", "key", "key_plus")


def verify_file(path, size, digest):
    if path.stat().st_size != size:
        raise ValueError(f"Unexpected size for {path}")
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch for {path}")
    print(f"SHA-256 OK  {path.name}  {size:,} bytes")


def asset(source=None, fetch=False):
    dst = HERE / "assets.pt"
    if dst.exists() or dst.is_symlink():
        verify_file(dst, ASSET_BYTES, ASSET)
        return
    if source is None and not fetch:
        raise FileNotFoundError("Run verify.py --asset /path/to/assets.pt or verify.py --fetch")
    with tempfile.TemporaryDirectory(dir=HERE) as d:
        tmp = Path(d) / "assets.pt"
        with (source.open("rb") if source else urlopen(URL, timeout=120)) as src, tmp.open("xb") as out:
            shutil.copyfileobj(src, out, length=1024**2)
        verify_file(tmp, ASSET_BYTES, ASSET)
        # Never replace a teammate's existing asset.
        os.link(tmp, dst)


def summarize(name, rows):
    raw = sum(int(x["original_bytes"]) for x in rows)
    full = sum(float(x["full_credit"]) for x in rows) if all(x["full_credit"] for x in rows) else None
    print(f"\n{name}  n={len(rows)}  full={full if full is not None else 'incomplete'}")
    for v in VERSIONS:
        size = sum(int(x[v + "_bytes"]) for x in rows)
        credit = sum(float(x[v + "_credit"]) for x in rows)
        lost = [x["case"] for x in rows if float(x[v + "_credit"]) < float(x["precision_credit"])]
        gained = [x["case"] for x in rows if float(x[v + "_credit"]) > float(x["precision_credit"])]
        perf = f"{100 * credit / full:.2f}" if full else "n/a"
        print(f"  {v:<10} {raw/size:7.2f}x   credit={credit:5.2f}   perf={perf:>6}   "
              f"vs Precision +{gained} -{lost}")


def metrics():
    with (HERE / "paired.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 75 or len({x["case"] for x in rows}) != 75:
        raise ValueError("Expected 75 unique cases")
    for r in rows:
        if int(r["original_bytes"]) != 147456 * int(r["tokens"]):
            raise ValueError(f"Unexpected KV size in {r['case']}")
        if (r["cohort"] == "retrieval8") != (r["full_credit"] == ""):
            raise ValueError(f"Missing or unexpected reference in {r['case']}")
    scored = [r for r in rows if r["full_credit"]]
    summarize("paired", rows)
    summarize("with full-cache credit", scored)
    summarize("4096..16384, with full-cache credit", [r for r in scored if 4096 <= int(r["tokens"]) <= 16384])
    for name in ("prior30", "extra13"):
        summarize(name, [r for r in rows if r["cohort"] == name])
    for group in ("short", "long"):
        s = [r for r in rows if r["route"] == "prose" and (int(r["tokens"]) > 8192) == (group == "long")]
        summarize(group + " prose", s)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    g = parser.add_mutually_exclusive_group()
    g.add_argument("--asset", type=Path, help="copy a verified local assets.pt next to compress.py")
    g.add_argument("--fetch", action="store_true", help="download assets.pt from the pinned team commit")
    args = parser.parse_args()
    verify_file(HERE / "compress.py", 58_556, CODE)
    metrics()
    if args.fetch or args.asset or (HERE / "assets.pt").exists():
        asset(args.asset, args.fetch)
    else:
        print("\nNo asset checked. Use --asset PATH or --fetch to prepare the codec.")
