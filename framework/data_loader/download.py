"""Download the benchmark data a local test needs (small by default).

  python -m framework.data_loader.download                 # RULER 4096 only (~25 MB) = the default shared benchmark
  python -m framework.data_loader.download --lengths 4096 8192 16384 --longbench
Model weights (Qwen3-8B, ~16 GB) are downloaded automatically by transformers on first use, or with --model."""
import argparse

from huggingface_hub import snapshot_download as sd

from framework.benchmark.experiment_manager import ROOT

EXT = ROOT / "datasets" / "external"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lengths", type=int, nargs="+", default=[4096])
    ap.add_argument("--longbench", action="store_true")
    ap.add_argument("--model", action="store_true", help="also pre-download Qwen/Qwen3-8B (~16 GB)")
    a = ap.parse_args()
    sd("simonjegou/ruler", repo_type="dataset", local_dir=EXT / "ruler",
       allow_patterns=[f"{L}/*" for L in a.lengths] + ["README.md"])
    print("RULER lengths:", a.lengths)
    if a.longbench:
        sd("THUDM/LongBench", repo_type="dataset", local_dir=EXT / "LongBench")
        import zipfile
        zipfile.ZipFile(EXT / "LongBench" / "data.zip").extractall(EXT / "LongBench")
        print("LongBench ready")
    if a.model:
        sd("Qwen/Qwen3-8B")
        print("Qwen3-8B ready")


if __name__ == "__main__":
    main()
