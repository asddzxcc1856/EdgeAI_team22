"""Independent-process COMPRESS worker (mirror of worker.py for decompress).

usage: python -m framework.benchmark.compress_worker METHOD_PY KV_IN COMPRESSED_OUT DEVICE
KV_IN = torch.save({"kv", "queries", "info"}). Writes the serialized compressed object to
COMPRESSED_OUT (its file size IS the measured serialized size) and prints one JSON line of timings."""
import json
import sys
import time

import torch

from framework.benchmark.method_loader import load_compressor_class
from framework.evaluation.runtime import cpu_peak_rss_mb, gpu_peak_mb


def main():
    method, src, dst, device = sys.argv[1:5]
    d = torch.load(src, map_location=device, weights_only=False)
    t0 = time.perf_counter()
    comp = load_compressor_class(method)(None, None)
    t_init = time.perf_counter() - t0
    t1 = time.perf_counter()
    obj = comp.compress(d["kv"], d["queries"], d["info"])
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    t_comp = time.perf_counter() - t1
    t2 = time.perf_counter()
    torch.save(obj, dst)
    t_ser = time.perf_counter() - t2
    print(json.dumps({"init_s": t_init, "compress_s": t_comp, "serialize_s": t_ser,
                      "cpu_peak_mb": cpu_peak_rss_mb(), "gpu_peak_mb": gpu_peak_mb()}))


if __name__ == "__main__":
    main()
