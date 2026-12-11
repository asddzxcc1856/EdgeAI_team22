"""Independent-process decompression worker.

usage: python -m framework.benchmark.worker METHOD_PY COMPRESSED_IN DECOMPRESSED_OUT DEVICE
Builds a FRESH KVCompressor (no state carried over from compress), loads the serialized
compressed object, decompresses, writes the restored KV, prints one JSON line of timings.
"""
import json
import sys
import time

import torch

from framework.benchmark.method_loader import load_compressor_class
from framework.evaluation.runtime import cpu_peak_rss_mb, gpu_peak_mb


def main():
    method, src, dst, device = sys.argv[1:5]
    cls = load_compressor_class(method)
    t0 = time.perf_counter()
    obj = torch.load(src, map_location=device, weights_only=False)
    t_load = time.perf_counter() - t0
    comp = cls(None, None)
    t1 = time.perf_counter()
    out = comp.decompress(obj)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    t_dec = time.perf_counter() - t1
    torch.save([tuple(t.cpu() for t in e) for e in out], dst)
    print(json.dumps({"load_s": t_load, "decompress_s": t_dec,
                      "cpu_peak_mb": cpu_peak_rss_mb(), "gpu_peak_mb": gpu_peak_mb()}))


if __name__ == "__main__":
    main()
