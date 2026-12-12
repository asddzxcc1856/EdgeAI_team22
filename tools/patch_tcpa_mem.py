"""Output-identical peak-memory reduction for tcpa-family compress.py files (in place).

usage: python tools/patch_tcpa_mem.py FILE [FILE ...]
1. _ECSQ.encode: build the packed (table, symbol) int32 array in 16M-symbol chunks instead of materializing full-length
   int32 copies of k and sym (and their product) at once.
2. _encode_kv: concatenate + encode K, free its per-layer symbol lists, then do the same for V.
The coded streams are bit-identical (same values, same order); only temporaries change.
"""
import sys


def patch(p):
    s = open(p).read()
    if "PATCH_MEM" in s:
        print("already patched", p)
        return
    old = "        flat[:N] = k.to(torch.int32) * self.A + sym.to(torch.int32)\n"
    new = ("        for a in range(0, N, 1 << 24):                                   # PATCH_MEM: chunked, no full temps\n"
           "            b = min(N, a + (1 << 24))\n"
           "            flat[a:b] = k[a:b].to(torch.int32) * self.A + sym[a:b].to(torch.int32)\n")
    assert s.count(old) == 1, p
    s = s.replace(old, new)
    old = ("            if allsym[w]:\n"
           "                wd, nn = E.encode(torch.cat(allsym[w]), torch.cat(allk[w]))\n")
    new = ("            if allsym[w]:\n"
           "                sy = torch.cat(allsym[w])\n"
           "                allsym[w].clear()\n"
           "                kk_ = torch.cat(allk[w])\n"
           "                allk[w].clear()\n"
           "                wd, nn = E.encode(sy, kk_)\n"
           "                del sy, kk_\n")
    assert s.count(old) == 1, p
    s = s.replace(old, new)
    open(p, "w").write(s)
    print("patched", p)


for p in sys.argv[1:]:
    patch(p)
