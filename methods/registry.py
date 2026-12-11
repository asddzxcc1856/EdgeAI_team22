"""Method registry: name -> config. Every entry is an *adapted / partial reimplementation written
from the papers' ideas (not the official repos); see literature/reproduction_status.md."""
from __future__ import annotations

from methods.lib.compressor import make_compressor
from methods.lib.xkv import make_compressor as make_xkv

K = lambda b, **kw: dict(k_bits=b, v_bits=b, group=kw.pop("group", 32), residual=kw.pop("residual", 64), **kw)

CONFIGS = {
    "identity":            {},
    # quantisation (KIVI-style: K per-channel, V per-token)
    "kivi_b8":             K(8),
    "kivi_b4":             K(4),
    "kivi_b2":             K(2),
    "kivi_b4_g128":        K(4, group=128),
    "kivi_b2_g128":        K(2, group=128),
    "tokquant_b4":         K(4, key_mode="token"),            # ablation: keys per-token
    "tokquant_b2":         K(2, key_mode="token"),
    # low-rank residual on top of 2-bit (GEAR-style, without sparse outliers)
    "gear_b2_r4":          K(2, rank=4),
    "gear_b2_r16":         K(2, rank=16),
    # token selection (evicted tokens zero-filled on decompress)
    "streaming_r50":       dict(select="streaming", ratio=0.50),
    "streaming_r25":       dict(select="streaming", ratio=0.25),
    "snapkv_r50":          dict(select="snapkv", ratio=0.50),
    "snapkv_r25":          dict(select="snapkv", ratio=0.25),
    "snapkv_pyr_r25":      dict(select="snapkv", ratio=0.25, pyramid=0.5),
    # hybrids: select + quantise kept tokens
    "snapkv_r50_kivi4":    dict(select="snapkv", ratio=0.50, **K(4)),
    "snapkv_r25_kivi4":    dict(select="snapkv", ratio=0.25, **K(4)),
    "snapkv_r50_kivi2":    dict(select="snapkv", ratio=0.50, **K(2)),
    "snapkv_r40_kivi2":    dict(select="snapkv", ratio=0.40, **K(2)),
    "kivi_b2_z":           K(2, zlib=3),
    "kivi_b4_z":           K(4, zlib=3),
    "kivi_b3_z":           K(3, zlib=3),
    "adakv_r40_kivi2":     dict(select="adakv", ratio=0.40, exact=True, **K(2)),
    "adakv_r60_kivi2":     dict(select="adakv", ratio=0.60, exact=True, **K(2)),
    "adakv_r50_kivi4":     dict(select="adakv", ratio=0.50, exact=True, **K(4)),
    "think_p40_kivi4":     dict(think=0.40, **K(4)),
    "think_p50_kivi4":     dict(think=0.50, **K(4)),
    "think_p40_kivi2":     dict(think=0.40, **K(2)),
    "think_p30_kivi4_z":   dict(think=0.30, zlib=3, **K(4)),
    "chunkkv_r60_kivi2":   dict(select="chunkkv", ratio=0.60, **K(2)),
    "chunkkv_r60_kivi2_ex": dict(select="chunkkv", ratio=0.60, exact=True, **K(2)),
    "duolike_kivi2":       dict(select="duo", ratio=1.0, exact=True, **K(2)),
    "duolike_kivi4":       dict(select="duo", ratio=1.0, exact=True, **K(4)),
    "mixkvq_25_4_2_v2":    dict(mixk=(0.25, 4, 2), **K(2)),
    "mixkvq_25_4_2_v4":    dict(mixk=(0.25, 4, 2), k_bits=2, v_bits=4, group=32, residual=64),
    "h2o_r60_kivi2":       dict(select="obs_h2o", ratio=0.60, **K(2)),
    "tova_r60_kivi2":      dict(select="obs_tova", ratio=0.60, **K(2)),
    "prkv_r60_kivi2":      dict(select="obs_prkv", ratio=0.60, **K(2)),
    "entrokv_r60_kivi2":   dict(select="entrokv", ratio=0.60, exact=True, **K(2)),
    "kvzap_r60_kivi2":     dict(select="obs_kvzap", ratio=0.60, **K(2)),
    "kvzapmlp_r60_kivi2":  dict(select="obs_kvzapmlp", ratio=0.60, **K(2)),
    "kvzip_r60_kivi2":     dict(select="obs_kvzip", ratio=0.60, **K(2)),
    "kvzip_r40_kivi2":     dict(select="obs_kvzip", ratio=0.40, **K(2)),
    "fastkvzip_r60_kivi2": dict(select="obs_fastkvzip", ratio=0.60, **K(2)),
    "fastkvzip_r40_kivi2": dict(select="obs_fastkvzip", ratio=0.40, **K(2)),
    "rocketkv_s1_r60_kivi2": dict(select="rocketkv_s1", ratio=0.60, **K(2)),
    "rocketkv_s1_r40_kivi2": dict(select="rocketkv_s1", ratio=0.40, **K(2)),
    "snapkv_r40_kivi2_ex": dict(select="snapkv", ratio=0.40, exact=True, **K(2)),
    "snapkv_r50_kivi2_ex": dict(select="snapkv", ratio=0.50, exact=True, **K(2)),
    "snapkv_r30_kivi2_ex": dict(select="snapkv", ratio=0.30, exact=True, **K(2)),
    "snapkv_r20_kivi2_ex": dict(select="snapkv", ratio=0.20, exact=True, **K(2)),
    "snapkv_r25_kivi2_ex": dict(select="snapkv", ratio=0.25, exact=True, **K(2)),
    "snapkv_r60_kivi2":    dict(select="snapkv", ratio=0.60, **K(2)),
}


# Official implementations (upstream code unmodified; see methods/adapters and literature/reproduction_status.md)
def _official():
    from methods.adapters import kvfactory as kf, oscar as oc
    return {
        "official_snapkv_r50":      lambda: kf.make_compressor("snapkv", 0.50),
        "official_snapkv_r25":      lambda: kf.make_compressor("snapkv", 0.25),
        "official_pyramidkv_r50":   lambda: kf.make_compressor("pyramidkv", 0.50),
        "official_pyramidkv_r25":   lambda: kf.make_compressor("pyramidkv", 0.25),
        "official_snapkv_r50_kivi4": lambda: kf.make_compressor("snapkv", 0.50, 4, 4),
        "official_snapkv_r25_kivi4": lambda: kf.make_compressor("snapkv", 0.25, 4, 4),
        "official_snapkv_r50_kivi2": lambda: kf.make_compressor("snapkv", 0.50, 2, 2),
        "official_snapkv_r60_kivi2": lambda: kf.make_compressor("snapkv", 0.60, 2, 2),
        "official_snapkv_r40_kivi2": lambda: kf.make_compressor("snapkv", 0.40, 2, 2),
        "official_pyramidkv_r50_kivi2": lambda: kf.make_compressor("pyramidkv", 0.50, 2, 2),
        # OScaR (official transforms + real packing)
        "official_oscar_k2v2":      lambda: oc.make_compressor(2, 2),
        "official_oscar_k2v2_z":    lambda: oc.make_compressor(2, 2, zl=3),
        "official_oscar_k2v2_r64":  lambda: oc.make_compressor(2, 2, res=64),
        "official_oscar_k3v2":      lambda: oc.make_compressor(3, 2),
        "official_oscar_k4v2":      lambda: oc.make_compressor(4, 2),
        "official_oscar_k4v4":      lambda: oc.make_compressor(4, 4),
    }


OFFICIAL_NAMES = ["official_snapkv_r50", "official_snapkv_r25", "official_pyramidkv_r50", "official_pyramidkv_r25",
                  "official_snapkv_r50_kivi4", "official_snapkv_r25_kivi4", "official_snapkv_r50_kivi2",
                  "official_snapkv_r60_kivi2", "official_snapkv_r40_kivi2", "official_pyramidkv_r50_kivi2",
                  "official_oscar_k2v2", "official_oscar_k2v2_z", "official_oscar_k2v2_r64", "official_oscar_k3v2",
                  "official_oscar_k4v2", "official_oscar_k4v4"]


XKV = {   # cross-layer SVD (xKV, ICML'26 algorithm); rank_k/rank_v per layer-group, lat_bits = latent quantisation
    "xkv_g4_r384_576":      dict(group_layers=4, rank_k=384, rank_v=576),
    "xkv_g4_r256_384":      dict(group_layers=4, rank_k=256, rank_v=384),
    "xkv_g4_r192_288":      dict(group_layers=4, rank_k=192, rank_v=288),
    "xkv_g4_r384_576_q8":   dict(group_layers=4, rank_k=384, rank_v=576, lat_bits=8),
    "xkv_g4_r384_576_q8_z": dict(group_layers=4, rank_k=384, rank_v=576, lat_bits=8, zlib=3),
    "starkv_e99_q8_z":      dict(group_layers=4, rank_k=640, rank_v=768, energy=0.99, lat_bits=8, zlib=3),
    "starkv_e97_q8_z":      dict(group_layers=4, rank_k=640, rank_v=768, energy=0.97, lat_bits=8, zlib=3),
    "xkv_g4_r384_576_q4":   dict(group_layers=4, rank_k=384, rank_v=576, lat_bits=4),
    "xkv_g4_r256_384_q4":   dict(group_layers=4, rank_k=256, rank_v=384, lat_bits=4),
}


TURBO = {   # TurboQuant-MSE and PolarQuant-style (own reimplementations, methods/lib/turbo.py)
    "turbo_k2v2":    dict(mode="turbo", k_bits=2, v_bits=2),
    "turbo_k3v3":    dict(mode="turbo", k_bits=3, v_bits=3),
    "turbo_k4v4":    dict(mode="turbo", k_bits=4, v_bits=4),
    "turbo_k3v3_z":  dict(mode="turbo", k_bits=3, v_bits=3, zlib=3),
    "polar_k3_3v3":  dict(mode="polar", bt=3, br=3, v_bits=3),
    "polar_k2_2v3":  dict(mode="polar", bt=2, br=2, v_bits=3),
}
KVTC = ["kvtc_a0.5", "kvtc_a0.75", "kvtc_a1.0", "kvtc_a1.25", "kvtc_a1.5", "kvtc_a1.75", "kvtc_a2.0", "kvtc_a2.5", "kvtc_a3.0"]   # reimplementation from paper


PUZZLE = {
    "puzzlekv_r16_14": dict(),
    "puzzlekv_r16_14_q8": dict(bits=8),
    "puzzlekv_r16_14_q4_z": dict(bits=4, zlib=3),
    "puzzlekv_r8_6_q4_z": dict(rank_k=8, rank_v=6, bits=4, zlib=3),
}


def get(name: str):
    if name in PUZZLE:
        from methods.lib.puzzle import make_compressor as mp
        return mp(PUZZLE[name])
    if name in TURBO:
        from methods.lib.turbo import make_compressor as mt
        return mt(TURBO[name])
    if name in KVTC:
        from methods.kvtc import kvtc
        return kvtc.make_compressor(name.split("_")[1])
    if name.startswith("kvtc_a") and name.split("_")[1] in {k.split("_")[1] for k in KVTC}:
        # kvtc_a1.5_w32_s4 : budget a1.5, `w` recent tokens kept bf16, `s` sink tokens kept bf16
        from methods.kvtc import kvtc
        parts = name.split("_")
        kw = {"w": kvtc.RECENT, "s": kvtc.SINK}
        for p_ in parts[2:]:
            kw[p_[0]] = int(p_[1:])
        return kvtc.make_compressor(parts[1], recent=kw["w"], sink=kw["s"])
    if name in OFFICIAL_NAMES:
        return _official()[name]()
    if name in XKV:
        return make_xkv(XKV[name])
    return make_compressor(CONFIGS[name])
