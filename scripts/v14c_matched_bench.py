# -*- coding: utf-8 -*-
"""matched-bound timing on one core, with the repeat_bench.py protocol
(one untimed warm-up, then REPS timed encode and decode repetitions; summary() and repeat() below
are copies of the repeat_bench.py functions).

Inputs, read as repeat_bench.py reads them (unmodified, non-finite values set to 0):
  uci5000/<name>   the three UCI sets, first 5,000 steps (the Table IV slices)
  ucifull/<name>   the same sets at full length
  metropt_w10000   MetroPT-3 in windows of 10,000 steps (the Fig. 8 protocol); each codec encodes
                   window by window and the timing covers the whole file
  metropt_full     MetroPT-3 as one array (eps 1e-3 only)

Codecs, eps in (1e-2, 1e-3, 1e-4):
  zfp_array_eps{e}       zfpy on the (vars, time) array, tolerance = eps * min_i range_i
  zfp_perchannel_eps{e}  zfpy on each variable, tolerance_i = eps * range_i
  tracq_bank_z19_eps{e}  lattice.encode, predictor bank, zstd 19 (archival)
  tracq_p1_z19_eps{e}    lattice.encode, P1, zstd 19 (the Fig. 8 archival row)
  tracq_p1_z1_eps{e}     lattice.encode, P1, zstd 1 (fast)
range_i follows TRACQ's rule (lattice._derive_steps: a zero range becomes max(|x_i0|, 1)) and is taken
per window. Before timing, each codec's decode is compared with eps * range_i on every variable of every
window; the largest error / bound ratio is stored, and a codec above 1 + 1e-6 is recorded and not timed.

TRACQ-PNG (eps 1e-3, P1 grid): ImageCodec.save_png (8-bit grayscale, DEFLATE level 6, header in tEXt)
to /dev/shm and load_png back; timed apart from the grid encode (which is the tracq_p1_z1 row).

The inputs are also saved as .npy with a manifest, so scripts/v14c_sz3_bench.py (its own venv) times SZ3
on the same arrays.

Usage: python scripts/v14c_matched_bench.py <out_dir> [reps]      TINY=1 for a smoke test
"""

import json
import os
import shutil
import sys
import tempfile
import time

import numpy as np
import pandas as pd
from scipy import stats

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))

from tracq import lattice  # noqa: E402
from tracq.codec import ImageCodec  # noqa: E402
import realworld_benchmark as RWB  # noqa: E402
import zfpy  # noqa: E402

OUT_DIR = sys.argv[1]
REPS = int(sys.argv[2]) if len(sys.argv) > 2 else 30
TINY = os.environ.get("TINY") == "1"
EPS_LIST = (1e-2, 1e-3, 1e-4)
W_METRO = 10_000


def summary(x):
    x = np.asarray(x, dtype=float)
    m, sd = float(x.mean()), float(x.std(ddof=1))
    h = float(stats.t.ppf(0.975, len(x) - 1) * sd / np.sqrt(len(x)))
    return {"mean": m, "sd": sd, "min": float(x.min()), "max": float(x.max()),
            "ci95_lo": m - h, "ci95_hi": m + h, "ci95_halfwidth_pct": 100 * h / m, "n": len(x)}


def repeat(enc_fn, dec_fn, mb, size_fn):
    """Warm up once, then time encode and decode REPS times each (as repeat_bench.repeat)."""
    obj = enc_fn()
    dec_fn(obj)
    enc_t, dec_t, sizes = [], [], []
    for _ in range(REPS):
        t0 = time.perf_counter(); obj = enc_fn(); enc_t.append(time.perf_counter() - t0)
        sizes.append(size_fn(obj))
        t0 = time.perf_counter(); dec_fn(obj); dec_t.append(time.perf_counter() - t0)
    return {"enc_mbs": summary(mb / np.array(enc_t)), "dec_mbs": summary(mb / np.array(dec_t)),
            "enc_s": summary(enc_t), "dec_s": summary(dec_t),
            "bytes": sizes[0], "size_identical_all_reps": len(set(sizes)) == 1}


def ranges(x):
    rng = x.max(axis=1) - x.min(axis=1)
    return np.where(rng <= 0, np.maximum(np.abs(x[:, 0]), 1.0), rng)


# ---- codecs on a list of windows (one window = one (vars, time) array) ----
def zfp_array(wins, eps):
    return [zfpy.compress_numpy(w, tolerance=eps * float(ranges(w).min())) for w in wins]


def zfp_array_dec(objs):
    return [zfpy.decompress_numpy(b) for b in objs]


def zfp_perch(wins, eps):
    out = []
    for w in wins:
        r = ranges(w)
        out.append([zfpy.compress_numpy(np.ascontiguousarray(w[i]), tolerance=eps * float(r[i]))
                    for i in range(w.shape[0])])
    return out


def zfp_perch_dec(objs):
    return [np.stack([zfpy.decompress_numpy(b) for b in bl]) for bl in objs]


def tracq_enc(wins, eps, pred, level):
    return [lattice.encode(w, eps=eps, mode="abs", predictors=pred, zstd_level=level)[0] for w in wins]


def tracq_dec(objs):
    return [lattice.decode(b)[0] for b in objs]


def codecs(wins, eps_list):
    c = {}
    for e in eps_list:
        c[f"zfp_array_eps{e:g}"] = (lambda e=e: zfp_array(wins, e), zfp_array_dec,
                                    lambda o: sum(len(b) for b in o))
        c[f"zfp_perchannel_eps{e:g}"] = (lambda e=e: zfp_perch(wins, e), zfp_perch_dec,
                                         lambda o: sum(len(b) for bl in o for b in bl))
        for tag, pred, lvl in (("bank_z19", "bank", 19), ("p1_z19", "p1", 19), ("p1_z1", "p1", 1)):
            c[f"tracq_{tag}_eps{e:g}"] = (lambda e=e, pred=pred, lvl=lvl: tracq_enc(wins, e, pred, lvl), tracq_dec,
                                          lambda o: sum(len(b) for b in o))
    return c


def bound_ratio(wins, dec, eps):
    worst = 0.0
    for w, xh in zip(wins, dec):
        err = np.abs(np.asarray(xh) - w).max(axis=1)
        worst = max(worst, float((err / (eps * ranges(w))).max()))
    return worst


def png_timing(wins, mb, shm):
    grids = [lattice.encode(w, eps=1e-3, mode="abs", predictors="p1", zstd_level=1)[1:] for w in wins]
    paths = [os.path.join(shm, "v%05d.png" % k) for k in range(len(wins))]

    def enc():
        for (g, h), p in zip(grids, paths):
            ImageCodec.save_png(p, g, h)
        return paths

    def dec(ps):
        return [ImageCodec.load_png(p)[0] for p in ps]

    r = repeat(enc, dec, mb, lambda ps: sum(os.path.getsize(p) for p in ps))
    back = dec(paths)
    r["grid_roundtrip_identical"] = all(np.array_equal(a, g) for a, (g, _) in zip(back, grids))
    r["n_escapes"] = int(sum(int((g == lattice.ESCAPE).sum()) for g, _ in grids))
    r["grid_cells"] = int(sum(g.size for g, _ in grids))
    r["note"] = "save_png and load_png only; the grid encode is the tracq_p1_z1_eps0.001 row"
    return r


def save(out, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f, indent=1)
    os.replace(tmp, path)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    npy_dir = os.path.join(OUT_DIR, "inputs")
    os.makedirs(npy_dir, exist_ok=True)
    out_path = os.path.join(OUT_DIR, "matched_bench.json")
    import platform
    import zstandard
    out = {"reps": REPS, "tiny": TINY, "started": time.ctime(), "eps": list(EPS_LIST),
           "platform": {"node": platform.node(), "python": platform.python_version(), "numpy": np.__version__,
                        "zstandard": zstandard.__version__, "zfpy": getattr(zfpy, "__version__", "unknown"),
                        "sched_getaffinity": sorted(os.sched_getaffinity(0)),
                        "threads_env": {k: os.environ.get(k) for k in
                                        ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                                         "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS")}},
           "inputs": {}}
    manifest = {}

    # ---- inputs ----
    sets = []
    for name, cfg in RWB.DATASETS.items():
        d = pd.read_csv(os.path.join(RWB.DATA_DIR, cfg["file"]), header=None).values.T.astype(np.float64)
        d = np.where(np.isfinite(d), d, 0.0)
        full = np.ascontiguousarray(d[:, :500] if TINY else d)
        s5 = np.ascontiguousarray(d[:, :(300 if TINY else cfg["max_steps"])])
        sets.append((f"uci5000/{name}", [s5], EPS_LIST))
        sets.append((f"ucifull/{name}", [full], EPS_LIST))
    csv = os.path.join(REPO, "data", "raw", "metropt3", "MetroPT3(AirCompressor).csv")
    df = pd.read_csv(csv)
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
    md = df.select_dtypes(include=[np.number]).values.T.astype(np.float64)
    md = np.ascontiguousarray(np.where(np.isfinite(md), md, 0.0))
    if TINY:
        md = np.ascontiguousarray(md[:, :3 * W_METRO + 1234])
    sets.append(("metropt_w10000", [np.ascontiguousarray(md[:, s:s + W_METRO]) for s in range(0, md.shape[1], W_METRO)],
                 EPS_LIST))
    sets.append(("metropt_full", [md], (1e-3,)))

    for key, wins, _ in sets:
        if key == "metropt_w10000":
            continue
        fn = key.replace("/", "__") + ".npy"
        np.save(os.path.join(npy_dir, fn), wins[0])
        manifest[key] = {"file": fn, "window": None, "eps": [1e-3] if key == "metropt_full" else list(EPS_LIST)}
    manifest["metropt_w10000"] = {"file": "metropt_full.npy", "window": W_METRO, "eps": list(EPS_LIST)}
    with open(os.path.join(npy_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    print("inputs saved:", sorted(manifest), flush=True)

    shm = tempfile.mkdtemp(prefix="v14png_", dir="/dev/shm" if os.path.isdir("/dev/shm") else None)
    try:
        for key, wins, eps_list in sets:
            mb = sum(w.nbytes for w in wins) / 1e6
            rec = {"mb": mb, "n_windows": len(wins), "shape_first": list(wins[0].shape),
                   "n_time_total": int(sum(w.shape[1] for w in wins)), "codecs": {}}
            cs = codecs(wins, eps_list)
            if key == "metropt_full":
                cs = {k: v for k, v in cs.items() if not k.startswith("tracq_p1_z1")}
            for cname, (e, d, s) in cs.items():
                eps = float(cname.split("_eps")[1])
                ratio = bound_ratio(wins, d(e()), eps)
                if ratio > 1 + 1e-6:
                    rec["codecs"][cname] = {"bound_violation": True, "max_err_over_bound": ratio}
                    print(f"{key:<34}{cname:<30} BOUND VIOLATION ratio {ratio:.6f}", flush=True)
                    continue
                r = repeat(e, d, mb, s)
                r["max_err_over_bound"] = ratio
                rec["codecs"][cname] = r
                print(f"{key:<34}{cname:<30} enc {r['enc_mbs']['mean']:8.2f} +-{r['enc_mbs']['ci95_halfwidth_pct']:.1f}% "
                      f"MB/s  dec {r['dec_mbs']['mean']:8.2f}  bytes {r['bytes']}  err/bound {ratio:.4f}", flush=True)
                out["inputs"][key] = rec
                save(out, out_path)
            if key != "metropt_full":
                rec["png_view_eps0.001"] = png_timing(wins, mb, shm)
                p = rec["png_view_eps0.001"]
                print(f"{key:<34}{'png_view_eps0.001':<30} write {p['enc_mbs']['mean']:8.2f} MB/s  read "
                      f"{p['dec_mbs']['mean']:8.2f} MB/s  bytes {p['bytes']}  identical {p['grid_roundtrip_identical']}",
                      flush=True)
            out["inputs"][key] = rec
            save(out, out_path)
    finally:
        shutil.rmtree(shm, ignore_errors=True)
    out["finished"] = time.ctime()
    save(out, out_path)
    print("DONE", out_path, flush=True)


if __name__ == "__main__":
    main()
