# -*- coding: utf-8 -*-
"""SZ3 single-core timing on the arrays saved by v14c_matched_bench.py.

Runs in its own venv (numpy, h5py, hdf5plugin 7.0.0); no tracq import. SZ3 runs through the hdf5plugin
filter on an in-memory HDF5 file, absolute-error mode:
  sz3_array_eps{e}       the (vars, time) array as one 2D dataset, tolerance = eps * min_i range_i
  sz3_perchannel_eps{e}  each variable as its own 1D dataset, tolerance_i = eps * range_i
range_i follows TRACQ's rule (a zero range becomes max(|x_i0|, 1)), per window for the windowed MetroPT-3
input. "bytes" is the compressed chunk payload (h5py get_storage_size); "file_bytes" adds the HDF5
container. The timings include the HDF5 layer; the hdf5_nofilter_array / _perchannel rows write and read
the same layout with no filter, so they time the container alone. Protocol as repeat_bench.py: one untimed warm-up, then REPS
timed encode and decode repetitions; the 95% interval uses Student's t (table below, no scipy here).
Each codec's decode is checked against eps * range_i on every variable before timing.

Usage: python scripts/v14c_sz3_bench.py <inputs_dir> <out_json> [reps]
"""

import io
import json
import os
import sys
import time

import h5py
import hdf5plugin
import numpy as np

IN_DIR, OUT = sys.argv[1], sys.argv[2]
REPS = int(sys.argv[3]) if len(sys.argv) > 3 else 30
T975 = {1: 12.7062, 2: 4.3027, 3: 3.1824, 4: 2.7764, 5: 2.5706, 9: 2.2622, 19: 2.0930, 29: 2.0452}


def summary(x):
    x = np.asarray(x, dtype=float)
    m, sd = float(x.mean()), float(x.std(ddof=1))
    t = T975.get(len(x) - 1, 1.96)
    h = t * sd / np.sqrt(len(x))
    return {"mean": m, "sd": sd, "min": float(x.min()), "max": float(x.max()),
            "ci95_lo": m - h, "ci95_hi": m + h, "ci95_halfwidth_pct": 100 * h / m, "n": len(x)}


def repeat(enc_fn, dec_fn, mb, size_fn):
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


def pack(arrays, tols):
    """tols None: the same HDF5 layout with no filter (container-overhead control)."""
    bio = io.BytesIO()
    payload = 0
    with h5py.File(bio, "w") as f:
        for k, a in enumerate(arrays):
            filt = {} if tols is None else hdf5plugin.SZ3(absolute=float(tols[k]))
            ds = f.create_dataset("d%d" % k, data=a, chunks=a.shape, **filt)
            payload += ds.id.get_storage_size()
    return bio.getvalue(), payload


def enc_nofilter_array(wins, eps):
    return [pack([w], None) for w in wins]


def enc_nofilter_perch(wins, eps):
    return [pack([np.ascontiguousarray(w[i]) for i in range(w.shape[0])], None) for w in wins]


def unpack(raw):
    with h5py.File(io.BytesIO(raw), "r") as f:
        return [f["d%d" % k][()] for k in range(len(f.keys()))]


def enc_array(wins, eps):
    return [pack([w], [eps * float(ranges(w).min())]) for w in wins]


def dec_array(objs):
    return [unpack(raw)[0] for raw, _ in objs]


def enc_perch(wins, eps):
    return [pack([np.ascontiguousarray(w[i]) for i in range(w.shape[0])], eps * ranges(w)) for w in wins]


def dec_perch(objs):
    return [np.stack(unpack(raw)) for raw, _ in objs]


def bound_ratio(wins, dec, eps):
    worst = 0.0
    for w, xh in zip(wins, dec):
        err = np.abs(np.asarray(xh) - w).max(axis=1)
        worst = max(worst, float((err / (eps * ranges(w))).max()))
    return worst


def save(out):
    tmp = OUT + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f, indent=1)
    os.replace(tmp, OUT)


def main():
    with open(os.path.join(IN_DIR, "manifest.json")) as f:
        manifest = json.load(f)
    import platform
    out = {"reps": REPS, "started": time.ctime(),
           "platform": {"node": platform.node(), "python": platform.python_version(), "numpy": np.__version__,
                        "h5py": h5py.__version__, "hdf5plugin": hdf5plugin.version,
                        "sched_getaffinity": sorted(os.sched_getaffinity(0)),
                        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS")},
           "inputs": {}}
    for key, m in manifest.items():
        x = np.load(os.path.join(IN_DIR, m["file"]))
        W = m["window"]
        wins = [np.ascontiguousarray(x[:, s:s + W]) for s in range(0, x.shape[1], W)] if W else [x]
        mb = sum(w.nbytes for w in wins) / 1e6
        rec = {"mb": mb, "n_windows": len(wins), "shape_first": list(wins[0].shape), "codecs": {}}
        runs = [(f"sz3_{lay}_eps{e:g}", e, ef, df) for e in m["eps"]
                for lay, ef, df in (("array", enc_array, dec_array), ("perchannel", enc_perch, dec_perch))]
        runs += [("hdf5_nofilter_array", 1.0, enc_nofilter_array, dec_array),
                 ("hdf5_nofilter_perchannel", 1.0, enc_nofilter_perch, dec_perch)]
        for name, e, ef, df in runs:
            enc = (lambda ef=ef, e=e: ef(wins, e))
            ratio = bound_ratio(wins, df(enc()), e)
            if ratio > 1 + 1e-6:
                rec["codecs"][name] = {"bound_violation": True, "max_err_over_bound": ratio}
                print(f"{key:<34}{name:<28} BOUND VIOLATION ratio {ratio:.6f}", flush=True)
                continue
            r = repeat(enc, df, mb, lambda o: sum(p for _, p in o))
            r["file_bytes"] = sum(len(raw) for raw, _ in enc())
            r["max_err_over_bound"] = ratio
            rec["codecs"][name] = r
            print(f"{key:<34}{name:<28} enc {r['enc_mbs']['mean']:8.2f} +-{r['enc_mbs']['ci95_halfwidth_pct']:.1f}% "
                  f"MB/s  dec {r['dec_mbs']['mean']:8.2f}  bytes {r['bytes']}  err/bound {ratio:.4f}", flush=True)
            out["inputs"][key] = rec
            save(out)
        out["inputs"][key] = rec
        save(out)
    out["finished"] = time.ctime()
    save(out)
    print("DONE", OUT, flush=True)


if __name__ == "__main__":
    main()
