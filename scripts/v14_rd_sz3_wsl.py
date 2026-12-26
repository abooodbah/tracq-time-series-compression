#!/usr/bin/env python3
"""SZ3 side of the per-channel rate-distortion runs (runs in WSL with hdf5plugin's SZ3 filter, absolute
mode, as sz3_dense_sweep.py). Reads the .npy files written by
`v14_rd_local.py export`, never reconstructions; writes OUT/sz3_<name>.json.

  pc_range    per-channel 1D SZ3, tol_i = e * bound_i, e in PC_RANGE_E
  pc_uniform  per-channel 1D SZ3, one absolute tol for all channels, PC_UNIFORM_TOL
  matched     at eps in MATCHED_EPS: per-channel tol_i = eps * bound_i, and the
              whole-array 2D SZ3 at tol = min_i(eps * bound_i)
  wa          whole-array 2D SZ3 over WA_TOLS (sz3_dense_sweep.TOLS) where no stored
              curve exists; elsewhere two anchor points against sz3_dense.json and
              sz3_overhead.json

Sizes: "bytes"/"ratio" = SZ3 payload (sum of dset.id.get_storage_size() over the
channel datasets); "file_bytes"/"file_ratio" = one HDF5 file holding every
channel dataset (whole-array: the one 2D dataset). Per-channel datasets are
written as separate 1D datasets, one chunk each.

Usage: ~/sz3env/bin/python -I v14_rd_sz3_wsl.py NPYDIR [--out DIR] [--tiny N] [--only a,b]
"""
import json
import os
import sys
import tempfile

import numpy as np
import h5py
import hdf5plugin

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import v14_rd_common as C  # noqa: E402


def arg(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


NPY = sys.argv[1]
OUT = arg("--out", C.OUTD)
TINY = int(arg("--tiny", "0"))
ONLY = arg("--only")
NAMES = ONLY.split(",") if ONLY else list(C.DATASETS)
ISO_KEY = {"uci5k_air_quality": "air_quality", "uci5k_appliances": "appliances",
           "uci5k_metro_traffic": "metro_traffic", "metropt3": "metropt3"}


def pc_point(x, tols, e_for_bound, b, tmp, keep_channels=False):
    path = os.path.join(tmp, "pc.h5")
    n_vars, n = x.shape
    payload = np.zeros(n_vars, dtype=np.int64)
    with h5py.File(path, "w") as f:
        for i in range(n_vars):
            ds = f.create_dataset(f"c{i}", data=np.ascontiguousarray(x[i]), chunks=(n,),
                                  **hdf5plugin.SZ3(absolute=float(tols[i])))
            f.flush()
            payload[i] = ds.id.get_storage_size()
    fbytes = os.path.getsize(path)
    sse = np.zeros(n_vars)
    mx = np.zeros(n_vars)
    with h5py.File(path, "r") as f:
        for i in range(n_vars):
            d = f[f"c{i}"][...] - x[i]
            sse[i] = float((d * d).sum())
            mx[i] = float(np.abs(d).max())
    os.remove(path)
    tot = int(payload.sum())
    p = {"bytes": tot, "ratio": tot / x.nbytes, "factor": x.nbytes / tot,
         "file_bytes": int(fbytes), "file_ratio": fbytes / x.nbytes,
         "rmse": float(np.sqrt(sse.sum() / x.size)), "max_err": float(mx.max())}
    worst = None
    if e_for_bound is not None:
        worst = mx / (e_for_bound * b)
        p["worst_err_over_bound"] = float(worst.max())
        p["bound_ok"] = bool((worst <= 1 + C.SLACK).all())
    tol_ratio = mx / np.asarray(tols, dtype=float)
    p["worst_err_over_sz3_tol"] = float(tol_ratio.max())
    if keep_channels:
        p["channel_bytes"] = payload.tolist()
        p["channel_max_err"] = mx.tolist()
        p["channel_tol"] = [float(t) for t in tols]
        if worst is not None:
            p["channel_err_over_bound"] = worst.tolist()
    return p


def wa_point(x, tol, tmp, b=None, e=None):
    path = os.path.join(tmp, "wa.h5")
    with h5py.File(path, "w") as f:
        ds = f.create_dataset("d", data=np.ascontiguousarray(x), chunks=x.shape,
                              **hdf5plugin.SZ3(absolute=float(tol)))
        f.flush()
        payload = int(ds.id.get_storage_size())
    fbytes = os.path.getsize(path)
    with h5py.File(path, "r") as f:
        d = f["d"][...] - x
    os.remove(path)
    sse = (d * d).sum(axis=1)
    mx = np.abs(d).max(axis=1)
    del d
    p = {"tol": float(tol), "bytes": payload, "ratio": payload / x.nbytes, "factor": x.nbytes / payload,
         "file_bytes": int(fbytes), "file_ratio": fbytes / x.nbytes,
         "rmse": float(np.sqrt(sse.sum() / x.size)), "max_err": float(mx.max()),
         "worst_err_over_sz3_tol": float(mx.max() / tol)}
    if b is not None:
        worst = mx / (e * b)
        p["worst_err_over_bound"] = float(worst.max())
        p["bound_ok"] = bool((worst <= 1 + C.SLACK).all())
        p["channel_err_over_bound"] = worst.tolist()
    return p


def main():
    dense = json.load(open(os.path.join(C.LAT, "sz3_dense.json")))
    ovh = json.load(open(os.path.join(C.REV, "sz3_overhead.json")))
    with tempfile.TemporaryDirectory() as tmp:
        for name in NAMES:
            x = np.load(os.path.join(NPY, name + ".npy"))
            if TINY:
                x = np.ascontiguousarray(x[:, :TINY])
            b = C.bound_vec(x)
            res = {"dataset": name, "shape": list(x.shape), "tiny": TINY,
                   "versions": {"numpy": np.__version__, "h5py": h5py.__version__,
                                "hdf5plugin": hdf5plugin.version},
                   "sha256": C.sha256_array(x),
                   "pc_range": {"desc": "per-channel 1D SZ3 abs, tol_i = e * bound_i", "e_grid": C.PC_RANGE_E.tolist(), "points": []},
                   "pc_uniform": {"desc": "per-channel 1D SZ3 abs, tol_i = t for all i", "tol_grid": C.PC_UNIFORM_TOL.tolist(), "points": []},
                   "matched": {}}
            for e in C.PC_RANGE_E:
                p = pc_point(x, e * b, e, b, tmp)
                p["eps"] = float(e)
                res["pc_range"]["points"].append(p)
                print(f"{name} sz3 pc_range e={e:.3e} factor={p['factor']:.3f} rmse={p['rmse']:.4g} "
                      f"worst={p['worst_err_over_bound']:.4f}", flush=True)
            for t in C.PC_UNIFORM_TOL:
                p = pc_point(x, np.full(x.shape[0], t), None, b, tmp)
                p["tol"] = float(t)
                res["pc_uniform"]["points"].append(p)
                print(f"{name} sz3 pc_uniform t={t:.3e} factor={p['factor']:.3f} rmse={p['rmse']:.4g}", flush=True)
            for e in C.MATCHED_EPS:
                pc = pc_point(x, e * b, e, b, tmp, keep_channels=True)
                pc["eps"] = e
                tol_wa = float((e * b).min())
                wa = wa_point(x, tol_wa, tmp, b, e)
                res["matched"][f"{e:g}"] = {"pc_sz3": pc, "wa_sz3": wa, "wa_tol": tol_wa}
                print(f"{name} sz3 matched eps={e:g} pc factor={pc['factor']:.3f} worst={pc['worst_err_over_bound']:.4f} "
                      f"ok={pc['bound_ok']} | wa tol={tol_wa:.4g} factor={wa['factor']:.3f} "
                      f"worst={wa['worst_err_over_bound']:.4f} ok={wa['bound_ok']}", flush=True)
            if name in ISO_KEY and not TINY:
                k = ISO_KEY[name]
                anchors = []
                for i in (5, 12):
                    p = wa_point(x, C.WA_TOLS[i], tmp)
                    s, o = dense[k]["sz3"][i], ovh[k][i]
                    anchors.append({"index": i, "tol": p["tol"], "tol_stored": s["tol"],
                                    "file_ratio": p["file_ratio"], "file_ratio_stored_sz3_dense": s["ratio"],
                                    "payload_bytes": p["bytes"], "payload_bytes_stored_sz3_overhead": o["payload_bytes"],
                                    "file_bytes": p["file_bytes"], "file_bytes_stored_sz3_overhead": o["file_bytes"],
                                    "rmse": p["rmse"], "rmse_stored": s["rmse"],
                                    "payload_equal": p["bytes"] == o["payload_bytes"],
                                    "rmse_rel_diff": abs(p["rmse"] - s["rmse"]) / s["rmse"]})
                    print(name, "sz3 wa anchor", anchors[-1], flush=True)
                res["wa"] = {"curve_source": f"paper_results/lattice/sz3_dense.json [{k}] (file) and "
                                             f"revision/sz3_overhead.json [{k}] (payload), stored",
                             "anchors_vs_stored_curve": anchors}
            else:
                pts = []
                for t in C.WA_TOLS:
                    pts.append(wa_point(x, t, tmp))
                    print(f"{name} sz3 wa tol={t:.3e} factor={pts[-1]['factor']:.3f} rmse={pts[-1]['rmse']:.4g}", flush=True)
                res["wa"] = {"curve_source": "this file", "tol_grid": C.WA_TOLS.tolist(), "points": pts}
            os.makedirs(OUT, exist_ok=True)
            p = os.path.join(OUT, f"sz3_{name}.json")
            with open(p, "w") as f:
                json.dump(res, f, indent=1)
            print("saved", p, flush=True)


if __name__ == "__main__":
    main()
