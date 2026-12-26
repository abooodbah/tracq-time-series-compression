#!/usr/bin/env python3
"""SZ3 dense sweep on one dataset window, same protocol as electricity_sz3_wsl.py:
sz3_dense_sweep.sz3_point (hdf5plugin SZ3 filter, absolute mode, one chunk) over
sz3_dense_sweep.TOLS = logspace(-5, 3, 20), times an optional scale factor (the
same factor run_dataset.py uses for ZFP; 1 = the Electricity grid).
Also records the scale-mix fields of run_dataset.py for every point.

Runs in WSL:  /root/sz3env/bin/python -I sz3_wsl.py NAME NPY OUT.json [--scale K]
"""
import json
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))          # scripts/ (for sz3_dense_sweep)
from sz3_dense_sweep import TOLS, sz3_point  # noqa: E402
import h5py  # noqa: E402


def mix_fields(d, rec, rng0):
    varying = rng0 > 0
    rr = rec.max(axis=1) - rec.min(axis=1)
    sse = ((rec - d) ** 2).sum(axis=1)
    tot = float(sse.sum())
    srt = np.sort(sse)[::-1]
    return {"varying_channels_reconstructed_flat": int((varying & (rr == 0)).sum()),
            "sse_share_top1": float(srt[0] / tot) if tot > 0 else 0.0,
            "sse_share_top10": float(srt[:10].sum() / tot) if tot > 0 else 0.0,
            "top1_channel": int(np.argmax(sse))}


def main():
    name, npy, out = sys.argv[1:4]
    scale = float(sys.argv[sys.argv.index("--scale") + 1]) if "--scale" in sys.argv else 1.0
    d = np.ascontiguousarray(np.load(npy).astype(np.float64))
    rng0 = d.max(axis=1) - d.min(axis=1)
    pts = []
    with tempfile.TemporaryDirectory() as tmp:
        for tol in TOLS * scale:
            r = sz3_point(d, float(tol), tmp)
            with h5py.File(os.path.join(tmp, "sz3.h5"), "r") as f:
                rec = f["d"][...]
            r.update(mix_fields(d, rec, rng0))
            del rec
            pts.append(r)
            print(f"{name} sz3 tol {tol:9.3e} ratio {r['ratio']:.5f} rmse {r['rmse']:.4g} "
                  f"maxerr {r['max_err']:.4g} flat {r['varying_channels_reconstructed_flat']} "
                  f"top1 {r['sse_share_top1']:.3f}", flush=True)
    json.dump({"shape": list(d.shape), "tol_scale": scale, "tol_grid": (TOLS * scale).tolist(), "sz3": pts},
              open(out, "w"), indent=1)
    print("Saved:", out)


if __name__ == "__main__":
    main()
