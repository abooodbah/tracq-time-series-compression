# -*- coding: utf-8 -*-
"""ZFP SMAPE sweep for Fig. 12(b) on the unmodified UCI data (revision).

The earlier sweep (paper_results/lattice/zfp_smape_dense.json) was run on the
data prepared by realworld_benchmark.load_dataset, which offset the two Metro
Traffic variables whose first value is zero. This reruns the same tolerance
grid on the processed CSVs as they are (first 5,000 steps), with the same
SMAPE function (tracq.metrics.smape).

Output: paper_results/lattice/revision/zfp_smape_dense_unmodified.json
"""

import json
import os
import sys

import numpy as np
import pandas as pd
import zfpy

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from tracq.metrics import smape  # noqa: E402

OLD = json.load(open(os.path.join(REPO, "paper_results", "lattice", "zfp_smape_dense.json")))
OUT = os.path.join(REPO, "paper_results", "lattice", "revision", "zfp_smape_dense_unmodified.json")

out = {}
for ds in ("uci_air_quality", "uci_appliances_energy", "uci_metro_traffic"):
    d = pd.read_csv(os.path.join(REPO, "data", "processed", ds + ".csv"), header=None).values.T.astype(np.float64)
    d = np.ascontiguousarray(np.where(np.isfinite(d), d, 0.0)[:, :5000])
    pts = []
    for p in OLD[ds]:
        zb = zfpy.compress_numpy(d, tolerance=float(p["tol"]))
        rec = zfpy.decompress_numpy(zb)
        pts.append({"tol": p["tol"], "ratio": len(zb) / d.nbytes, "smape": float(smape(d, rec))})
    out[ds] = pts
    print(ds, [(round(p["tol"], 4), round(p["smape"], 4)) for p in pts[::4]])
json.dump(out, open(OUT, "w"), indent=1)
print("Saved:", OUT)
