# -*- coding: utf-8 -*-
"""Arcsinh-mode bound in the original units, per channel.

per_channel.json checks the arcsinh-mode guarantee in the transform domain.
This adds the same check in data units: for every channel, the largest
|x_hat - x| / (eps (|x| + s)) over its samples. The bound holds when the
value is at most 1. Same data, settings and encoder call as
per_channel_stats.py.

Output: paper_results/lattice/revision/per_channel_relbound.json
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import per_channel_stats as P  # noqa: E402
from tracq import lattice  # noqa: E402
import pandas as pd  # noqa: E402

OUT = os.path.join(P.REPO, "paper_results", "lattice", "revision", "per_channel_relbound.json")


def ratios(x, eps):
    blob, _, hdr = lattice.encode(x, eps=eps, mode="rel", predictors="bank")
    xh, _ = lattice.decode(blob)
    s = np.empty(x.shape[0])
    s[np.asarray(hdr["order"])] = np.asarray(hdr["s"])
    r = np.abs(xh - x) / (eps * (np.abs(x) + s[:, None]))
    return [float(v) for v in r.max(axis=1)]


def main():
    data = {}
    for ds in P.UCI:
        x = pd.read_csv(os.path.join(P.REPO, "data", "processed", ds + ".csv"), header=None).values.T
        data[ds] = np.ascontiguousarray(np.where(np.isfinite(x), x, 0.0).astype(np.float64))
    df = pd.read_csv(os.path.join(P.REPO, "data", "raw", "metropt3", "MetroPT3(AirCompressor).csv"))
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
    x = df.select_dtypes(include=[np.number]).values.T.astype(np.float64)
    data["metropt3"] = np.ascontiguousarray(np.where(np.isfinite(x), x, 0.0))
    out = {}
    for ds, x in data.items():
        out[ds] = {}
        for eps in (1e-2, 1e-3):
            out[ds][f"rel_eps{eps:g}"] = r = ratios(x, eps)
            print(ds, eps, "max ratio %.4f" % max(r), flush=True)
    json.dump(out, open(OUT, "w"), indent=1)
    print("saved", OUT)


if __name__ == "__main__":
    main()
