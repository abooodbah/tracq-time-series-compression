# -*- coding: utf-8 -*-
"""Per-channel fidelity for the revision.

For each dataset and each Table IV TRACQ configuration, reports per channel:
Pearson r between original and reconstruction (and 1 - r, so values that
print as 1.000 are distinguishable), RMSE, range-normalized RMSE, max
absolute error, the guaranteed bound for that channel, max error / bound,
and SMAPE. Also how the global figures in Table IV relate to the channels.

Output: paper_results/lattice/revision/per_channel.json
"""

import json
import os
import sys

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from tracq import lattice  # noqa: E402

OUT = os.path.join(REPO, "paper_results", "lattice", "revision", "per_channel.json")
UCI = ["uci_air_quality", "uci_appliances_energy", "uci_metro_traffic"]
CONFIGS = [("abs", 1e-2), ("abs", 1e-3), ("abs", 1e-4), ("rel", 1e-2), ("rel", 1e-3)]


def smape_row(a, b):
    d = np.abs(a) + np.abs(b)
    m = d > 1e-12
    out = np.zeros_like(a)
    out[m] = 2 * np.abs(a - b)[m] / d[m]
    return float(out.mean())


def channel_stats(x, xh, mode, eps):
    rows = []
    for i in range(x.shape[0]):
        a, b = x[i], xh[i]
        rng = float(a.max() - a.min())
        err = np.abs(a - b)
        if np.std(a) == 0 or np.std(b) == 0:
            r = float("nan")
        else:
            r = float(np.corrcoef(a, b)[0, 1])
        if mode == "abs":
            bound = eps * (rng if rng > 0 else max(abs(a[0]), 1.0))
            bound_ratio = float(err.max() / bound) if bound > 0 else float("nan")
        else:
            bound_ratio = None   # mixed bound; checked pointwise below
        rows.append({"channel": i, "range": rng, "pearson_r": r,
                     "one_minus_r": (1 - r) if r == r else None,
                     "rmse": float(np.sqrt(np.mean((a - b) ** 2))),
                     "nrmse": float(np.sqrt(np.mean((a - b) ** 2)) / rng) if rng > 0 else None,
                     "max_abs_err": float(err.max()), "max_err_over_bound": bound_ratio,
                     "smape": smape_row(a, b), "constant_channel": rng == 0})
    return rows


def rel_bound_ok(x, xh, hdr):
    """Rel mode guarantee, checked where it is stated: in the transform domain,
    |asinh(x_hat/s) - asinh(x/s)| <= q/2 = ln(1+eps) for every sample."""
    eps = hdr["eps"]
    order = np.asarray(hdr["order"])
    s = np.empty(x.shape[0]); s[order] = np.asarray(hdr["s"])
    d = np.abs(np.arcsinh(xh / s[:, None]) - np.arcsinh(x / s[:, None]))
    return bool((d <= np.log1p(eps) * (1 + 1e-9) + 1e-12).all())


def run(name, x):
    res = {"shape": list(x.shape), "configs": {}}
    for mode, eps in CONFIGS:
        blob, _, hdr = lattice.encode(x, eps=eps, mode=mode, predictors="bank")
        xh, _ = lattice.decode(blob)
        ch = channel_stats(x, xh, mode, eps)
        r = np.array([c["pearson_r"] for c in ch if c["pearson_r"] == c["pearson_r"]])
        entry = {"factor": x.nbytes / len(blob),
                 "global_rmse": float(np.sqrt(np.mean((x - xh) ** 2))),
                 "global_pearson_flat": float(np.corrcoef(x.ravel(), xh.ravel())[0, 1]),
                 "min_channel_r": float(r.min()), "median_channel_r": float(np.median(r)),
                 "max_one_minus_r": float((1 - r).max()),
                 "worst_channel": int(np.argmin([c["pearson_r"] if c["pearson_r"] == c["pearson_r"] else 9 for c in ch])),
                 "channels": ch}
        if mode == "abs":
            entry["all_within_bound"] = all(c["max_err_over_bound"] <= 1 + 1e-9 for c in ch)
        else:
            entry["all_within_bound"] = rel_bound_ok(x, xh, hdr)
        res["configs"][f"{mode}_eps{eps:g}"] = entry
        print(f"{name:<24}{mode} {eps:<7g} factor {entry['factor']:6.1f}  "
              f"min r {entry['min_channel_r']:.6f}  max(1-r) {entry['max_one_minus_r']:.2e}  "
              f"bound ok {entry['all_within_bound']}", flush=True)
    return res


def main():
    out = {}
    for ds in UCI:
        x = pd.read_csv(os.path.join(REPO, "data", "processed", ds + ".csv"), header=None).values.T.astype(np.float64)
        x = np.where(np.isfinite(x), x, 0.0)
        out[ds] = run(ds, np.ascontiguousarray(x))
    df = pd.read_csv(os.path.join(REPO, "data", "raw", "metropt3", "MetroPT3(AirCompressor).csv"))
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
    x = df.select_dtypes(include=[np.number]).values.T.astype(np.float64)
    out["metropt3"] = run("metropt3", np.ascontiguousarray(np.where(np.isfinite(x), x, 0.0)))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
