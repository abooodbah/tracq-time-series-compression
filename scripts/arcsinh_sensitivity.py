# -*- coding: utf-8 -*-
"""Sensitivity of relative mode to the arcsinh scale s.

The default is s_i = 0.01 * median|x_i| (std fallback when the median is 0).
This sweeps the factor c in s_i = c * median|x_i| over 0.1%, 0.3%, 1%, 3%, 10%
at eps = 1e-2 and 1e-3 (bank predictors, zstd 19) on the three UCI datasets
(first 5000 steps) and MetroPT-3, and records the compression ratio, RMSE,
range-normalized RMSE, SMAPE, the largest relative error on samples with
|x| >= 10 s, and the largest absolute error divided by s on samples with
|x| < s. The arcsinh-domain bound is checked on every sample.

Output: paper_results/lattice/revision/arcsinh_sensitivity.json
"""

import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))
from tracq import lattice  # noqa: E402
import pandas as pd  # noqa: E402


def load_uci(fname):
    d = pd.read_csv(os.path.join(REPO, "data", "processed", fname), header=None).values.T.astype(np.float64)
    return np.where(np.isfinite(d), d, 0.0)[:, :5000]


def load_metropt():
    df = pd.read_csv(os.path.join(REPO, "data", "raw", "metropt3", "MetroPT3(AirCompressor).csv"))
    num = df.select_dtypes(include=[np.number])
    num = num.drop(columns=[c for c in num.columns if "unnamed" in str(c).lower()], errors="ignore")
    d = num.values.T.astype(np.float64)
    return np.where(np.isfinite(d), d, 0.0)

FACTORS = [0.001, 0.003, 0.01, 0.03, 0.1]
EPSS = [1e-2, 1e-3]
OUT = os.path.join(REPO, "paper_results", "lattice", "revision", "arcsinh_sensitivity.json")


def scale_for(x, c):
    med = np.median(np.abs(x), axis=1)
    s = np.maximum(c * med, 1e-12)
    return np.where(med <= 0, np.maximum(np.std(x, axis=1) * c, 1e-12), s)


def smape(a, b):
    d = (np.abs(a) + np.abs(b)) / 2.0
    m = d > 1e-12
    o = np.zeros_like(a)
    o[m] = np.abs(a - b)[m] / d[m]
    return float(o.mean())


def main():
    data = {"air_quality": load_uci("uci_air_quality.csv"),
            "appliances": load_uci("uci_appliances_energy.csv"),
            "metro_traffic": load_uci("uci_metro_traffic.csv"),
            "metropt3": load_metropt()}
    out = {}
    for name, x in data.items():
        rng = x.max(axis=1) - x.min(axis=1)
        rng = np.where(rng <= 0, 1.0, rng)
        out[name] = []
        for eps in EPSS:
            for c in FACTORS:
                s = scale_for(x, c)
                blob, _, _ = lattice.encode(x.copy(), eps=eps, mode="rel", predictors="bank",
                                            zstd_level=19, rel_scale=s)
                rec, _ = lattice.decode(blob)
                S = s[:, None]
                dt = np.abs(np.arcsinh(rec / S) - np.arcsinh(x / S))
                big = np.abs(x) >= 10 * S
                small = np.abs(x) < S
                err = np.abs(rec - x)
                row = {"eps": eps, "factor": c, "ratio": len(blob) / x.nbytes,
                       "rmse": float(np.sqrt(np.mean(err ** 2))),
                       "nrmse": float(np.mean(np.sqrt(np.mean(err ** 2, axis=1)) / rng)),
                       "smape": smape(x, rec),
                       "bound_ok": bool((dt <= np.log1p(eps) * (1 + 1e-9) + 1e-12).all()),
                       "max_rel_err_large": float((err[big] / np.abs(x[big])).max()) if big.any() else None,
                       "max_abs_err_over_s_small": float((err / S)[small].max()) if small.any() else None,
                       "frac_large": float(big.mean()), "frac_small": float(small.mean())}
                out[name].append(row)
                print(f"{name:13s} eps={eps:g} c={c:g} ratio={row['ratio']:.4f} rmse={row['rmse']:.4g} "
                      f"smape={row['smape']:.2e} ok={row['bound_ok']}", flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, "w"), indent=1)
    print("Saved:", OUT)


if __name__ == "__main__":
    main()
