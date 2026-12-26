# -*- coding: utf-8 -*-
"""Shared pieces of (per-channel 1D ZFP / SZ3 and TRACQ-Fast
rate-distortion curves). Imported by v14_rd_local.py (Windows) and
v14_rd_sz3_wsl.py (WSL), so the top level needs numpy only.

Datasets (channels x time, float64, NaN/inf -> 0 as per_channel_stats.py and
repeat_bench.py do):
  uci5k_*    data/processed/uci_*.csv as stored (5,000 rows each; the paper's
             Table IV / Fig. 15 protocol).
  ucifull_*  the same three UCI sets at their full raw length, rebuilt from
             data/raw with prepare_uci_processed.py's pipeline minus the
             5,000-row cap (Air Quality: the trailing all-empty rows of the raw
             file are dropped first). The first 5,000 steps must equal the
             processed CSV exactly (checked in v14_rd_local.py export).
  metropt3   MetroPT-3 full length, 15 numeric channels (as repeat_bench.py).

Per-channel bound (TRACQ abs mode, tracq/lattice.py _derive_steps):
  bound_i = range_i = max - min, or max(|x_i[0]|, 1) for a constant channel;
  the guarantee is |x_hat - x| <= eps * bound_i.
"""
import hashlib
import os

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTD = os.path.join(REPO, "paper_results", "lattice", "revision", "v14", "A_RD")
REV = os.path.join(REPO, "paper_results", "lattice", "revision")
LAT = os.path.join(REPO, "paper_results", "lattice")

UCI = {  # short name -> processed CSV
    "air_quality": "uci_air_quality.csv",
    "appliances": "uci_appliances_energy.csv",
    "metro_traffic": "uci_metro_traffic.csv",
}
DATASETS = (["uci5k_" + k for k in UCI] + ["ucifull_" + k for k in UCI] + ["metropt3"])

MATCHED_EPS = (1e-2, 1e-3, 1e-4)
# TRACQ-Fast sweep: 0.25-decade steps from 1e-6 to 10^-0.5 (contains 1e-4, 1e-3, 1e-2).
FAST_EPS = 10.0 ** (-6.0 + 0.25 * np.arange(23))
# TRACQ archival sweep, iso_rmse_experiment.TRACQ_EPS (the stored curves use it).
ARCH_EPS = np.logspace(-6, -0.5, 14)
# Per-channel codecs, "range" family: tol_i = e * bound_i, e on 0.25-decade steps
# from 1e-7 to 10^0.5 (contains 1e-4, 1e-3, 1e-2).
PC_RANGE_E = 10.0 ** (-7.0 + 0.25 * np.arange(31))
# Per-channel codecs, "uniform" family: one absolute tol for every channel,
# powers of two (ZFP fixed accuracy only changes at powers of two).
PC_UNIFORM_TOL = 2.0 ** np.arange(-17, 14)
# Whole-array grid of iso_rmse_experiment.ZFP_TOLS and sz3_dense_sweep.TOLS.
WA_TOLS = np.logspace(-5, 3, 20)
SLACK = 1e-9   # relative slack of the repo's bound checks (per_channel_stats.py)


def bound_vec(x):
    rng = x.max(axis=1) - x.min(axis=1)
    return np.where(rng <= 0, np.maximum(np.abs(x[:, 0]), 1.0), rng)


def sha256_array(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def on_grid(grid, v):
    return int(np.argmin(np.abs(np.log10(grid) - np.log10(v))))


# ----------------------------------------------------------------------------
# Loaders (Windows side; pandas imported lazily)
# ----------------------------------------------------------------------------

def _clean(x):
    x = np.asarray(x, dtype=np.float64)
    return np.ascontiguousarray(np.where(np.isfinite(x), x, 0.0))


def load_uci5k(short):
    import pandas as pd
    p = os.path.join(REPO, "data", "processed", UCI[short])
    return _clean(pd.read_csv(p, header=None).values.T)


def load_ucifull(short):
    """Full raw length of a UCI set, built so that its first 5,000 steps equal
    load_uci5k exactly. Measured on 2026-12-06 (see datasets.json): the stored
    data/processed CSVs are the raw numeric columns in raw column order, first
    5,000 rows, values unmodified (Air Quality keeps its -200 missing-value
    sentinel; Metro Traffic is temp, rain_1h, snow_1h, clouds_all,
    traffic_volume), written with pandas to_csv. prepare_uci_processed.py's
    docstring describes a different pipeline (-200 -> NaN, ffill, reordered
    Metro columns) that does NOT reproduce the stored files. Here: raw numeric
    columns, all rows, then the same to_csv / read_csv round trip the stored
    files went through (it changes some Appliances values by one ulp)."""
    import io
    import pandas as pd
    raw = os.path.join(REPO, "data", "raw")
    notes = {}
    if short == "air_quality":
        df = pd.read_csv(os.path.join(raw, "AirQualityUCI.csv"), sep=";", decimal=",")
        df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")], errors="ignore")
        n0 = len(df)
        df = df[df["Date"].notna()]
        notes["raw_rows_incl_empty"] = int(n0)
        notes["dropped_all_empty_rows"] = int(n0 - len(df))
        df = df.drop(columns=["Date", "Time"]).apply(pd.to_numeric, errors="coerce")
        notes["minus200_sentinel_values_kept"] = int((df == -200).sum().sum())
    elif short == "appliances":
        df = pd.read_csv(os.path.join(raw, "energydata_complete.csv"))
        df = df.drop(columns=["date"])
    elif short == "metro_traffic":
        df = pd.read_csv(os.path.join(raw, "Metro_Interstate_Traffic_Volume.csv"))
        df = df.select_dtypes(include=[np.number])
    else:
        raise KeyError(short)
    notes["columns"] = [str(c) for c in df.columns]
    buf = io.StringIO()
    df.to_csv(buf, index=False, header=False)
    buf.seek(0)
    return _clean(pd.read_csv(buf, header=None).values.T), notes


def load_metropt():
    import pandas as pd
    csv = os.path.join(REPO, "data", "raw", "metropt3", "MetroPT3(AirCompressor).csv")
    df = pd.read_csv(csv)
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
    num = df.select_dtypes(include=[np.number])
    return _clean(num.values.T), {"columns": [str(c) for c in num.columns]}


def load(name):
    """Returns (x, notes)."""
    if name.startswith("uci5k_"):
        return load_uci5k(name[len("uci5k_"):]), {"source": "data/processed/" + UCI[name[6:]]}
    if name.startswith("ucifull_"):
        return load_ucifull(name[len("ucifull_"):])
    if name == "metropt3":
        return load_metropt()
    raise KeyError(name)
