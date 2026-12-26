"""Shared helpers for the Parquet rows (Table V candidate rows).

Table V protocol:
  * inputs: data/processed/uci_{air_quality,appliances_energy,metro_traffic}.csv,
    read with pandas header=None, transposed to (n_vars, n_time), float64,
    non-finite values set to 0, first 5,000 steps (each CSV has exactly 5,000 rows).
    This is the array scripts/lattice_benchmark.py gives TRACQ (no zero offset).
  * factor = data.nbytes (float64) / bytes counted.
  * RMSE = tracq.metrics.rmse over all values; correlation = tracq.metrics.corr,
    the pooled Pearson correlation of the flattened arrays.
  * printed factor: one decimal below 100, whole number at or above 100
    .
"""

import json
import os
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from tracq.metrics import rmse as calc_rmse, corr as calc_corr  # noqa: E402

DATA_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
RES = os.path.join(PROJECT_ROOT, "paper_results")
OUT_DIR = os.path.join(RES, "lattice", "revision", "v14", "D_PARQUET_PLA")

DATASETS = ["uci_air_quality", "uci_appliances_energy", "uci_metro_traffic"]
SHORT = dict(zip(DATASETS, ["air_quality", "appliances", "metro_traffic"]))
EXPECTED_NBYTES = {"uci_air_quality": 520000, "uci_appliances_energy": 1120000,
                   "uci_metro_traffic": 200000}
MAX_STEPS = 5000
SZ3_HDF5_WRAPPER = 4024  # bytes, paper Table IV


def load_raw(ds):
    """The Table V / TRACQ input array (no zero offset)."""
    path = os.path.join(DATA_DIR, ds + ".csv")
    data = pd.read_csv(path, header=None).values.T.astype(np.float64)
    data = data[:, :MAX_STEPS]
    data = np.where(np.isfinite(data), data, 0.0)
    data = np.ascontiguousarray(data)
    assert data.nbytes == EXPECTED_NBYTES[ds], (ds, data.shape, data.nbytes)
    return data


def load_offset(ds):
    """The realworld_benchmark.py input: zero-baseline variables shifted by mean |x|
    (or 1.0 if all zero). Used there for the stored Gzip, Delta+Zstd and ZFP rows."""
    data = load_raw(ds).copy()
    offsets = np.zeros(data.shape[0])
    for i in range(data.shape[0]):
        if data[i, 0] == 0.0:
            mean_abs = np.mean(np.abs(data[i]))
            offsets[i] = mean_abs if mean_abs > 0 else 1.0
            data[i] += offsets[i]
    return data, offsets


def metrics(orig, recon):
    return {
        "rmse": float(calc_rmse(orig, recon)),
        "corr": float(calc_corr(orig, recon)),
        "max_abs_err": float(np.max(np.abs(orig - recon))),
    }


def factor_str(f):
    return "%.0f" % f if f >= 100 else "%.1f" % f


def save_json(name, obj):
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, name)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1)
    return path


def load_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)
