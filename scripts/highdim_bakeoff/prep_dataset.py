# -*- coding: utf-8 -*-
"""Prepare one 10,000-step window (channels x 10000, float64 .npy) per dataset.

Same idea as electricity_rd.py prep (last 10,000 steps), with the extra rules of the
high-dimensional sets: all-NaN channels in the window are dropped, gaps are forward
filled and only leading gaps (nothing to carry forward) are set to zero, and the
counts of every step are written to a slice JSON.

Usage (run with python -I; raw paths are arguments, never imported):
  python -I prep_dataset.py solar    <solar_AL.txt.gz>   <out.npy> <out_slice.json>
  python -I prep_dataset.py traffic  <traffic.txt.gz>    <out.npy> <out_slice.json>
  python -I prep_dataset.py exathlon <1_0_1000000_14.csv> <out.npy> <out_slice.json>
  python -I prep_dataset.py kelmarsh <dir with Turbine_Data_Kelmarsh_*.csv> <out.npy> <out_slice.json>
Optional: --start S takes the window [S, S+10000) instead of the last 10,000 steps.
"""
import glob
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

T = 10000
KELMARSH_STATS = ("standard deviation", "minimum", "maximum", "max", "min", "stddev", "std")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_txt(path):
    """Lai et al. release: rows = time steps, columns = series, comma separated, no header."""
    x = np.loadtxt(path, delimiter=",").T.astype(np.float64)
    names = [f"col{i}" for i in range(x.shape[0])]
    return x, names, None, {"source_files": {os.path.basename(path): sha256(path)}}


def load_exathlon(path):
    """Exathlon raw trace: column t (unix seconds) + 2,283 metrics. The file writes -1
    where a metric has no value (executors that never ran are -1 throughout; OS
    metrics of a node drop to -1 for single seconds, on the same rows for every
    metric of that node). -1 is treated as missing."""
    df = pd.read_csv(path)
    t = df["t"].values.astype(np.int64)
    cols = [c for c in df.columns if c != "t"]
    x = df[cols].apply(pd.to_numeric, errors="coerce").values.T.astype(np.float64)
    n_minus1 = int((x == -1).sum())
    other_neg_cols = int((((x < 0) & (x != -1)).any(axis=1)).sum())
    x[x == -1] = np.nan
    dt = np.diff(t)
    extra = {"source_files": {os.path.basename(path): sha256(path)},
             "minus1_entries_full_trace": n_minus1,
             "columns_with_other_negative_values": other_neg_cols,
             "rows_full_trace": int(len(t)),
             "dt_counts_full_trace": {str(k): int(v) for k, v in zip(*np.unique(dt, return_counts=True))}}
    return x, cols, t, extra


def _base(c):
    return c[:c.rfind(" (")] if c.endswith(")") and " (" in c else c


def kelmarsh_is_stat(c):
    b = _base(c).lower()
    return ", " in b and b.rsplit(", ", 1)[1] in KELMARSH_STATS


def load_kelmarsh(d):
    """Six per-turbine Greenbyte exports (9 comment lines, then a header that starts
    with '# Date and time'). Keeps the 10-minute mean-value columns; the standard
    deviation / minimum / maximum columns are dropped (they are statistics of the
    same signals, and in the 2016 files every one of them is empty)."""
    files = sorted(glob.glob(os.path.join(d, "Turbine_Data_Kelmarsh_*.csv")))
    assert len(files) == 6, files
    xs, names, times, extra = [], [], None, {"source_files": {}, "per_turbine": []}
    for f in files:
        turb = os.path.basename(f).split("_")[3]
        df = pd.read_csv(f, skiprows=9)
        df = df.rename(columns={df.columns[0]: "time"})
        tt = pd.to_datetime(df["time"]).values
        if times is None:
            times = tt
        else:
            assert len(tt) == len(times) and (tt == times).all(), f"time axis differs in {f}"
        cols = list(df.columns[1:])
        stat = [c for c in cols if kelmarsh_is_stat(c)]
        mean = [c for c in cols if not kelmarsh_is_stat(c)]
        num = df[mean].apply(pd.to_numeric, errors="coerce")
        stat_nonempty = int(df[stat].apply(pd.to_numeric, errors="coerce").notna().any().sum())
        extra["per_turbine"].append({"turbine": turb, "columns": len(cols), "statistic_columns": len(stat),
                                     "statistic_columns_nonempty": stat_nonempty,
                                     "mean_columns": len(mean),
                                     "mean_columns_nonempty_full_year": int(num.notna().any().sum())})
        xs.append(num.values.T.astype(np.float64))
        names += [f"T{turb}|{c}" for c in mean]
        extra["source_files"][os.path.basename(f)] = sha256(f)
    zipf = glob.glob(os.path.join(d, "Kelmarsh_SCADA_2016_3082.zip"))
    if zipf:
        extra["source_files"][os.path.basename(zipf[0])] = sha256(zipf[0])
    tsec = (times.astype("datetime64[s]").astype(np.int64))
    return np.vstack(xs), names, tsec, extra


def window_nan_profile(x, step=1000):
    """NaN fraction of each 10,000-step window (stride `step`), over channels that are
    not all-NaN in the full series; used to check whether gaps force another window."""
    keep = ~np.isnan(x).all(axis=1)
    m = np.isnan(x[keep])
    out = []
    for s in list(range(0, x.shape[1] - T + 1, step)) + [x.shape[1] - T]:
        out.append((s, float(m[:, s:s + T].mean())))
    return out


def fill(w):
    """Forward fill along time; leading gaps (no earlier value) become 0."""
    nan = np.isnan(w)
    n_nan = int(nan.sum())
    idx = np.where(~nan, np.arange(w.shape[1])[None, :], 0)
    np.maximum.accumulate(idx, axis=1, out=idx)
    out = w[np.arange(w.shape[0])[:, None], idx]
    lead = np.isnan(out)
    n_zero = int(lead.sum())
    out[lead] = 0.0
    return out, n_nan, n_zero, int(lead.any(axis=1).sum())


def main():
    name, src, out_npy, out_json = sys.argv[1:5]
    start = None
    if "--start" in sys.argv:
        start = int(sys.argv[sys.argv.index("--start") + 1])
    loader = {"solar": load_txt, "traffic": load_txt, "exathlon": load_exathlon, "kelmarsh": load_kelmarsh}[name]
    x, names, tsec, extra = loader(src)
    n_raw, L = x.shape
    info = {"dataset": name, "raw_channels": int(n_raw), "trace_length": int(L)}
    info.update(extra)
    allnan_full = np.isnan(x).all(axis=1)
    info["all_nan_channels_full_trace"] = int(allnan_full.sum())
    info["window_nan_profile"] = window_nan_profile(x)
    if L < T:
        raise SystemExit(f"{name}: trace has {L} steps, fewer than {T}")
    s = L - T if start is None else start
    info["window"] = {"start_index": int(s), "end_index_exclusive": int(s + T),
                      "rule": "last 10,000 steps" if start is None else f"--start {s}"}
    if tsec is not None:
        info["window"]["first_time"] = str(np.datetime64(int(tsec[s]), "s"))
        info["window"]["last_time"] = str(np.datetime64(int(tsec[s + T - 1]), "s"))
        dt = np.diff(tsec[s:s + T])
        info["window"]["dt_seconds_counts"] = {str(k): int(v) for k, v in zip(*np.unique(dt, return_counts=True))}
    w = x[:, s:s + T]
    allnan = np.isnan(w).all(axis=1)
    info["all_nan_channels_in_window_dropped"] = int(allnan.sum())
    w = w[~allnan]
    kept = [n for n, a in zip(names, allnan) if not a]
    dropped = [n for n, a in zip(names, allnan) if a]
    info["nan_fraction_before_fill"] = float(np.isnan(w).mean())
    w, n_nan, n_zero, n_zero_ch = fill(w)
    info["filled_entries_total"] = n_nan
    info["filled_forward"] = n_nan - n_zero
    info["filled_zero_leading"] = n_zero
    info["channels_with_zero_fill"] = n_zero_ch
    rng = w.max(axis=1) - w.min(axis=1)
    info["shape"] = list(w.shape)
    info["constant_channels"] = int((rng == 0).sum())
    info["constant_channel_names"] = [n for n, r in zip(kept, rng) if r == 0]
    info["all_zero_channels"] = int((np.abs(w).max(axis=1) == 0).sum())
    info["zero_fraction"] = float((w == 0).mean())
    info["value_min"] = float(w.min())
    info["value_max"] = float(w.max())
    info["median_channel_range"] = float(np.median(rng))
    info["global_range"] = float(w.max() - w.min())
    info["kept_channel_names"] = kept
    info["dropped_all_nan_channel_names"] = dropped
    os.makedirs(os.path.dirname(out_npy), exist_ok=True)
    np.save(out_npy, np.ascontiguousarray(w, dtype=np.float64))
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    json.dump(info, open(out_json, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    short = {k: v for k, v in info.items() if k not in ("kept_channel_names", "dropped_all_nan_channel_names",
                                                        "constant_channel_names", "window_nan_profile",
                                                        "source_files", "per_turbine")}
    print(json.dumps(short, indent=1, ensure_ascii=False))
    prof = info["window_nan_profile"]
    print("window NaN profile (start, frac): best", min(prof, key=lambda p: p[1]), "last", prof[-1])


if __name__ == "__main__":
    main()
