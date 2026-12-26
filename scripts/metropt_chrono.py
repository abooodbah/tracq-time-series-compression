# -*- coding: utf-8 -*-
"""MetroPT-3 real-fault screening with a chronological protocol (revision).

Protocol (replaces metropt_real_faults.py):
  * train / validation / test are consecutive time periods;
  * Isolation Forest is fit on the training period only, with
    contamination="auto" (no label information enters the detector);
  * the F1 threshold is chosen on the validation period only and applied
    unchanged to the test period; ROC-AUC and PR-AUC are threshold-free;
  * 10 detector seeds, mean and 95% t-interval; plus a moving-block
    bootstrap interval over test windows for the seed-0 run;
  * both pipelines are timed from the SAME stored Zstandard blob, stage by
    stage (container decode, integer accumulation + inverse transform,
    feature extraction, detector scoring).

Feature sets:
  numerical/float   paper's Pipeline-A features on fully decoded floats
  numerical/index   the SAME features on accumulated lattice indices m
                    (container decode + cumulative sum, no inverse transform)
  grid              paper's grid-native + trajectory features (container
                    decode only)

Output: paper_results/lattice/revision/metropt_chrono.json (new file; the
files behind the submitted numbers are not touched).
"""

import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))
from tracq import lattice  # noqa: E402
from metropt_grid import (numerical_features, native_features,  # noqa: E402
                          trajectory_features, FAILURES)

CSV = os.path.join(REPO, "data", "raw", "metropt3", "MetroPT3(AirCompressor).csv")
OUT = os.path.join(REPO, "paper_results", "lattice", "revision", "metropt_chrono.json")
EPS, MODE = 1e-2, "rel"
SEEDS = list(range(10))
TRAIN_END = pd.Timestamp("2020-04-01")
VAL_END = pd.Timestamp("2020-06-01")
WINDOWS = (100, 500, 2000)


def t_interval(x, conf=0.95):
    x = np.asarray(x, dtype=float)
    m = x.mean()
    if len(x) < 2:
        return m, m, m
    h = stats.t.ppf(0.5 + conf / 2, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return m, m - h, m + h


def block_bootstrap(labels, scores, metric, block=20, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(labels)
    nb = int(np.ceil(n / block))
    vals = []
    for _ in range(n_boot):
        starts = rng.integers(0, max(n - block, 1), nb)
        idx = np.concatenate([np.arange(s, min(s + block, n)) for s in starts])[:n]
        if labels[idx].sum() == 0:
            continue
        vals.append(metric(labels[idx], scores[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def best_threshold(labels, scores):
    """Threshold maximising F1 on the given (validation) data."""
    cand = np.unique(np.percentile(scores, np.linspace(50, 99.9, 400)))
    best_t, best_f = cand[0], -1.0
    for t in cand:
        f = f1_score(labels, (scores >= t).astype(int), zero_division=0)
        if f > best_f:
            best_t, best_f = t, f
    return best_t


def index_trajectory(blob):
    """Container decode + exact integer accumulation; no inverse transform."""
    header, grid, esc_pos, esc_val = lattice._unpack(blob)
    r = grid.astype(np.int64) - 128
    if esc_pos.size:
        r.ravel()[esc_pos.astype(np.int64)] = esc_val
    m0 = np.asarray(header["m0"], dtype=np.int64)
    m = np.empty((r.shape[0], r.shape[1] + 1), dtype=np.int64)
    m[:, 0] = m0
    m[:, 1:] = m0[:, None] + np.cumsum(r, axis=1)   # p1 predictor only
    return m


def run_window(data, ts, fault, W):
    n = data.shape[1] // W
    starts = ts.iloc[np.arange(n) * W].to_numpy()
    labels = np.array([int(fault[i * W:(i + 1) * W].any()) for i in range(n)])
    split = np.where(starts < np.datetime64(TRAIN_END), 0,
                     np.where(starts < np.datetime64(VAL_END), 1, 2))

    blobs = []
    for i in range(n):
        blob, _, _ = lattice.encode(data[:, i * W:(i + 1) * W].copy(), eps=EPS,
                                    mode=MODE, predictors="p1", zstd_level=3)
        blobs.append(blob)

    # ---- stage timing, all from the same stored blobs -------------------
    tm = {}
    t0 = time.perf_counter(); unpacked = [lattice._unpack(b) for b in blobs]
    tm["container_decode"] = time.perf_counter() - t0
    t0 = time.perf_counter(); floats = [lattice.decode(b)[0] for b in blobs]
    tm["full_decode"] = time.perf_counter() - t0
    t0 = time.perf_counter(); idx = [index_trajectory(b) for b in blobs]
    tm["container_decode_plus_accumulate"] = time.perf_counter() - t0
    t0 = time.perf_counter(); F_float = np.array([numerical_features(x) for x in floats])
    tm["features_numerical_float"] = time.perf_counter() - t0
    t0 = time.perf_counter(); F_index = np.array([numerical_features(m.astype(np.float64)) for m in idx])
    tm["features_numerical_index"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    F_grid = np.array([np.concatenate([native_features(u[1]), trajectory_features(u[1])])
                       for u in unpacked])
    tm["features_grid"] = time.perf_counter() - t0

    sets = {"numerical/float": F_float, "numerical/index": F_index, "grid": F_grid}
    stage = {"numerical/float": tm["full_decode"],
             "numerical/index": tm["container_decode_plus_accumulate"],
             "grid": tm["container_decode"]}
    feat_t = {"numerical/float": tm["features_numerical_float"],
              "numerical/index": tm["features_numerical_index"],
              "grid": tm["features_grid"]}

    res = {"W": W, "n_windows": n,
           "positives": {k: int(labels[split == s].sum()) for s, k in enumerate(("train", "val", "test"))},
           "windows": {k: int((split == s).sum()) for s, k in enumerate(("train", "val", "test"))},
           "test_base_rate": float(labels[split == 2].mean()),
           "stage_seconds": tm, "pipelines": {}}

    for name, F in sets.items():
        X = np.nan_to_num(F, nan=0, posinf=1e6, neginf=-1e6)
        per_seed = {"roc": [], "pr": [], "f1": [], "fit_s": [], "score_s": []}
        boot = None
        for sd in SEEDS:
            t0 = time.perf_counter()
            det = IsolationForest(n_estimators=100, contamination="auto", random_state=sd)
            det.fit(X[split == 0])
            per_seed["fit_s"].append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            s = -det.score_samples(X)
            per_seed["score_s"].append(time.perf_counter() - t0)
            thr = best_threshold(labels[split == 1], s[split == 1])
            yt, st = labels[split == 2], s[split == 2]
            per_seed["roc"].append(roc_auc_score(yt, st))
            per_seed["pr"].append(average_precision_score(yt, st))
            per_seed["f1"].append(f1_score(yt, (st >= thr).astype(int), zero_division=0))
            if sd == 0:
                boot = {"roc": block_bootstrap(yt, st, roc_auc_score),
                        "pr": block_bootstrap(yt, st, average_precision_score)}
        score_s = float(np.mean(per_seed["score_s"]))
        # throughput: windows scored per second, from stored bytes to scores
        total = stage[name] + feat_t[name] + score_s
        res["pipelines"][name] = {
            **{k: dict(zip(("mean", "lo", "hi"), t_interval(per_seed[k])))
               for k in ("roc", "pr", "f1")},
            "bootstrap_seed0": boot,
            "seconds": {"decode_stage": stage[name], "features": feat_t[name],
                        "detector_score": score_s,
                        "detector_fit_train_only": float(np.mean(per_seed["fit_s"]))},
            "windows_per_s_end_to_end": n / total,
        }
    return res


def main():
    print("loading MetroPT-3 ...", flush=True)
    df = pd.read_csv(CSV)
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
    ts = pd.to_datetime(df.pop("timestamp"))
    data = df.to_numpy(dtype=np.float64).T
    data = np.where(np.isfinite(data), data, 0.0)
    fault = np.zeros(len(ts), dtype=bool)
    for a, b in FAILURES:
        fault |= ((ts >= pd.Timestamp(a)) & (ts <= pd.Timestamp(b))).to_numpy()
    for a, b in FAILURES:
        i = int(np.searchsorted(ts.to_numpy(), np.datetime64(pd.Timestamp(a))))
        print(f"  failure {a} .. {b}: row {i:,} ({100 * i / len(ts):.1f}% of timeline)")
    print(f"  split: train < {TRAIN_END.date()} <= val < {VAL_END.date()} <= test", flush=True)

    out = {"eps": EPS, "mode": MODE, "seeds": SEEDS,
           "train_end": str(TRAIN_END), "val_end": str(VAL_END), "results": []}
    for W in WINDOWS:
        r = run_window(data, ts, fault, W)
        out["results"].append(r)
        print(f"\nW={W}: windows {r['windows']}, positives {r['positives']}, "
              f"test base rate {r['test_base_rate']:.4f}")
        for name, p in r["pipelines"].items():
            print(f"  {name:<17} ROC {p['roc']['mean']:.3f} [{p['roc']['lo']:.3f},{p['roc']['hi']:.3f}]"
                  f"  PR {p['pr']['mean']:.3f} [{p['pr']['lo']:.3f},{p['pr']['hi']:.3f}]"
                  f"  F1 {p['f1']['mean']:.3f}  boot-PR {p['bootstrap_seed0']['pr']}"
                  f"  {p['windows_per_s_end_to_end']:,.0f} win/s  {p['seconds']}", flush=True)
        print("  stages (s):", {k: round(v, 3) for k, v in r["stage_seconds"].items()}, flush=True)
        os.makedirs(os.path.dirname(OUT), exist_ok=True)
        with open(OUT, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
