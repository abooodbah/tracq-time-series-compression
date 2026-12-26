# -*- coding: utf-8 -*-
"""MetroPT-3: the SMD autoencoder as a second detector.

Same data, windows, encoding, features and chronological split as metropt_chrono.py
(train Feb-Mar, validation Apr-May, test Jun-Aug; F1 threshold chosen on validation).
Two detectors on each feature set, 10 seeds each:
  IF  Isolation Forest, exactly as metropt_chrono.py (fit on the training period,
      contamination="auto"); recomputed here as a check that this run reproduces the
      published values;
  AE  the autoencoder of smd_screening.py (MLPRegressor 64-16-64 on standardized
      features, reconstruction error as the score), fit on the training period.

Output: paper_results/lattice/revision/metropt_autoencoder.json (new file; the files
behind the published numbers are not touched). No timing is reported here.
"""

import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))
from tracq import lattice  # noqa: E402
from metropt_grid import numerical_features, native_features, trajectory_features, FAILURES  # noqa: E402
from metropt_chrono import (CSV, EPS, MODE, SEEDS, TRAIN_END, VAL_END,  # noqa: E402
                            index_trajectory, best_threshold, t_interval)
from smd_screening import scores as smd_scores  # noqa: E402

warnings.filterwarnings("ignore")
OUT = os.path.join(REPO, "paper_results", "lattice", "revision", "metropt_autoencoder.json")
WINDOWS = tuple(int(a) for a in sys.argv[1:]) or (500, 100, 2000)


def features(data, ts, fault, W):
    n = data.shape[1] // W
    starts = ts.iloc[np.arange(n) * W].to_numpy()
    labels = np.array([int(fault[i * W:(i + 1) * W].any()) for i in range(n)])
    split = np.where(starts < np.datetime64(TRAIN_END), 0,
                     np.where(starts < np.datetime64(VAL_END), 1, 2))
    blobs = [lattice.encode(data[:, i * W:(i + 1) * W].copy(), eps=EPS, mode=MODE,
                            predictors="p1", zstd_level=3)[0] for i in range(n)]
    unpacked = [lattice._unpack(b) for b in blobs]
    floats = [lattice.decode(b)[0] for b in blobs]
    idx = [index_trajectory(b) for b in blobs]
    F = {"numerical/float": np.array([numerical_features(x) for x in floats]),
         "numerical/index": np.array([numerical_features(m.astype(np.float64)) for m in idx]),
         "grid": np.array([np.concatenate([native_features(u[1]), trajectory_features(u[1])])
                           for u in unpacked])}
    F = {k: np.nan_to_num(v, nan=0, posinf=1e6, neginf=-1e6) for k, v in F.items()}
    return n, labels, split, F


def if_scores(Xtr, X, sd):
    det = IsolationForest(n_estimators=100, contamination="auto", random_state=sd)
    det.fit(Xtr)
    return -det.score_samples(X)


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

    out = {"eps": EPS, "mode": MODE, "seeds": SEEDS, "variables": int(data.shape[0]),
           "train_end": str(TRAIN_END), "val_end": str(VAL_END), "results": []}
    for W in WINDOWS:
        n, labels, split, F = features(data, ts, fault, W)
        yv, yt = labels[split == 1], labels[split == 2]
        res = {"W": W, "n_windows": n, "positives_test": int(yt.sum()),
               "windows_test": int(len(yt)), "detectors": {}}
        for det in ("IF", "AE"):
            for name, X in F.items():
                per = {"roc": [], "pr": [], "f1": []}
                for sd in SEEDS:
                    s = if_scores(X[split == 0], X, sd) if det == "IF" else smd_scores("AE", X[split == 0], X, sd)
                    thr = best_threshold(yv, s[split == 1])
                    st = s[split == 2]
                    per["roc"].append(roc_auc_score(yt, st))
                    per["pr"].append(average_precision_score(yt, st))
                    per["f1"].append(f1_score(yt, (st >= thr).astype(int), zero_division=0))
                res["detectors"][f"{det}|{name}"] = {
                    k: dict(zip(("mean", "lo", "hi"), t_interval(v))) for k, v in per.items()}
                p = res["detectors"][f"{det}|{name}"]
                print(f"W={W} {det} {name:<16} ROC {p['roc']['mean']:.3f} [{p['roc']['lo']:.3f},"
                      f"{p['roc']['hi']:.3f}]  PR {p['pr']['mean']:.3f} [{p['pr']['lo']:.3f},"
                      f"{p['pr']['hi']:.3f}]  F1 {p['f1']['mean']:.3f}", flush=True)
        out["results"].append(res)
        os.makedirs(os.path.dirname(OUT), exist_ok=True)
        with open(OUT, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
