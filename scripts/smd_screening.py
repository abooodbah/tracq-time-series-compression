# -*- coding: utf-8 -*-
"""Compressed-domain screening on SMD (Server Machine Dataset), revision.

Replaces the injected-anomaly experiment of Section V-K with real, labelled
incidents. SMD [OmniAnomaly, KDD 2019]: 28 machines,
38 metrics each, a train half and a later test half with point labels.

Protocol (chronological, label-free fitting):
  * per machine, detectors are fit on the train half only;
  * the test half is split in time: first 30% = validation (threshold for
    F1 chosen there), last 70% = test (all reported metrics);
  * non-overlapping windows of W=100 steps; a window is positive if any of
    its points is labelled anomalous;
  * Isolation Forest (contamination="auto", 5 seeds) and a small neural
    autoencoder (sklearn MLPRegressor 64-16-64 on standardized features,
    reconstruction error as score, 5 seeds);
  * three feature sets: decoded floats (paper's numerical features), the
    same features on accumulated lattice indices, and grid features;
  * results per machine, then mean and 95% t-interval across machines.
  * all pipelines timed from the same stored Zstandard blobs.

Usage: python smd_screening.py <smd_root>   (folder holding train/ test/ test_label/)
Output: paper_results/lattice/revision/smd_screening.json
"""

import json
import os
import sys
import time
import warnings

import numpy as np
from scipy import stats
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))
from tracq import lattice  # noqa: E402
from metropt_grid import numerical_features, native_features, trajectory_features  # noqa: E402
from metropt_chrono import index_trajectory, best_threshold  # noqa: E402

warnings.filterwarnings("ignore")
OUT = os.path.join(REPO, "paper_results", "lattice", "revision", "smd_screening.json")
W = 100
EPS, MODE = 1e-2, "rel"
SEEDS = list(range(5))
VAL_FRAC = 0.3


def ci(x):
    x = np.asarray([v for v in x if v == v], dtype=float)
    m = float(x.mean())
    h = float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0
    return {"mean": m, "lo": m - h, "hi": m + h, "n": len(x)}


def windows(x):
    n = x.shape[1] // W
    return [np.ascontiguousarray(x[:, i * W:(i + 1) * W]) for i in range(n)]


def featurize(blobs, timing):
    t0 = time.perf_counter(); unpacked = [lattice._unpack(b) for b in blobs]; t_c = time.perf_counter() - t0
    t0 = time.perf_counter(); floats = [lattice.decode(b)[0] for b in blobs]; t_f = time.perf_counter() - t0
    t0 = time.perf_counter(); idx = [index_trajectory(b) for b in blobs]; t_i = time.perf_counter() - t0
    t0 = time.perf_counter(); Ff = np.array([numerical_features(v) for v in floats]); tf = time.perf_counter() - t0
    t0 = time.perf_counter(); Fi = np.array([numerical_features(m.astype(np.float64)) for m in idx]); ti = time.perf_counter() - t0
    t0 = time.perf_counter()
    Fg = np.array([np.concatenate([native_features(u[1]), trajectory_features(u[1])]) for u in unpacked])
    tg = time.perf_counter() - t0
    for k, v in (("container_decode", t_c), ("full_decode", t_f), ("decode_plus_accumulate", t_i),
                 ("feat_float", tf), ("feat_index", ti), ("feat_grid", tg)):
        timing[k] = timing.get(k, 0.0) + v
    clean = lambda F: np.nan_to_num(F, nan=0, posinf=1e6, neginf=-1e6)
    return {"numerical/float": clean(Ff), "numerical/index": clean(Fi), "grid": clean(Fg)}


def scores(det, Xtr, Xev, seed):
    if det == "IF":
        m = IsolationForest(n_estimators=100, contamination="auto", random_state=seed).fit(Xtr)
        return -m.score_samples(Xev)
    sc = StandardScaler().fit(Xtr)
    a, b = np.clip(sc.transform(Xtr), -10, 10), np.clip(sc.transform(Xev), -10, 10)
    ae = MLPRegressor(hidden_layer_sizes=(64, 16, 64), max_iter=300, random_state=seed,
                      early_stopping=True).fit(a, a)
    return ((ae.predict(b) - b) ** 2).mean(axis=1)


def main(root):
    machines = sorted(f[:-4] for f in os.listdir(os.path.join(root, "train")) if f.endswith(".txt"))
    per = {}
    timing = {}
    n_eval_windows = 0
    for mname in machines:
        tr = np.loadtxt(os.path.join(root, "train", mname + ".txt"), delimiter=",").T
        te = np.loadtxt(os.path.join(root, "test", mname + ".txt"), delimiter=",").T
        lab = np.loadtxt(os.path.join(root, "test_label", mname + ".txt"), delimiter=",")
        wtr, wte = windows(tr), windows(te)
        y = np.array([int(lab[i * W:(i + 1) * W].any()) for i in range(len(wte))])
        nval = int(len(wte) * VAL_FRAC)
        enc = lambda ws: [lattice.encode(w.copy(), eps=EPS, mode=MODE, predictors="p1", zstd_level=3)[0] for w in ws]
        Ftr = featurize(enc(wtr), {})
        Fte = featurize(enc(wte), timing)
        n_eval_windows += len(wte)
        yv, yt = y[:nval], y[nval:]
        res = {"windows_train": len(wtr), "windows_val": int(nval), "windows_test": int(len(yt)),
               "pos_val": int(yv.sum()), "pos_test": int(yt.sum())}
        if yt.sum() == 0 or yt.sum() == len(yt):
            res["skipped"] = "no positives (or no negatives) in the test part"
            per[mname] = res
            print(mname, res, flush=True)
            continue
        for det in ("IF", "AE"):
            for fs in Fte:
                roc, pr, f1 = [], [], []
                for sd in SEEDS:
                    s = scores(det, Ftr[fs], Fte[fs], sd)
                    thr = best_threshold(yv, s[:nval]) if yv.sum() > 0 else np.percentile(s[:nval], 99)
                    st = s[nval:]
                    roc.append(roc_auc_score(yt, st)); pr.append(average_precision_score(yt, st))
                    f1.append(f1_score(yt, (st >= thr).astype(int), zero_division=0))
                res[f"{det}|{fs}"] = {"roc": float(np.mean(roc)), "pr": float(np.mean(pr)),
                                      "f1": float(np.mean(f1)), "base_rate": float(yt.mean())}
        per[mname] = res
        print(mname, {k: (round(v["roc"], 3), round(v["pr"], 3)) for k, v in res.items() if "|" in k}, flush=True)

    summary = {}
    keys = sorted({k for r in per.values() for k in r if "|" in k})
    for k in keys:
        rows = [r[k] for r in per.values() if k in r]
        summary[k] = {m: ci([r[m] for r in rows]) for m in ("roc", "pr", "f1")}
        summary[k]["mean_base_rate"] = float(np.mean([r["base_rate"] for r in rows]))
    stage = {"numerical/float": timing["full_decode"] + timing["feat_float"],
             "numerical/index": timing["decode_plus_accumulate"] + timing["feat_index"],
             "grid": timing["container_decode"] + timing["feat_grid"]}
    out = {"W": W, "eps": EPS, "mode": MODE, "seeds": SEEDS, "val_frac": VAL_FRAC,
           "machines": per, "summary": summary, "stage_seconds_test_half": timing,
           "windows_per_s_decode_plus_features": {k: n_eval_windows / v for k, v in stage.items()}}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    for k, v in summary.items():
        print(f"{k:<24} ROC {v['roc']['mean']:.3f} [{v['roc']['lo']:.3f},{v['roc']['hi']:.3f}]  "
              f"PR {v['pr']['mean']:.3f} [{v['pr']['lo']:.3f},{v['pr']['hi']:.3f}]  F1 {v['f1']['mean']:.3f}  n={v['roc']['n']}")
    print("throughput (decode+features, windows/s):", out["windows_per_s_decode_plus_features"])


if __name__ == "__main__":
    main(sys.argv[1])
