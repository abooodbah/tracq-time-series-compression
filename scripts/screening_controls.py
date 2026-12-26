# -*- coding: utf-8 -*-
"""Feature-swap controls for the compressed-domain screening.

Runs the SMD and MetroPT-3 protocols of smd_screening.py / metropt_chrono.py
unchanged (same windows, eps, mode, seeds, splits, detectors, stored blobs) and
adds three feature sets so that speed and accuracy can be separated:

  numerical/float      as before: full features on fully decoded floats
  numerical/index      as before: same features on accumulated lattice indices
  grid                 as before: grid-native + trajectory features
  gridstyle/float      NEW: the grid features computed on decoded floats
                       (full decode, forward transform, difference, divide by
                       the step q). Isolates the cost of decoding.
  numerical/grid       NEW: the full numerical features on the grid residuals.
                       Isolates the cost of the feature set.
  grid+anchors         NEW: grid features plus each row's anchor m0 and step q
                       (and scale s in arcsinh mode) from the window header.
  grid+physanchor      NEW: grid features plus each row's anchor on the
                       transformed scale, q*m0 (the first sample's value in abs
                       mode), and the scale s in arcsinh mode, from the header.

Timing for every set starts from the same stored Zstandard blobs.

Usage:  python screening_controls.py smd <smd_root> [--out PATH]
        python screening_controls.py metropt [--out PATH]
        python screening_controls.py selftest
"""

import argparse
import json
import os
import sys
import time
import warnings

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))
from tracq import lattice  # noqa: E402
from metropt_grid import numerical_features, native_features, trajectory_features  # noqa: E402

warnings.filterwarnings("ignore")
RES = os.path.join(REPO, "paper_results", "lattice", "revision")


# ---- grid-style features on any residual array r (grid - 128 equivalent) ----
def _native_r(r, esc):
    dev = np.abs(r)
    active = dev > 2
    row_max = dev.max(axis=1)
    return np.array([dev.mean(), dev.std(), dev.max(), float(active.mean()),
                     float(esc.sum()), row_max.mean(), row_max.max(),
                     float(active.mean(axis=0).max()),
                     float((dev > 20).sum()), float(np.percentile(dev, 99))])


def _traj_r(r, esc):
    r = np.where(esc, 127.0, r)
    t = np.cumsum(r, axis=1)
    half = t.shape[1] // 2
    scale = np.maximum(np.percentile(np.abs(r), 90, axis=1), 1.0)
    tn = t / scale[:, None]
    drift = np.abs(tn[:, -1])
    span = tn.max(axis=1) - tn.min(axis=1)
    shift = np.abs(tn[:, half:].mean(axis=1) - tn[:, :half].mean(axis=1))
    rough = np.abs(np.diff(np.sign(np.diff(tn, axis=1) + 1e-9), axis=1)).mean(axis=1)
    return np.array([drift.max(), drift.mean(), span.max(), span.mean(),
                     shift.max(), shift.mean(), rough.max(), rough.mean()])


def grid_feats_from_grid(grid):
    r = grid.astype(np.float64) - 128.0
    esc = grid == lattice.ESCAPE
    return np.concatenate([_native_r(r, esc), _traj_r(r, esc)])


def gridstyle_float(x, header):
    """Grid features from decoded floats: transform, difference, divide by q."""
    q = np.asarray(header["q"], dtype=np.float64)
    s = np.asarray(header["s"], dtype=np.float64) if header.get("s") is not None else None
    y = lattice._forward_transform(x, header["mode"], s)
    r = np.round(np.diff(y, axis=1) / q[:, None])
    esc = (r < -128) | (r > 126)
    r = np.clip(r, -128, 127)
    return np.concatenate([_native_r(r, esc), _traj_r(r, esc)])


def anchors(header):
    f = [np.asarray(header["m0"], dtype=np.float64), np.log(np.asarray(header["q"], dtype=np.float64))]
    if header.get("s") is not None:
        f.append(np.log(np.maximum(np.asarray(header["s"], dtype=np.float64), 1e-300)))
    return np.concatenate(f)


def physanchors(header):
    """q*m0 per row (the first sample in abs mode; arcsinh(x0/s) in arcsinh mode), plus s in arcsinh mode."""
    q = np.asarray(header["q"], dtype=np.float64)
    f = [q * np.asarray(header["m0"], dtype=np.float64)]
    if header.get("s") is not None:
        f.append(np.asarray(header["s"], dtype=np.float64))
    return np.concatenate(f)


def index_trajectory(u):
    header, grid, esc_pos, esc_val = u
    r = grid.astype(np.int64) - 128
    if esc_pos.size:
        r.ravel()[esc_pos.astype(np.int64)] = esc_val
    m0 = np.asarray(header["m0"], dtype=np.int64)
    m = np.empty((r.shape[0], r.shape[1] + 1), dtype=np.int64)
    m[:, 0] = m0
    m[:, 1:] = m0[:, None] + np.cumsum(r, axis=1)
    return m


def featurize_all(blobs):
    """Every feature set plus stage seconds, all from the same stored blobs."""
    tm = {}
    t0 = time.perf_counter(); un = [lattice._unpack(b) for b in blobs]; tm["container_decode"] = time.perf_counter() - t0
    t0 = time.perf_counter(); fl = [lattice.decode(b) for b in blobs]; tm["full_decode"] = time.perf_counter() - t0
    t0 = time.perf_counter(); ix = [index_trajectory(lattice._unpack(b)) for b in blobs]
    tm["decode_plus_accumulate"] = time.perf_counter() - t0
    F, ft = {}, {}

    def timed(name, fn):
        t0 = time.perf_counter(); F[name] = np.array([fn(i) for i in range(len(blobs))]); ft[name] = time.perf_counter() - t0

    timed("numerical/float", lambda i: numerical_features(fl[i][0]))
    timed("numerical/index", lambda i: numerical_features(ix[i].astype(np.float64)))
    timed("grid", lambda i: np.concatenate([native_features(un[i][1]), trajectory_features(un[i][1])]))
    timed("gridstyle/float", lambda i: gridstyle_float(fl[i][0], fl[i][1]))
    timed("numerical/grid", lambda i: numerical_features(un[i][1].astype(np.float64) - 128.0))
    timed("grid+anchors", lambda i: np.concatenate([native_features(un[i][1]), trajectory_features(un[i][1]),
                                                     anchors(un[i][0])]))
    timed("grid+physanchor", lambda i: np.concatenate([native_features(un[i][1]), trajectory_features(un[i][1]),
                                                        physanchors(un[i][0])]))
    stage = {"numerical/float": tm["full_decode"], "numerical/index": tm["decode_plus_accumulate"],
             "grid": tm["container_decode"], "gridstyle/float": tm["full_decode"],
             "numerical/grid": tm["container_decode"], "grid+anchors": tm["container_decode"],
             "grid+physanchor": tm["container_decode"]}
    clean = {k: np.nan_to_num(v, nan=0, posinf=1e6, neginf=-1e6) for k, v in F.items()}
    return clean, tm, ft, stage


# ---- SMD -----------------------------------------------------------------
def run_smd(root, out):
    import smd_screening as S
    from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
    from metropt_chrono import best_threshold
    machines = sorted(f[:-4] for f in os.listdir(os.path.join(root, "train")) if f.endswith(".txt"))
    if os.environ.get("SMD_MACHINES"):
        machines = machines[:int(os.environ["SMD_MACHINES"])]
    per, tsum, fsum, ssum, n_eval = {}, {}, {}, {}, 0
    for mname in machines:
        tr = np.loadtxt(os.path.join(root, "train", mname + ".txt"), delimiter=",").T
        te = np.loadtxt(os.path.join(root, "test", mname + ".txt"), delimiter=",").T
        lab = np.loadtxt(os.path.join(root, "test_label", mname + ".txt"), delimiter=",")
        wtr, wte = S.windows(tr), S.windows(te)
        y = np.array([int(lab[i * S.W:(i + 1) * S.W].any()) for i in range(len(wte))])
        nval = int(len(wte) * S.VAL_FRAC)
        enc = lambda ws: [lattice.encode(w.copy(), eps=S.EPS, mode=S.MODE, predictors="p1", zstd_level=3)[0] for w in ws]
        Ftr = featurize_all(enc(wtr))[0]
        Fte, tm, ft, st = featurize_all(enc(wte))
        for d, src in ((tsum, tm), (fsum, ft), (ssum, st)):
            for k, v in src.items():
                d[k] = d.get(k, 0.0) + v
        n_eval += len(wte)
        yv, yt = y[:nval], y[nval:]
        res = {"windows_test": int(len(yt)), "pos_test": int(yt.sum())}
        if yt.sum() == 0 or yt.sum() == len(yt):
            res["skipped"] = "no positives (or no negatives) in the test part"
            per[mname] = res; print(mname, res, flush=True); continue
        for det in ("IF", "AE"):
            for fs in Fte:
                roc, pr, f1 = [], [], []
                for sd in S.SEEDS:
                    s = S.scores(det, Ftr[fs], Fte[fs], sd)
                    thr = best_threshold(yv, s[:nval]) if yv.sum() > 0 else np.percentile(s[:nval], 99)
                    sc = s[nval:]
                    roc.append(roc_auc_score(yt, sc)); pr.append(average_precision_score(yt, sc))
                    f1.append(f1_score(yt, (sc >= thr).astype(int), zero_division=0))
                res[f"{det}|{fs}"] = {"roc": float(np.mean(roc)), "pr": float(np.mean(pr)),
                                      "f1": float(np.mean(f1)), "base_rate": float(yt.mean())}
        per[mname] = res
        print(mname, {k: (round(v["roc"], 3), round(v["pr"], 3)) for k, v in res.items() if "|" in k}, flush=True)
    summary = {}
    for k in sorted({k for r in per.values() for k in r if "|" in k}):
        rows = [r[k] for r in per.values() if k in r]
        summary[k] = {m: S.ci([r[m] for r in rows]) for m in ("roc", "pr", "f1")}
    wps = {k: n_eval / (ssum[k] + fsum[k]) for k in fsum}
    result = {"protocol": "smd_screening.py, unchanged", "W": S.W, "eps": S.EPS, "mode": S.MODE,
              "seeds": S.SEEDS, "val_frac": S.VAL_FRAC, "n_eval_windows": n_eval, "machines": per,
              "summary": summary, "stage_seconds": tsum, "feature_seconds": fsum,
              "windows_per_s_decode_plus_features": wps, "platform": platform_info()}
    dump(result, out)
    for k, v in summary.items():
        print(f"{k:<22} ROC {v['roc']['mean']:.3f}  PR {v['pr']['mean']:.3f}  F1 {v['f1']['mean']:.3f}  n={v['roc']['n']}")
    print("windows/s:", {k: round(v, 1) for k, v in wps.items()})


# ---- MetroPT-3 -----------------------------------------------------------
def run_metropt(out):
    import pandas as pd
    from sklearn.ensemble import IsolationForest
    from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
    import metropt_chrono as M
    from metropt_grid import FAILURES
    df = pd.read_csv(M.CSV)
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
    ts = pd.to_datetime(df.pop("timestamp"))
    data = df.to_numpy(dtype=np.float64).T
    data = np.where(np.isfinite(data), data, 0.0)
    fault = np.zeros(len(ts), dtype=bool)
    for a, b in FAILURES:
        fault |= ((ts >= pd.Timestamp(a)) & (ts <= pd.Timestamp(b))).to_numpy()
    windows = tuple(int(w) for w in os.environ.get("METRO_WINDOWS", ",".join(map(str, M.WINDOWS))).split(","))
    result = {"protocol": "metropt_chrono.py, unchanged", "eps": M.EPS, "mode": M.MODE, "seeds": M.SEEDS,
              "results": [], "platform": platform_info()}
    for W in windows:
        n = data.shape[1] // W
        starts = ts.iloc[np.arange(n) * W].to_numpy()
        labels = np.array([int(fault[i * W:(i + 1) * W].any()) for i in range(n)])
        split = np.where(starts < np.datetime64(M.TRAIN_END), 0, np.where(starts < np.datetime64(M.VAL_END), 1, 2))
        blobs = [lattice.encode(data[:, i * W:(i + 1) * W].copy(), eps=M.EPS, mode=M.MODE,
                                predictors="p1", zstd_level=3)[0] for i in range(n)]
        F, tm, ft, stage = featurize_all(blobs)
        res = {"W": W, "n_windows": n, "test_base_rate": float(labels[split == 2].mean()),
               "stage_seconds": tm, "feature_seconds": ft, "pipelines": {}}
        for name, X in F.items():
            per = {"roc": [], "pr": [], "f1": [], "score_s": []}
            for sd in M.SEEDS:
                det = IsolationForest(n_estimators=100, contamination="auto", random_state=sd).fit(X[split == 0])
                t0 = time.perf_counter(); s = -det.score_samples(X); per["score_s"].append(time.perf_counter() - t0)
                thr = M.best_threshold(labels[split == 1], s[split == 1])
                yt, st = labels[split == 2], s[split == 2]
                per["roc"].append(roc_auc_score(yt, st)); per["pr"].append(average_precision_score(yt, st))
                per["f1"].append(f1_score(yt, (st >= thr).astype(int), zero_division=0))
            total = stage[name] + ft[name] + float(np.mean(per["score_s"]))
            res["pipelines"][name] = {**{k: dict(zip(("mean", "lo", "hi"), M.t_interval(per[k])))
                                         for k in ("roc", "pr", "f1")},
                                      "seconds": {"decode_stage": stage[name], "features": ft[name],
                                                  "detector_score": float(np.mean(per["score_s"]))},
                                      "windows_per_s_end_to_end": n / total}
            p = res["pipelines"][name]
            print(f"W={W} {name:<17} ROC {p['roc']['mean']:.3f} PR {p['pr']['mean']:.3f} "
                  f"F1 {p['f1']['mean']:.3f} {p['windows_per_s_end_to_end']:,.0f} win/s", flush=True)
        result["results"].append(res)
        dump(result, out)


# ---- helpers -------------------------------------------------------------
def platform_info():
    import platform
    import subprocess
    info = {"node": platform.node(), "python": platform.python_version(), "numpy": np.__version__}
    try:
        info["lscpu"] = subprocess.run(["lscpu"], capture_output=True, text=True).stdout
    except OSError:
        pass
    return info


def dump(obj, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)


def selftest():
    """grid_feats_from_grid must equal the paper's grid features; gridstyle/float
    on a decoded window must give the same features as the stored grid when no
    residual escapes (it re-derives the same lattice differences)."""
    rng = np.random.default_rng(0)
    for mode in ("rel", "abs"):
        for trial in range(20):
            x = 50 + np.cumsum(rng.normal(0, 0.3, (7, 300)), axis=1)
            if trial % 5 == 0:
                x[2, 150] += 400.0   # forces an escape
            blob = lattice.encode(x, eps=1e-2, mode=mode, predictors="p1", zstd_level=3)[0]
            h, g, ep, ev = lattice._unpack(blob)
            ref = np.concatenate([native_features(g), trajectory_features(g)])
            assert np.allclose(grid_feats_from_grid(g), ref), "grid feature mismatch"
            xh, hh = lattice.decode(blob)
            gf = gridstyle_float(xh, hh)
            if ep.size == 0:
                assert np.allclose(gf, ref, atol=1e-9), (mode, trial, np.abs(gf - ref).max())
            m = index_trajectory((h, g, ep, ev))
            assert m.shape == (7, 300)
            pa = physanchors(h)
            if mode == "abs":
                ok = np.all(np.abs(pa - x[:, 0]) <= 0.5 * np.asarray(h["q"]) + 1e-9)
                assert pa.shape == (7,) and ok, "physical anchor is not the first sample within q/2"
            else:
                assert pa.shape == (14,) and np.allclose(pa[7:], h["s"])
    F, tm, ft, st = featurize_all([lattice.encode(50 + rng.normal(0, 1, (5, 100)), eps=1e-2, mode="rel",
                                                  predictors="p1", zstd_level=3)[0] for _ in range(4)])
    assert set(F) == set(st) == set(ft) and all(v.shape[0] == 4 for v in F.values())
    print("selftest OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=("smd", "metropt", "selftest"))
    ap.add_argument("root", nargs="?")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.which == "selftest":
        selftest()
    elif a.which == "smd":
        run_smd(a.root, a.out or os.path.join(RES, "screening_controls_smd.json"))
    else:
        run_metropt(a.out or os.path.join(RES, "screening_controls_metropt.json"))


if __name__ == "__main__":
    main()
