# -*- coding: utf-8 -*-
"""Compressed-domain window classification on UCI HAR.

A supervised task, activity classification of short windows, computed on the
stored TRACQ containers.

Data: UCI "Human Activity Recognition Using Smartphones" (UCI id 240). One
window = 9 inertial channels x 128 steps; the train/test folders split the
windows by subject. The folder split is used as given; the subject files only
group the test windows for the per-subject summary.

Protocol:
  * every window is encoded as its own TRACQ container:
    lattice.encode(w, eps=0.01, mode='rel', predictors='p1', zstd_level=3,
    rel_scale=S), with S fixed per channel from the training windows only by
    the codec's own rule (s = max(0.01 median|x|, 1e-12); where the median is
    0, s = max(0.01 std, 1e-12));
  * five representations; all but the first come from the same stored blobs:
      original      uncompressed input floats (reference only)
      decoded       lattice.decode floats
      index         lattice indices m = m0 + cumsum(residuals) (no step
                    scaling, no inverse transform; metropt_chrono.index_trajectory)
      grid_anchors  integer residual rows (escapes restored from the sidecar)
                    plus the 9 per-channel anchors m0 from the header
      grid_rows     integer residual rows only
  * one feature function for all: per channel mean, standard deviation,
    range, kurtosis, largest absolute step, 5th-95th percentile spread
    (metropt_grid.numerical_features, the paper's numerical features);
    grid_anchors appends the 9 anchors;
  * RandomForestClassifier(n_estimators=500, n_jobs=1), random_state 0..4,
    fit on the training windows, predict the test windows;
  * accuracy and macro-F1 per test subject (averaged over seeds), then mean
    and 95% t-interval across test subjects; paired per-subject differences
    from the decoded row; pooled test accuracy and macro-F1 as a secondary
    number;
  * stage timing over all test windows from the same stored blobs, one core,
    R timed passes after one untimed warm-up pass;
  * compression of all windows, and a bound check of every decoded window.

Usage: python scripts/har_classification.py <har_root> [--seeds 5] [--timing-reps 5] [--out PATH]
       (<har_root> holds train/ and test/, directly or one or two folders down)
Output: paper_results/lattice/revision/har_classification.json (default)
"""

import os

# one core for every stage (set before numpy is imported)
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import struct  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

import numpy as np  # noqa: E402
import scipy  # noqa: E402
import sklearn  # noqa: E402
import zstandard  # noqa: E402
from scipy import stats  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))
from tracq import lattice  # noqa: E402
from metropt_grid import numerical_features  # noqa: E402
from metropt_chrono import index_trajectory  # noqa: E402

warnings.filterwarnings("ignore")
OUT = os.path.join(REPO, "paper_results", "lattice", "revision", "har_classification.json")
CHANNELS = ("body_acc_x", "body_acc_y", "body_acc_z",
            "body_gyro_x", "body_gyro_y", "body_gyro_z",
            "total_acc_x", "total_acc_y", "total_acc_z")
EPS, MODE, PREDICTORS, ZSTD_LEVEL = 1e-2, "rel", "p1", 3
N_TREES = 500
REPS = ("original", "decoded", "index", "grid_anchors", "grid_rows")
NAMES = {"original": "original floats", "decoded": "decoded floats",
         "index": "lattice indices", "grid_anchors": "grid rows + anchors",
         "grid_rows": "grid rows only"}
PIPELINES = {"decoded": ("full_decode", "features_decoded"),
             "index": ("decode_to_indices", "features_index"),
             "grid_anchors": ("container_decode", "features_grid_anchors"),
             "grid_rows": ("container_decode", "features_grid_rows")}
FEATURE_STAGE = {"original": "features_original", "decoded": "features_decoded",
                 "index": "features_index", "grid_anchors": "features_grid_anchors",
                 "grid_rows": "features_grid_rows"}


def ci(x):
    """Mean and 95% t-interval (n-1 df); lo = hi = mean when n == 1."""
    x = np.asarray([v for v in x if v == v], dtype=float)
    if len(x) == 0:
        return {"mean": None, "lo": None, "hi": None, "n": 0}
    m = float(x.mean())
    h = float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0
    return {"mean": m, "lo": m - h, "hi": m + h, "n": len(x)}


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------

def _is_har_dir(d):
    return all(os.path.isfile(os.path.join(d, sp, f"{k}_{sp}.txt"))
               and os.path.isdir(os.path.join(d, sp, "Inertial Signals"))
               for sp in ("train", "test") for k in ("y", "subject"))


def find_har_dir(root):
    """The folder holding train/ and test/: root itself or one or two levels down."""
    level = [os.path.abspath(root)]
    for _ in range(3):
        hits = sorted(d for d in level if _is_har_dir(d))
        if len(hits) == 1:
            return hits[0]
        if len(hits) > 1:
            raise SystemExit(f"several HAR folders at the same depth: {hits}")
        nxt = []
        for d in level:
            try:
                names = sorted(os.listdir(d))
            except OSError:
                continue
            for n in names:
                p = os.path.join(d, n)
                if os.path.isdir(p) and not n.startswith((".", "__MACOSX")):
                    nxt.append(p)
        level = nxt
    raise SystemExit(f"no folder with train/ and test/ (y_<split>.txt, subject_<split>.txt, "
                     f"'Inertial Signals'/) found in {root} or two levels below it")


def load_split(d, split):
    base = os.path.join(d, split)
    y = np.rint(np.loadtxt(os.path.join(base, f"y_{split}.txt"), ndmin=1)).astype(np.int64).ravel()
    subj = np.rint(np.loadtxt(os.path.join(base, f"subject_{split}.txt"), ndmin=1)).astype(np.int64).ravel()
    chans = []
    for ch in CHANNELS:
        p = os.path.join(base, "Inertial Signals", f"{ch}_{split}.txt")
        if not os.path.isfile(p):
            raise SystemExit(f"missing {split}/Inertial Signals/{ch}_{split}.txt")
        chans.append(np.loadtxt(p, dtype=np.float64, ndmin=2))
    shapes = sorted({c.shape for c in chans})
    if len(shapes) != 1:
        raise SystemExit(f"{split}: channel files differ in shape: {shapes}")
    X = np.ascontiguousarray(np.stack(chans, axis=1))  # (windows, 9, T)
    if not X.shape[0] == y.size == subj.size:
        raise SystemExit(f"{split}: {X.shape[0]} windows, {y.size} labels, {subj.size} subject ids")
    return X, y, subj


def rel_scale_from_train(Xtr):
    """Per-channel s over all training samples, by the codec's own rule (lattice.encode)."""
    flat = Xtr.transpose(1, 0, 2).reshape(Xtr.shape[1], -1)
    med = np.median(np.abs(flat), axis=1)
    s = np.maximum(0.01 * med, 1e-12)
    s = np.where(med <= 0, np.maximum(np.std(flat, axis=1) * 0.01, 1e-12), s)
    return s


def encode_windows(X, s):
    return [lattice.encode(w.copy(), eps=EPS, mode=MODE, predictors=PREDICTORS,
                           zstd_level=ZSTD_LEVEL, rel_scale=s)[0] for w in X]


# ----------------------------------------------------------------------------
# Stages (all from the stored blobs)
# ----------------------------------------------------------------------------

def container_decode(blob):
    """Zstd + header parse (lattice._unpack), then escapes restored from the
    sidecar. Returns (header, integer residual rows)."""
    header, grid, esc_pos, esc_val = lattice._unpack(blob)
    r = grid.astype(np.int64) - 128
    if esc_pos.size:
        r.ravel()[esc_pos.astype(np.int64)] = esc_val
    return header, r


def accumulate(header, r):
    """Integer accumulation of P1 residual rows to lattice indices."""
    m0 = np.asarray(header["m0"], dtype=np.int64)
    m = np.empty((r.shape[0], r.shape[1] + 1), dtype=np.int64)
    m[:, 0] = m0
    m[:, 1:] = m0[:, None] + np.cumsum(r, axis=1)
    return m


def run_stages(blobs, X):
    """One pass over a set of windows: every stage timed separately."""
    pc = time.perf_counter
    t = {}
    t0 = pc(); cd = [container_decode(b) for b in blobs]; t["container_decode"] = pc() - t0
    t0 = pc(); acc = [accumulate(h, r) for h, r in cd]; t["accumulate"] = pc() - t0
    t0 = pc(); idx = [index_trajectory(b) for b in blobs]; t["decode_to_indices"] = pc() - t0
    t0 = pc(); dec = [lattice.decode(b)[0] for b in blobs]; t["full_decode"] = pc() - t0
    F = {}
    t0 = pc(); F["original"] = np.array([numerical_features(w) for w in X])
    t["features_original"] = pc() - t0
    t0 = pc(); F["decoded"] = np.array([numerical_features(v) for v in dec])
    t["features_decoded"] = pc() - t0
    t0 = pc(); F["index"] = np.array([numerical_features(m.astype(np.float64)) for m in idx])
    t["features_index"] = pc() - t0
    t0 = pc()
    F["grid_anchors"] = np.array([np.concatenate([numerical_features(r.astype(np.float64)),
                                                  np.asarray(h["m0"], dtype=np.float64)]) for h, r in cd])
    t["features_grid_anchors"] = pc() - t0
    t0 = pc(); F["grid_rows"] = np.array([numerical_features(r.astype(np.float64)) for _, r in cd])
    t["features_grid_rows"] = pc() - t0
    return F, t, {"cd": cd, "acc": acc, "idx": idx, "dec": dec}


def check_containers(aux, s, n_vars):
    """Design assumptions the representations rely on; abort if one fails."""
    q = np.full(n_vars, 2.0 * np.log1p(EPS))
    ident = list(range(n_vars))
    n_esc = n_res = 0
    for (h, r), m_acc, m_idx in zip(aux["cd"], aux["acc"], aux["idx"]):
        if h["mode"] != MODE or any(int(p) != lattice.PRED_P1 for p in h["pred"]) or h["order"] != ident:
            raise SystemExit("container is not a P1 container in identity row order")
        if not np.array_equal(np.asarray(h["s"]), s) or not np.array_equal(np.asarray(h["q"]), q):
            raise SystemExit("header s or q differs from the fixed per-channel values")
        if not np.array_equal(m_acc, m_idx):
            raise SystemExit("accumulate() and index_trajectory() disagree")
        n_esc += int((np.abs(r) > lattice.RMAX).sum())
        n_res += r.size
    return {"windows": len(aux["cd"]), "escaped_residuals": n_esc, "residuals": n_res}


def bound_check(X, dec, s):
    """|asinh(x/s) - asinh(x_hat/s)| <= q/2 (transformed domain) and the
    equivalent x-domain bound (cosh(q/2)-1)|x| + sinh(q/2) sqrt(x^2+s^2)."""
    q = 2.0 * np.log1p(EPS)
    S = s[:, None]
    worst_t = worst_x = max_abs = 0.0
    bad_t = bad_x = 0
    for w, xh in zip(X, dec):
        dt = np.abs(np.arcsinh(xh / S) - np.arcsinh(w / S))
        ex = np.abs(xh - w)
        xb = (np.cosh(q / 2) - 1.0) * np.abs(w) + np.sinh(q / 2) * np.sqrt(w * w + S * S)
        worst_t = max(worst_t, float(dt.max()) / (q / 2))
        worst_x = max(worst_x, float((ex / xb).max()))
        max_abs = max(max_abs, float(ex.max()))
        bad_t += int((dt > q / 2 + 1e-12).any())
        bad_x += int((ex > xb * (1.0 + 1e-9)).any())
    return {"windows": len(dec), "q": q, "max_transformed_error_over_half_q": worst_t,
            "windows_violating_transformed_bound": bad_t,
            "max_abs_error_over_x_bound": worst_x, "windows_violating_x_bound": bad_x,
            "max_abs_error": max_abs}


def compression_stats(blobs, n_vars, n_time):
    dctx = zstandard.ZstdDecompressor()
    cctx = zstandard.ZstdCompressor(level=ZSTD_LEVEL)
    pre = struct.calcsize("<IQQ")
    sizes, hdr, pay, nohdr = [], [], [], []
    for b in blobs:
        p = dctx.decompress(b)
        hl = struct.unpack_from("<IQQ", p, 0)[0]
        sizes.append(len(b)); hdr.append(hl); pay.append(len(p))
        nohdr.append(len(cctx.compress(p[:pre] + p[pre + hl:])))
    sizes = np.asarray(sizes)
    total, raw = int(sizes.sum()), len(blobs) * n_vars * n_time * 8
    return {"windows": len(blobs), "float64_bytes": raw, "container_bytes_total": total,
            "compression_factor": raw / total,
            "container_bytes_per_window": {"mean": float(sizes.mean()), "min": int(sizes.min()),
                                           "max": int(sizes.max())},
            "json_header_bytes_mean": float(np.mean(hdr)),
            "uncompressed_payload_bytes_mean": float(np.mean(pay)),
            "json_header_share_of_uncompressed_payload": float(np.sum(hdr) / np.sum(pay)),
            "container_bytes_total_without_header": int(np.sum(nohdr)),
            "header_marginal_share_of_container_bytes": float((total - np.sum(nohdr)) / total)}


# ----------------------------------------------------------------------------
# Classification
# ----------------------------------------------------------------------------

def classify(Ftr, ytr, Fte, yte, subj_te, seeds):
    subjects = sorted(int(s) for s in np.unique(subj_te))
    acc = {s: [] for s in subjects}
    f1 = {s: [] for s in subjects}
    pooled_acc, pooled_f1, fit_s, pred_s = [], [], [], []
    params = None
    for sd in seeds:
        clf = RandomForestClassifier(n_estimators=N_TREES, n_jobs=1, random_state=sd)
        t0 = time.perf_counter(); clf.fit(Ftr, ytr); fit_s.append(time.perf_counter() - t0)
        t0 = time.perf_counter(); pred = clf.predict(Fte); pred_s.append(time.perf_counter() - t0)
        pooled_acc.append(float(np.mean(pred == yte)))
        pooled_f1.append(float(f1_score(yte, pred, labels=np.unique(yte), average="macro",
                                        zero_division=0)))
        for s in subjects:
            m = subj_te == s
            acc[s].append(float(np.mean(pred[m] == yte[m])))
            f1[s].append(float(f1_score(yte[m], pred[m], labels=np.unique(yte[m]),
                                        average="macro", zero_division=0)))
        params = clf.get_params()
    per_subject = {str(s): {"windows": int((subj_te == s).sum()),
                            "accuracy": float(np.mean(acc[s])), "macro_f1": float(np.mean(f1[s])),
                            "accuracy_per_seed": acc[s], "macro_f1_per_seed": f1[s]}
                   for s in subjects}
    return {"per_subject": per_subject,
            "pooled": {"accuracy_mean_over_seeds": float(np.mean(pooled_acc)),
                       "macro_f1_mean_over_seeds": float(np.mean(pooled_f1)),
                       "accuracy_per_seed": pooled_acc, "macro_f1_per_seed": pooled_f1},
            "fit_seconds_per_seed": fit_s, "predict_seconds_per_seed": pred_s}, params


# ----------------------------------------------------------------------------
# Records
# ----------------------------------------------------------------------------

def versions():
    v = {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
         "scikit-learn": sklearn.__version__, "zstandard": zstandard.__version__,
         "platform": platform.platform(), "machine": platform.machine(),
         "processor": platform.processor(), "cpu_count": os.cpu_count()}
    try:
        import numba
        v["numba"] = numba.__version__
    except Exception:
        v["numba"] = None
    try:
        v["repo_git_head"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True,
                                            text=True, timeout=20).stdout.strip() or None
    except Exception:
        v["repo_git_head"] = None
    with open(os.path.abspath(__file__), "rb") as f:
        v["script_sha256"] = hashlib.sha256(f.read()).hexdigest()
    return v


def _jsonable(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def _f(c, nd=4):
    if c["mean"] is None:
        return "n/a"
    return f"{c['mean']:.{nd}f} [{c['lo']:.{nd}f}, {c['hi']:.{nd}f}]"


def print_summary(out):
    cl, tm = out["classification"], out["timing"]
    nsub = len(out["dataset"]["test_subjects"])
    print()
    print(f"Classification, per test subject (n={nsub}), mean [95% t-interval], "
          f"{len(out['settings']['seeds'])} seeds averaged")
    print(f"{'representation':<21}{'accuracy':<26}{'macro-F1':<26}{'pooled acc':>11}{'pooled F1':>11}")
    for k in REPS:
        s, p = cl["summary"][k], cl["pooled"][k]
        print(f"{NAMES[k]:<21}{_f(s['accuracy']):<26}{_f(s['macro_f1']):<26}"
              f"{p['accuracy_mean_over_seeds']:>11.4f}{p['macro_f1_mean_over_seeds']:>11.4f}")
    print()
    print("Paired per-subject difference from decoded floats, mean [95% t-interval]")
    print(f"{'representation':<21}{'d accuracy':<30}{'d macro-F1':<30}")
    for k in REPS:
        if k == "decoded":
            continue
        d = cl["paired_vs_decoded"][k]
        print(f"{NAMES[k]:<21}{_f(d['accuracy'], 4):<30}{_f(d['macro_f1'], 4):<30}")
    print()
    print(f"Stage timing over {tm['windows']} test windows, one core, {tm['reps']} timed passes")
    for st, v in tm["stages"].items():
        print(f"  {st:<28}{_f(v['seconds'], 4)} s")
    print(f"{'pipeline':<21}{'seconds':<30}{'windows/s':<34}{'speed-up vs decoded':<26}")
    for k, v in tm["pipelines"].items():
        print(f"{NAMES.get(k, k):<21}{_f(v['seconds'], 4):<30}{_f(v['windows_per_s'], 0):<34}"
              f"{_f(v['speedup_vs_decoded'], 2):<26}")
    c = out["compression"]["all"]
    print()
    print(f"Compression, all {c['windows']} windows: factor {c['compression_factor']:.2f} "
          f"({c['float64_bytes']} float64 bytes -> {c['container_bytes_total']} container bytes); "
          f"{c['container_bytes_per_window']['mean']:.1f} bytes/window; JSON header "
          f"{c['json_header_bytes_mean']:.0f} B = {100 * c['json_header_share_of_uncompressed_payload']:.1f}% "
          f"of the uncompressed payload, {100 * c['header_marginal_share_of_container_bytes']:.1f}% "
          f"of the container bytes (marginal)")
    b = out["bound_check"]
    e = out["checks"]
    print(f"Bound check, {b['windows']} windows: max |dy|/(q/2) = {b['max_transformed_error_over_half_q']:.6f} "
          f"({b['windows_violating_transformed_bound']} windows over); max |dx|/x-bound = "
          f"{b['max_abs_error_over_x_bound']:.6f} ({b['windows_violating_x_bound']} over); escaped residuals "
          f"{e['escaped_residuals']} of {e['residuals']}")
    print(f"Wall time {out['wall_seconds_total']:.1f} s")


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("har_root")
    ap.add_argument("--seeds", type=int, default=5, help="random forest seeds 0..N-1 (default 5)")
    ap.add_argument("--timing-reps", type=int, default=5, help="timed passes (default 5)")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args(argv)
    if a.seeds < 1 or a.timing_reps < 1:
        ap.error("--seeds and --timing-reps must be >= 1")
    seeds = list(range(a.seeds))
    wall0 = time.perf_counter()

    d = find_har_dir(a.har_root)
    rel = os.path.relpath(d, os.path.abspath(a.har_root)).replace("\\", "/")
    print(f"HAR folder: {d}", flush=True)
    t0 = time.perf_counter()
    Xtr, ytr, subj_tr = load_split(d, "train")
    Xte, yte, subj_te = load_split(d, "test")
    load_s = time.perf_counter() - t0
    if Xtr.shape[1:] != Xte.shape[1:]:
        raise SystemExit(f"train windows {Xtr.shape[1:]} and test windows {Xte.shape[1:]} differ")
    n_vars, n_time = Xtr.shape[1], Xtr.shape[2]
    print(f"train {Xtr.shape[0]} windows / {len(np.unique(subj_tr))} subjects, test {Xte.shape[0]} "
          f"windows / {len(np.unique(subj_te))} subjects, {n_vars} x {n_time} per window "
          f"(load {load_s:.1f} s)", flush=True)

    s = rel_scale_from_train(Xtr)
    t0 = time.perf_counter(); btr = encode_windows(Xtr, s); enc_tr = time.perf_counter() - t0
    t0 = time.perf_counter(); bte = encode_windows(Xte, s); enc_te = time.perf_counter() - t0
    print(f"encoded: train {enc_tr:.1f} s, test {enc_te:.1f} s", flush=True)

    # training pass (features for fitting), with checks
    t0 = time.perf_counter()
    Ftr, t_train, aux = run_stages(btr, Xtr)
    chk_tr = check_containers(aux, s, n_vars)
    bnd_tr = bound_check(Xtr, aux["dec"], s)
    del aux
    train_pass_s = time.perf_counter() - t0

    # test: one untimed warm-up pass (its features are used), then R timed passes
    Fte, t_warm, aux = run_stages(bte, Xte)
    chk_te = check_containers(aux, s, n_vars)
    bnd_te = bound_check(Xte, aux["dec"], s)
    del aux
    reps_t, identical = [], True
    for r in range(a.timing_reps):
        F_r, t_r, _ = run_stages(bte, Xte)
        identical &= all(np.array_equal(F_r[k], Fte[k], equal_nan=True) for k in REPS)
        reps_t.append(t_r)
        print(f"timing pass {r + 1}/{a.timing_reps}: " +
              ", ".join(f"{k} {v:.2f}s" for k, v in t_r.items()), flush=True)

    n_te = Xte.shape[0]
    stages = {k: {"seconds_per_pass": [t[k] for t in reps_t], "seconds": ci([t[k] for t in reps_t])}
              for k in reps_t[0]}
    dec_s = [t["full_decode"] + t["features_decoded"] for t in reps_t]
    pipelines = {}
    for k, comp in PIPELINES.items():
        sec = [sum(t[c] for c in comp) for t in reps_t]
        pipelines[k] = {"components": list(comp), "seconds_per_pass": sec, "seconds": ci(sec),
                        "windows_per_s": ci([n_te / x for x in sec]),
                        "speedup_vs_decoded": ci([dd / x for dd, x in zip(dec_s, sec)])}
    pipelines["original"] = {"components": ["features_original"],
                             "note": "reference only: features on the uncompressed input, no decode",
                             "seconds_per_pass": [t["features_original"] for t in reps_t],
                             "seconds": ci([t["features_original"] for t in reps_t]),
                             "windows_per_s": ci([n_te / t["features_original"] for t in reps_t]),
                             "speedup_vs_decoded": ci([dd / t["features_original"]
                                                       for dd, t in zip(dec_s, reps_t)])}

    # classification
    clean = lambda F: np.nan_to_num(F, nan=0, posinf=1e6, neginf=-1e6)  # noqa: E731
    nonfinite = {k: {"train": int((~np.isfinite(Ftr[k])).sum()), "test": int((~np.isfinite(Fte[k])).sum())}
                 for k in REPS}
    results, rf_params = {}, None
    for k in REPS:
        t0 = time.perf_counter()
        results[k], rf_params = classify(clean(Ftr[k]), ytr, clean(Fte[k]), yte, subj_te, seeds)
        pa = results[k]["pooled"]
        print(f"{NAMES[k]:<21} pooled acc {pa['accuracy_mean_over_seeds']:.4f}  macro-F1 "
              f"{pa['macro_f1_mean_over_seeds']:.4f}  ({time.perf_counter() - t0:.1f} s)", flush=True)
    subjects = sorted(results["decoded"]["per_subject"], key=int)
    summary, paired = {}, {}
    for k in REPS:
        ps = results[k]["per_subject"]
        summary[k] = {m: ci([ps[sb][m] for sb in subjects]) for m in ("accuracy", "macro_f1")}
        if k != "decoded":
            base = results["decoded"]["per_subject"]
            diffs = {m: [ps[sb][m] - base[sb][m] for sb in subjects] for m in ("accuracy", "macro_f1")}
            paired[k] = {m: ci(diffs[m]) for m in diffs}
            paired[k].update({f"{m}_per_subject": diffs[m] for m in diffs})

    def counts(y):
        u, c = np.unique(y, return_counts=True)
        return {str(int(a_)): int(b_) for a_, b_ in zip(u, c)}

    q = 2.0 * np.log1p(EPS)
    out = {
        "experiment": "har_classification",
        "purpose": "compressed-domain window classification on stored TRACQ containers",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": {
            "name": "UCI Human Activity Recognition Using Smartphones (UCI id 240)",
            "har_dir_relative_to_root": rel, "root_basename": os.path.basename(os.path.abspath(a.har_root)),
            "channels": list(CHANNELS), "window_length": n_time,
            "n_train_windows": int(Xtr.shape[0]), "n_test_windows": int(n_te),
            "train_subjects": sorted(int(v) for v in np.unique(subj_tr)),
            "test_subjects": [int(v) for v in subjects],
            "subjects_in_both_splits": sorted(int(v) for v in set(subj_tr.tolist()) & set(subj_te.tolist())),
            "class_counts_train": counts(ytr), "class_counts_test": counts(yte),
            "test_windows_per_subject": {sb: results["decoded"]["per_subject"][sb]["windows"] for sb in subjects},
            "nonfinite_input_values": {"train": int((~np.isfinite(Xtr)).sum()),
                                       "test": int((~np.isfinite(Xte)).sum())},
        },
        "settings": {
            "codec": {"call": "lattice.encode(w, eps=0.01, mode='rel', predictors='p1', zstd_level=3, rel_scale=S)",
                      "eps": EPS, "mode": MODE, "predictors": PREDICTORS, "zstd_level": ZSTD_LEVEL,
                      "one_container_per_window": True},
            "rel_scale_rule": "per channel over all training-window samples: s = max(0.01*median|x|, 1e-12); "
                              "where median|x| = 0, s = max(0.01*std(x), 1e-12) (lattice.encode's rule); "
                              "overlapping window halves are counted as stored",
            "rel_scale_per_channel": dict(zip(CHANNELS, s.tolist())),
            "lattice_step_q": q,
            "representations": {
                "original": "uncompressed input floats (reference only)",
                "decoded": "lattice.decode(blob) floats",
                "index": "metropt_chrono.index_trajectory(blob): m0 + cumsum(residuals), int, n_time steps",
                "grid_anchors": "residual rows (grid - 128, escapes restored from the sidecar), n_time-1 steps, "
                                "plus the 9 header anchors m0",
                "grid_rows": "residual rows only"},
            "features": "metropt_grid.numerical_features per channel: mean, std, max-min, kurtosis "
                        "(scipy, Fisher, biased), max|diff|, P95-P5; grid_anchors appends m0 (9 values)",
            "feature_dims": {k: int(Fte[k].shape[1]) for k in REPS},
            "nonfinite_rule": "np.nan_to_num(F, nan=0, posinf=1e6, neginf=-1e6)",
            "classifier": {"type": "sklearn.ensemble.RandomForestClassifier", "params": rf_params},
            "seeds": seeds,
            "metrics": "accuracy and macro-F1 per test subject, mean over seeds, then mean and 95% "
                       "t-interval across test subjects (n-1 df); paired differences per subject vs decoded",
            "per_subject_macro_f1_labels": "classes present in that subject's true labels "
                                           "(f1_score labels=np.unique(y_subject), zero_division=0)",
            "pooled_macro_f1_labels": "classes present in the test labels",
            "timing": {"windows": "all test windows", "timed_passes": a.timing_reps,
                       "untimed_warmup_passes": 1, "clock": "time.perf_counter",
                       "thread_env": {k: os.environ.get(k) for k in
                                      ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                       "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS")}},
        },
        "versions": versions(),
        "checks": {"p1_identity_order_fixed_s_q": True, "accumulate_equals_index_trajectory": True,
                   "timed_pass_features_identical_to_warmup": bool(identical),
                   "windows": chk_tr["windows"] + chk_te["windows"],
                   "escaped_residuals": chk_tr["escaped_residuals"] + chk_te["escaped_residuals"],
                   "residuals": chk_tr["residuals"] + chk_te["residuals"],
                   "train": chk_tr, "test": chk_te},
        "bound_check": {"windows": bnd_tr["windows"] + bnd_te["windows"], "q": q,
                        "max_transformed_error_over_half_q": max(bnd_tr["max_transformed_error_over_half_q"],
                                                                 bnd_te["max_transformed_error_over_half_q"]),
                        "windows_violating_transformed_bound": bnd_tr["windows_violating_transformed_bound"]
                        + bnd_te["windows_violating_transformed_bound"],
                        "max_abs_error_over_x_bound": max(bnd_tr["max_abs_error_over_x_bound"],
                                                          bnd_te["max_abs_error_over_x_bound"]),
                        "windows_violating_x_bound": bnd_tr["windows_violating_x_bound"]
                        + bnd_te["windows_violating_x_bound"],
                        "tolerances": {"transformed": "q/2 + 1e-12", "x": "bound * (1 + 1e-9)"},
                        "train": bnd_tr, "test": bnd_te},
        "compression": {"all": compression_stats(btr + bte, n_vars, n_time),
                        "train": compression_stats(btr, n_vars, n_time),
                        "test": compression_stats(bte, n_vars, n_time)},
        "classification": {"summary": summary, "paired_vs_decoded": paired,
                           "pooled": {k: results[k]["pooled"] for k in REPS},
                           "per_subject": {k: results[k]["per_subject"] for k in REPS},
                           "fit_seconds_per_seed": {k: results[k]["fit_seconds_per_seed"] for k in REPS},
                           "predict_seconds_per_seed": {k: results[k]["predict_seconds_per_seed"] for k in REPS},
                           "nonfinite_feature_values_replaced": nonfinite},
        "timing": {"windows": int(n_te), "reps": a.timing_reps, "stages": stages, "pipelines": pipelines,
                   "warmup_pass_seconds": t_warm, "train_pass_seconds": t_train},
        "other_seconds": {"load": load_s, "encode_train": enc_tr, "encode_test": enc_te,
                          "train_feature_pass_with_checks": train_pass_s},
    }
    out["wall_seconds_total"] = time.perf_counter() - wall0
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1, default=_jsonable)
    print_summary(out)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
