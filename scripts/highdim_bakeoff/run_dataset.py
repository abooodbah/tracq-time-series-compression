# -*- coding: utf-8 -*-
"""Electricity protocol (electricity_rd.py, per_channel_electricity.py) for any
channels x time window, high-dimensional datasets.

Stages (one per call; data path is an argument, results go to
paper_results/lattice/revision/highdim_bakeoff/<name>_<stage>.json):

  rd_tracq   TRACQ bank / abs / zstd 19 over TRACQ_EPS = logspace(-6, -0.5, 14), as
             electricity_rd.rd. Per-sample bound checked two ways: against the
             codec's own bound (eps x range, or eps x max(|x0|, 1) for a constant
             channel, as in lattice._derive_steps and per_channel_stats.py) and
             with electricity_rd.py's formula (constant channel range set to 1).
  rd_zfp     ZFP fixed-accuracy over ZFP_TOLS = logspace(-4, 3, 22) x scale.
             --scale 1 is electricity_rd.py's grid. --scale auto uses
             tol_scale(): the geometric mean, over the 14 TRACQ eps values, of
             this dataset's TRACQ RMSE divided by Electricity's TRACQ RMSE at the
             same eps. That moves the grid (same 22 points, same log spacing) to
             the same place relative to TRACQ's measured RMSE span as on
             Electricity; for Electricity itself the factor is 1.
  perchan    per_channel_stats.run (five TRACQ settings) + per_channel_relbound.ratios
             at rel 1e-2 and 1e-3, as per_channel_electricity.py.
  scale      encode speed over the ladder N//16, N//8, N//4, N//2, N (first n
             channels, as electricity_rd.scale; for N = 370 this is 23 ... 370),
             fast = p1 + zstd 1, archival = bank + zstd 19, eps 1e-3 abs, one
             warm-up + 5 repetitions, mean and 95% CI. Imports only numpy, scipy
             and tracq.lattice, so it also runs on the cluster.
  profile    cProfile of the real lattice.encode at full width (bank, abs, eps 1e-3)
             at zstd 3 (the P1 setting) and zstd 19
             (archival); plus highdim_experiment.py's selection_share.

Every RD point also records how many channels that vary in the original come back
flat, and the share of the squared error carried by the top 1 and top 10 channels.

Usage: python -I run_dataset.py NAME NPY STAGE [--scale 1|auto|<float>] [--tag T] [--reps 5]
Set OMP/MKL/OPENBLAS threads to 1 (one core, as the LS6 runs).
"""
import json
import os
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from tracq import lattice  # noqa: E402

OUTD = os.path.join(REPO, "paper_results", "lattice", "revision", "highdim_bakeoff")
REV = os.path.join(REPO, "paper_results", "lattice", "revision")
TRACQ_EPS = np.logspace(-6, -0.5, 14)      # electricity_rd.py
ZFP_TOLS = np.logspace(-4, 3, 22)          # electricity_rd.py
SZ3_TOLS = np.logspace(-5, 3, 20)          # sz3_dense_sweep.py (used by sz3_wsl.py)


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def mix_fields(d, rec, rng0):
    """Scale-mix diagnostics of one reconstruction."""
    varying = rng0 > 0
    rr = rec.max(axis=1) - rec.min(axis=1)
    sse = ((rec - d) ** 2).sum(axis=1)
    tot = float(sse.sum())
    srt = np.sort(sse)[::-1]
    return {"varying_channels_reconstructed_flat": int((varying & (rr == 0)).sum()),
            "sse_share_top1": float(srt[0] / tot) if tot > 0 else 0.0,
            "sse_share_top10": float(srt[:10].sum() / tot) if tot > 0 else 0.0,
            "top1_channel": int(np.argmax(sse))}


def out_path(name, stage, tag=""):
    return os.path.join(OUTD, f"{name}_{stage}{('_' + tag) if tag else ''}.json")


def rd_tracq(name, d):
    orig = d.nbytes
    rng0 = d.max(axis=1) - d.min(axis=1)
    bound_codec = np.where(rng0 > 0, rng0, np.maximum(np.abs(d[:, 0]), 1.0))
    rng_elec = np.where(rng0 <= 0, 1.0, rng0)
    pts = []
    for eps in TRACQ_EPS:
        t0 = time.perf_counter()
        blob, _, _ = lattice.encode(d.copy(), eps=float(eps), mode="abs", predictors="bank", zstd_level=19)
        enc_s = time.perf_counter() - t0
        rec, _ = lattice.decode(blob)
        err = np.abs(rec - d)
        ok = bool((err <= eps * bound_codec[:, None] * (1 + 1e-9) + 1e-12).all())
        ok_e = bool((err <= eps * rng_elec[:, None] * (1 + 1e-9) + 1e-12).all())
        worst = float((err / (eps * bound_codec[:, None])).max())
        p = {"eps": float(eps), "ratio": len(blob) / orig, "rmse": rmse(d, rec), "bound_ok": ok,
             "bound_ok_electricity_formula": ok_e, "max_err_over_bound": worst, "encode_s": enc_s}
        p.update(mix_fields(d, rec, rng0))
        pts.append(p)
        print(f"{name} tracq eps={eps:.2e} ratio={p['ratio']:.5f} rmse={p['rmse']:.4g} ok={ok} "
              f"ok_elec_formula={ok_e} max_err/bound={worst:.4f} flat={p['varying_channels_reconstructed_flat']} "
              f"top1={p['sse_share_top1']:.3f} [{enc_s:.1f}s]", flush=True)
        del blob, rec, err
    json.dump({"tracq": pts, "shape": list(d.shape), "eps_grid": TRACQ_EPS.tolist()},
              open(out_path(name, "rd_tracq"), "w"), indent=1)


def tol_scale(name):
    """Geometric mean over the 14 eps values of RMSE_TRACQ(name) / RMSE_TRACQ(Electricity)."""
    if name == "electricity":
        return 1.0
    a = json.load(open(out_path(name, "rd_tracq")))["tracq"]
    b = json.load(open(os.path.join(REV, "electricity_rd_tracq.json")))["tracq"]
    assert [round(p["eps"], 12) for p in a] == [round(p["eps"], 12) for p in b]
    return float(10 ** np.mean([np.log10(p["rmse"] / q["rmse"]) for p, q in zip(a, b)]))


def parse_scale(name, val):
    if val == "auto":
        return tol_scale(name)
    return float(val)


def rd_zfp(name, d, scale, tag):
    import zfpy
    orig = d.nbytes
    rng0 = d.max(axis=1) - d.min(axis=1)
    arr = np.ascontiguousarray(d)
    pts = []
    for tol in ZFP_TOLS * scale:
        zb = zfpy.compress_numpy(arr, tolerance=float(tol))
        rec = zfpy.decompress_numpy(zb)
        p = {"tol": float(tol), "ratio": len(zb) / orig, "rmse": rmse(d, rec),
             "max_err": float(np.abs(rec - d).max())}
        p.update(mix_fields(d, rec, rng0))
        pts.append(p)
        print(f"{name} zfp tol={tol:.3e} ratio={p['ratio']:.5f} rmse={p['rmse']:.4g} "
              f"flat={p['varying_channels_reconstructed_flat']} top1={p['sse_share_top1']:.3f}", flush=True)
        del zb, rec
    json.dump({"zfp": pts, "shape": list(d.shape), "tol_scale": scale,
               "tol_grid": (ZFP_TOLS * scale).tolist()},
              open(out_path(name, "rd_zfp", tag), "w"), indent=1)


def perchan(name, d):
    sys.path.insert(0, os.path.join(REPO, "scripts"))
    import per_channel_stats as P
    import per_channel_relbound as RBND
    x = np.ascontiguousarray(np.where(np.isfinite(d), d, 0.0))
    res = P.run(name, x)
    res["relbound"] = {}
    for eps in (1e-2, 1e-3):
        r = RBND.ratios(x, eps)
        res["relbound"][f"rel_eps{eps:g}"] = r
        print(name, "rel", eps, "max ratio %.4f" % max(r), flush=True)
    json.dump(res, open(out_path(name, "per_channel"), "w"), indent=1)


def ci(x):
    from scipy import stats
    x = np.asarray(x, float)
    m = float(x.mean())
    h = float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))
    return {"mean": m, "lo": m - h, "hi": m + h, "sd": float(x.std(ddof=1)), "n": len(x)}


def scale(name, d, reps, tag):
    N = d.shape[0]
    ladder = [N // 16, N // 8, N // 4, N // 2, N]
    out = []
    for n in ladder:
        x = np.ascontiguousarray(d[:n])
        mb = x.nbytes / 1e6
        rngn = x.max(axis=1) - x.min(axis=1)
        row = {"n_channels": n, "mb": mb, "constant_channels": int((rngn == 0).sum())}
        for nm, pred, lvl in (("fast_p1_z1", "p1", 1), ("archival_bank_z19", "bank", 19)):
            lattice.encode(x.copy(), eps=1e-3, mode="abs", predictors=pred, zstd_level=lvl)  # warm-up
            ts, size = [], None
            for _ in range(reps):
                y = x.copy()
                t0 = time.perf_counter()
                blob, _, _ = lattice.encode(y, eps=1e-3, mode="abs", predictors=pred, zstd_level=lvl)
                ts.append(time.perf_counter() - t0)
                size = len(blob)
            row[nm] = {"mbs": ci([mb / t for t in ts]), "seconds": ci(ts), "ratio": size / x.nbytes}
        print(name, n, "const", row["constant_channels"],
              {k: round(v["mbs"]["mean"], 1) for k, v in row.items() if isinstance(v, dict)}, flush=True)
        out.append(row)
    json.dump({"dataset": name, "ladder": ladder, "rows": out,
               "threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                                                          "OPENBLAS_NUM_THREADS")}},
              open(out_path(name, "scale", tag), "w"), indent=1)


def _profile_once(d, lvl):
    import cProfile
    import pstats
    pr = cProfile.Profile()
    y = d.copy()
    pr.enable()
    lattice.encode(y, eps=1e-3, mode="abs", predictors="bank", zstd_level=lvl)
    pr.disable()
    st = pstats.Stats(pr)
    total = 0.0
    parts = {"seasonal_lag_detection": 0.0, "predictor_scoring": 0.0, "corrcoef": 0.0,
             "ordering_argmax": 0.0, "zstd": 0.0}
    for (fn, ln, fname), (cc, nc, tt, ct, callers) in st.stats.items():
        if fname == "encode" and fn.endswith("lattice.py"):
            total = ct
        elif fname == "_detect_lag":
            parts["seasonal_lag_detection"] += ct
        elif fname == "_row_cost":
            parts["predictor_scoring"] += ct
        elif fname == "corrcoef":
            parts["corrcoef"] += ct
        elif "argmax" in fname:
            # argmax called directly from encode = the greedy ordering loop
            for (cfn, cln, cname), cst in callers.items():
                if cname == "encode" and cfn.endswith("lattice.py"):
                    parts["ordering_argmax"] += cst[3]
        elif "compress" in fname and "zstd" in (fn + fname).lower() or fname == "compress":
            parts["zstd"] += ct
    parts["correlation_ordering"] = parts["corrcoef"] + parts["ordering_argmax"]
    shares = {k: v / total for k, v in parts.items()}
    shares["selection_lag_plus_ordering"] = (parts["seasonal_lag_detection"] + parts["correlation_ordering"]) / total
    return total, parts, shares


def profile(name, d, reps=3):
    res = {"dataset": name, "shape": list(d.shape)}
    for lvl in (3, 19):
        runs = [_profile_once(d, lvl) for _ in range(reps)]
        best = min(runs, key=lambda r: r[0])
        res[f"zstd{lvl}"] = {"total_s_profiled": best[0], "seconds": best[1], "shares": best[2],
                             "all_totals": [r[0] for r in runs]}
        print(name, f"zstd {lvl}", {k: round(v * 100, 1) for k, v in best[2].items()}, flush=True)
    # highdim_experiment.py selection_share: (bank - p1) / bank encode time, zstd 1 (its
    # definition) and zstd 19 (archival analogue); best of 3, unprofiled.
    def tbest(pred, lvl):
        ts = []
        for _ in range(3):
            y = d.copy()
            t0 = time.perf_counter()
            lattice.encode(y, eps=1e-3, mode="abs", predictors=pred, zstd_level=lvl)
            ts.append(time.perf_counter() - t0)
        return min(ts)
    for lvl in (1, 19):
        tb, tp = tbest("bank", lvl), tbest("p1", lvl)
        res[f"selection_share_zstd{lvl}"] = {"t_bank": tb, "t_p1": tp, "share": max(0.0, (tb - tp) / tb)}
        print(name, f"selection_share zstd{lvl} = {res[f'selection_share_zstd{lvl}']['share']:.3f}", flush=True)
    json.dump(res, open(out_path(name, "profile"), "w"), indent=1)


def main():
    name, npy, stage = sys.argv[1:4]
    opt = {"--scale": "1", "--tag": "", "--reps": "5"}
    for k in opt:
        if k in sys.argv:
            opt[k] = sys.argv[sys.argv.index(k) + 1]
    os.makedirs(OUTD, exist_ok=True)
    d = np.ascontiguousarray(np.load(npy).astype(np.float64))
    assert np.isfinite(d).all(), "window has non-finite values"
    print(name, "shape", d.shape, "threads", os.environ.get("OMP_NUM_THREADS"), flush=True)
    t0 = time.perf_counter()
    if stage == "rd_tracq":
        rd_tracq(name, d)
    elif stage == "rd_zfp":
        s = parse_scale(name, opt["--scale"])
        print(name, "zfp tolerance scale", s, flush=True)
        rd_zfp(name, d, s, opt["--tag"])
    elif stage == "tol_scale":
        print(name, "tol_scale", tol_scale(name))
    elif stage == "perchan":
        perchan(name, d)
    elif stage == "scale":
        scale(name, d, int(opt["--reps"]), opt["--tag"])
    elif stage == "profile":
        profile(name, d)
    else:
        raise SystemExit("unknown stage " + stage)
    print(name, stage, f"done in {time.perf_counter() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
