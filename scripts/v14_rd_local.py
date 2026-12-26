# -*- coding: utf-8 -*-
"""data export, TRACQ-Fast / archival curves,
per-channel 1D ZFP and whole-array ZFP, matched-RMSE comparison, figures.
SZ3 runs in WSL (v14_rd_sz3_wsl.py) on the .npy files written by `export`.

Usage (PYTHONNOUSERSITE=1 python -X utf8 scripts/v14_rd_local.py STAGE ...):
  export --npy DIR            write every dataset as DIR/<name>.npy and
                              OUT/datasets.json (shapes, sha256, ranges, bounds,
                              prefix check of the full UCI arrays)
  tracq  --npy DIR            TRACQ-Fast (p1, zstd 1, abs) over FAST_EPS; TRACQ
                              archival (bank, zstd 19, abs) at the matched eps,
                              over ARCH_EPS for datasets with no stored curve, and
                              at anchor points of the stored curves
  zfp    --npy DIR            per-channel 1D ZFP (range and uniform families,
                              matched points), whole-array 2D ZFP at the matched
                              tolerance, whole-array curve or anchors
  iso                         matched-RMSE comparison + matched-bound table
  fig                         one diagnostic RD figure per dataset
Options: --out DIR (default paper_results/lattice/revision/v14/A_RD),
         --tiny N (first N steps only; smoke test), --only a,b
Factor = float64 input bytes / encoded bytes; ratio = its inverse.
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "highdim_bakeoff"))
sys.path.insert(0, os.path.dirname(HERE))
import v14_rd_common as C  # noqa: E402


def arg(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


OUT = arg("--out", C.OUTD)
NPY = arg("--npy")
TINY = int(arg("--tiny", "0"))
ONLY = arg("--only")
NAMES = ONLY.split(",") if ONLY else list(C.DATASETS)


def dump(obj, fname):
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, fname)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
    print("saved", p, flush=True)


def get(name):
    x = np.load(os.path.join(NPY, name + ".npy"))
    if TINY:
        x = np.ascontiguousarray(x[:, :TINY])
    return x


def errstats(x, rec, b, e):
    """Per-channel SSE and max error; worst max|err_i| / (e * b_i)."""
    d = rec - x
    sse = (d * d).sum(axis=1)
    mx = np.abs(d).max(axis=1)
    worst = mx / (e * b) if e is not None else None
    return sse, mx, worst


def point(nbytes, n, sse, mx, worst=None, extra=None):
    p = {"bytes": int(nbytes), "ratio": nbytes / (8.0 * n), "factor": 8.0 * n / nbytes,
         "rmse": float(np.sqrt(sse.sum() / n)), "max_err": float(mx.max())}
    if worst is not None:
        p["worst_err_over_bound"] = float(worst.max())
        p["bound_ok"] = bool((worst <= 1 + C.SLACK).all())
    if extra:
        p.update(extra)
    return p


# ----------------------------------------------------------------------------
# export
# ----------------------------------------------------------------------------

def stage_export():
    os.makedirs(NPY, exist_ok=True)
    meta = {}
    for name in NAMES:
        x, notes = C.load(name)
        np.save(os.path.join(NPY, name + ".npy"), x)
        rng = x.max(axis=1) - x.min(axis=1)
        b = C.bound_vec(x)
        m = {"shape": list(x.shape), "float64_bytes": int(x.nbytes), "sha256": C.sha256_array(x),
             "range": rng.tolist(), "bound": b.tolist(),
             "constant_channels": [int(i) for i in np.flatnonzero(rng <= 0)],
             "min_bound": float(b.min()), "notes": notes}
        if name.startswith("ucifull_"):
            x5 = C.load_uci5k(name[len("ucifull_"):])
            m["first5000_equal_uci5k"] = bool(np.array_equal(x[:, :5000], x5))
            m["first5000_max_abs_diff"] = float(np.abs(x[:, :5000] - x5).max())
        meta[name] = m
        print(name, x.shape, "const", m["constant_channels"], m.get("first5000_equal_uci5k", ""), flush=True)
    dump(meta, "datasets.json")


# ----------------------------------------------------------------------------
# TRACQ
# ----------------------------------------------------------------------------

def tracq_point(x, b, eps, pred, lvl):
    from tracq import lattice
    blob, _, _ = lattice.encode(x.copy(), eps=float(eps), mode="abs", predictors=pred, zstd_level=lvl)
    rec, _ = lattice.decode(blob)
    sse, mx, worst = errstats(x, rec, b, eps)
    return point(len(blob), x.size, sse, mx, worst, {"eps": float(eps)})


def stage_tracq():
    stored_iso = json.load(open(os.path.join(C.LAT, "iso_rmse.json")))
    stored_pc = json.load(open(os.path.join(C.REV, "per_channel.json")))
    iso_key = {"uci5k_air_quality": "air_quality", "uci5k_appliances": "appliances",
               "uci5k_metro_traffic": "metro_traffic", "metropt3": "metropt3"}
    pc_key = {"uci5k_air_quality": "uci_air_quality", "uci5k_appliances": "uci_appliances_energy",
              "uci5k_metro_traffic": "uci_metro_traffic", "metropt3": "metropt3"}
    for name in NAMES:
        t0 = time.perf_counter()
        x = get(name)
        b = C.bound_vec(x)
        res = {"dataset": name, "shape": list(x.shape), "tiny": TINY,
               "fast": {"config": "lattice.encode(x, eps, mode='abs', predictors='p1', zstd_level=1)",
                        "eps_grid": C.FAST_EPS.tolist(), "points": []},
               "archival": {"config": "lattice.encode(x, eps, mode='abs', predictors='bank', zstd_level=19)"}}
        for eps in C.FAST_EPS:
            p = tracq_point(x, b, eps, "p1", 1)
            res["fast"]["points"].append(p)
            print(f"{name} fast eps={eps:.3e} factor={p['factor']:.3f} rmse={p['rmse']:.4g} "
                  f"worst={p['worst_err_over_bound']:.6f}", flush=True)
        res["fast"]["matched"] = {f"{e:g}": res["fast"]["points"][C.on_grid(C.FAST_EPS, e)] for e in C.MATCHED_EPS}
        res["archival"]["matched"] = {}
        for e in C.MATCHED_EPS:
            p = tracq_point(x, b, e, "bank", 19)
            if name in pc_key and not TINY:
                ref = stored_pc[pc_key[name]]["configs"][f"abs_eps{e:g}"]
                p["anchor_per_channel_json"] = {"factor_stored": ref["factor"], "rmse_stored": ref["global_rmse"],
                                                "factor_equal": ref["factor"] == p["factor"],
                                                "rmse_rel_diff": abs(ref["global_rmse"] - p["rmse"]) / ref["global_rmse"]}
            res["archival"]["matched"][f"{e:g}"] = p
            print(f"{name} archival matched eps={e:g} factor={p['factor']:.3f} rmse={p['rmse']:.4g} "
                  f"worst={p['worst_err_over_bound']:.6f} {p.get('anchor_per_channel_json', '')}", flush=True)
        if name in iso_key and not TINY:
            st = stored_iso[iso_key[name]]["tracq"]
            anchors = []
            for k in (3, 8):
                p = tracq_point(x, b, C.ARCH_EPS[k], "bank", 19)
                s = st[k]
                anchors.append({"index": k, "eps": p["eps"], "eps_stored": s["eps"], "ratio": p["ratio"],
                                "ratio_stored": s["ratio"], "rmse": p["rmse"], "rmse_stored": s["rmse"],
                                "ratio_equal": p["ratio"] == s["ratio"],
                                "rmse_rel_diff": abs(p["rmse"] - s["rmse"]) / s["rmse"]})
                print(name, "archival anchor", anchors[-1], flush=True)
            res["archival"]["curve_source"] = "paper_results/lattice/iso_rmse.json [%s].tracq (stored)" % iso_key[name]
            res["archival"]["anchors_vs_stored_curve"] = anchors
        else:
            res["archival"]["eps_grid"] = C.ARCH_EPS.tolist()
            res["archival"]["points"] = []
            for eps in C.ARCH_EPS:
                p = tracq_point(x, b, eps, "bank", 19)
                res["archival"]["points"].append(p)
                print(f"{name} archival eps={eps:.3e} factor={p['factor']:.3f} rmse={p['rmse']:.4g} "
                      f"worst={p['worst_err_over_bound']:.6f}", flush=True)
            res["archival"]["curve_source"] = "this file"
        res["elapsed_s_not_a_speed_measure"] = time.perf_counter() - t0
        dump(res, f"tracq_{name}.json")


# ----------------------------------------------------------------------------
# ZFP
# ----------------------------------------------------------------------------

def zfp_pc(x, tols, e_for_bound, b, keep_channels=False):
    import zfpy
    n_vars = x.shape[0]
    byt = np.zeros(n_vars, dtype=np.int64)
    byt_nh = np.zeros(n_vars, dtype=np.int64)
    sse = np.zeros(n_vars)
    mx = np.zeros(n_vars)
    for i in range(n_vars):
        row = np.ascontiguousarray(x[i])
        zb = zfpy.compress_numpy(row, tolerance=float(tols[i]))
        byt[i] = len(zb)
        byt_nh[i] = len(zfpy.compress_numpy(row, tolerance=float(tols[i]), write_header=False))
        rec = zfpy.decompress_numpy(zb)
        d = rec - row
        sse[i] = float((d * d).sum())
        mx[i] = float(np.abs(d).max())
    worst = mx / (e_for_bound * b) if e_for_bound is not None else None
    p = point(byt.sum(), x.size, sse, mx, worst, {"bytes_no_header": int(byt_nh.sum())})
    if keep_channels:
        p["channel_bytes"] = byt.tolist()
        p["channel_max_err"] = mx.tolist()
        p["channel_tol"] = [float(t) for t in tols]
        if worst is not None:
            p["channel_err_over_bound"] = worst.tolist()
    return p


def zfp_wa(x, tol, b=None, e=None):
    import zfpy
    arr = np.ascontiguousarray(x)
    zb = zfpy.compress_numpy(arr, tolerance=float(tol))
    rec = zfpy.decompress_numpy(zb)
    sse, mx, worst = errstats(x, rec, b, e) if b is not None else errstats(x, rec, np.ones(x.shape[0]), 1.0)
    if b is None:
        worst = None
    p = point(len(zb), x.size, sse, mx, worst, {"tol": float(tol)})
    if b is not None:
        p["channel_err_over_bound"] = worst.tolist()
    return p


def stage_zfp():
    stored_iso = json.load(open(os.path.join(C.LAT, "iso_rmse.json")))
    iso_key = {"uci5k_air_quality": "air_quality", "uci5k_appliances": "appliances",
               "uci5k_metro_traffic": "metro_traffic", "metropt3": "metropt3"}
    for name in NAMES:
        x = get(name)
        b = C.bound_vec(x)
        res = {"dataset": name, "shape": list(x.shape), "tiny": TINY,
               "pc_range": {"desc": "per-channel 1D zfpy fixed accuracy, tol_i = e * bound_i", "e_grid": C.PC_RANGE_E.tolist(), "points": []},
               "pc_uniform": {"desc": "per-channel 1D zfpy fixed accuracy, tol_i = t for all i", "tol_grid": C.PC_UNIFORM_TOL.tolist(), "points": []},
               "matched": {}}
        for e in C.PC_RANGE_E:
            p = zfp_pc(x, e * b, e, b)
            p["eps"] = float(e)
            res["pc_range"]["points"].append(p)
            print(f"{name} zfp pc_range e={e:.3e} factor={p['factor']:.3f} rmse={p['rmse']:.4g} worst={p['worst_err_over_bound']:.4f}", flush=True)
        for t in C.PC_UNIFORM_TOL:
            p = zfp_pc(x, np.full(x.shape[0], t), None, b)
            p["tol"] = float(t)
            res["pc_uniform"]["points"].append(p)
            print(f"{name} zfp pc_uniform t={t:.3e} factor={p['factor']:.3f} rmse={p['rmse']:.4g}", flush=True)
        for e in C.MATCHED_EPS:
            pc = zfp_pc(x, e * b, e, b, keep_channels=True)
            pc["eps"] = e
            tol_wa = float((e * b).min())
            wa = zfp_wa(x, tol_wa, b, e)
            res["matched"][f"{e:g}"] = {"pc_zfp": pc, "wa_zfp": wa, "wa_tol": tol_wa}
            print(f"{name} zfp matched eps={e:g} pc factor={pc['factor']:.3f} worst={pc['worst_err_over_bound']:.4f} ok={pc['bound_ok']} | "
                  f"wa tol={tol_wa:.4g} factor={wa['factor']:.3f} worst={wa['worst_err_over_bound']:.4f} ok={wa['bound_ok']}", flush=True)
        if name in iso_key and not TINY:
            st = stored_iso[iso_key[name]]["zfp"]
            anchors = []
            for k in (5, 12):
                p = zfp_wa(x, C.WA_TOLS[k])
                s = st[k]
                anchors.append({"index": k, "tol": p["tol"], "tol_stored": s["tol"], "ratio": p["ratio"],
                                "ratio_stored": s["ratio"], "rmse": p["rmse"], "rmse_stored": s["rmse"],
                                "ratio_equal": p["ratio"] == s["ratio"],
                                "rmse_rel_diff": abs(p["rmse"] - s["rmse"]) / s["rmse"]})
                print(name, "zfp wa anchor", anchors[-1], flush=True)
            res["wa"] = {"curve_source": "paper_results/lattice/iso_rmse.json [%s].zfp (stored)" % iso_key[name],
                         "anchors_vs_stored_curve": anchors}
        else:
            res["wa"] = {"curve_source": "this file", "tol_grid": C.WA_TOLS.tolist(),
                         "points": [zfp_wa(x, t) for t in C.WA_TOLS]}
        dump(res, f"zfp_{name}.json")


# ----------------------------------------------------------------------------
# matched-RMSE comparison
# ----------------------------------------------------------------------------

def _pts(lst, key):
    return [{key: p[key], "rmse": p["rmse"], "ratio": p["ratio"]} for p in lst]


def curves_for(name):
    """All RD curves of one dataset as lists of {eps|tol, rmse, ratio}."""
    tq = json.load(open(os.path.join(OUT, f"tracq_{name}.json")))
    zf = json.load(open(os.path.join(OUT, f"zfp_{name}.json")))
    sz = json.load(open(os.path.join(OUT, f"sz3_{name}.json")))
    cv, src = {}, {}
    cv["tracq_fast"] = _pts(tq["fast"]["points"], "eps")
    src["tracq_fast"] = f"tracq_{name}.json fast.points"
    iso_key = {"uci5k_air_quality": "air_quality", "uci5k_appliances": "appliances",
               "uci5k_metro_traffic": "metro_traffic", "metropt3": "metropt3"}
    if "points" in tq["archival"]:
        cv["tracq_archival"] = _pts(tq["archival"]["points"], "eps")
        src["tracq_archival"] = f"tracq_{name}.json archival.points"
    else:
        k = iso_key[name]
        stored = json.load(open(os.path.join(C.LAT, "iso_rmse.json")))[k]
        cv["tracq_archival"] = _pts(stored["tracq"], "eps")
        src["tracq_archival"] = f"paper_results/lattice/iso_rmse.json [{k}].tracq"
    cv["pc_zfp_range"] = _pts(zf["pc_range"]["points"], "eps")
    cv["pc_zfp_uniform"] = _pts(zf["pc_uniform"]["points"], "tol")
    src["pc_zfp_range"] = f"zfp_{name}.json pc_range.points"
    src["pc_zfp_uniform"] = f"zfp_{name}.json pc_uniform.points"
    for fam in ("range", "uniform"):
        key = "eps" if fam == "range" else "tol"
        pts = sz[f"pc_{fam}"]["points"]
        cv[f"pc_sz3_{fam}_payload"] = [{key: p[key], "rmse": p["rmse"], "ratio": p["ratio"]} for p in pts]
        cv[f"pc_sz3_{fam}_file"] = [{key: p[key], "rmse": p["rmse"], "ratio": p["file_ratio"]} for p in pts]
        src[f"pc_sz3_{fam}_payload"] = f"sz3_{name}.json pc_{fam}.points (ratio = payload bytes)"
        src[f"pc_sz3_{fam}_file"] = f"sz3_{name}.json pc_{fam}.points (file_ratio = one HDF5 file)"
    if "points" in zf["wa"]:
        cv["wa_zfp"] = _pts(zf["wa"]["points"], "tol")
        src["wa_zfp"] = f"zfp_{name}.json wa.points"
    else:
        k = iso_key[name]
        cv["wa_zfp"] = _pts(json.load(open(os.path.join(C.LAT, "iso_rmse.json")))[k]["zfp"], "tol")
        src["wa_zfp"] = f"paper_results/lattice/iso_rmse.json [{k}].zfp"
    if "points" in sz["wa"]:
        cv["wa_sz3_payload"] = [{"tol": p["tol"], "rmse": p["rmse"], "ratio": p["ratio"]} for p in sz["wa"]["points"]]
        cv["wa_sz3_file"] = [{"tol": p["tol"], "rmse": p["rmse"], "ratio": p["file_ratio"]} for p in sz["wa"]["points"]]
        src["wa_sz3_payload"] = f"sz3_{name}.json wa.points ratio"
        src["wa_sz3_file"] = f"sz3_{name}.json wa.points file_ratio"
    else:
        k = iso_key[name]
        dense = json.load(open(os.path.join(C.LAT, "sz3_dense.json")))[k]["sz3"]
        ovh = json.load(open(os.path.join(C.REV, "sz3_overhead.json")))[k]
        assert [round(p["tol"], 15) for p in dense] == [round(r["tol"], 15) for r in ovh]
        cv["wa_sz3_file"] = [{"tol": p["tol"], "rmse": p["rmse"], "ratio": p["ratio"]} for p in dense]
        cv["wa_sz3_payload"] = [{"tol": p["tol"], "rmse": p["rmse"], "ratio": r["payload_bytes"] / r["nbytes"]}
                                for p, r in zip(dense, ovh)]
        src["wa_sz3_file"] = f"paper_results/lattice/sz3_dense.json [{k}].sz3"
        src["wa_sz3_payload"] = (f"rmse: paper_results/lattice/sz3_dense.json [{k}].sz3; bytes: "
                                 f"paper_results/lattice/revision/sz3_overhead.json [{k}] payload_bytes")
    return cv, src


COMPETITORS = ["pc_zfp_range", "pc_zfp_uniform", "pc_sz3_range_payload", "pc_sz3_uniform_payload",
               "pc_sz3_range_file", "pc_sz3_uniform_file", "wa_zfp", "wa_sz3_payload", "wa_sz3_file"]


def matched_table(name):
    tq = json.load(open(os.path.join(OUT, f"tracq_{name}.json")))
    zf = json.load(open(os.path.join(OUT, f"zfp_{name}.json")))
    sz = json.load(open(os.path.join(OUT, f"sz3_{name}.json")))
    rows = {}
    for e in C.MATCHED_EPS:
        k = f"{e:g}"
        r = {"tracq_fast": tq["fast"]["matched"][k], "tracq_archival": tq["archival"]["matched"][k],
             "pc_zfp": zf["matched"][k]["pc_zfp"], "wa_zfp": zf["matched"][k]["wa_zfp"],
             "pc_sz3": sz["matched"][k]["pc_sz3"], "wa_sz3": sz["matched"][k]["wa_sz3"]}
        slim = {}
        for codec, p in r.items():
            s = {f: p[f] for f in ("factor", "rmse", "max_err", "worst_err_over_bound", "bound_ok") if f in p}
            if "file_ratio" in p:
                s["factor_file"] = 1.0 / p["file_ratio"]
            slim[codec] = s
        slim["wa_tol"] = zf["matched"][k]["wa_tol"]
        slim["all_bound_ok"] = all(v["bound_ok"] for kk, v in slim.items() if isinstance(v, dict))
        rows[k] = slim
    return rows


def select_pareto(points):
    """Pareto front of (rmse, ratio): walking in increasing RMSE, keep a point only if
    its ratio is below every ratio at lower RMSE. Gives every codec its best size at
    each accuracy reached in its sweep."""
    pts = sorted((p["rmse"], p["ratio"]) for p in points if p["rmse"] > 0)
    out, best = [], np.inf
    for r, q in pts:
        if q < best and (not out or r > out[-1][0]):
            out.append((r, q))
            best = q
    return out, len(points) - len(out)


def select_monotone(points):
    import matched_rmse as MR
    return MR.curve(points)


def iso_pair(tc, oc, method, n_grid=12):
    """Same grid and interpolation as matched_rmse.matched / iso_rmse_experiment.iso_compare,
    on curves already selected (lists of (rmse, ratio) sorted by rmse)."""
    import matched_rmse as MR
    lo = max(tc[0][0], oc[0][0])
    hi = min(tc[-1][0], oc[-1][0])
    if not hi > lo:
        return {"overlap": None, "tracq_rmse_span": [tc[0][0], tc[-1][0]], "other_rmse_span": [oc[0][0], oc[-1][0]]}
    grid = np.logspace(np.log10(lo * 1.001), np.log10(hi * 0.999), n_grid)
    r = MR._interp(oc, grid, method) / MR._interp(tc, grid, method)
    return {"median": float(np.median(r)), "min": float(r.min()), "max": float(r.max()),
            "n_grid_below_1": int((r < 1).sum()),
            "overlap": [float(lo), float(hi)], "overlap_decades": float(np.log10(hi / lo)),
            "tracq_points_inside": int(sum(lo <= a <= hi for a, _ in tc)),
            "other_points_inside": int(sum(lo <= a <= hi for a, _ in oc)),
            "grid": grid.tolist(), "ratios": r.tolist()}


def stage_iso():
    import matched_rmse as MR
    import iso_rmse_experiment as IRE
    out = {"protocol": {
        "grid": "iso_rmse_experiment.iso_compare / matched_rmse.matched: overlap of the two curves in measured "
                "RMSE, 12 log-spaced points from 1.001 x lower end to 0.999 x upper end",
        "loglog": "log10(ratio) interpolated against log10(RMSE) (iso_rmse_experiment.py, Fig. 15)",
        "semilog": "ratio interpolated against log10(RMSE) (matched_rmse.py, the Electricity sentence)",
        "selection_pareto": "Pareto front of each curve: walking in increasing RMSE, a point is kept only if its "
                            "ratio is below every ratio at lower RMSE (each codec gets its best size at each "
                            "accuracy its sweep reached); PRIMARY together with loglog",
        "selection_monotone": "matched_rmse.curve: points walked in tolerance order; a point whose RMSE does not "
                              "exceed every earlier RMSE is dropped",
        "value": "competitor bytes / TRACQ bytes at the same RMSE; above 1 means the TRACQ artifact is smaller",
        "dropped": "number of sweep points removed by the selection, per curve"},
        "selfcheck_stored_fig15": {}, "datasets": {}}
    stored = json.load(open(os.path.join(C.LAT, "iso_rmse.json")))
    for k, v in stored.items():
        rep = IRE.iso_compare(v["tracq"], v["zfp"])
        same = len(rep) == len(v["iso"]) and all(abs(a["advantage"] - b["advantage"]) <= 1e-12 * b["advantage"]
                                                  for a, b in zip(rep, v["iso"]))
        mr = MR.matched(v["tracq"], v["zfp"], "loglog")
        out["selfcheck_stored_fig15"][k] = {
            "iso_compare_reproduces_stored_iso": bool(same),
            "stored_median": float(np.median([r["advantage"] for r in v["iso"]])),
            "matched_rmse_loglog_median": mr.get("median"), "matched_rmse_loglog_min": mr.get("min"),
            "matched_rmse_loglog_max": mr.get("max"), "dropped": mr["dropped_nonincreasing"]}
    for name in NAMES:
        cv, src = curves_for(name)
        sel = {s: {k: f(v) for k, v in cv.items()} for s, f in (("pareto", select_pareto), ("monotone", select_monotone))}
        d = {"curve_sources": src, "points_dropped_by_selection": {s: {k: v[1] for k, v in sel[s].items()} for s in sel},
             "pairs": {}}
        for tq in ("tracq_fast", "tracq_archival"):
            for comp in COMPETITORS:
                pr = {}
                for s in ("pareto", "monotone"):
                    for m in ("loglog", "semilog"):
                        pr[f"{s}_{m}"] = iso_pair(sel[s][tq][0], sel[s][comp][0], m)
                # competitor bytes / TRACQ bytes at the RMSE TRACQ itself reaches at eps 1e-2, 1e-3, 1e-4
                # (competitor Pareto curve interpolated loglog at that RMSE; None outside its span)
                tqj = json.load(open(os.path.join(OUT, f"tracq_{name}.json")))
                part = "fast" if tq == "tracq_fast" else "archival"
                oc = sel["pareto"][comp][0]
                at = {}
                for e in C.MATCHED_EPS:
                    mp = tqj[part]["matched"][f"{e:g}"]
                    if oc[0][0] <= mp["rmse"] <= oc[-1][0]:
                        rc = float(MR._interp(oc, np.array([mp["rmse"]]), "loglog")[0])
                        at[f"{e:g}"] = {"tracq_rmse": mp["rmse"], "tracq_ratio": mp["ratio"], "other_ratio": rc,
                                        "other_over_tracq": rc / mp["ratio"]}
                    else:
                        at[f"{e:g}"] = {"tracq_rmse": mp["rmse"], "other_over_tracq": None,
                                        "note": "TRACQ RMSE outside the competitor curve's RMSE span"}
                pr["at_tracq_matched_rmse_pareto_loglog"] = at
                d["pairs"][f"{comp}_over_{tq}"] = pr
                ll, mo = pr["pareto_loglog"], pr["monotone_loglog"]
                if ll.get("overlap"):
                    print(f"{name:24s} {comp:23s}/{tq:14s} pareto-loglog median {ll['median']:.3f} ({ll['min']:.3f}-"
                          f"{ll['max']:.3f}) {ll['overlap_decades']:.2f} dec | monotone {mo.get('median', float('nan')):.3f}",
                          flush=True)
                else:
                    print(f"{name:24s} {comp:23s}/{tq:14s} no overlap", flush=True)
        d["matched_bound"] = matched_table(name)
        out["datasets"][name] = d
    dump(out, "iso_summary.json")


# ----------------------------------------------------------------------------
# figures
# ----------------------------------------------------------------------------

def stage_fig():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    style = {"tracq_fast": ("TRACQ-Fast (p1, zstd 1)", "C0", "-", "o"),
             "tracq_archival": ("TRACQ archival (bank, zstd 19)", "C0", "--", "s"),
             "pc_zfp_range": ("per-channel 1D ZFP, tol = e x range", "C1", "-", "^"),
             "pc_zfp_uniform": ("per-channel 1D ZFP, one tol", "C1", ":", "v"),
             "pc_sz3_range_payload": ("per-channel 1D SZ3, tol = e x range (payload)", "C2", "-", "^"),
             "pc_sz3_uniform_payload": ("per-channel 1D SZ3, one tol (payload)", "C2", ":", "v"),
             "wa_zfp": ("whole-array 2D ZFP", "C3", "-.", "x"),
             "wa_sz3_payload": ("whole-array 2D SZ3 (payload)", "C4", "-.", "+")}
    for name in NAMES:
        cv, _ = curves_for(name)
        mt = matched_table(name)
        fig, ax = plt.subplots(figsize=(8, 5.5))
        for key, (lab, col, ls, mk) in style.items():
            pts = sorted([(1 / p["ratio"], p["rmse"]) for p in cv[key] if p["rmse"] > 0])
            ax.plot([a for a, _ in pts], [b for _, b in pts], ls=ls, color=col, marker=mk, ms=3, lw=1.2, label=lab)
        mk = {"tracq_fast": ("C0", "o"), "tracq_archival": ("C0", "s"), "pc_zfp": ("C1", "^"),
              "pc_sz3": ("C2", "^"), "wa_zfp": ("C3", "x"), "wa_sz3": ("C4", "+")}
        for e, row in mt.items():
            for codec, (col, m) in mk.items():
                ax.plot(row[codec]["factor"], row[codec]["rmse"], m, color=col, ms=11, mfc="none", mew=1.6)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("compression factor (float64 bytes / encoded bytes)")
        ax.set_ylabel("global RMSE")
        ax.set_title(f"{name}: RD curves (large hollow markers = matched bound eps 1e-2, 1e-3, 1e-4)", fontsize=9)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=7, loc="lower right")
        fig.tight_layout()
        os.makedirs(OUT, exist_ok=True)
        p = os.path.join(OUT, f"rd_{name}.png")
        fig.savefig(p, dpi=130)
        plt.close(fig)
        print("saved", p, flush=True)


if __name__ == "__main__":
    stage = sys.argv[1]
    {"export": stage_export, "tracq": stage_tracq, "zfp": stage_zfp, "iso": stage_iso, "fig": stage_fig}[stage]()
