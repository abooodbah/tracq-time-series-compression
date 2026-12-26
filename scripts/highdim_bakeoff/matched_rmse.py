# -*- coding: utf-8 -*-
"""Matched-RMSE size ratios (SZ3/TRACQ, ZFP/TRACQ) for the high-dimensional datasets.

Method:

  * the grid of iso_rmse_experiment.iso_compare: the overlap of the TRACQ curve and
    the competitor curve in measured RMSE, 12 log-spaced points between
    1.001 x lower end and 0.999 x upper end, computed separately per competitor;
  * the size ratio of each codec interpolated LINEARLY against log10(RMSE)
    ("semilog"); iso_compare itself interpolates log ratio against log RMSE
    ("loglog"), which gives SZ3 0.555 (0.195-0.850), not 0.18 at the low end.

`selftest` asserts that the semilog method reproduces six reference values on
electricity_rd_tracq.json, electricity_rd_zfp.json and electricity_sz3.json.
The Electricity set is not in the paper and those two files are not in this repository.

Usage:
  python -I matched_rmse.py selftest
  python -I matched_rmse.py compare NAME TRACQ.json ZFP.json SZ3.json OUT.json
(JSON files: TRACQ and ZFP as written by electricity_rd.py / run_dataset.py, keys
"tracq" and "zfp"; SZ3 as written by electricity_sz3_wsl.py / sz3_wsl.py, key "sz3".)
"""
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REV = os.path.join(REPO, "paper_results", "lattice", "revision")
N_GRID = 12
PUBLISHED = {"zfp": (0.93, 0.74, 1.12), "sz3": (0.55, 0.18, 0.85)}


def curve(points):
    """(rmse, ratio) sorted by rmse, rmse > 0, as iso_compare. Walking the sweep in
    tolerance order, a point whose RMSE does not exceed every RMSE before it is
    dropped: past the data range a looser tolerance returns a flat reconstruction
    whose RMSE stops rising or falls back. This keeps np.interp on a strictly
    increasing x. On Electricity nothing is dropped (selftest asserts it)."""
    key = "eps" if "eps" in points[0] else "tol"
    out, dropped, top = [], 0, -np.inf
    for p in sorted(points, key=lambda q: q[key]):
        if p["rmse"] <= 0:
            continue
        if p["rmse"] <= top:
            dropped += 1
            continue
        top = p["rmse"]
        out.append((p["rmse"], p["ratio"]))
    return sorted(out), dropped


def _interp(c, x, method):
    xs = np.log10([a for a, _ in c])
    ys = np.array([b for _, b in c])
    if method == "semilog":
        return np.interp(np.log10(x), xs, ys)
    return 10 ** np.interp(np.log10(x), xs, np.log10(ys))


def matched(tr_points, other_points, method="semilog", n_grid=N_GRID):
    t, dt = curve(tr_points)
    o, do = curve(other_points)
    lo = max(t[0][0], o[0][0])
    hi = min(t[-1][0], o[-1][0])
    res = {"method": method, "dropped_nonincreasing": {"tracq": dt, "other": do},
           "tracq_rmse_span": [t[0][0], t[-1][0]], "other_rmse_span": [o[0][0], o[-1][0]]}
    if not hi > lo:
        res.update({"overlap": None})
        return res
    grid = np.logspace(np.log10(lo * 1.001), np.log10(hi * 0.999), n_grid)
    r = _interp(o, grid, method) / _interp(t, grid, method)
    res.update({"overlap": [float(lo), float(hi)], "overlap_decades": float(np.log10(hi / lo)),
                "tracq_points_inside": int(sum(lo <= a <= hi for a, _ in t)),
                "other_points_inside": int(sum(lo <= a <= hi for a, _ in o)),
                "grid": grid.tolist(), "ratios": r.tolist(),
                "median": float(np.median(r)), "min": float(r.min()), "max": float(r.max())})
    return res


def common_interval(*curves_points):
    cs = [curve(p)[0] for p in curves_points]
    lo = max(c[0][0] for c in cs)
    hi = min(c[-1][0] for c in cs)
    return [float(lo), float(hi), float(np.log10(hi / lo))] if hi > lo else None


def compare(name, tr, zf, sz):
    out = {"dataset": name, "n_grid": N_GRID,
           "common_interval_all_three": common_interval(tr, zf, sz)}
    for codec, pts in (("zfp", zf), ("sz3", sz)):
        out[codec] = {m: matched(tr, pts, m) for m in ("semilog", "loglog")}
    return out


def fmt(m):
    if m.get("overlap") is None:
        return "no overlap"
    return (f"median {m['median']:.3f} ({m['min']:.3f} to {m['max']:.3f}) over RMSE "
            f"{m['overlap'][0]:.3g} to {m['overlap'][1]:.3g} ({m['overlap_decades']:.1f} decades, "
            f"{m['tracq_points_inside']} TRACQ / {m['other_points_inside']} other points inside)")


def load(path, key):
    return json.load(open(path, encoding="utf-8"))[key]


def selftest():
    tr = load(os.path.join(REV, "electricity_rd_tracq.json"), "tracq")
    zf = load(os.path.join(REV, "electricity_rd_zfp.json"), "zfp")
    sz = load(os.path.join(REV, "electricity_sz3.json"), "sz3")
    res = compare("electricity", tr, zf, sz)
    ok = True
    for codec in ("zfp", "sz3"):
        m = res[codec]["semilog"]
        got = (round(m["median"], 2), round(m["min"], 2), round(m["max"], 2))
        hit = got == PUBLISHED[codec] and m["dropped_nonincreasing"] == {"tracq": 0, "other": 0}
        ok &= hit
        print(f"{codec} semilog: {fmt(m)} -> rounded {got}, published {PUBLISHED[codec]}: "
              f"{'REPRODUCED' if hit else 'MISMATCH'}")
        print(f"{codec} loglog : {fmt(res[codec]['loglog'])}")
    print("common interval (TRACQ, ZFP, SZ3):", res["common_interval_all_three"])
    res["selftest_reproduced"] = bool(ok)
    return res, ok


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "selftest":
        res, ok = selftest()
        if len(sys.argv) > 2:
            json.dump(res, open(sys.argv[2], "w"), indent=1)
        sys.exit(0 if ok else 1)
    elif cmd == "compare":
        name, ftr, fzf, fsz, fout = sys.argv[2:7]
        res = compare(name, load(ftr, "tracq"), load(fzf, "zfp"), load(fsz, "sz3"))
        for codec in ("zfp", "sz3"):
            for m in ("semilog", "loglog"):
                print(f"{name} {codec} {m}: {fmt(res[codec][m])}")
        print("common interval (TRACQ, ZFP, SZ3):", res["common_interval_all_three"])
        json.dump(res, open(fout, "w"), indent=1)
