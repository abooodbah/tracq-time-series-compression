# -*- coding: utf-8 -*-
"""aggregate bound and accounting checks over every result JSON
in paper_results/lattice/revision/v14/A_RD; writes A_RD/checks.json.

  worst_matched        per codec, the largest worst_err_over_bound over all datasets
                       and the three matched eps, and whether any exceeds 1 + 1e-9
  own_tolerance        per sweep, the largest max|err| / tolerance the codec was given
                       (ZFP and SZ3 sweeps; TRACQ: max|err| / (eps x bound))
  zfp_header_share     per-channel ZFP at the matched points: header bytes / total
  sz3_file_overhead    per-channel SZ3 at the matched points: file bytes - payload bytes
Usage: PYTHONNOUSERSITE=1 python -X utf8 scripts/v14_rd_checks.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import v14_rd_common as C  # noqa: E402


def J(f):
    return json.load(open(os.path.join(C.OUTD, f), encoding="utf-8"))


def main():
    out = {"worst_matched": {}, "own_tolerance": {}, "zfp_header_share": {}, "sz3_file_overhead": {}}
    wm = {}
    for n in C.DATASETS:
        tq, zf, sz = J(f"tracq_{n}.json"), J(f"zfp_{n}.json"), J(f"sz3_{n}.json")
        for e in ("0.01", "0.001", "0.0001"):
            for codec, p in (("tracq_fast", tq["fast"]["matched"][e]), ("tracq_archival", tq["archival"]["matched"][e]),
                             ("pc_zfp", zf["matched"][e]["pc_zfp"]), ("wa_zfp", zf["matched"][e]["wa_zfp"]),
                             ("pc_sz3", sz["matched"][e]["pc_sz3"]), ("wa_sz3", sz["matched"][e]["wa_sz3"])):
                w = wm.setdefault(codec, {"max_worst": 0.0, "where": None, "any_fail": False})
                if p["worst_err_over_bound"] > w["max_worst"]:
                    w["max_worst"], w["where"] = p["worst_err_over_bound"], f"{n} eps {e}"
                w["any_fail"] |= not p["bound_ok"]
            pc = zf["matched"][e]["pc_zfp"]
            out["zfp_header_share"][f"{n} eps {e}"] = (pc["bytes"] - pc["bytes_no_header"]) / pc["bytes"]
            ps = sz["matched"][e]["pc_sz3"]
            out["sz3_file_overhead"][f"{n} eps {e}"] = {"file_minus_payload_bytes": ps["file_bytes"] - ps["bytes"],
                                                        "share_of_file": (ps["file_bytes"] - ps["bytes"]) / ps["file_bytes"]}
        ot = {}
        ot["tracq_fast"] = max(p["worst_err_over_bound"] for p in tq["fast"]["points"])
        if "points" in tq["archival"]:
            ot["tracq_archival"] = max(p["worst_err_over_bound"] for p in tq["archival"]["points"])
        ot["pc_zfp_range"] = max(p["worst_err_over_bound"] for p in zf["pc_range"]["points"])
        ot["pc_zfp_uniform"] = max(p["max_err"] / p["tol"] for p in zf["pc_uniform"]["points"])
        if "points" in zf["wa"]:
            ot["wa_zfp"] = max(p["max_err"] / p["tol"] for p in zf["wa"]["points"])
        ot["pc_sz3_range"] = max(p["worst_err_over_sz3_tol"] for p in sz["pc_range"]["points"])
        ot["pc_sz3_uniform"] = max(p["worst_err_over_sz3_tol"] for p in sz["pc_uniform"]["points"])
        if "points" in sz["wa"]:
            ot["wa_sz3"] = max(p["worst_err_over_sz3_tol"] for p in sz["wa"]["points"])
        out["own_tolerance"][n] = ot
    out["worst_matched"] = wm
    # matched-bound points where a competitor's factor (SZ3: payload) exceeds TRACQ's
    iso = J("iso_summary.json")
    wins = []
    for n in C.DATASETS:
        for e, row in iso["datasets"][n]["matched_bound"].items():
            for t in ("tracq_fast", "tracq_archival"):
                for c in ("pc_zfp", "wa_zfp", "pc_sz3", "wa_sz3"):
                    if row[c]["factor"] > row[t]["factor"]:
                        wins.append({"dataset": n, "eps": e, "tracq": t, "competitor": c,
                                     "competitor_factor": row[c]["factor"], "tracq_factor": row[t]["factor"]})
    out["matched_bound_competitor_factor_above_tracq"] = wins
    # the WSL (SZ3) runs read the same arrays as the Windows export
    ds = J("datasets.json")
    out["sz3_input_sha256_equals_export"] = {n: J(f"sz3_{n}.json")["sha256"] == ds[n]["sha256"] for n in C.DATASETS}
    import importlib.metadata as md
    out["versions_windows"] = {k: md.version(k) for k in ("zfpy", "zstandard", "numpy", "pandas")}
    out["versions_wsl_sz3"] = J(f"sz3_{C.DATASETS[0]}.json")["versions"]
    out["zfp_header_share_max"] = max(out["zfp_header_share"].values())
    out["sz3_file_overhead_share_range"] = [min(v["share_of_file"] for v in out["sz3_file_overhead"].values()),
                                            max(v["share_of_file"] for v in out["sz3_file_overhead"].values())]
    p = os.path.join(C.OUTD, "checks.json")
    json.dump(out, open(p, "w", encoding="utf-8"), indent=1)
    print(json.dumps({k: out[k] for k in ("worst_matched", "own_tolerance", "zfp_header_share_max",
                                          "sz3_file_overhead_share_range")}, indent=1))
    print("saved", p)


if __name__ == "__main__":
    main()
