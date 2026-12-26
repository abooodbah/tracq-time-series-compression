# -*- coding: utf-8 -*-
"""flat table and derived checks from png_escape.json (no new measurement).

Writes, next to png_escape.json:
  png_escape_table.csv   one row per (input, config, eps)
  png_escape_checks.json
     - PNG/container ratio ranges per input group and per config, with where each extreme occurs
     - entries outside the old supplement range 0.22-1.64
     - png_plus_sidecar_over_container = (png_bytes + sidecar_alone_zstd_bytes) / container_bytes,
       i.e. the PNG view plus the escape dictionary compressed alone at the same Zstandard
       level, a view that could be decoded completely
     - Section VI-C of the paper check: entries where the header + escape dictionary marginal share >= 1.0%
     - escape rate and marginal escape byte share per eps (min / max over inputs) per config
Usage: python scripts/v14_png_escape_tables.py
       python scripts/v14_png_escape_tables.py --mode rel [--outdir DIR]

--mode rel: reads png_escape_rel.json and header_share_rel.json in
--outdir (default v14/B_REL) and writes png_escape_rel_table.csv and
png_escape_rel_checks.json there, with a few rel-only keys (bound ratio counts, direct
[290] shares per config and eps). --outdir in abs mode reads from and writes to that
directory. The default (abs, no --outdir) is unchanged.
"""

import argparse
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import v14_png_escape as V  # noqa: E402

SRC = os.path.join(V.OUT_DIR, "png_escape.json")
COLS = ["input", "config", "predictors", "zstd_level", "eps", "n_vars", "n_windows", "raw_bytes", "container_bytes",
        "factor", "png_bytes", "png_over_container", "png_text_bytes", "png_text_share_of_png", "header_json_bytes",
        "n_resid", "n_esc", "esc_rate", "max_var_esc_rate", "n_vars_with_escapes",
        "esc_share_marginal", "esc_share_alone_zstd_over_container", "esc_share_raw12_over_container",
        "hdr_share_marginal", "hdr_plus_esc_share_marginal", "png_plus_sidecar_over_container", "max_err_over_bound"]
# rel mode only: the direct (standalone) header and header + dictionary shares joined from header_share_rel.json
REL_EXTRA_COLS = ["hdr_alone_share", "hdr_plus_esc_alone_share", "hdr_alone_plus_esc_marginal"]


def rng(rows, key):
    lo = min(rows, key=lambda r: r[key])
    hi = max(rows, key=lambda r: r[key])
    return {"min": lo[key], "min_at": f"{lo['input']} {lo['config']} eps {lo['eps']:g}",
            "max": hi[key], "max_at": f"{hi['input']} {hi['config']} eps {hi['eps']:g}", "n": len(rows)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("abs", "rel"), default="abs")
    ap.add_argument("--outdir", default=None)
    args = ap.parse_args()
    mode = args.mode
    outdir = args.outdir or (V.OUT_DIR if mode == "abs" else V.REL_OUT_DIR)
    if mode == "rel" and os.path.abspath(outdir) == os.path.abspath(V.OUT_DIR):
        raise SystemExit("rel mode must not write into the linear item B folder")
    if mode == "abs":
        src = SRC if args.outdir is None else os.path.join(outdir, "png_escape.json")
        table_name, checks_name, hs_name = "png_escape_table.csv", "png_escape_checks.json", "header_share.json"
        src_label = "paper_results/lattice/revision/v14/B_PNG_ESC_MEM/png_escape.json"
        hs_label = "paper_results/lattice/revision/v14/B_PNG_ESC_MEM/header_share.json"
    else:
        src = os.path.join(outdir, "png_escape_rel.json")
        table_name, checks_name, hs_name = "png_escape_rel_table.csv", "png_escape_rel_checks.json", "header_share_rel.json"
        lab = os.path.relpath(outdir, V.REPO).replace("\\", "/")
        src_label = f"{lab}/png_escape_rel.json"
        hs_label = f"{lab}/header_share_rel.json"

    d = json.load(open(src))
    rows = []
    for inp, res in d["results"].items():
        for k, r in res.items():
            if k.startswith("_"):
                continue
            row = dict(r)
            row["input"] = inp
            row["png_plus_sidecar_over_container"] = (r["png_bytes"] + r["sidecar_alone_zstd_bytes"]) / r["container_bytes"]
            rows.append(row)

    hp = os.path.join(outdir, hs_name)
    hs = json.load(open(hp)) if os.path.exists(hp) else None
    cols = COLS
    if mode == "rel":
        cols = COLS + REL_EXTRA_COLS
        if hs is not None:
            for row in rows:
                h = hs["inputs"].get(row["input"], {}).get(f"{row['config']}_eps{row['eps']:g}")
                if h is not None:
                    row["hdr_alone_share"] = h["hdr_alone_share"]
                    row["hdr_plus_esc_alone_share"] = h["hdr_plus_esc_alone_share"]
                    # second [290] measure: header alone + marginal escape share (the dictionary
                    # compressed alone can exceed its in-frame cost, see esc_alone_over_container_gt_1)
                    row["hdr_alone_plus_esc_marginal"] = h["hdr_alone_share"] + row["esc_share_marginal"]
    with open(os.path.join(outdir, table_name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)

    groups = {
        "uci_5000": lambda r: r["input"].startswith("uci_") and r["input"].endswith("_5000"),
        "uci_full": lambda r: r["input"].startswith("uci_") and r["input"].endswith("_full"),
        "metropt3_full": lambda r: r["input"] == "metropt3_full",
        "metropt3_w10000": lambda r: r["input"] == "metropt3_w10000",
        "traffic_solar": lambda r: r["input"].startswith(("traffic", "solar")),
        "all": lambda r: True,
    }
    checks = {"source": src_label,
              "n_entries": len(rows), "png_over_container": {}, "png_plus_sidecar_over_container": {}}
    for g, f in groups.items():
        sub = [r for r in rows if f(r)]
        if not sub:
            continue
        checks["png_over_container"][g] = {"all_configs": rng(sub, "png_over_container")}
        checks["png_plus_sidecar_over_container"][g] = rng(sub, "png_plus_sidecar_over_container")
        for c in V.CONFIGS:
            s2 = [r for r in sub if r["config"] == c]
            if s2:
                checks["png_over_container"][g][c] = rng(s2, "png_over_container")
    outside = [r for r in rows if r["png_over_container"] < 0.22 or r["png_over_container"] > 1.64]
    checks["outside_0.22_1.64"] = [{"input": r["input"], "config": r["config"], "eps": r["eps"],
                                    "png_over_container": r["png_over_container"]} for r in outside]
    checks["png_smaller_than_container"] = {"n": sum(r["png_over_container"] < 1 for r in rows), "of": len(rows)}
    checks["png_smaller_than_container_when_no_escapes"] = {
        "n": sum(r["png_over_container"] < 1 for r in rows if r["n_esc"] == 0),
        "of": sum(1 for r in rows if r["n_esc"] == 0)}
    over = [r for r in rows if r["hdr_plus_esc_share_marginal"] >= 0.01]
    checks["paper_290_hdr_plus_esc_ge_1pct"] = {
        "n": len(over), "of": len(rows),
        "n_by_eps": {f"{e:g}": sum(1 for r in over if r["eps"] == e) for e in V.EPS},
        "of_by_eps": {f"{e:g}": sum(1 for r in rows if r["eps"] == e) for e in V.EPS}}
    by = {}
    for c in V.CONFIGS:
        for e in V.EPS:
            sub = [r for r in rows if r["config"] == c and r["eps"] == e]
            if sub:
                by[f"{c} eps {e:g}"] = {"esc_rate": rng(sub, "esc_rate"),
                                        "esc_share_marginal": rng(sub, "esc_share_marginal"),
                                        "esc_share_alone_zstd_over_container": rng(sub, "esc_share_alone_zstd_over_container"),
                                        "hdr_plus_esc_share_marginal": rng(sub, "hdr_plus_esc_share_marginal"),
                                        "hdr_share_marginal": rng(sub, "hdr_share_marginal")}
    checks["escape_by_config_eps"] = by
    checks["max_err_over_bound_max"] = max(r["max_err_over_bound"] for r in rows)

    # extra keys cited by the report
    paper_inputs = [r for r in rows if (r["input"].startswith("uci_") and r["input"].endswith("_5000"))
                    or r["input"] in ("metropt3_w10000", "traffic_last10000", "solar_last10000")]
    checks["png_over_container_paper_inputs"] = {
        "inputs": "uci_*_5000, metropt3_w10000, traffic_last10000, solar_last10000",
        **rng(paper_inputs, "png_over_container")}
    checks["png_text_share_of_png"] = {"all": rng(rows, "png_text_share_of_png"),
                                       "traffic_last10000": rng([r for r in rows if r["input"] == "traffic_last10000"],
                                                                "png_text_share_of_png"),
                                       "traffic_last10000_png_text_bytes": rng(
                                           [r for r in rows if r["input"] == "traffic_last10000"], "png_text_bytes")}
    for r in rows:
        r["esc_share_gap_marginal_vs_alone"] = abs(r["esc_share_marginal"] - r["esc_share_alone_zstd_over_container"])
    checks["esc_share_gap_marginal_vs_alone"] = rng(rows, "esc_share_gap_marginal_vs_alone")
    wrows = [r for r in rows if r["input"] == "metropt3_w10000"]
    lo = min(wrows, key=lambda r: r["per_window_png_over_container_min"])
    hi = max(wrows, key=lambda r: r["per_window_png_over_container_max"])
    checks["metropt3_w10000_single_window_png_over_container"] = {
        "min": lo["per_window_png_over_container_min"], "min_at": f"{lo['config']} eps {lo['eps']:g}",
        "max": hi["per_window_png_over_container_max"], "max_at": f"{hi['config']} eps {hi['eps']:g}",
        "n_windows": lo["n_windows"],
        "zero_escape_entries_with_a_window_below_1": [
            f"{r['config']} eps {r['eps']:g} (window min {r['per_window_png_over_container_min']:.3f})"
            for r in wrows if r["n_esc"] == 0 and r["per_window_png_over_container_min"] < 1]}

    checks["air_quality_minus200_cells"] = {
        "uci_air_quality_5000": int((V.load_uci_5000("uci_air_quality") == -200).sum()),
        "uci_air_quality_full": int((V.load_uci_full("uci_air_quality") == -200).sum()),
        "note": "cells equal to the dataset's -200 missing-value code in the encoder input"}


    # direct (standalone-compressed) header and escape-dictionary shares, from header_share.json
    if hs is not None:
        hrows = []
        for inp, v in hs["inputs"].items():
            for k, r in v.items():
                rr = dict(r)
                rr["input"] = inp
                rr["config"] = k.rsplit("_eps", 1)[0]
                rr["eps"] = float(k.rsplit("_eps", 1)[1])
                hrows.append(rr)
        direct = {"source": hs_label,
                  "n_hdr_plus_esc_alone_ge_1pct_by_eps": {}, "of_by_eps": {}, "hdr_alone_share_by_group": {},
                  "pad_test": hs["summary"]}
        for e in V.EPS:
            sub = [r for r in hrows if r["eps"] == e]
            direct["n_hdr_plus_esc_alone_ge_1pct_by_eps"][f"{e:g}"] = sum(r["hdr_plus_esc_alone_share"] >= 0.01 for r in sub)
            direct["of_by_eps"][f"{e:g}"] = len(sub)
        for g, f in groups.items():
            sub = [r for r in hrows if f(r)]
            if sub:
                direct["hdr_alone_share_by_group"][g] = rng(sub, "hdr_alone_share")
        sub = [r for r in hrows if r["eps"] == 0.01]
        direct["eps0.01_hdr_alone_ge_1pct"] = sorted({r["input"] for r in sub if r["hdr_alone_share"] >= 0.01})
        direct["eps0.01_hdr_alone_lt_1pct"] = sorted({r["input"] for r in sub if r["hdr_alone_share"] < 0.01})
        for e in V.EPS:
            s2 = [r for r in hrows if r["eps"] == e]
            direct[f"hdr_plus_esc_alone_share_eps{e:g}"] = rng(s2, "hdr_plus_esc_alone_share")
        if mode == "rel":
            # rel only: per config and eps, and the entries below 1%
            direct["hdr_plus_esc_alone_share_by_config_eps"] = {}
            direct["hdr_alone_share_by_config_eps"] = {}
            for c in V.CONFIGS:
                for e in V.EPS:
                    s2 = [r for r in hrows if r["config"] == c and r["eps"] == e]
                    if s2:
                        direct["hdr_plus_esc_alone_share_by_config_eps"][f"{c} eps {e:g}"] = rng(s2, "hdr_plus_esc_alone_share")
                        direct["hdr_alone_share_by_config_eps"][f"{c} eps {e:g}"] = rng(s2, "hdr_alone_share")
            direct["entries_below_1pct"] = sorted(
                f"{r['input']} {r['config']} eps {r['eps']:g} ({r['hdr_plus_esc_alone_share']:.5f})"
                for r in hrows if r["hdr_plus_esc_alone_share"] < 0.01)
        checks["paper_290_direct"] = direct

    if mode == "rel":
        # rel only: bound ratio (|x_hat - x| / (eps (|x| + s_i))) and escape counts by eps over all configs
        checks["max_err_over_bound_rel"] = {
            "definition": "max over samples of |x_hat - x| / (eps (|x| + s_i)), s_i from header['s']",
            **rng(rows, "max_err_over_bound"),
            "n_entries_above_1": sum(r["max_err_over_bound"] > 1 for r in rows),
            "s_header_equals_rule_all": all(r.get("s_header_equals_rule") for r in rows)}
        checks["entries_with_zero_escapes"] = {
            "n": sum(r["n_esc"] == 0 for r in rows), "of": len(rows),
            "n_by_eps": {f"{e:g}": sum(1 for r in rows if r["eps"] == e and r["n_esc"] == 0) for e in V.EPS}}
        checks["esc_rate_by_eps_all_configs"] = {f"{e:g}": rng([r for r in rows if r["eps"] == e], "esc_rate")
                                                 for e in V.EPS}
        checks["esc_share_marginal_by_eps_all_configs"] = {
            f"{e:g}": rng([r for r in rows if r["eps"] == e], "esc_share_marginal") for e in V.EPS}
        checks["esc_share_alone_by_eps_all_configs"] = {
            f"{e:g}": rng([r for r in rows if r["eps"] == e], "esc_share_alone_zstd_over_container") for e in V.EPS}
        checks["esc_alone_over_container_gt_1"] = [
            f"{r['input']} {r['config']} eps {r['eps']:g} ({r['esc_share_alone_zstd_over_container']:.4f})"
            for r in rows if r["esc_share_alone_zstd_over_container"] > 1]
        if all("hdr_alone_plus_esc_marginal" in r for r in rows):
            checks["paper_290_hdr_alone_plus_esc_marginal"] = {
                "definition": "hdr_alone_share (header_share_rel.json) + esc_share_marginal (png_escape_rel.json)",
                "n_ge_1pct_by_eps": {f"{e:g}": sum(r["hdr_alone_plus_esc_marginal"] >= 0.01 for r in rows if r["eps"] == e)
                                     for e in V.EPS},
                "of_by_eps": {f"{e:g}": sum(1 for r in rows if r["eps"] == e) for e in V.EPS},
                **{f"eps{e:g}": rng([r for r in rows if r["eps"] == e], "hdr_alone_plus_esc_marginal") for e in V.EPS},
                "by_config_eps": {f"{c} eps {e:g}": rng([r for r in rows if r["eps"] == e and r["config"] == c],
                                                        "hdr_alone_plus_esc_marginal")
                                  for c in V.CONFIGS for e in V.EPS}}

    with open(os.path.join(outdir, checks_name), "w") as f:
        json.dump(checks, f, indent=1)
    print(json.dumps({k: checks[k] for k in ("png_smaller_than_container", "paper_290_hdr_plus_esc_ge_1pct",
                                              "max_err_over_bound_max")}, indent=1))
    for g, v in checks["png_over_container"].items():
        print(g, {c: (round(x["min"], 3), x["min_at"], round(x["max"], 3), x["max_at"]) for c, x in v.items()})
    print("outside 0.22-1.64:", [(r["input"], r["config"], r["eps"], round(r["png_over_container"], 3)) for r in outside])


if __name__ == "__main__":
    main()
