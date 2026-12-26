# -*- coding: utf-8 -*-
"""print the report tables straight from the result JSONs in
paper_results/lattice/revision/v14/A_RD (no numbers typed by hand).
Writes A_RD/tables.md.
Usage: PYTHONNOUSERSITE=1 python -X utf8 scripts/v14_rd_tables.py [--out DIR]
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import v14_rd_common as C  # noqa: E402

OUT = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else C.OUTD


def J(f):
    return json.load(open(os.path.join(OUT, f), encoding="utf-8"))


def main():
    L = []
    ds = J("datasets.json")
    iso = J("iso_summary.json")
    L.append("## Datasets (datasets.json)\n")
    L.append("| dataset | shape (channels x steps) | float64 MB | constant channels | min bound | first 5,000 steps equal stored 5k array |")
    L.append("|---|---|---|---|---|---|")
    for n in C.DATASETS:
        m = ds[n]
        L.append(f"| {n} | {m['shape'][0]} x {m['shape'][1]} | {m['float64_bytes'] / 1e6:.3f} | "
                 f"{m['constant_channels'] or 'none'} | {m['min_bound']:.6g} | {m.get('first5000_equal_uci5k', 'n/a')} |")

    codecs = [("tracq_fast", "TRACQ-Fast"), ("tracq_archival", "TRACQ arch."), ("pc_zfp", "pc ZFP"),
              ("wa_zfp", "2D ZFP"), ("pc_sz3", "pc SZ3"), ("wa_sz3", "2D SZ3")]
    L.append("\n## Matched bound: compression factor (iso_summary.json datasets.<name>.matched_bound.<eps>.<codec>.factor)\n")
    L.append("pc = per-channel 1D, tol_i = eps x bound_i; 2D = whole array at tol = min_i(eps x bound_i). "
             "SZ3 factors use payload bytes; the HDF5 file factor is in brackets.\n")
    L.append("| dataset | eps | " + " | ".join(c[1] for c in codecs) + " | 2D tol |")
    L.append("|---|---|" + "---|" * (len(codecs) + 1))
    for n in C.DATASETS:
        for e, row in iso["datasets"][n]["matched_bound"].items():
            cells = []
            for k, _ in codecs:
                s = f"{row[k]['factor']:.2f}"
                if "factor_file" in row[k]:
                    s += f" [{row[k]['factor_file']:.2f}]"
                cells.append(s)
            L.append(f"| {n} | {e} | " + " | ".join(cells) + f" | {row['wa_tol']:.4g} |")

    L.append("\n## Matched bound: global RMSE and worst max|err_i| / (eps x bound_i) (same keys: rmse, worst_err_over_bound)\n")
    L.append("| dataset | eps | " + " | ".join(c[1] for c in codecs) + " | all within bound |")
    L.append("|---|---|" + "---|" * (len(codecs) + 1))
    for n in C.DATASETS:
        for e, row in iso["datasets"][n]["matched_bound"].items():
            cells = [f"{row[k]['rmse']:.4g} / {row[k]['worst_err_over_bound']:.6f}" for k, _ in codecs]
            L.append(f"| {n} | {e} | " + " | ".join(cells) + f" | {row['all_bound_ok']} |")

    comps = [("pc_zfp_range", "pc ZFP, tol = e x bound"), ("pc_zfp_uniform", "pc ZFP, one tol"),
             ("pc_sz3_range_payload", "pc SZ3, tol = e x bound (payload)"), ("pc_sz3_uniform_payload", "pc SZ3, one tol (payload)"),
             ("pc_sz3_range_file", "pc SZ3, tol = e x bound (HDF5 file)"), ("pc_sz3_uniform_file", "pc SZ3, one tol (HDF5 file)"),
             ("wa_zfp", "2D ZFP"), ("wa_sz3_payload", "2D SZ3 (payload)"), ("wa_sz3_file", "2D SZ3 (HDF5 file)")]
    main_c = [("pc_zfp_range", "pc ZFP e x bound"), ("pc_zfp_uniform", "pc ZFP one tol"),
              ("pc_sz3_range_payload", "pc SZ3 e x bound"), ("pc_sz3_uniform_payload", "pc SZ3 one tol"),
              ("wa_zfp", "2D ZFP"), ("wa_sz3_payload", "2D SZ3 payload"), ("wa_sz3_file", "2D SZ3 file")]
    for t, tl in (("tracq_archival", "TRACQ archival"), ("tracq_fast", "TRACQ-Fast")):
        L.append(f"\n## Condensed: competitor bytes / {tl} bytes at matched global RMSE, pareto_loglog, median (min-max)\n")
        L.append("| dataset | " + " | ".join(c[1] for c in main_c) + " |")
        L.append("|---|" + "---|" * len(main_c))
        for n in C.DATASETS:
            cells = []
            for c, _ in main_c:
                r = iso["datasets"][n]["pairs"][f"{c}_over_{t}"]["pareto_loglog"]
                cells.append("no overlap" if r.get("overlap") is None else f"{r['median']:.3f} ({r['min']:.3f}-{r['max']:.3f})")
            L.append(f"| {n} | " + " | ".join(cells) + " |")
        L.append(f"\nSame medians under the other selection/interpolation choices (monotone_loglog / pareto_semilog):\n")
        L.append("| dataset | " + " | ".join(c[1] for c in main_c) + " |")
        L.append("|---|" + "---|" * len(main_c))
        for n in C.DATASETS:
            cells = []
            for c, _ in main_c:
                p = iso["datasets"][n]["pairs"][f"{c}_over_{t}"]
                cells.append(" / ".join("-" if p[s].get("overlap") is None else f"{p[s]['median']:.3f}"
                                        for s in ("monotone_loglog", "pareto_semilog")))
            L.append(f"| {n} | " + " | ".join(cells) + " |")

    for sel in ("pareto_loglog", "monotone_loglog", "pareto_semilog"):
        L.append(f"\n## Matched RMSE, selection/interpolation = {sel} "
                 f"(iso_summary.json datasets.<name>.pairs.<competitor>_over_<tracq>.{sel}: median, min, max, overlap_decades)\n")
        L.append("Competitor bytes / TRACQ bytes at equal global RMSE, 12-point grid over the overlap; above 1 = TRACQ smaller.\n")
        for n in C.DATASETS:
            L.append(f"\n**{n}**\n")
            L.append("| competitor | vs TRACQ-Fast: median (min-max), decades, grid pts < 1 | vs TRACQ archival: median (min-max), decades, grid pts < 1 |")
            L.append("|---|---|---|")
            for c, lab in comps:
                cells = []
                for t in ("tracq_fast", "tracq_archival"):
                    r = iso["datasets"][n]["pairs"][f"{c}_over_{t}"][sel]
                    if r.get("overlap") is None:
                        cells.append("no overlap")
                    else:
                        cells.append(f"{r['median']:.3f} ({r['min']:.3f}-{r['max']:.3f}), {r['overlap_decades']:.2f}, {r['n_grid_below_1']}")
                L.append(f"| {lab} | " + " | ".join(cells) + " |")

    L.append("\n## Competitor bytes / TRACQ bytes at the RMSE TRACQ reaches at eps 1e-2 / 1e-3 / 1e-4 "
             "(iso_summary.json datasets.<name>.pairs.<competitor>_over_<tracq>.at_tracq_matched_rmse_pareto_loglog.<eps>.other_over_tracq)\n")
    L.append("Competitor Pareto curve interpolated (log-log) at TRACQ's own global RMSE; TRACQ-Fast and archival have the same RMSE "
             "at a given eps, so the two columns differ only in TRACQ bytes. '-' = outside the competitor's RMSE span.\n")
    L.append("| dataset | competitor | vs TRACQ-Fast (1e-2 / 1e-3 / 1e-4) | vs TRACQ archival (1e-2 / 1e-3 / 1e-4) |")
    L.append("|---|---|---|---|")
    for n in C.DATASETS:
        for c, lab in comps:
            cells = []
            for t in ("tracq_fast", "tracq_archival"):
                at = iso["datasets"][n]["pairs"][f"{c}_over_{t}"]["at_tracq_matched_rmse_pareto_loglog"]
                cells.append(" / ".join("-" if at[e]["other_over_tracq"] is None else f"{at[e]['other_over_tracq']:.3f}"
                                        for e in ("0.01", "0.001", "0.0001")))
            L.append(f"| {n} | {lab} | " + " | ".join(cells) + " |")

    L.append("\n## Points dropped by the curve selection (iso_summary.json datasets.<name>.points_dropped_by_selection)\n")
    keys = list(iso["datasets"][C.DATASETS[0]]["points_dropped_by_selection"]["pareto"].keys())
    L.append("| dataset | selection | " + " | ".join(keys) + " |")
    L.append("|---|---|" + "---|" * len(keys))
    for n in C.DATASETS:
        for s in ("pareto", "monotone"):
            d = iso["datasets"][n]["points_dropped_by_selection"][s]
            L.append(f"| {n} | {s} | " + " | ".join(str(d[k]) for k in keys) + " |")

    L.append("\n## Anchors against stored curves\n")
    L.append("| dataset | check | result |")
    L.append("|---|---|---|")
    for n in C.DATASETS:
        tq = J(f"tracq_{n}.json")
        zf = J(f"zfp_{n}.json")
        sz = J(f"sz3_{n}.json")
        for e, p in tq["archival"]["matched"].items():
            a = p.get("anchor_per_channel_json")
            if a:
                L.append(f"| {n} | archival eps {e} vs per_channel.json factor | equal={a['factor_equal']}, rmse rel diff {a['rmse_rel_diff']:.2e} |")
        for a in tq["archival"].get("anchors_vs_stored_curve", []):
            L.append(f"| {n} | archival iso_rmse.json tracq[{a['index']}] | ratio equal={a['ratio_equal']}, rmse rel diff {a['rmse_rel_diff']:.2e} |")
        for a in zf["wa"].get("anchors_vs_stored_curve", []):
            L.append(f"| {n} | 2D ZFP iso_rmse.json zfp[{a['index']}] | ratio equal={a['ratio_equal']}, rmse rel diff {a['rmse_rel_diff']:.2e} |")
        for a in sz["wa"].get("anchors_vs_stored_curve", []):
            L.append(f"| {n} | 2D SZ3 sz3_dense/sz3_overhead [{a['index']}] | payload equal={a['payload_equal']}, file bytes {a['file_bytes']} vs {a['file_bytes_stored_sz3_overhead']}, "
                     f"file ratio {a['file_ratio']:.6g} vs {a['file_ratio_stored_sz3_dense']:.6g}, rmse rel diff {a['rmse_rel_diff']:.2e} |")
    L.append("\n## Self-check: stored Fig. 15 ZFP comparison (iso_summary.json selfcheck_stored_fig15)\n")
    for k, v in iso["selfcheck_stored_fig15"].items():
        L.append(f"- {k}: iso_compare reproduces stored iso = {v['iso_compare_reproduces_stored_iso']}; stored median "
                 f"{v['stored_median']:.4f}; matched_rmse loglog median {v['matched_rmse_loglog_median']:.4f}")
    p = os.path.join(OUT, "tables.md")
    open(p, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("saved", p)


if __name__ == "__main__":
    main()
