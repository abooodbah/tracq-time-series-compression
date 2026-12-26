# -*- coding: utf-8 -*-
"""per-variable escape rates for the P1 predictor.

For P1 the grid is exactly diff(round(x / q)) per window, so the escape pattern can be
computed without packing. This script

  * recomputes the P1 escape count for every input and tolerance and checks it equals
    n_esc of the fast_p1_z1 entries in png_escape.json (cross-check of the main run);
  * records the escape rate of every variable (P1 only; the predictor bank changes which
    residuals escape, see png_escape.json for its totals);
  * for UCI Air Quality, counts escapes at a transition into or out of the dataset's -200
    missing-value code (exactly one of x[t-1], x[t] equals -200).

Inputs and loaders are those of scripts/v14_png_escape.py.
Usage: python scripts/v14_escape_per_var.py
       python scripts/v14_escape_per_var.py --mode rel [--outdir DIR] [only_inputs_csv out_json]

--mode rel: the lattice is round(asinh(x / s_i) / q) with
q = 2 ln(1+eps) and s_i from the encoder's own rule (per window), computed with the same
expressions as lattice.encode (lattice._derive_steps, lattice._forward_transform). The
cross-check reads png_escape_rel.json; the output is escape_per_var_rel.json in --outdir
(default v14/B_REL). In rel mode each record also counts escapes at a sign change
(sign(x[t-1]) != sign(x[t]), zero counted as its own sign). The default (abs) is unchanged.
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import v14_png_escape as V  # noqa: E402
from tracq import lattice  # noqa: E402

OUT = os.path.join(V.OUT_DIR, "escape_per_var.json")


def var_names(name, n):
    raw = os.path.join(V.REPO, "data", "raw")
    if name.startswith("uci_air_quality"):
        cols = pd.read_csv(os.path.join(raw, "AirQualityUCI.csv"), sep=";", nrows=1).columns
        return [c for c in cols if not c.startswith("Unnamed") and c not in ("Date", "Time")]
    if name.startswith("uci_appliances_energy"):
        cols = pd.read_csv(os.path.join(raw, "energydata_complete.csv"), nrows=1).columns
        return [c for c in cols if c != "date"]
    if name.startswith("uci_metro_traffic"):
        return ["temp", "rain_1h", "snow_1h", "clouds_all", "traffic_volume"]
    if name.startswith("metropt3"):
        df = pd.read_csv(os.path.join(raw, "metropt3", "MetroPT3(AirCompressor).csv"), nrows=5)
        df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
        return list(df.select_dtypes(include=[np.number]).columns)
    return [f"ch{i}" for i in range(n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("only", nargs="?", default=None)
    ap.add_argument("out_json", nargs="?", default=None)
    ap.add_argument("--mode", choices=("abs", "rel"), default="abs")
    ap.add_argument("--outdir", default=None)
    args = ap.parse_args()
    mode = args.mode
    outdir = args.outdir or (V.OUT_DIR if mode == "abs" else V.REL_OUT_DIR)
    if mode == "rel" and os.path.abspath(outdir) == os.path.abspath(V.OUT_DIR):
        raise SystemExit("rel mode must not write into the linear item B folder")
    main_name = "png_escape.json" if mode == "abs" else "png_escape_rel.json"
    default_out = (OUT if (mode == "abs" and args.outdir is None)
                   else os.path.join(outdir, "escape_per_var.json" if mode == "abs" else "escape_per_var_rel.json"))

    main_json = json.load(open(os.path.join(outdir, main_name)))
    out = {"script": "scripts/v14_escape_per_var.py", "predictor": "P1 only", "rmax": lattice.RMAX, "inputs": {}}
    if mode == "rel":
        out["mode"] = "rel"
        out["command"] = " ".join(sys.argv)
    only = set(args.only.split(",")) if args.only else None
    if only is None:
        out_path = default_out
    else:
        if not args.out_json:
            raise SystemExit("give out_json when only_inputs_csv is given")
        out_path = args.out_json
    for name, loader, win in V.inputs(only):
        x = loader()
        n_vars, n_time = x.shape
        names = var_names(name, n_vars)
        assert len(names) == n_vars, (name, len(names), n_vars)
        wins = [x] if not win else [np.ascontiguousarray(x[:, s:s + win]) for s in range(0, n_time, win)]
        rec = {"shape": [n_vars, n_time], "window": win, "var_names": names, "eps": {}}
        for eps in V.EPS:
            esc = np.zeros(n_vars, dtype=np.int64)
            n_per_var = 0
            sentinel = 0
            signchg = 0
            for w in wins:
                if mode == "rel":
                    s_rel = V.rel_scale_rule(w)
                    q = lattice._derive_steps(w, "rel", eps, s_rel)
                    m = np.round(lattice._forward_transform(w, "rel", s_rel) / q[:, None]).astype(np.int64)
                else:
                    q = lattice._derive_steps(w, "abs", eps, np.ones(n_vars))
                    m = np.round(w / q[:, None]).astype(np.int64)
                e = np.abs(np.diff(m, axis=1)) > lattice.RMAX
                esc += e.sum(axis=1)
                n_per_var += e.shape[1]
                if name.startswith("uci_air_quality"):
                    s = w == -200
                    sentinel += int((e & (s[:, 1:] ^ s[:, :-1])).sum())
                if mode == "rel":
                    sg = np.sign(w)
                    signchg += int((e & (sg[:, 1:] != sg[:, :-1])).sum())
            total = int(esc.sum())
            stored = main_json["results"].get(name, {}).get(f"fast_p1_z1_eps{eps:g}", {}).get("n_esc")
            rate = esc / n_per_var
            order = np.argsort(-rate)
            r = {"n_esc": total, "n_resid": int(n_per_var * n_vars), "esc_rate": total / (n_per_var * n_vars),
                 "matches_png_escape_json": (stored == total) if stored is not None else None,
                 "per_var_rate": {names[i]: float(rate[i]) for i in range(n_vars)},
                 "n_vars_with_escapes": int((esc > 0).sum()),
                 "top5": [[names[i], float(rate[i]), int(esc[i])] for i in order[:5]]}
            if total:
                r["top3_share_of_escapes"] = float(esc[order[:3]].sum() / total)
            if name.startswith("uci_air_quality"):
                r["esc_at_minus200_transition"] = sentinel
                r["esc_at_minus200_transition_share"] = sentinel / total if total else None
            if mode == "rel":
                r["esc_at_sign_change"] = signchg
                r["esc_at_sign_change_share"] = signchg / total if total else None
                if stored is not None:
                    st_pv = main_json["results"][name][f"fast_p1_z1_eps{eps:g}"].get("esc_per_var")
                    r["per_var_counts_match_png_escape_rel_json"] = (
                        None if st_pv is None else bool(list(map(int, esc)) == list(map(int, st_pv))))
            rec["eps"][f"{eps:g}"] = r
            print(name, eps, total, r["esc_rate"], "match", r["matches_png_escape_json"], r["top5"][:3], flush=True)
        out["inputs"][name] = rec
        with open(out_path, "w") as f:
            json.dump(out, f, indent=1)
        del x
    print("written", out_path)


if __name__ == "__main__":
    main()
