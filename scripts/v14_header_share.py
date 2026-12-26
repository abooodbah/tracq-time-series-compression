# -*- coding: utf-8 -*-
"""direct header cost and the noise floor of the repack (marginal) method.

1. Header alone. The header JSON is the first payload after the 20-byte length field in
   the single Zstandard frame (tracq/lattice.py _pack), so it is coded with no history.
   Its cost is measured as the header JSON compressed alone at the same Zstandard level
   (hdr_alone_zstd_bytes), plus the 20-byte length field. Summed over windows.
   share = (20 * n_windows + hdr_alone_zstd_bytes) / container_bytes (container from
   png_escape.json). Combined with the escape dictionary compressed alone
   (sidecar_alone_zstd_bytes in png_escape.json) this gives a direct estimate of the
   header + escape-dictionary share that Section VI-C of the paper bounds at 1.0%.
2. Noise floor. For the small inputs (UCI 5,000-step and full length) the same header,
   grid and dictionary are repacked with the header padded by 0..16 bytes; the spread of
   the container size over the 17 packs, divided by the container size, is the size change
   caused by a byte shift alone (Zstandard block and parse decisions), i.e. the noise floor
   of the marginal shares in png_escape.json.

Usage: python scripts/v14_header_share.py [only_inputs_csv out_json]
       python scripts/v14_header_share.py --mode rel [--outdir DIR] [only_inputs_csv out_json]

--mode rel: encode with lattice.encode(mode="rel"), read
png_escape_rel.json and write header_share_rel.json in --outdir (default v14/B_REL).
--outdir in abs mode reads png_escape.json from and writes header_share.json to that
directory. The default (abs, no --outdir) is unchanged.
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import zstandard as zstd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import v14_png_escape as V  # noqa: E402
from tracq import lattice  # noqa: E402

OUT = os.path.join(V.OUT_DIR, "header_share.json")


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
                   else os.path.join(outdir, "header_share.json" if mode == "abs" else "header_share_rel.json"))

    only = set(args.only.split(",")) if args.only else None
    out_path = args.out_json if args.out_json else default_out
    main_json = json.load(open(os.path.join(outdir, main_name)))
    out = {"script": "scripts/v14_header_share.py", "started": time.ctime(), "inputs": {}}
    if mode == "rel":
        out["mode"] = "rel"
        out["command"] = " ".join(sys.argv)
    for name, loader, win in V.inputs(only):
        x = loader()
        n_time = x.shape[1]
        wins = [x] if not win else [np.ascontiguousarray(x[:, s:s + win]) for s in range(0, n_time, win)]
        rec = {}
        for cname, (pred, level) in V.CONFIGS.items():
            for eps in V.EPS:
                key = f"{cname}_eps{eps:g}"
                hdr_alone = 0
                hdr_raw = 0
                pad_spread = None
                pad = (not win) and name.startswith("uci_")
                for w in wins:
                    # the header does not depend on the Zstandard level; encode at level 1 unless
                    # the pad test needs the real container
                    blob, grid, header = lattice.encode(w, eps=eps, mode=mode, predictors=pred,
                                                        zstd_level=level if pad else 1)
                    hj = json.dumps(header, separators=(",", ":")).encode("utf-8")
                    hdr_raw += len(hj)
                    hdr_alone += len(zstd.ZstdCompressor(level=level).compress(hj))
                    if pad:
                        h, g, pos, val = lattice._unpack(blob)
                        pos, val = np.array(pos), np.array(val)
                        sizes = []
                        for pad in range(17):
                            hh = dict(h)
                            hh["pad"] = "x" * pad
                            sizes.append(len(lattice._pack(hh, g, pos, val, level=level)))
                        pad_spread = {"min": min(sizes), "max": max(sizes),
                                      "spread_over_container": (max(sizes) - min(sizes)) / len(blob)}
                m = main_json["results"][name][key]
                c = m["container_bytes"]
                if pad and len(blob) != c:
                    raise RuntimeError(f"container size differs from {main_name} for {name} {key}")
                r = {"n_windows": len(wins), "header_json_bytes": hdr_raw, "hdr_alone_zstd_bytes": hdr_alone,
                     "length_field_bytes": 20 * len(wins), "container_bytes": c,
                     "hdr_alone_share": (20 * len(wins) + hdr_alone) / c,
                     "esc_alone_share": m["sidecar_alone_zstd_bytes"] / c,
                     "hdr_plus_esc_alone_share": (20 * len(wins) + hdr_alone + m["sidecar_alone_zstd_bytes"]) / c,
                     "esc_share_marginal": m["esc_share_marginal"]}
                if pad_spread:
                    r["pad_test"] = pad_spread
                if hdr_raw != m["header_json_bytes"]:
                    raise RuntimeError(f"header size differs from {main_name} for {name} {key}")
                rec[key] = r
                print(f"{name:24s} {key:30s} hdr {r['hdr_alone_share']:.4f} esc {r['esc_alone_share']:.4f} "
                      f"sum {r['hdr_plus_esc_alone_share']:.4f}"
                      + (f" pad {pad_spread['spread_over_container']:.4f}" if pad_spread else ""), flush=True)
        out["inputs"][name] = rec
        rows = [r for v in out["inputs"].values() for r in v.values()]
        pads = [r["pad_test"]["spread_over_container"] for r in rows if "pad_test" in r]
        out["summary"] = {
            "pad_spread_max": max(pads) if pads else None,
            "pad_spread_median": float(np.median(pads)) if pads else None,
            "n_pad_tests": len(pads),
            "hdr_alone_share_min": min(r["hdr_alone_share"] for r in rows),
            "hdr_alone_share_max": max(r["hdr_alone_share"] for r in rows),
            "n_hdr_plus_esc_alone_ge_1pct": sum(r["hdr_plus_esc_alone_share"] >= 0.01 for r in rows),
            "n_hdr_alone_ge_1pct": sum(r["hdr_alone_share"] >= 0.01 for r in rows),
            "n_entries": len(rows)}
        out["updated"] = time.ctime()
        with open(out_path, "w") as f:
            json.dump(out, f, indent=1)
        del x
    print(json.dumps(out["summary"], indent=1))
    print("written", out_path)


if __name__ == "__main__":
    main()
