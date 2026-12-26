# -*- coding: utf-8 -*-
"""PNG view size and escape statistics.

For every input, tolerance and configuration this script encodes the data with
tracq.lattice.encode (linear mode), then measures

  container_bytes   len(blob), the Zstandard container (header + grid + escape dictionary)
  png_bytes         size of the PNG view written by tracq.lattice.save_view_png
                    (tracq/codec.py ImageCodec.save_png, Pillow, compress_level 6, header
                    JSON stored uncompressed in a tEXt chunk; no escape values)
  png_text_bytes    length of the header JSON stored in that tEXt chunk
  n_resid, n_esc    grid cells (n_vars x (n_time - 1)) and escaped residuals
  escape byte share the container is ONE Zstandard frame over
                    [20-byte length field | header JSON | grid | esc_pos u4 | esc_val i8]
                    (tracq/lattice.py _pack), so escape bytes are not separable inside it.
                    We measure the marginal share: the same header and grid are packed with
                    an empty escape dictionary at the same Zstandard level
                    (no_sidecar_bytes), and
                        esc_share = (container_bytes - no_sidecar_bytes) / container_bytes.
                    The 255 escape markers stay in the grid in both packs, so their cost is
                    not counted. Secondary: the raw dictionary size 12 * n_esc bytes and the
                    dictionary compressed alone at the same level.
                    Header marginal share (for Section VI-C of the paper): pack with the header replaced by
                    "{}"; header + dictionary share: pack "{}" + grid with an empty dictionary.

Configurations (keyed by predictor and level, so each maps to a paper label):
  fast_p1_z1          TRACQ-Fast, P1 predictor, Zstandard level 1 (paper Figs. 6-8 "fast")
  archival_bank_z19   predictor bank, level 19 (paper Table V)
  p1_z19              P1 predictor, level 19 (paper Fig. 8(b) "archival")

Inputs (all unmodified, no zero-baseline offset):
  uci_*_5000          data/processed/uci_*.csv, first 5,000 steps (repeat_bench.py loader,
                      the TRACQ rows of Table V)
  uci_*_full          data/raw full length, prepare_uci_processed.py rules without the
                      5,000-step cut (Air Quality: the trailing empty ';;;' rows are dropped
                      first); checked equal to the processed CSV on the first 5,000 steps
  metropt3_full       MetroPT-3, all 15 numeric channels, one encode of the whole series
  metropt3_w10000     the same series in 10,000-step windows (repeat_bench.py Fig. 8(b));
                      sizes and counts are summed over windows
  traffic_last10000   data/processed/highdim_2026-12/traffic.npy (862 x 10,000)
  solar_last10000     data/processed/highdim_2026-12/solar.npy (137 x 10,000)

Gate: before the full run, sizes are compared with the stored Stampede3 sizes in
paper_results/lattice/revision/stampede3_repeat_bench/repeat_bench.json; any mismatch stops
the run.

Usage:
  python scripts/v14_png_escape.py --tiny  <outdir>      smoke test on tiny slices
  python scripts/v14_png_escape.py --gate                gate only
  python scripts/v14_png_escape.py [--only name,name]    full run (gate first)

Arcsinh mode (the default is linear):
  --mode rel     encode with lattice.encode(mode="rel") (y = asinh(x/s_i), s_i from the
                 encoder's own rule, per window), write png_escape_rel.json, run gate_rel
                 (stored arcsinh-mode sizes and escape counts) instead of the linear gate.
                 Bound check: max over samples of |x_hat - x| / (eps (|x| + s_i)), s_i read
                 from header["s"] (grid order, mapped back with header["order"]); the
                 per-variable maxima are kept (max_err_over_bound_per_var).
  --outdir DIR   output directory. Default: v14/B_PNG_ESC_MEM for abs, v14/B_REL for rel.
                 NOTE: without --outdir, --gate in abs mode rewrites B_PNG_ESC_MEM/png_escape.json.
"""

import argparse
import json
import os
import platform
import shutil
import sys
import tempfile
import time

import numpy as np
import pandas as pd
import zstandard as zstd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from tracq import lattice  # noqa: E402
from tracq.codec import ImageCodec  # noqa: E402

OUT_DIR = os.path.join(REPO, "paper_results", "lattice", "revision", "v14", "B_PNG_ESC_MEM")
STORED = os.path.join(REPO, "paper_results", "lattice", "revision", "stampede3_repeat_bench", "repeat_bench.json")
# arcsinh (rel) mode outputs and the stored arcsinh-mode results used by gate_rel
REL_OUT_DIR = os.path.join(REPO, "paper_results", "lattice", "revision", "v14", "B_REL")
_REV = os.path.join(REPO, "paper_results", "lattice", "revision")
REL_STORED = {
    "numba_s3": os.path.join(_REV, "stampede3_repeat_bench", "repeat_bench_numba.json"),
    "numba_laptop": os.path.join(_REV, "repeat_bench_numba_laptop.json"),
    "lattice_results": os.path.join(REPO, "paper_results", "lattice", "lattice_results.json"),
    "per_channel": os.path.join(_REV, "per_channel.json"),
    "arcsinh_sensitivity": os.path.join(_REV, "arcsinh_sensitivity.json"),
    "per_channel_relbound": os.path.join(_REV, "per_channel_relbound.json"),
    "traffic_per_channel": os.path.join(_REV, "highdim_bakeoff", "traffic_per_channel.json"),
    "solar_per_channel": os.path.join(_REV, "highdim_bakeoff", "solar_per_channel.json"),
}
ARCSINH_SENS_NAMES = {"uci_air_quality": "air_quality", "uci_appliances_energy": "appliances",
                      "uci_metro_traffic": "metro_traffic", "metropt3": "metropt3"}

EPS = [0.01, 0.001, 0.0001]
CONFIGS = {
    "fast_p1_z1": ("p1", 1),
    "archival_bank_z19": ("bank", 19),
    "p1_z19": ("p1", 19),
}
UCI = ["uci_air_quality", "uci_appliances_energy", "uci_metro_traffic"]
W = 10_000


# ----------------------------------------------------------------------------
# Loaders
# ----------------------------------------------------------------------------

def load_uci_5000(name):
    x = pd.read_csv(os.path.join(REPO, "data", "processed", name + ".csv"), header=None).values.T.astype(np.float64)
    x = np.where(np.isfinite(x), x, 0.0)[:, :5000]
    return np.ascontiguousarray(x)


def load_uci_full(name):
    raw = os.path.join(REPO, "data", "raw")
    if name == "uci_air_quality":
        df = pd.read_csv(os.path.join(raw, "AirQualityUCI.csv"), sep=";", decimal=",")
        df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")], errors="ignore")
        df = df[df["Date"].notna()]
        df = df.drop(columns=["Date", "Time"], errors="ignore")
        df = df.apply(pd.to_numeric, errors="coerce")
        # data/processed/uci_air_quality.csv (the Table V input) KEEPS the dataset's -200
        # missing-value code; prepare_uci_processed.py's -200 -> NaN -> ffill rule does not
        # reproduce it. Keep -200 so the full series extends the paper's input.
        df = df.ffill().bfill()
        assert df.shape[1] == 13, df.shape
    elif name == "uci_appliances_energy":
        df = pd.read_csv(os.path.join(raw, "energydata_complete.csv"))
        df = df.drop(columns=["date"], errors="ignore")
        df = df.apply(pd.to_numeric, errors="coerce").ffill().bfill()
        assert df.shape[1] == 28, df.shape
    elif name == "uci_metro_traffic":
        df = pd.read_csv(os.path.join(raw, "Metro_Interstate_Traffic_Volume.csv"))
        # column order of data/processed/uci_metro_traffic.csv (temp first, traffic_volume last)
        df = df[["temp", "rain_1h", "snow_1h", "clouds_all", "traffic_volume"]]
        df = df.apply(pd.to_numeric, errors="coerce").ffill().bfill()
    else:
        raise ValueError(name)
    x = df.values.T.astype(np.float64)
    x = np.where(np.isfinite(x), x, 0.0)
    return np.ascontiguousarray(x)


def load_metropt():
    csv = os.path.join(REPO, "data", "raw", "metropt3", "MetroPT3(AirCompressor).csv")
    df = pd.read_csv(csv)
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
    x = df.select_dtypes(include=[np.number]).values.T.astype(np.float64)
    x = np.where(np.isfinite(x), x, 0.0)
    return np.ascontiguousarray(x)


def load_highdim(name):
    x = np.load(os.path.join(REPO, "data", "processed", "highdim_2026-12", name + ".npy")).astype(np.float64)
    return np.ascontiguousarray(x)


# ----------------------------------------------------------------------------
# One encode, all measurements
# ----------------------------------------------------------------------------

def bound_vector(x, eps):
    rng = x.max(axis=1) - x.min(axis=1)
    rng = np.where(rng <= 0, np.maximum(np.abs(x[:, 0]), 1.0), rng)
    return eps * rng


def rel_scale_rule(x):
    """s_i exactly as lattice.encode derives it in rel mode (rel_scale=None)."""
    med = np.median(np.abs(x), axis=1)
    s = np.maximum(0.01 * med, 1e-12)
    s = np.where(med <= 0, np.maximum(np.std(x, axis=1) * 0.01, 1e-12), s)
    return s


def header_s_var_order(header, n_vars):
    """header['s'] is in grid (row) order; map it back to variable order."""
    s = np.empty(n_vars)
    s[np.asarray(header["order"], dtype=np.int64)] = np.asarray(header["s"], dtype=np.float64)
    return s


def rel_err_over_bound_per_var(x, xhat, s, eps):
    """Per variable: max over samples of |x_hat - x| / (eps (|x| + s_i)) (Section III-B of the paper arcsinh bound).
    Same expression as scripts/per_channel_relbound.py."""
    r = np.abs(xhat - x) / (eps * (np.abs(x) + s[:, None]))
    return r.max(axis=1)


def measure_one(x, eps, pred, level, tmpdir, check_bound=True, mode="abs"):
    blob, grid, header = lattice.encode(x, eps=eps, mode=mode, predictors=pred, zstd_level=level)
    hdr2, grid2, pos, val = lattice._unpack(blob)
    pos = np.array(pos)
    val = np.array(val)
    repack = lattice._pack(hdr2, grid2, pos, val, level=level)
    if repack != blob:
        raise RuntimeError("repack is not byte-identical to the encoder's blob")
    n_esc = int(pos.size)
    if n_esc != int((grid == lattice.ESCAPE).sum()):
        raise RuntimeError("escape count mismatch between sidecar and grid markers")
    empty_pos = np.zeros(0, dtype=np.uint32)
    empty_val = np.zeros(0, dtype=np.int64)
    no_sidecar = len(lattice._pack(hdr2, grid2, empty_pos, empty_val, level=level))
    no_header = len(lattice._pack({}, grid2, pos, val, level=level))
    grid_only = len(lattice._pack({}, grid2, empty_pos, empty_val, level=level))
    sidecar_raw = n_esc * 12
    sidecar_alone = len(zstd.ZstdCompressor(level=level).compress(
        pos.astype("<u4").tobytes() + val.astype("<i8").tobytes())) if n_esc else 0

    png_path = os.path.join(tmpdir, "view.png")
    lattice.save_view_png(png_path, grid, header)
    png_bytes = os.path.getsize(png_path)
    os.remove(png_path)
    png_text = len(ImageCodec._serialize_metadata(header)["tracq_meta"].encode("utf-8"))
    hdr_json = len(json.dumps(header, separators=(",", ":")).encode("utf-8"))

    # per-variable escape counts (grid rows are in header['order'])
    order = np.asarray(header["order"], dtype=np.int64)
    esc_rows = (grid == lattice.ESCAPE).sum(axis=1)
    esc_var = np.zeros(x.shape[0], dtype=np.int64)
    esc_var[order] = esc_rows

    max_err_over_bound = None
    rel_extra = {}
    if mode == "rel":
        s_hdr = header_s_var_order(header, x.shape[0])
        rel_extra["s_header_equals_rule"] = bool(np.array_equal(s_hdr, rel_scale_rule(x)))
        rel_extra["max_err_over_bound_per_var"] = None
        if check_bound:
            xhat, _ = lattice.decode(blob)
            per_var = rel_err_over_bound_per_var(x, xhat, s_hdr, eps)
            rel_extra["max_err_over_bound_per_var"] = per_var
            max_err_over_bound = float(per_var.max())
    elif check_bound:
        xhat, _ = lattice.decode(blob)
        b = bound_vector(x, eps)
        max_err_over_bound = float(np.max(np.abs(xhat - x).max(axis=1) / b))
    res = {
        "container_bytes": len(blob),
        "no_sidecar_bytes": no_sidecar,
        "no_header_bytes": no_header,
        "grid_only_bytes": grid_only,
        "sidecar_raw_bytes": sidecar_raw,
        "sidecar_alone_zstd_bytes": sidecar_alone,
        "header_json_bytes": hdr_json,
        "png_bytes": png_bytes,
        "png_text_bytes": png_text,
        "n_resid": int(grid.size),
        "n_esc": n_esc,
        "esc_per_var": esc_var,
        "resid_per_var": int(grid.shape[1]),
        "max_err_over_bound": max_err_over_bound,
    }
    res.update(rel_extra)
    return res


SUM_KEYS = ["container_bytes", "no_sidecar_bytes", "no_header_bytes", "grid_only_bytes", "sidecar_raw_bytes",
            "sidecar_alone_zstd_bytes", "header_json_bytes", "png_bytes", "png_text_bytes", "n_resid", "n_esc"]


def finish(acc, raw_bytes, n_vars, extra=None):
    c = acc["container_bytes"]
    r = {k: int(acc[k]) for k in SUM_KEYS}
    r["raw_bytes"] = int(raw_bytes)
    r["factor"] = raw_bytes / c
    r["png_over_container"] = acc["png_bytes"] / c
    r["png_text_share_of_png"] = acc["png_text_bytes"] / acc["png_bytes"]
    r["esc_rate"] = acc["n_esc"] / acc["n_resid"]
    r["esc_share_marginal"] = (c - acc["no_sidecar_bytes"]) / c
    r["esc_share_raw12_over_container"] = acc["sidecar_raw_bytes"] / c
    r["esc_share_alone_zstd_over_container"] = acc["sidecar_alone_zstd_bytes"] / c
    r["hdr_share_marginal"] = (c - acc["no_header_bytes"]) / c
    r["hdr_plus_esc_share_marginal"] = (c - acc["grid_only_bytes"]) / c
    per_var_rate = acc["esc_per_var"] / acc["resid_per_var"]
    r["max_var_esc_rate"] = float(per_var_rate.max())
    r["max_var_esc_rate_var"] = int(np.argmax(per_var_rate))
    r["n_vars_with_escapes"] = int((acc["esc_per_var"] > 0).sum())
    r["n_vars"] = int(n_vars)
    r["max_err_over_bound"] = acc["max_err_over_bound"]
    if extra:
        r.update(extra)
    return r


def run_input(x, windows, tmpdir, check_bound=True, mode="abs"):
    """x: (n_vars, n_time). windows: None for one encode, else window length."""
    out = {}
    n_vars, n_time = x.shape
    if windows:
        wins = [np.ascontiguousarray(x[:, s:s + windows]) for s in range(0, n_time, windows)]
    else:
        wins = [x]
    for cname, (pred, level) in CONFIGS.items():
        for eps in EPS:
            t0 = time.perf_counter()
            acc = None
            ratios = []
            rel_pv = None          # rel mode only: per-variable max err/bound over windows
            rel_s_ok = True        # rel mode only: header s equals the encoder rule in every window
            for w in wins:
                m = measure_one(w, eps, pred, level, tmpdir, check_bound=check_bound, mode=mode)
                ratios.append(m["png_bytes"] / m["container_bytes"])
                if mode == "rel":
                    rel_s_ok &= m["s_header_equals_rule"]
                    if m["max_err_over_bound_per_var"] is not None:
                        pv = m["max_err_over_bound_per_var"]
                        rel_pv = pv.copy() if rel_pv is None else np.maximum(rel_pv, pv)
                if acc is None:
                    acc = {k: m[k] for k in SUM_KEYS}
                    acc["esc_per_var"] = m["esc_per_var"].copy()
                    acc["resid_per_var"] = m["resid_per_var"]
                    acc["max_err_over_bound"] = m["max_err_over_bound"]
                else:
                    for k in SUM_KEYS:
                        acc[k] += m[k]
                    acc["esc_per_var"] += m["esc_per_var"]
                    acc["resid_per_var"] += m["resid_per_var"]
                    if m["max_err_over_bound"] is not None:
                        acc["max_err_over_bound"] = max(acc["max_err_over_bound"], m["max_err_over_bound"])
            extra = {"n_windows": len(wins)}
            if windows:
                extra["per_window_png_over_container_min"] = float(min(ratios))
                extra["per_window_png_over_container_max"] = float(max(ratios))
            if mode == "rel":
                extra["mode"] = "rel"
                extra["s_header_equals_rule"] = bool(rel_s_ok)
                extra["esc_per_var"] = [int(v) for v in acc["esc_per_var"]]
                extra["max_err_over_bound_per_var"] = (None if rel_pv is None
                                                       else [float(v) for v in rel_pv])
            key = f"{cname}_eps{eps:g}"
            out[key] = finish(acc, x.nbytes, n_vars, extra)
            out[key].update({"config": cname, "predictors": pred, "zstd_level": level, "eps": eps})
            print(f"    {key:32s} cont {out[key]['container_bytes']:>11,d}  png {out[key]['png_bytes']:>11,d}  "
                  f"png/cont {out[key]['png_over_container']:.3f}  esc {out[key]['esc_rate']:.2e}  "
                  f"escshare {out[key]['esc_share_marginal']:.4f}  hdr {out[key]['hdr_share_marginal']:.4f}  "
                  f"err/bound {out[key]['max_err_over_bound']}  {time.perf_counter() - t0:.1f}s", flush=True)
    return out


# ----------------------------------------------------------------------------
# Gate against stored Stampede3 sizes
# ----------------------------------------------------------------------------

def gate():
    st = json.load(open(STORED))
    res = {"stored_file": os.path.relpath(STORED, REPO).replace("\\", "/"), "checks": []}
    ok = True
    for name in UCI:
        x = load_uci_5000(name)
        codecs = st["uci"][name]["codecs"]
        for eps in EPS:
            b = lattice.encode(x, eps=eps, mode="abs", predictors="bank", zstd_level=19)[0]
            want = codecs[f"tracq_archival_bank_z19_eps{eps:g}"]["bytes"]
            res["checks"].append({"input": name + "_5000", "config": "archival_bank_z19", "eps": eps,
                                  "local_bytes": len(b), "stored_bytes": want, "equal": len(b) == want})
            ok &= len(b) == want
        b = lattice.encode(x, eps=1e-3, mode="abs", predictors="p1", zstd_level=1)[0]
        want = codecs["tracq_fast_p1_z1_eps0.001"]["bytes"]
        res["checks"].append({"input": name + "_5000", "config": "fast_p1_z1", "eps": 0.001,
                              "local_bytes": len(b), "stored_bytes": want, "equal": len(b) == want})
        ok &= len(b) == want
    x = load_metropt()
    for tag, lvl in (("fast_z1", 1), ("archival_z19", 19)):
        tot = 0
        for s in range(0, x.shape[1], W):
            tot += len(lattice.encode(np.ascontiguousarray(x[:, s:s + W]), eps=1e-3, mode="abs",
                                      predictors="p1", zstd_level=lvl)[0])
        want = st["fig8_metropt"][tag]["bytes"]
        res["checks"].append({"input": "metropt3_w10000", "config": f"p1_z{lvl}", "stored_key": tag, "eps": 0.001,
                              "local_bytes": tot, "stored_bytes": want, "equal": tot == want})
        ok &= tot == want
    # full-length UCI rebuild equals processed CSV on the first 5,000 steps
    for name in UCI:
        full = load_uci_full(name)
        proc = load_uci_5000(name)
        same_shape = full.shape[0] == proc.shape[0]
        diff = float(np.max(np.abs(full[:, :5000] - proc))) if same_shape else None
        rel = float(np.max(np.abs(full[:, :5000] - proc) / np.maximum(np.abs(proc), 1e-300))) if same_shape else None
        # equal up to float text round-off (raw CSV '19.890000000000001' vs processed '19.89')
        eq = bool(same_shape and rel <= 1e-12)
        res["checks"].append({"input": name + "_full", "check": "first 5000 steps equal processed CSV (rel <= 1e-12)",
                              "full_shape": list(full.shape), "max_abs_diff": diff, "max_rel_diff": rel,
                              "n_cells_differing": int((full[:, :5000] != proc).sum()) if same_shape else None,
                              "equal": eq})
        ok &= eq
    res["all_equal"] = bool(ok)
    for c in res["checks"]:
        print("  gate", c)
    return res


# ----------------------------------------------------------------------------
# Gate for arcsinh (rel) mode against stored arcsinh-mode results
# ----------------------------------------------------------------------------

def _rel(p):
    return os.path.relpath(p, REPO).replace("\\", "/")


def _relbound_cmp(local, stored):
    local = np.asarray(local, dtype=np.float64)
    stored = np.asarray(stored, dtype=np.float64)
    if local.shape != stored.shape:
        return {"n_channels_local": int(local.size), "n_channels_stored": int(stored.size), "equal": False}
    return {"n_channels": int(local.size), "n_bitwise_equal": int((local == stored).sum()),
            "max_abs_diff": float(np.max(np.abs(local - stored))) if local.size else 0.0,
            "local_max": float(local.max()), "stored_max": float(stored.max()),
            "equal": bool(np.array_equal(local, stored))}


def gate_rel():
    """Re-encode the stored arcsinh-mode settings on the UCI 5,000-step inputs and compare.

    Sources (all read only):
      numba_s3 / numba_laptop  identity_check, lattice.encode(mode='rel', predictors='p1',
                               zstd_level=1): blob_bytes, n_escapes      -> fast_p1_z1
      lattice_results          C1_p1_rel_eps*, C2_bank_rel_eps* (encode default level 19):
                               bytes, escapes                            -> p1_z19, archival_bank_z19
      per_channel              rel_eps0.01/0.001 factor (bank, level 19)  -> archival_bank_z19
      arcsinh_sensitivity      factor c=0.01 ratio = bytes/raw (bank, 19) -> archival_bank_z19
      per_channel_relbound     per-channel max |x_hat-x|/(eps(|x|+s)) (bank, 19)
    The MetroPT-3, Traffic and Solar entries of these files are compared after the main run
    (gate_rel_post), from the main run's own re-encodes.
    """
    st = {k: json.load(open(p)) for k, p in REL_STORED.items()}
    res = {"stored_files": {k: _rel(p) for k, p in REL_STORED.items()}, "checks": []}
    ok = True

    def add(c):
        nonlocal ok
        res["checks"].append(c)
        ok &= bool(c["equal"])
        print("  gate_rel", {k: v for k, v in c.items() if k not in ("relbound",)}, flush=True)

    for name in UCI:
        x = load_uci_5000(name)
        for eps in EPS:
            # fast_p1_z1 vs the Stampede3 (and laptop) identity checks
            blob, grid, _ = lattice.encode(x, eps=eps, mode="rel", predictors="p1", zstd_level=1)
            nb, ne = len(blob), int((grid == lattice.ESCAPE).sum())
            for src in ("numba_s3", "numba_laptop"):
                ent = [e for e in st[src]["identity_check"]["uci/" + name] if e["mode"] == "rel" and e["eps"] == eps]
                assert len(ent) == 1, (src, name, eps)
                e = ent[0]
                add({"source": src, "stored_key": f"identity_check/uci/{name}[mode=rel,eps={eps:g}]",
                     "input": name + "_5000", "config": "fast_p1_z1", "eps": eps,
                     "local_bytes": nb, "stored_bytes": e["blob_bytes"],
                     "local_n_esc": ne, "stored_n_esc": e["n_escapes"],
                     "equal": nb == e["blob_bytes"] and ne == e["n_escapes"]})
            # p1_z19 and archival_bank_z19 vs lattice_results.json
            for cname, (pred, cand) in (("p1_z19", ("p1", "C1_p1")), ("archival_bank_z19", ("bank", "C2_bank"))):
                blob, grid, hdr = lattice.encode(x, eps=eps, mode="rel", predictors=pred, zstd_level=19)
                nb, ne = len(blob), int((grid == lattice.ESCAPE).sum())
                skey = f"{cand}_rel_eps{eps:g}"
                e = st["lattice_results"][name][skey]
                add({"source": "lattice_results", "stored_key": f"{name}/{skey}", "input": name + "_5000",
                     "config": cname, "eps": eps, "local_bytes": nb, "stored_bytes": e["bytes"],
                     "local_n_esc": ne, "stored_n_esc": e["escapes"],
                     "equal": nb == e["bytes"] and ne == e["escapes"]})
                if cname != "archival_bank_z19" or eps not in (1e-2, 1e-3):
                    continue
                # per_channel.json factor, arcsinh_sensitivity.json ratio (c = 0.01), relbound lists
                f_st = st["per_channel"][name]["configs"][f"rel_eps{eps:g}"]["factor"]
                add({"source": "per_channel", "stored_key": f"{name}/configs/rel_eps{eps:g}/factor",
                     "input": name + "_5000", "config": cname, "eps": eps, "local_bytes": nb,
                     "stored_bytes_implied": int(round(x.nbytes / f_st)), "local_factor": x.nbytes / nb,
                     "stored_factor": f_st, "equal": (x.nbytes / nb) == f_st})
                rows = [r for r in st["arcsinh_sensitivity"][ARCSINH_SENS_NAMES[name]]
                        if r["eps"] == eps and r["factor"] == 0.01]
                assert len(rows) == 1
                add({"source": "arcsinh_sensitivity", "stored_key": f"{ARCSINH_SENS_NAMES[name]}[eps={eps:g},factor=0.01]/ratio",
                     "input": name + "_5000", "config": cname, "eps": eps, "local_bytes": nb,
                     "stored_bytes_implied": int(round(rows[0]["ratio"] * x.nbytes)),
                     "local_ratio": nb / x.nbytes, "stored_ratio": rows[0]["ratio"],
                     "equal": (nb / x.nbytes) == rows[0]["ratio"]})
                xhat, _ = lattice.decode(blob)
                pv = rel_err_over_bound_per_var(x, xhat, header_s_var_order(hdr, x.shape[0]), eps)
                cmp_ = _relbound_cmp(pv, st["per_channel_relbound"][name][f"rel_eps{eps:g}"])
                add({"source": "per_channel_relbound", "stored_key": f"{name}/rel_eps{eps:g}",
                     "input": name + "_5000", "config": cname, "eps": eps, **cmp_})
    res["all_equal"] = bool(ok)
    res["n_checks"] = len(res["checks"])
    res["n_equal"] = sum(bool(c["equal"]) for c in res["checks"])
    return res


def gate_rel_post(results):
    """Compare the main run's archival_bank_z19 entries (MetroPT-3 whole series, Traffic, Solar)
    with the stored arcsinh-mode factors, ratios and per-channel bound ratios (eps 0.01, 0.001)."""
    st = {k: json.load(open(REL_STORED[k])) for k in ("per_channel", "arcsinh_sensitivity", "per_channel_relbound",
                                                       "traffic_per_channel", "solar_per_channel")}
    # (input, kind, source file key, stored key prefix inside that file)
    plan = [("metropt3_full", "factor", "per_channel", "metropt3"),
            ("metropt3_full", "ratio", "arcsinh_sensitivity", "metropt3"),
            ("metropt3_full", "relbound", "per_channel_relbound", "metropt3"),
            ("traffic_last10000", "factor", "traffic_per_channel", None),
            ("traffic_last10000", "relbound", "traffic_per_channel", None),
            ("solar_last10000", "factor", "solar_per_channel", None),
            ("solar_last10000", "relbound", "solar_per_channel", None)]
    checks = []
    for inp, kind, src, pre in plan:
        if inp not in results:
            continue
        for eps in (1e-2, 1e-3):
            r = results[inp].get(f"archival_bank_z19_eps{eps:g}")
            if r is None:
                continue
            nb, raw = r["container_bytes"], r["raw_bytes"]
            c = {"source": src, "input": inp, "config": "archival_bank_z19", "eps": eps}
            if kind == "factor":
                d = st[src][pre]["configs"] if pre else st[src]["configs"]
                f_st = d[f"rel_eps{eps:g}"]["factor"]
                c.update({"stored_key": (f"{pre}/" if pre else "") + f"configs/rel_eps{eps:g}/factor",
                          "local_bytes": nb, "stored_bytes_implied": int(round(raw / f_st)),
                          "local_factor": raw / nb, "stored_factor": f_st, "equal": (raw / nb) == f_st})
            elif kind == "ratio":
                rows = [q for q in st[src][pre] if q["eps"] == eps and q["factor"] == 0.01]
                assert len(rows) == 1
                c.update({"stored_key": f"{pre}[eps={eps:g},factor=0.01]/ratio", "local_bytes": nb,
                          "stored_bytes_implied": int(round(rows[0]["ratio"] * raw)), "local_ratio": nb / raw,
                          "stored_ratio": rows[0]["ratio"], "equal": (nb / raw) == rows[0]["ratio"]})
            else:
                stored = st[src][pre][f"rel_eps{eps:g}"] if pre else st[src]["relbound"][f"rel_eps{eps:g}"]
                c.update({"stored_key": (f"{pre}/" if pre else "relbound/") + f"rel_eps{eps:g}",
                          **_relbound_cmp(r["max_err_over_bound_per_var"], stored)})
            checks.append(c)
            print("  gate_rel_post", src, kind, inp, eps, c["equal"], flush=True)
    return {"checks": checks, "n_checks": len(checks), "n_equal": sum(bool(c["equal"]) for c in checks),
            "all_equal": all(bool(c["equal"]) for c in checks)}


# ----------------------------------------------------------------------------

def inputs(only=None):
    spec = []
    for n in UCI:
        spec.append((n + "_5000", lambda n=n: load_uci_5000(n), None))
    for n in UCI:
        spec.append((n + "_full", lambda n=n: load_uci_full(n), None))
    spec.append(("metropt3_full", load_metropt, None))
    spec.append(("metropt3_w10000", load_metropt, W))
    spec.append(("traffic_last10000", lambda: load_highdim("traffic"), None))
    spec.append(("solar_last10000", lambda: load_highdim("solar"), None))
    if only:
        spec = [s for s in spec if s[0] in only]
    return spec


def summarize(results):
    groups = {
        "uci_5000": [k for k in results if k.startswith("uci_") and k.endswith("_5000")],
        "uci_full": [k for k in results if k.startswith("uci_") and k.endswith("_full")],
        "metropt3": [k for k in results if k.startswith("metropt3")],
        "highdim": [k for k in results if k.startswith(("traffic", "solar"))],
    }
    groups["all"] = list(results)
    summ = {}
    for g, names in groups.items():
        rows = [(n, k, v) for n in names for k, v in results[n].items()]
        if not rows:
            continue
        s = {}
        for metric in ("png_over_container", "esc_rate", "esc_share_marginal", "hdr_share_marginal",
                       "hdr_plus_esc_share_marginal"):
            lo = min(rows, key=lambda r: r[2][metric])
            hi = max(rows, key=lambda r: r[2][metric])
            s[metric] = {"min": lo[2][metric], "min_at": f"{lo[0]} {lo[1]}",
                         "max": hi[2][metric], "max_at": f"{hi[0]} {hi[1]}"}
        for cname in CONFIGS:
            sub = [r for r in rows if r[2]["config"] == cname]
            if sub:
                lo = min(sub, key=lambda r: r[2]["png_over_container"])
                hi = max(sub, key=lambda r: r[2]["png_over_container"])
                s[f"png_over_container_{cname}"] = {"min": lo[2]["png_over_container"], "min_at": f"{lo[0]} {lo[1]}",
                                                    "max": hi[2]["png_over_container"], "max_at": f"{hi[0]} {hi[1]}"}
        summ[g] = s
    return summ


def to_jsonable(o):
    if isinstance(o, dict):
        return {k: to_jsonable(v) for k, v in o.items()}
    if isinstance(o, list):
        return [to_jsonable(v) for v in o]
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiny", default=None, help="smoke test: write to this directory, tiny slices")
    ap.add_argument("--gate", action="store_true", help="gate only")
    ap.add_argument("--only", default=None)
    ap.add_argument("--skip-gate", action="store_true")
    ap.add_argument("--tmp", default=None)
    ap.add_argument("--mode", choices=("abs", "rel"), default="abs",
                    help="abs (linear, default, unchanged) or rel (arcsinh)")
    ap.add_argument("--outdir", default=None,
                    help="output directory (default: v14/B_PNG_ESC_MEM for abs, v14/B_REL for rel)")
    args = ap.parse_args()
    mode = args.mode
    outdir = args.outdir or (OUT_DIR if mode == "abs" else REL_OUT_DIR)
    if mode == "rel" and os.path.abspath(outdir) == os.path.abspath(OUT_DIR):
        raise SystemExit("rel mode must not write into the linear item B folder")
    main_name = "png_escape.json" if mode == "abs" else "png_escape_rel.json"

    tmpdir = tempfile.mkdtemp(prefix="v14png_", dir=args.tmp)
    try:
        meta = {"script": "scripts/v14_png_escape.py", "started": time.ctime(),
                "platform": {"python": platform.python_version(), "numpy": np.__version__,
                             "zstandard": zstd.__version__, "zstd_lib": ".".join(map(str, zstd.ZSTD_VERSION)),
                             "pillow": __import__("PIL").__version__, "machine": platform.platform()},
                "eps": EPS, "configs": {k: {"predictors": p, "zstd_level": l} for k, (p, l) in CONFIGS.items()},
                "png_writer": "tracq.lattice.save_view_png -> tracq.codec.ImageCodec.save_png (Pillow, compress_level=6)"}
        if mode == "rel":
            meta["mode"] = "rel"
            meta["command"] = " ".join(sys.argv)
            meta["transform"] = ("lattice.encode(mode='rel', rel_scale=None): y = asinh(x/s_i), "
                                 "s_i = max(0.01 median|x_i|, 1e-12) (max(0.01 std(x_i), 1e-12) if the median is 0), "
                                 "q = 2 ln(1+eps); s_i is derived per encode, i.e. per window for metropt3_w10000")
            meta["bound_check"] = ("max over samples of |x_hat - x| / (eps (|x| + s_i)), s_i from header['s'] "
                                   "mapped to variable order with header['order']")
        if args.tiny:
            os.makedirs(args.tiny, exist_ok=True)
            results = {}
            rng = np.random.default_rng(0)
            x = 100 + np.cumsum(rng.normal(0, 1, (6, 700)), axis=1)
            x[2, 300] += 1e4  # force escapes
            x[4] = 3.0        # constant channel
            for name, win in (("tiny_one", None), ("tiny_win", 300)):
                print(name, flush=True)
                results[name] = run_input(x, win, tmpdir, mode=mode)
            ux = load_uci_5000("uci_metro_traffic")[:, :400]
            results["tiny_uci_metro"] = run_input(ux, None, tmpdir, mode=mode)
            out = {"meta": meta, "results": to_jsonable(results), "summary": summarize(results)}
            tiny_name = "png_escape_tiny.json" if mode == "abs" else "png_escape_rel_tiny.json"
            with open(os.path.join(args.tiny, tiny_name), "w") as f:
                json.dump(out, f, indent=1)
            print("tiny OK", os.path.join(args.tiny, tiny_name))
            return

        os.makedirs(outdir, exist_ok=True)
        out_path = os.path.join(outdir, main_name)
        if os.path.exists(out_path) and args.only:
            out = json.load(open(out_path))
        elif mode == "rel":
            out = {"meta": meta, "gate_rel": None, "results": {}, "summary": {}}
        else:
            out = {"meta": meta, "gate": None, "results": {}, "summary": {}}
        if not args.skip_gate:
            if mode == "rel":
                t0 = time.perf_counter()
                out["gate_rel"] = gate_rel()
                out["gate_rel"]["seconds"] = time.perf_counter() - t0
                gate_ok = out["gate_rel"]["all_equal"]
            else:
                out["gate"] = gate()
                gate_ok = out["gate"]["all_equal"]
            with open(out_path, "w") as f:
                json.dump(to_jsonable(out), f, indent=1)
            if not gate_ok:
                print("GATE FAILED: sizes differ from the stored sizes; stopping.")
                sys.exit(2)
            if args.gate:
                return
        only = set(args.only.split(",")) if args.only else None
        for name, loader, win in inputs(only):
            t0 = time.perf_counter()
            x = loader()
            print(f"== {name} shape {x.shape}", flush=True)
            res = run_input(x, win, tmpdir, mode=mode)
            out["results"][name] = to_jsonable(res)
            out["results"][name]["_input"] = {"shape": list(x.shape), "raw_bytes": int(x.nbytes),
                                              "window": win, "seconds": time.perf_counter() - t0}
            clean = {n: {k: v for k, v in r.items() if not k.startswith("_")} for n, r in out["results"].items()}
            out["summary"] = summarize(clean)
            out["meta"]["updated"] = time.ctime()
            if mode == "rel" and out.get("gate_rel") is not None:
                out["gate_rel"]["post_run"] = gate_rel_post(clean)
            with open(out_path, "w") as f:
                json.dump(to_jsonable(out), f, indent=1)
            del x
        print("DONE", out_path)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    main()
