# -*- coding: utf-8 -*-
"""30-repetition timing benchmark for the revision.

Repeats every timed measurement behind Figs. 6, 7 and 8 and the Table IV
codecs 30 times (after one untimed warm-up) and reports mean, standard
deviation, min, max and the 95% t-interval of the mean. Encoded sizes are
recorded on every repetition and checked to be identical (the codecs are
deterministic, so size has no run-to-run spread).

Inputs: UCI datasets read unmodified from data/processed (first 5,000
steps; the submitted baseline rows used realworld_benchmark.load_dataset,
which offsets zero-baseline variables, while the TRACQ rows did not),
MetroPT-3 full length, synthetic sensor data via test_enhancements.

Run alone on an idle machine:  python scripts/repeat_bench.py [reps]
Output: paper_results/lattice/revision/repeat_bench.json
"""

import gzip
import importlib.util
import json
import os
import platform
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))

from tracq import lattice  # noqa: E402
from tracq.core import TimeSeriesGrid  # noqa: E402
from tracq import baselines as B  # noqa: E402
import realworld_benchmark as RWB  # noqa: E402

spec = importlib.util.spec_from_file_location("te", os.path.join(REPO, "scripts", "test_enhancements.py"))
te = importlib.util.module_from_spec(spec)
spec.loader.exec_module(te)

REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 30
OUT = os.path.join(REPO, "paper_results", "lattice", "revision", "repeat_bench.json")


def summary(x):
    x = np.asarray(x, dtype=float)
    m, sd = float(x.mean()), float(x.std(ddof=1))
    h = float(stats.t.ppf(0.975, len(x) - 1) * sd / np.sqrt(len(x)))
    return {"mean": m, "sd": sd, "min": float(x.min()), "max": float(x.max()),
            "ci95_lo": m - h, "ci95_hi": m + h, "ci95_halfwidth_pct": 100 * h / m, "n": len(x)}


def repeat(enc_fn, dec_fn, mb, size_fn):
    """Warm up once, then time encode and decode REPS times each."""
    obj = enc_fn()
    dec_fn(obj)
    enc_t, dec_t, sizes = [], [], []
    for _ in range(REPS):
        t0 = time.perf_counter(); obj = enc_fn(); enc_t.append(time.perf_counter() - t0)
        sizes.append(size_fn(obj))
        t0 = time.perf_counter(); dec_fn(obj); dec_t.append(time.perf_counter() - t0)
    return {"enc_mbs": summary(mb / np.array(enc_t)), "dec_mbs": summary(mb / np.array(dec_t)),
            "enc_s": summary(enc_t), "dec_s": summary(dec_t),
            "bytes": sizes[0], "size_identical_all_reps": len(set(sizes)) == 1}


def codecs_for(data):
    """Table IV / Fig. 7 codecs with the submitted parameters."""
    raw = data.tobytes()
    c = {
        "gzip": (lambda: gzip.compress(raw), gzip.decompress, len),
        "delta_zstd": (lambda: B.delta_zstd_compress(data, 3),
                       lambda o: B.delta_zstd_decompress(*o), lambda o: len(o[0])),
        "paa64": (lambda: B.paa_compress(data, 64), lambda o: B.paa_decompress(*o), lambda o: o[0].nbytes),
        "sax64_a8": (lambda: B.sax_compress(data, 64, 8), lambda o: B.sax_decompress(*o), lambda o: o[0].nbytes),
        "rounded_delta": (lambda: B.gorilla_like_compress(data),
                          lambda o: B.gorilla_like_decompress(*o), lambda o: len(o[0])),
        "naive_8bit": (lambda: TimeSeriesGrid(data).quantize_8bit(),
                       lambda o: TimeSeriesGrid.reconstruct_from_quantized(*o), lambda o: o[0].nbytes),
    }
    if B.HAS_ZFP:
        for tol in (1e-1, 1e-3):
            c[f"zfp_tol_{tol:g}"] = (lambda tol=tol: B.zfp_compress(data, mode="tolerance", tolerance=tol),
                                     lambda o: B.zfp_decompress(*o), lambda o: len(o[0]))
    for eps in (1e-2, 1e-3, 1e-4):
        c[f"tracq_archival_bank_z19_eps{eps:g}"] = (
            lambda eps=eps: lattice.encode(data, eps=eps, mode="abs", predictors="bank", zstd_level=19)[0],
            lattice.decode, len)
    c["tracq_fast_p1_z1_eps0.001"] = (
        lambda: lattice.encode(data, eps=1e-3, mode="abs", predictors="p1", zstd_level=1)[0],
        lattice.decode, len)
    return c


def platform_info():
    import zstandard
    info = {"os": platform.platform(), "python": platform.python_version(),
            "processor": platform.processor(), "machine": platform.machine(),
            "numpy": np.__version__, "zstandard": zstandard.__version__,
            "logical_cpus": os.cpu_count()}
    try:
        import zfpy
        info["zfpy"] = getattr(zfpy, "__version__", "unknown")
    except Exception:
        pass
    try:
        import ctypes

        class MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("a", ctypes.c_ulonglong * 6)]
        ms = MS(); ms.dwLength = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
        info["ram_gb"] = round(ms.ullTotalPhys / 2**30, 1)
    except Exception:
        pass
    return info


def save(out):
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)


def main():
    out = {"reps": REPS, "platform": platform_info(), "started": time.ctime()}
    print(out["platform"], flush=True)

    # ---- Table IV / Fig. 7: UCI datasets --------------------------------
    out["uci"] = {}
    for name, cfg in RWB.DATASETS.items():
        # unmodified input (as lattice_benchmark.py reads it); the zero-baseline
        # offset in RWB.load_dataset is a naive-ablation workaround, not used here
        data = pd.read_csv(os.path.join(RWB.DATA_DIR, cfg["file"]), header=None).values.T.astype(np.float64)
        data = np.where(np.isfinite(data), data, 0.0)[:, :cfg["max_steps"]]
        data = np.ascontiguousarray(data)
        mb = data.nbytes / 1e6
        res = {}
        for cname, (e, d, s) in codecs_for(data).items():
            res[cname] = repeat(e, d, mb, s)
            r = res[cname]
            print(f"{name:<24}{cname:<36} enc {r['enc_mbs']['mean']:8.1f} "
                  f"+-{r['enc_mbs']['ci95_halfwidth_pct']:.1f}% MB/s  dec {r['dec_mbs']['mean']:8.1f}  "
                  f"same size {r['size_identical_all_reps']}", flush=True)
        out["uci"][name] = {"mb": mb, "shape": list(data.shape), "codecs": res}
        save(out)

    # ---- Fig. 6: synthetic sizes ----------------------------------------
    out["fig6"] = {}
    for nv, nt in [(50, 500), (100, 1000), (200, 2000), (500, 5000)]:
        data = te.generate_test_data(nv, nt, "sensor")
        mb = data.nbytes / 1e6
        cs = codecs_for(data)
        keep = ["naive_8bit", "tracq_fast_p1_z1_eps0.001"] + [k for k in cs if k == "zfp_tol_0.001"]
        out["fig6"][f"{nv}x{nt}"] = {k: repeat(*cs[k][:2], mb, cs[k][2]) for k in keep}
        print("fig6", nv, nt, {k: round(v["enc_mbs"]["mean"]) for k, v in out["fig6"][f"{nv}x{nt}"].items()}, flush=True)
        save(out)

    # ---- Fig. 8(b): MetroPT-3 windowed, fast / archival / gzip -----------
    csv = os.path.join(REPO, "data", "raw", "metropt3", "MetroPT3(AirCompressor).csv")
    df = pd.read_csv(csv)
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
    mdata = df.select_dtypes(include=[np.number]).values.T.astype(np.float64)
    mdata = np.where(np.isfinite(mdata), mdata, 0.0)
    mb = mdata.nbytes / 1e6
    W = 10_000
    wins = [np.ascontiguousarray(mdata[:, s:s + W]) for s in range(0, mdata.shape[1], W)]

    def windowed(level):
        return lambda: [lattice.encode(w, eps=1e-3, mode="abs", predictors="p1", zstd_level=level)[0] for w in wins]

    out["fig8_metropt"] = {"mb": mb, "shape": list(mdata.shape)}
    for tag, lvl in (("fast_z1", 1), ("archival_z19", 19)):
        out["fig8_metropt"][tag] = repeat(windowed(lvl), lambda bl: [lattice.decode(b) for b in bl],
                                          mb, lambda bl: sum(len(b) for b in bl))
        print("fig8 metropt", tag, round(out["fig8_metropt"][tag]["enc_mbs"]["mean"], 1), flush=True)
    raw = mdata.tobytes()
    out["fig8_metropt"]["gzip6"] = repeat(lambda: gzip.compress(raw, compresslevel=6), gzip.decompress, mb, len)
    print("fig8 metropt gzip", round(out["fig8_metropt"]["gzip6"]["enc_mbs"]["mean"], 1), flush=True)
    save(out)

    # ---- Fig. 8(a): synthetic streams, encode throughput -----------------
    out["fig8_stream"] = {}
    for total_rows in (10**6, 10**7, 10**8):
        window = 100_000
        rates = []
        rng = np.random.default_rng(0)
        for rep in range(REPS + 1):
            t_enc = 0.0
            for _ in range(total_rows // window):
                base = 100 + 10 * rng.standard_normal((16, 1))
                w = base + np.cumsum(rng.normal(0, 0.05, (16, window)), axis=1)
                t0 = time.perf_counter()
                lattice.encode(w, eps=1e-3, mode="abs", predictors="p1", zstd_level=1)
                t_enc += time.perf_counter() - t0
            if rep > 0:
                rates.append(total_rows * 16 * 8 / 1e6 / t_enc)
        out["fig8_stream"][str(total_rows)] = summary(rates)
        print("fig8 stream", total_rows, round(np.mean(rates), 1), flush=True)
        save(out)

    out["finished"] = time.ctime()
    save(out)


if __name__ == "__main__":
    main()
