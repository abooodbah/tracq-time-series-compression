# -*- coding: utf-8 -*-
"""Repeated timing of the Numba fast path against the NumPy P1 codec and ZFP.

Same harness as scripts/repeat_bench.py (its repeat(), summary(),
platform_info() and codecs_for() are imported, not copied): one untimed
warm-up, then REPS timed encode/decode repetitions per codec and input.

Inputs: the four Fig. 6 synthetic sizes (test_enhancements.generate_test_data
(nv, nt, 'sensor')) and the three UCI datasets read as repeat_bench.py reads
them (unmodified, non-finite -> 0, first 5,000 steps).
Codecs: tracq_fast_p1_z1_eps0.001        lattice.encode / lattice.decode
        tracq_fast_p1_z1_eps0.001_numba  lattice_numba.encode_fast / decode_fast
        zfp_tol_0.001                    as in repeat_bench.py (if zfpy is present)

Before any timing, every input is encoded and decoded by both paths in both
modes at eps 1e-2, 1e-3 and 1e-4 (zstd level 1); the script aborts (exit 2)
unless the blobs are byte-identical and the decodes bit-identical.
The JIT compile cost is measured once in a fresh subprocess whose Numba cache
directory is a new empty temp dir (first call minus second call), and again
with that cache populated.

Usage:  python scripts/repeat_bench_numba.py [reps] [--out PATH] [--note TEXT]
Default output: paper_results/lattice/revision/repeat_bench_numba.json
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))

from tracq import lattice  # noqa: E402
from tracq import lattice_numba as LN  # noqa: E402

DEFAULT_OUT = os.path.join(REPO, "paper_results", "lattice", "revision", "repeat_bench_numba.json")
NP_KEY = "tracq_fast_p1_z1_eps0.001"
NB_KEY = NP_KEY + "_numba"
ZFP_KEY = "zfp_tol_0.001"
FIG6_SIZES = [(50, 500), (100, 1000), (200, 2000), (500, 5000)]  # as in repeat_bench.py
CHECK_CONFIGS = [(mode, eps) for mode in ("abs", "rel") for eps in (1e-2, 1e-3, 1e-4)]


def parse_args(argv):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("reps", nargs="?", type=int, default=30, help="timed repetitions (default 30)")
    ap.add_argument("--out", default=DEFAULT_OUT, help="output JSON path")
    ap.add_argument("--note", default=None, help="free-text note stored in the JSON")
    return ap.parse_args(argv)


def import_repeat_bench(reps):
    """repeat_bench reads REPS from sys.argv[1] at import time; give it only
    the rep count, then set REPS explicitly so this script's argv rules."""
    saved = sys.argv
    sys.argv = [saved[0], str(reps)]
    try:
        import repeat_bench as RB
    finally:
        sys.argv = saved
    RB.REPS = reps
    return RB


def load_inputs(RB):
    inputs = []
    for name, cfg in RB.RWB.DATASETS.items():
        # same reading as repeat_bench.main()
        data = pd.read_csv(os.path.join(RB.RWB.DATA_DIR, cfg["file"]), header=None).values.T.astype(np.float64)
        data = np.where(np.isfinite(data), data, 0.0)[:, :cfg["max_steps"]]
        inputs.append(("uci", name, np.ascontiguousarray(data)))
    for nv, nt in FIG6_SIZES:
        inputs.append(("fig6", f"{nv}x{nt}", RB.te.generate_test_data(nv, nt, "sensor")))
    return inputs


def identity_check(inputs):
    report, bad = {}, []
    for group, name, data in inputs:
        rows = []
        for mode, eps in CHECK_CONFIGS:
            b0, g0, h0 = lattice.encode(data, eps=eps, mode=mode, predictors="p1", tau=0.0, zstd_level=1)
            x0, hd0 = lattice.decode(b0)
            n_esc = int(lattice._unpack(b0)[2].size)
            row = {"mode": mode, "eps": eps, "blob_identical": False, "decode_bit_identical": False,
                   "blob_bytes": len(b0), "n_escapes": n_esc}
            try:
                b1, g1, h1 = LN.encode_fast(data, eps=eps, mode=mode, zstd_level=1)
                row["blob_identical"] = bool(b0 == b1 and g0.shape == g1.shape and np.array_equal(g0, g1)
                                             and h0 == h1)
                x1, hd1 = LN.decode_fast(b0)  # same container through both decoders
                row["decode_bit_identical"] = bool(
                    x0.shape == x1.shape and x0.dtype == x1.dtype
                    and np.ascontiguousarray(x0).tobytes() == np.ascontiguousarray(x1).tobytes() and hd0 == hd1)
            except Exception as e:  # noqa: BLE001 - any failure of the fast path is a mismatch
                row["error"] = f"{type(e).__name__}: {e}"
            rows.append(row)
            if not (row["blob_identical"] and row["decode_bit_identical"]):
                bad.append(f"{group}/{name} mode={mode} eps={eps:g}: blob_identical={row['blob_identical']} "
                           f"decode_bit_identical={row['decode_bit_identical']}"
                           + (f" error={row['error']}" if "error" in row else ""))
        report[f"{group}/{name}"] = rows
        print(f"identity {group:<5}{name:<24} {len(rows)} configs  all identical "
              f"{all(r['blob_identical'] and r['decode_bit_identical'] for r in rows)}  "
              f"escapes {[r['n_escapes'] for r in rows]}", flush=True)
    return report, bad


JIT_CHILD = r'''
import json, os, sys, time
t0 = time.perf_counter(); import numpy as np; t_np = time.perf_counter() - t0
t0 = time.perf_counter(); import numba; t_nb = time.perf_counter() - t0
sys.path.insert(0, sys.argv[1])
t0 = time.perf_counter(); from tracq import lattice_numba as LN; t_mod = time.perf_counter() - t0
rng = np.random.default_rng(0)
x = 100 + np.cumsum(rng.normal(0, 1, (50, 500)), axis=1)
x[0, 250] += 1e5  # forces escapes, so both kernel passes run
r = {"import_numpy_s": t_np, "import_numba_s": t_nb, "import_tracq_lattice_numba_s": t_mod,
     "input_shape": list(x.shape), "numba": numba.__version__, "numpy": np.__version__,
     "numba_cache_dir": os.environ.get("NUMBA_CACHE_DIR")}
if sys.argv[2] == "init_first":
    # a trivial uncached njit function absorbs Numba's one-time per-process start-up
    @numba.njit(cache=False)
    def _trivial(a):
        return a + 1
    t0 = time.perf_counter(); _trivial(1); r["numba_runtime_init_s"] = time.perf_counter() - t0
t0 = time.perf_counter(); blob = LN.encode_fast(x, eps=1e-3, mode="abs", zstd_level=1)[0]; r["encode_first_s"] = time.perf_counter() - t0
t0 = time.perf_counter(); LN.encode_fast(x, eps=1e-3, mode="abs", zstd_level=1); r["encode_second_s"] = time.perf_counter() - t0
t0 = time.perf_counter(); LN.decode_fast(blob); r["decode_first_s"] = time.perf_counter() - t0
t0 = time.perf_counter(); LN.decode_fast(blob); r["decode_second_s"] = time.perf_counter() - t0
r["signatures"] = {"encode": [str(s) for s in LN._p1_encode_kernel.signatures],
                   "decode": [str(s) for s in LN._p1_decode_kernel.signatures]}
print("JIT_JSON " + json.dumps(r), flush=True)
'''


def _run_jit_child(cache_dir, variant="plain"):
    env = dict(os.environ, NUMBA_CACHE_DIR=cache_dir)
    p = subprocess.run([sys.executable, "-c", JIT_CHILD, REPO, variant], env=env, capture_output=True, text=True)
    lines = [ln for ln in p.stdout.splitlines() if ln.startswith("JIT_JSON ")]
    if p.returncode != 0 or not lines:
        raise RuntimeError(f"JIT measurement subprocess failed (rc={p.returncode}):\n{p.stdout}\n{p.stderr}")
    r = json.loads(lines[-1][len("JIT_JSON "):])
    r["encode_first_minus_second_s"] = r["encode_first_s"] - r["encode_second_s"]
    r["decode_first_minus_second_s"] = r["decode_first_s"] - r["decode_second_s"]
    return r


def _cache_files(d):
    return sorted(os.path.relpath(os.path.join(root, f), d) for root, _, fs in os.walk(d) for f in fs)


def measure_jit():
    """First-call cost in a fresh process: once with an empty Numba cache dir
    (compile + cache write), then twice with that dir populated: plain (cache
    load + Numba's one-time per-process start-up) and after a trivial uncached
    njit call has absorbed that start-up (cache load alone)."""
    cache_dir = tempfile.mkdtemp(prefix="tracq_numba_cold_")
    try:
        before = _cache_files(cache_dir)
        cold = _run_jit_child(cache_dir)
        cold["cache_files_before"] = len(before)
        cold["cache_files_after"] = len(_cache_files(cache_dir))
        warm = _run_jit_child(cache_dir)
        warm_init = _run_jit_child(cache_dir, "init_first")
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)
    for tag, r in (("cold (empty cache)", cold), ("warm (cached)", warm), ("warm, after init", warm_init)):
        extra = f"  numba start-up {r['numba_runtime_init_s']:.3f} s" if "numba_runtime_init_s" in r else ""
        print(f"jit {tag:<19} import numba {r['import_numba_s']:.2f} s{extra}  encode first {r['encode_first_s']:.3f} s "
              f"(first - second {r['encode_first_minus_second_s']:.3f} s)  decode first {r['decode_first_s']:.3f} s "
              f"(first - second {r['decode_first_minus_second_s']:.3f} s)", flush=True)
    return {"cold_empty_cache": cold, "warm_populated_cache": warm, "warm_cache_after_runtime_init": warm_init,
            "method": "fresh subprocess per row, NUMBA_CACHE_DIR = new empty temp dir; *_first_minus_second_s = first call - "
                      "second call. cold: empty cache (Numba start-up + compile + cache write). warm: same dir after "
                      "the cold run filled it (Numba start-up + cache load). warm_cache_after_runtime_init: a trivial "
                      "uncached njit call first takes the one-time start-up (numba_runtime_init_s), so the first "
                      "encode/decode calls show the cache load alone"}


def time_input(RB, data):
    mb = data.nbytes / 1e6
    cs = RB.codecs_for(data)  # the NumPy and zfp entries are repeat_bench's own lambdas
    codecs = {
        NP_KEY: cs[NP_KEY],
        NB_KEY: (lambda: LN.encode_fast(data, eps=1e-3, mode="abs", zstd_level=1)[0], LN.decode_fast, len),
    }
    if ZFP_KEY in cs:
        codecs[ZFP_KEY] = cs[ZFP_KEY]
    return mb, {k: RB.repeat(e, d, mb, s) for k, (e, d, s) in codecs.items()}


def ratios(res):
    out = {"numba_bytes_equal_numpy": res[NB_KEY]["bytes"] == res[NP_KEY]["bytes"]}
    for ref, tag in ((NP_KEY, "numpy"), (ZFP_KEY, "zfp")):
        if ref in res:
            for d in ("enc", "dec"):
                out[f"{d}_numba_over_{tag}"] = res[NB_KEY][f"{d}_mbs"]["mean"] / res[ref][f"{d}_mbs"]["mean"]
    return out


def save(out, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f, indent=1)
    os.replace(tmp, path)


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    RB = import_repeat_bench(args.reps)

    import numba
    import llvmlite
    import scipy
    info = RB.platform_info()
    info.update({"numba": numba.__version__, "llvmlite": llvmlite.__version__, "scipy": scipy.__version__,
                 "pandas": pd.__version__, "python_executable": sys.executable,
                 "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
                 "NUMBA_NUM_THREADS": os.environ.get("NUMBA_NUM_THREADS")})
    out = {"reps": RB.REPS, "note": args.note, "platform": info, "started": time.ctime(),
           "codecs": {NP_KEY: "lattice.encode/decode, mode abs, predictors p1, zstd 1",
                      NB_KEY: "lattice_numba.encode_fast/decode_fast, same settings",
                      ZFP_KEY: "repeat_bench.codecs_for zfp tolerance 1e-3"}}
    print(info, flush=True)

    inputs = load_inputs(RB)

    # ---- identity check: before any timing, abort on any mismatch ----------
    out["identity_check"], bad = identity_check(inputs)
    if bad:
        out["identity_check_failed"] = bad
        save(out, args.out)
        print("ABORT: the Numba path does not reproduce the NumPy path:\n  " + "\n  ".join(bad), flush=True)
        sys.exit(2)
    print("identity check passed on every input (blobs byte-identical, decodes bit-identical)", flush=True)
    save(out, args.out)

    # ---- JIT compile cost, fresh process, empty Numba cache ---------------
    out["jit_compile"] = measure_jit()
    out["kernel_signatures_main_process"] = {
        "encode": [str(s) for s in LN._p1_encode_kernel.signatures],
        "decode": [str(s) for s in LN._p1_decode_kernel.signatures]}
    save(out, args.out)

    # ---- timings ----------------------------------------------------------
    out["uci"], out["fig6"] = {}, {}
    for group, name, data in inputs:
        mb, res = time_input(RB, data)
        rat = ratios(res)
        out[group][name] = {"mb": mb, "shape": list(data.shape), "codecs": res, "ratios": rat}
        for k, r in res.items():
            print(f"{group:<5}{name:<24}{k:<34} enc {r['enc_mbs']['mean']:8.1f} +-{r['enc_mbs']['ci95_halfwidth_pct']:.1f}% "
                  f"MB/s  dec {r['dec_mbs']['mean']:8.1f} +-{r['dec_mbs']['ci95_halfwidth_pct']:.1f}% MB/s  "
                  f"bytes {r['bytes']}  same size {r['size_identical_all_reps']}", flush=True)
        print(f"{group:<5}{name:<24}ratios " + "  ".join(f"{k} {v:.2f}" if isinstance(v, float) else f"{k} {v}"
                                                      for k, v in rat.items()), flush=True)
        save(out, args.out)

    out["finished"] = time.ctime()
    save(out, args.out)
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
