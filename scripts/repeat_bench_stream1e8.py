# -*- coding: utf-8 -*-
"""Rerun only the 10^8-row synthetic stream point of repeat_bench.py (the
first run stopped there when the machine ran out of memory) and merge it
into paper_results/lattice/revision/repeat_bench.json. Same generator,
window, seed and repetition count as repeat_bench.py.

Usage: python repeat_bench_stream1e8.py [reps]
"""

import json
import os
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))
from tracq import lattice  # noqa: E402
from repeat_bench import summary  # noqa: E402

OUT = os.path.join(REPO, "paper_results", "lattice", "revision", "repeat_bench.json")


def main(reps):
    total_rows, window = 10**8, 100_000
    rng = np.random.default_rng(0)
    rates = []
    for rep in range(reps + 1):
        t_enc = 0.0
        for _ in range(total_rows // window):
            base = 100 + 10 * rng.standard_normal((16, 1))
            w = base + np.cumsum(rng.normal(0, 0.05, (16, window)), axis=1)
            t0 = time.perf_counter()
            lattice.encode(w, eps=1e-3, mode="abs", predictors="p1", zstd_level=1)
            t_enc += time.perf_counter() - t0
            del w
        if rep > 0:
            rates.append(total_rows * 16 * 8 / 1e6 / t_enc)
            print("rep", rep, round(rates[-1], 1), flush=True)
    out = json.load(open(OUT))
    out["fig8_stream"][str(total_rows)] = summary(rates)
    out["fig8_stream_1e8_rerun"] = time.ctime()
    out["finished"] = time.ctime()
    json.dump(out, open(OUT, "w"), indent=1)
    print("fig8 stream", total_rows, round(float(np.mean(rates)), 1))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 30)
