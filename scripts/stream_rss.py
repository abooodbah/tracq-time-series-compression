#!/usr/bin/env python3
"""Peak resident memory of the Fig. 8(a) synthetic stream (revision).

Same stream as repeat_bench.py (16 variables, 100,000-step windows, eps 1e-3,
abs mode, P1, Zstandard level 1). Each run is a fresh process that encodes the
whole stream once and reports its peak resident set (ru_maxrss), so the value
belongs to that stream length alone. Units match scaling_study.py (KiB / 1024).

Usage: python3 stream_rss.py <out_json> [reps]
"""

import json
import os
import resource
import subprocess
import sys
import time

CHILD = r"""
import resource, sys
import numpy as np
from tracq import lattice
total_rows = int(sys.argv[1]); window = 100_000
rng = np.random.default_rng(0)
for _ in range(total_rows // window):
    base = 100 + 10 * rng.standard_normal((16, 1))
    w = base + np.cumsum(rng.normal(0, 0.05, (16, window)), axis=1)
    lattice.encode(w, eps=1e-3, mode="abs", predictors="p1", zstd_level=1)
    del w
print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0)
"""


def main():
    out_path = sys.argv[1]
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    report = {"hostname": os.uname().nodename, "reps": reps, "started": time.ctime(), "rss_mb": {}}
    for rows in (10**6, 10**7, 10**8):
        vals = []
        for _ in range(reps):
            r = subprocess.run([sys.executable, "-c", CHILD, str(rows)], capture_output=True,
                               text=True, cwd=repo, check=True)
            vals.append(float(r.stdout.strip().splitlines()[-1]))
        report["rss_mb"][str(rows)] = vals
        print(rows, "min %.1f max %.1f" % (min(vals), max(vals)), flush=True)
        with open(out_path, "w") as f:
            json.dump(report, f, indent=1)
    report["finished"] = time.ctime()
    with open(out_path, "w") as f:
        json.dump(report, f, indent=1)
    print("DONE")


if __name__ == "__main__":
    main()
