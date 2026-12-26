#!/usr/bin/env python3
"""Longer strong-scaling runs (revision check on the 112-worker point).

Same windows, encoder settings and timing as scaling_study.py; only the
stream length changes.

MODE=length: 56 and 112 workers on 50, 100, 200 and 500 GB streams.
MODE=full:   1..112 workers on one fixed LONG_GB stream (default 500).
REPS repetitions (REP0 offsets the index). Every run is stored.

Usage: MODE=... REPS=... REP0=... python3 scaling_long.py <out_json>
"""

import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scaling_study import COUNTS, run  # noqa: E402

MODE = os.environ.get("MODE", "length")
REPS = int(os.environ.get("REPS", "30"))
REP0 = int(os.environ.get("REP0", "0"))
LONG_GB = float(os.environ.get("LONG_GB", "500"))
LENGTHS = [50.0, 100.0, 200.0, 500.0]


def main():
    out_path = sys.argv[1]
    report = {"hostname": os.uname().nodename, "mode": MODE,
              "lscpu": subprocess.run(["lscpu"], capture_output=True, text=True).stdout,
              "runs": []}
    if MODE == "length":
        plan = [(gb, w) for gb in LENGTHS for w in (56, 112)]
    else:
        plan = [(LONG_GB, w) for w in COUNTS]
    for rep in range(REP0, REP0 + REPS):
        for gb, w in plan:
            r = run(gb, w)
            r["rep"] = rep
            r["stream_gb"] = gb
            report["runs"].append(r)
            print("rep%d gb=%5.0f w=%3d wall=%8.2fs enc/core=%6.1f" %
                  (rep, gb, w, r["wall_s"], r["enc_core_mbs"]), flush=True)
            with open(out_path, "w") as f:
                json.dump(report, f, indent=1)
    print("DONE")


if __name__ == "__main__":
    main()
