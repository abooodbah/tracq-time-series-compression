# -*- coding: utf-8 -*-
"""Which timing job each single-core throughput value of Figs. 6 and 7 comes from.

Two jobs timed TRACQ's NumPy fast path and ZFP on the same Stampede3 node type
with the same harness (one untimed warm-up run, then 30 timed runs):
  job 3757785  stampede3_repeat_bench/repeat_bench.json
  job 3785796  stampede3_repeat_bench/repeat_bench_numba.json (also the compiled path)
Background activity on a node can only slow a run, so for each cell and each
direction (encode, decode) the plotted value is the job with the higher mean,
for TRACQ and ZFP alike. A value is taken whole from one job: its mean and its
own 95% interval. Codecs timed in one job only (the compiled path; Gzip and
Delta+Zstd) come from that job.

The figure renderer (render_revision_figs.py) and the text script
both read values through pick(), so the text and the bars
cannot drift apart.
"""

import json
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RB_DIR = os.path.join(REPO, "paper_results", "lattice", "revision", "stampede3_repeat_bench")
JOBS = {"3757785": "repeat_bench.json", "3785796": "repeat_bench_numba.json"}
FAST = "tracq_fast_p1_z1_eps0.001"
NUMBA = "tracq_fast_p1_z1_eps0.001_numba"
ZFP = "zfp_tol_0.001"
TWICE = (FAST, ZFP)

_cache = {}


def load(job):
    if job not in _cache:
        _cache[job] = json.load(open(os.path.join(RB_DIR, JOBS[job])))
    return _cache[job]


def _codecs(job, group, cell):
    v = load(job)[group].get(cell)
    if v is None:
        return {}
    return v["codecs"] if "codecs" in v else v


def pick(group, cell, codec, key):
    """(stat dict, job id) for group in {'fig6','uci'}, key in {'enc_mbs','dec_mbs'}."""
    have = [(j, _codecs(j, group, cell).get(codec)) for j in JOBS]
    have = [(j, c[key]) for j, c in have if c is not None and key in c]
    if not have:
        raise KeyError((group, cell, codec, key))
    if codec not in TWICE:
        assert len(have) == 1, (group, cell, codec, key, [j for j, _ in have])
    job, st = max(have, key=lambda t: t[1]["mean"])
    return st, job


def cells(group):
    return list(load("3785796")[group].keys())
