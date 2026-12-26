# -*- coding: utf-8 -*-
"""Fig. 14 for the revision: compressed-domain screening on SMD.

(a) ROC-AUC and PR-AUC per pipeline and detector, mean over 28 machines
    with 95% confidence intervals; (b) decode + feature throughput.
Reads paper_results/lattice/revision/smd_screening.json. The canvas matches
the submitted Fig. 14 (2176 x 879 px at 300 dpi, printed 6.77 in wide), and
fonts are sized so that text prints at 10 pt.

Usage: python fig14_smd.py <out.png>
"""

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = json.load(open(os.path.join(REPO, "paper_results", "lattice", "revision", "smd_screening.json")))
S = R["summary"]
W_IN, H_IN = 2176 / 300, 879 / 300
FS = 10 * W_IN / 6.766          # prints at 10 pt when scaled to 6.77 in

plt.rcParams.update({"font.family": "serif", "font.size": FS, "axes.titlesize": FS,
                     "axes.labelsize": FS, "xtick.labelsize": FS, "ytick.labelsize": FS,
                     "legend.fontsize": FS})

FEATS = [("numerical/float", "Dec."), ("numerical/index", "Idx."), ("grid", "Grid")]
DETS = [("IF", "Isolation Forest"), ("AE", "Autoencoder")]


def main(out):
    fig, (a, b) = plt.subplots(1, 2, figsize=(W_IN, H_IN), gridspec_kw={"width_ratios": [1.6, 1]})
    labels, roc, roc_e, pr, pr_e = [], [], [], [], []
    for det, dl in DETS:
        for fk, fl in FEATS:
            s = S[f"{det}|{fk}"]
            labels.append(fl)
            roc.append(s["roc"]["mean"]); roc_e.append(s["roc"]["mean"] - s["roc"]["lo"])
            pr.append(s["pr"]["mean"]); pr_e.append(s["pr"]["mean"] - s["pr"]["lo"])
    x = np.arange(len(labels))
    a.bar(x - 0.2, roc, 0.4, yerr=roc_e, capsize=3, color="#1f77b4", edgecolor="black", lw=0.6, label="ROC-AUC")
    a.bar(x + 0.2, pr, 0.4, yerr=pr_e, capsize=3, color="#aec7e8", edgecolor="black", lw=0.6, label="PR-AUC")
    a.set_xticks(x)
    a.set_xticklabels(labels)
    a.set_ylim(0, 1.18)
    a.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    a.set_ylabel("Score")
    a.grid(axis="y", alpha=0.3)
    a.legend(loc="upper right", ncol=2, frameon=True)
    for gi, (_, dl) in enumerate(DETS):
        a.text(1 + 3 * gi, -0.115, dl, ha="center", va="top", transform=a.get_xaxis_transform())
    a.axvline(2.5, color="gray", lw=0.6, ls=":")
    a.set_xlabel("(a)", labelpad=FS * 2.3)

    tp = R["windows_per_s_decode_plus_features"]
    names = ["Decoded", "Index", "Grid"]
    vals = [tp["numerical/float"], tp["numerical/index"], tp["grid"]]
    y = np.arange(3)[::-1]
    b.barh(y, vals, 0.55, color=["#d62728", "#ff9896", "#2ca02c"], edgecolor="black", lw=0.6)
    for yi, v in zip(y, vals):
        b.text(v + 40, yi, f"{v:,.0f}", va="center")
    b.set_yticks(y)
    b.set_yticklabels(names)
    b.set_xlim(0, max(vals) * 1.35)
    b.set_xlabel("Windows per second\n(b)")
    b.grid(axis="x", alpha=0.3)
    fig.tight_layout(pad=0.4, w_pad=1.2)
    fig.savefig(out, dpi=300)
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1])
