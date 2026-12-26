# -*- coding: utf-8 -*-
"""Figures of the revised paper (Figs. 6 to 9, 12, 15 and 16).

Same canvases, data and drawing code as render_paper_figs.py, with three
changes:

* SZ3 sizes count SZ3's compressed stream only. The earlier figures counted
  the whole HDF5 file, which adds a fixed 4,024-byte wrapper
  (paper_results/lattice/revision/sz3_overhead.json). Figs. 9 and 15.
* The ZFP SMAPE curves in Fig. 12(b) come from the unmodified data
  (zfp_smape_dense_unmodified.json); the PAA markers from
  paper_results/realworld_no_offset.
* Every text element prints at 10 pt: canvas size = 10 x canvas width /
  printed width.

Usage: python render_revision_figs.py <out_dir> [9 12 15]
Writes image9.png, image12.png and image16.png.
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import render_paper_figs as R  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

REV = os.path.join(R.LAT, "revision")
OVH = 4024  # bytes of HDF5 file wrapper around the SZ3 stream
NBYTES = {"air_quality": 520000, "appliances": 1120000, "metro_traffic": 200000,
          "metropt3": 15 * 1516948 * 8}
PRINT_IN = {9: 6.767, 12: 6.766, 15: 3.479, 16: 3.061}

for ds in R.RW:
    R.RW[ds] = json.load(open(os.path.join(R.PROJECT_ROOT, "paper_results", "realworld_no_offset",
                                           ds + "_results.json")))["results"]


def fs_for(n_canvas_px, printed_in):
    return 10.0 * (n_canvas_px / 300.0) / printed_in


def set_fonts(fs):
    plt.rcParams.update({"font.size": fs, "axes.labelsize": fs, "axes.titlesize": fs,
                         "xtick.labelsize": fs, "ytick.labelsize": fs, "legend.fontsize": fs})


def sz3_payload_curve(key, iso):
    nb = NBYTES[key]
    return [dict(p, ratio=p["ratio"] - OVH / nb) for p in iso[key]["sz3"]]


def fig9(out):
    fs = fs_for(R.SIZES[9][0], PRINT_IN[9])
    set_fonts(fs)
    names = {"uci_air_quality": "Air Quality", "uci_appliances_energy": "Appliances",
             "uci_metro_traffic": "Metro Traffic"}
    letters = {"uci_air_quality": "(a)", "uci_appliances_energy": "(b)", "uci_metro_traffic": "(c)"}
    iso = json.load(open(os.path.join(R.LAT, "iso_rmse.json")))
    iso_key = {"uci_air_quality": "air_quality", "uci_appliances_energy": "appliances",
               "uci_metro_traffic": "metro_traffic"}
    fig, axes = R.newfig(9, ncols=3)
    for ax, (ds, nm) in zip(axes, names.items()):
        first = ds == "uci_air_quality"
        for m, lab, c, mk in [("paa", "PAA", R.ORANGE, "v"), ("sax", "SAX", R.GRAY, "x")]:
            r = R.RW[ds].get(m)
            if r and "metrics" in r and 1e-12 < r["metrics"]["rmse"] < 1e10:
                ax.plot(1 / r["ratio"], r["metrics"]["rmse"], mk, color=c, ms=7, label=lab if first else None)
        zsw = sorted([(1 / p["ratio"], max(p["rmse"], 1e-7)) for p in iso[iso_key[ds]]["zfp"]
                      if p["ratio"] > 0 and p["rmse"] > 0])
        ax.plot([p[0] for p in zsw], [p[1] for p in zsw], "P-", color=R.BLUE, ms=5, lw=1.2,
                label="ZFP" if first else None)
        ssw = sorted([(1 / p["ratio"], max(p["rmse"], 1e-7)) for p in sz3_payload_curve(iso_key[ds], iso)
                      if p["ratio"] > 0 and p["rmse"] > 0])
        ax.plot([p[0] for p in ssw], [p[1] for p in ssw], "s-", color="#e377c2", ms=4, lw=1.2,
                label="SZ3" if first else None)
        lz = sorted((1 / r, m) for m, r in R.lfzip_curve(iso_key[ds]))
        ax.plot([p[0] for p in lz], [p[1] for p in lz], "o-", color=R.LFZIP_C, ms=3.5, lw=1.2,
                label="LFZip" if first else None)
        for mode, c, mk, lab in [("abs", R.GREEN, "^", "TRACQ (abs)"), ("rel", R.PURPLE, "d", "TRACQ (rel)")]:
            sweep = sorted([r for r in R.LR[ds].values() if r["candidate"] == "C2_bank" and r["mode"] == mode],
                           key=lambda r: r["ratio"])
            ax.plot([1 / r["ratio"] for r in sweep], [r["rmse"] for r in sweep], mk + "-", color=c,
                    ms=5, lw=1.2, label=lab if first else None)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(plt.LogLocator(base=10, numticks=5))
        ax.set_xlabel("Compression factor")
        R.plabel(ax, f"{letters[ds]} {nm}")
        if first:
            ax.set_ylabel("RMSE")
    fig.legend(loc="lower center", ncols=4, frameon=True, framealpha=0.95,
               columnspacing=1.2, handletextpad=0.5, borderpad=0.35)
    fig.tight_layout(rect=[0, 0.17, 1, 1], w_pad=0.6)
    fig.savefig(os.path.join(out, "image9.png"), dpi=300)
    plt.close(fig)


def fig12(out):
    fs = fs_for(R.SIZES[12][0], PRINT_IN[12])
    set_fonts(fs)
    ZS = json.load(open(os.path.join(REV, "zfp_smape_dense_unmodified.json")))
    pv = R.PT["SMAPE_pervar"]
    order = np.argsort(pv["var_mean_abs"])
    fig, axes = R.newfig(12, ncols=2)
    ax = axes[0]
    x = np.arange(len(order))
    for key, c, mk, lab in [("base_16bit", R.GRAY, "o", "Naive (16b)"),
                            ("enh_rel_eps1e-2", R.GREEN, "^", "TRACQ (0.01)"),
                            ("enh_rel_eps1e-3", R.PURPLE, "d", "TRACQ (0.001)"),
                            ("zfp_tol_0.1", R.BLUE, "P", "ZFP (0.1)")]:
        ls = "--" if key == "base_16bit" else "-"
        ax.plot(x, np.array(pv[key])[order], marker=mk, ls=ls, color=c, ms=4, lw=1, label=lab)
    ax.set_yscale("log")
    ax.set_ylim(3e-6, 3e6)
    ax.set_yticks([1e-4, 1e-2, 1e0])
    ax.set_xlabel("Variable (sorted by mean magnitude)")
    ax.set_ylabel("Per-variable SMAPE")
    R.plabel(ax, "(a)")
    ax.legend(ncols=1, loc="upper right", labelspacing=0.2, borderpad=0.3, handlelength=1.6,
              handletextpad=0.4)

    ax = axes[1]
    for ds, dsl in [("uci_air_quality", "o"), ("uci_appliances_energy", "s"), ("uci_metro_traffic", "^")]:
        sweep = sorted([r for r in R.LR[ds].values() if r["candidate"] == "C2_bank" and r["mode"] == "rel"],
                       key=lambda r: r["ratio"])
        ax.plot([1 / r["ratio"] for r in sweep], [r["smape"] for r in sweep], dsl + "-",
                color=R.PURPLE, ms=4, lw=1)
        zs = sorted([(1 / p["ratio"], p["smape"]) for p in ZS[ds] if p["ratio"] > 0])
        ax.plot([p[0] for p in zs], [p[1] for p in zs], dsl + "-", color=R.BLUE, ms=4, lw=1)
        r = R.RW[ds].get("paa")
        if r:
            ax.plot(1 / r["ratio"], r["metrics"].get("smape", 0), dsl, color=R.ORANGE, ms=6)
    handles = [Line2D([], [], color=R.PURPLE, marker="s", ls="-", label="TRACQ (rel)"),
               Line2D([], [], color=R.BLUE, marker="s", ls="-", label="ZFP"),
               Line2D([], [], color=R.ORANGE, marker="s", ls="", label="PAA"),
               Line2D([], [], color="k", marker="o", ls="", label="Air Quality"),
               Line2D([], [], color="k", marker="s", ls="", label="Appliances"),
               Line2D([], [], color="k", marker="^", ls="", label="Metro Traffic")]
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(8e-7, 3e3)
    ax.set_yticks([1e-5, 1e-3, 1e-1])
    ax.set_xlabel("Compression factor")
    ax.set_ylabel("SMAPE")
    R.plabel(ax, "(b)")
    ax.legend(handles=handles, ncols=2, loc="upper center", labelspacing=0.2, borderpad=0.3,
              handlelength=1.2, handletextpad=0.4, columnspacing=0.8)
    fig.tight_layout(w_pad=0.8)
    fig.savefig(os.path.join(out, "image12.png"), dpi=300)
    plt.close(fig)


def fig15(out):
    fs = fs_for(1044, PRINT_IN[15])
    set_fonts(fs)
    iso = json.load(open(os.path.join(R.LAT, "iso_rmse.json")))
    pay = json.load(open(os.path.join(REV, "sz3_payload_iso.json")))
    fig, ax = plt.subplots(figsize=(1044 / 300, 780 / 300))
    names = {"air_quality": ("Air Quality", R.RED, "o"), "appliances": ("Appliances", R.GREEN, "s"),
             "metro_traffic": ("Metro Traffic", R.PURPLE, "d"), "metropt3": ("MetroPT-3", R.BLUE, "^")}
    for key, (lab, c, mk) in names.items():
        rows = iso[key]["iso3"]
        prow = {round(np.log10(p["rmse"]), 6): p["sz3_payload_ratio"] for p in pay[key]}
        lz = R.lfzip_curve(key)
        lx = np.log10([p[0] for p in lz])
        ly = np.log10([p[1] for p in lz])
        adv = []
        for r in rows:
            cands = []
            if r.get("zfp_ratio") and r["zfp_ratio"] > 0:
                cands.append(r["zfp_ratio"])
            if r.get("sz3_ratio") and r["sz3_ratio"] > 0:
                cands.append(prow[round(np.log10(r["rmse"]), 6)])
            if lz[0][0] <= r["rmse"] <= lz[-1][0]:
                cands.append(float(10 ** np.interp(np.log10(r["rmse"]), lx, ly)))
            adv.append(min(cands) / r["tracq_ratio"])
        ax.plot([r["rmse"] for r in rows], adv, mk + "-", color=c, ms=4.5, lw=1.4, label=lab)
        print(key, "median best-competitor advantage %.2f, min %.2f" % (np.median(adv), min(adv)))
    ax.axhline(1.0, color="black", ls=":", lw=1.2)
    ax.set_xscale("log")
    ax.set_xlabel("RMSE (matched)")
    ax.set_ylabel("Best competitor ÷\nTRACQ size")
    ax.set_ylim(0.6, 5.4)
    ax.legend(ncols=2, loc="upper left", framealpha=0.95, columnspacing=0.8, handletextpad=0.4,
              handlelength=1.5, borderpad=0.3)
    fig.tight_layout(pad=0.6)
    fig.savefig(os.path.join(out, "image16.png"), dpi=300)
    plt.close(fig)


def _mean_ci(v):
    from scipy import stats
    v = np.asarray(v, dtype=float)
    m = v.mean()
    h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return m, m - h, m + h


def fig16(out):
    """Node-parallel scaling, mean of 30 runs (15 on each of two Stampede3
    nodes) with 95% confidence intervals."""
    fs = fs_for(1044, PRINT_IN[16])
    set_fonts(fs)
    d = os.path.join(REV, "stampede3_scaling30")
    A = json.load(open(os.path.join(d, "scaling30_A.json")))
    B = json.load(open(os.path.join(d, "scaling30_B.json")))
    S, Wk = A["strong"] + B["strong"], A["weak"] + B["weak"]
    counts = sorted({r["workers"] for r in S})

    def walls(runs, w, key="wall_s"):
        return [r[key] for r in runs if r["workers"] == w]

    fig, axes = plt.subplots(nrows=2, figsize=(1044 / 300, 1500 / 300))
    ax = axes[0]
    base = np.mean(walls(S, 1))
    sp, lo, hi = [], [], []
    for w in counts:
        m, a, b = _mean_ci(walls(S, w))
        sp.append(base / m)
        lo.append(base / b)
        hi.append(base / a)
    sp, lo, hi = map(np.array, (sp, lo, hi))
    print("strong speedup", dict(zip(counts, np.round(sp, 1))), "112 CI", lo[-1], hi[-1])
    ax.plot(counts, counts, "--", color="black", lw=1.1, label="Ideal")
    ax.errorbar(counts, sp, yerr=[sp - lo, hi - sp], fmt="o-", color=R.GREEN, ms=4.5, lw=1.5,
                capsize=2.5, label="Measured")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)
    ax.set_xticks(counts, [("" if c == 56 else str(c)) for c in counts])
    ax.set_xlabel("Workers")
    ax.set_ylabel("Speedup")
    R.plabel(ax, "(a)")
    ax.legend(loc="upper left", handlelength=1.2, borderpad=0.25, labelspacing=0.2, handletextpad=0.4)

    ax = axes[1]
    wbase = np.mean(walls(Wk, 1))
    eff, elo, ehi, enc, nlo, nhi = [], [], [], [], [], []
    for w in counts:
        m, a, b = _mean_ci(walls(Wk, w))
        eff.append(100 * wbase / m)
        elo.append(100 * wbase / b)
        ehi.append(100 * wbase / a)
        m, a, b = _mean_ci(walls(Wk, w, "enc_core_mbs"))
        enc.append(m)
        nlo.append(a)
        nhi.append(b)
    eff, elo, ehi, enc, nlo, nhi = map(np.array, (eff, elo, ehi, enc, nlo, nhi))
    print("weak efficiency", dict(zip(counts, np.round(eff, 1))), "enc/core", np.round(enc))
    ax.errorbar(counts, eff, yerr=[eff - elo, ehi - eff], fmt="s-", color=R.BLUE, ms=4.5, lw=1.5,
                capsize=2.5)
    ax.axhline(100, color="black", ls="--", lw=1.1)
    ax.set_xscale("log", base=2)
    ax.set_xticks(counts, [("" if c == 56 else str(c)) for c in counts])
    ax.set_ylim(0, 115)
    ax.set_xlabel("Workers")
    ax.set_ylabel("Parallel efficiency (%)", color=R.BLUE)
    R.plabel(ax, "(b)")
    ax2 = ax.twinx()
    ax2.errorbar(counts, enc, yerr=[enc - nlo, nhi - enc], fmt="^-", color=R.GREEN, ms=4.5, lw=1.3,
                 capsize=2.5)
    ax2.set_ylabel("Encode throughput\n(MB/s per core)", color=R.GREEN)
    ax2.set_ylim(0, max(nhi) * 1.25)
    ax2.grid(False)
    fig.tight_layout(pad=0.6)
    fig.savefig(os.path.join(out, "image17.png"), dpi=300)
    plt.close(fig)


# ---- Figs. 6-8: single-core throughput, 30 runs on one Stampede3 node ----
# stampede3_repeat_bench/repeat_bench.json (job 3757785, exclusive SPR node,
# one untimed warm-up then 30 timed runs). Error bars are 95% t-intervals.
RB_DIR = os.path.join(REV, "stampede3_repeat_bench")
PRINT_IN.update({6: 6.767, 7: 5.834, 8: 5.833})


def _rb():
    return json.load(open(os.path.join(RB_DIR, "repeat_bench.json")))


# Compiled (Numba) fast path, revision 1.1: job 3785796, same node type and
# harness (repeat_bench_numba.py). It also re-timed TRACQ NumPy and ZFP. For those
# two codecs each bar is the job with the higher mean, per cell and direction,
# taken whole (mean and its own interval) from that job; see throughput_select.py.
# Gzip and Delta+Zstd in Fig. 7 come from repeat_bench.json (job 3757785) only.
import throughput_select as TS  # noqa: E402

NB_KEY = TS.NUMBA
NB_COLOR = "#17becf"


def _err(s):
    return [[s["mean"] - s["ci95_lo"]], [s["ci95_hi"] - s["mean"]]]


EB = dict(ecolor="black", capsize=2.5, error_kw=dict(lw=0.9, capthick=0.9))


def fig6(out):
    """(a) encode and (b) decode throughput on the synthetic sizes. image6.png."""
    W_, H_ = R.SIZES[6]
    set_fonts(fs_for(W_, PRINT_IN[6]))
    sizes = TS.cells("fig6")
    x = np.arange(len(sizes))
    w = 0.27
    series = ((-w, "tracq_fast_p1_z1_eps0.001", R.GREEN, "TRACQ (NumPy)"),
              (0.0, NB_KEY, NB_COLOR, "TRACQ (Numba)"),
              (w, "zfp_tol_0.001", R.BLUE, "ZFP"))
    fig, axes = plt.subplots(ncols=2, figsize=(W_ / 300, H_ / 300))
    for ax, key, letter in zip(axes, ["enc_mbs", "dec_mbs"], ["(a)", "(b)"]):
        for dx, codec, c, lab in series:
            for i, s in enumerate(sizes):
                st, _ = TS.pick("fig6", s, codec, key)
                ax.bar(x[i] + dx, st["mean"], w, color=c, edgecolor="black", lw=0.5,
                       yerr=_err(st), label=lab if i == 0 else None, **EB)
        ax.set_xticks(x, [s.replace("x", "×") for s in sizes], rotation=20, ha="right",
                      rotation_mode="anchor")
        ax.set_xlabel("Variables × time steps")
        ax.set_ylabel("Throughput (MB/s)")
        top = max(TS.pick("fig6", s, c, key)[0]["ci95_hi"] for s in sizes for _, c, _, _ in series)
        ax.set_ylim(0, top * 1.45)
        R.plabel(ax, letter)
        ax.legend(loc="upper left", ncols=2, handlelength=1.2, borderpad=0.25,
                  columnspacing=0.8, handletextpad=0.4, labelspacing=0.2)
        ax.set_axisbelow(True)
    fig.tight_layout(pad=0.5)
    fig.savefig(os.path.join(out, "image6.png"), dpi=300)
    plt.close(fig)


def fig7(out):
    """Encode throughput on the UCI datasets (log scale). image7.png."""
    W_, H_ = R.SIZES[7]
    set_fonts(fs_for(W_, PRINT_IN[7]))
    names = {"uci_air_quality": "Air Quality", "uci_appliances_energy": "Appliances",
             "uci_metro_traffic": "Metro Traffic"}
    methods = [("gzip", "Gzip", R.GRAY), ("delta_zstd", "Delta+Zstd", R.ORANGE),
               ("tracq_fast_p1_z1_eps0.001", "TRACQ (NumPy)", R.GREEN),
               (NB_KEY, "TRACQ (Numba)", NB_COLOR),
               ("zfp_tol_0.001", "ZFP", R.BLUE)]
    x = np.arange(len(names))
    w = 0.16
    fig, ax = plt.subplots(figsize=(W_ / 300, H_ / 300))
    for i, (key, lab, c) in enumerate(methods):
        for j, ds in enumerate(names):
            st, _ = TS.pick("uci", ds, key, "enc_mbs")
            ax.bar(x[j] + (i - 2) * w, st["mean"], w, color=c, edgecolor="black", lw=0.5,
                   yerr=_err(st), label=lab if j == 0 else None, **EB)
    ax.set_xticks(x, list(names.values()))
    ax.set_ylabel("Encode throughput (MB/s)")
    ax.set_yscale("log")
    ax.set_ylim(1, 1e5)
    ax.legend(ncols=3, loc="upper center", handlelength=1.0, borderpad=0.25,
              columnspacing=1.0, handletextpad=0.3, labelspacing=0.2)
    ax.set_axisbelow(True)
    fig.tight_layout(pad=0.5)
    fig.savefig(os.path.join(out, "image7.png"), dpi=300)
    plt.close(fig)


def fig8(out):
    """(a) synthetic streams: encode throughput and peak resident memory;
    (b) MetroPT-3 (15 sensors) encode throughput and compression factor. image8.png."""
    W_, H_ = R.SIZES[8]
    set_fonts(fs_for(W_, PRINT_IN[8]))
    rb = _rb()
    rss = json.load(open(os.path.join(RB_DIR, "stream_rss.json")))["rss_mb"]
    rows = [int(k) for k in rb["fig8_stream"]]
    fig, axes = plt.subplots(ncols=2, figsize=(W_ / 300, H_ / 300))
    ax = axes[0]
    st = [rb["fig8_stream"][str(r)] for r in rows]
    m = np.array([s["mean"] for s in st])
    ax.errorbar(rows, m, yerr=[m - [s["ci95_lo"] for s in st], [s["ci95_hi"] for s in st] - m],
                fmt="o-", color=R.BLUE, lw=1.5, ms=5, capsize=2.5)
    ax.set_xscale("log")
    ax.set_xlabel("Total rows processed")
    ax.set_ylabel("Encode (MB/s)", color=R.BLUE)
    ax.tick_params(axis="y", labelcolor=R.BLUE)
    ax.set_ylim(0, m.max() * 1.3)
    ax2 = ax.twinx()
    rm, rlo, rhi = zip(*[_mean_ci(rss[str(r)]) for r in rows])
    rm, rlo, rhi = map(np.array, (rm, rlo, rhi))
    ax2.errorbar(rows, rm, yerr=[rm - rlo, rhi - rm], fmt="s-", color=R.RED, lw=1.5, ms=5,
                 capsize=2.5)
    ax2.set_ylabel("Peak RSS (MiB)", color=R.RED)
    ax2.tick_params(axis="y", labelcolor=R.RED)
    ax2.set_ylim(0, rm.max() * 2.2)
    ax2.grid(False)
    ax.set_xlim(5e5, 2e8)
    ax.set_xticks(rows)
    R.plabel(ax, "(a)")

    ax = axes[1]
    mp = rb["fig8_metropt"]
    keys = ["fast_z1", "archival_z19", "gzip6"]
    x = np.arange(3)
    w = 0.34
    for i, k in enumerate(keys):
        s = mp[k]["enc_mbs"]
        ax.bar(x[i] - w / 2, s["mean"], w, color=R.GREEN, edgecolor="black", lw=0.5,
               yerr=_err(s), label="Encode MB/s" if i == 0 else None, **EB)
    ax.set_ylabel("Encode (MB/s)")
    ax3 = ax.twinx()
    ax3.bar(x + w / 2, [mp["mb"] * 1e6 / mp[k]["bytes"] for k in keys], w, color=R.PURPLE,
            edgecolor="black", lw=0.5, label="Compression factor")
    ax3.set_ylabel("Compression factor")
    ax3.grid(False)
    ax.set_xticks(x, ["Fast", "Archival", "Gzip"])
    R.plabel(ax, "(b)")
    ax.set_ylim(0, mp["fast_z1"]["enc_mbs"]["ci95_hi"] * 1.45)
    ax3.set_ylim(0, 75)
    h1, l1 = ax.get_legend_handles_labels()
    h3, l3 = ax3.get_legend_handles_labels()
    ax.legend(h1 + h3, l1 + l3, loc="upper right", handlelength=1.2, borderpad=0.25,
              labelspacing=0.2, handletextpad=0.4)
    ax.set_axisbelow(True)
    fig.tight_layout(pad=0.5)
    fig.savefig(os.path.join(out, "image8.png"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    for n in sys.argv[2:] or ["9", "12", "15"]:
        {"6": fig6, "7": fig7, "8": fig8,
         "9": fig9, "12": fig12, "15": fig15, "16": fig16}[n](out)
        print("fig", n, "written")
