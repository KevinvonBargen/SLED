#!/usr/bin/env python
"""Collocation sets of the fixed collocation rules of Table 1, at the pre-trained parameters of
one seed, n = 16,384: points in (t, x) coloured by their weight omega (one log colour scale),
and under each panel the points per time interval (32 equal intervals) with the uniform count
n/32 as a dashed line.

    python make_rule_sets.py --out .                 # figures from ./rule_sets_data.npz

Writes rule_sets.pdf/.png (Fig. C.2 of the paper: rows Burgers and KS, columns the six rules) and
rule_sets_<Benchmark>.pdf/.png (one benchmark, six panels, three rows of two). The sets are built
by build_rule_sets.py. Needs matplotlib with a LaTeX installation and ghostscript (gs); CPU only.
"""
import argparse
import os
import subprocess
import tempfile

import numpy as np

N_SLABS = 32
BENCHMARKS = [("burgers", "Burgers"), ("allen_cahn", "AC"), ("kdv", "KdV"), ("ks", "KS")]
RULES = [("uniform", "Uniform"), ("sobol", "Sobol"), ("rad", "RAD"),
         ("pinnacle_k", "PINNACLE-K"), ("pinnacle_s", "PINNACLE-S"),
         ("sled_kout_rho", r"\textsc{Sled}\,$(K_{\mathrm{out}},\,\rho)$")]
LABEL_PLAIN = {"uniform": "Uniform", "sobol": "Sobol", "rad": "RAD",
               "pinnacle_k": "PINNACLE-K", "pinnacle_s": "PINNACLE-S",
               "sled_kout_rho": "SLED (K_out, rho)"}
PAPER_ROWS = ("burgers", "ks")


def weight_cmap():
    """Colour map of the weights omega, the same as in Fig. 1 of the paper: viridis truncated at
    0.85, so the largest weights stay visible on white."""
    from matplotlib import colormaps
    from matplotlib.colors import ListedColormap
    return ListedColormap(colormaps["viridis"](np.linspace(0.0, 0.85, 256)), name="viridis085")


def setup_tex():
    import matplotlib
    tmp = tempfile.mkdtemp(prefix="texstub_")
    with open(os.path.join(tmp, "type1cm.sty"), "w") as fh:   # an empty stub of type1cm
        fh.write("\\ProvidesPackage{type1cm}\n")
    os.environ["TEXINPUTS"] = tmp + os.pathsep + os.environ.get("TEXINPUTS", "")
    matplotlib.use("pdf")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "text.usetex": True,
        "text.latex.preamble": r"\usepackage[T1]{fontenc}\usepackage{lmodern}\usepackage{amsmath}",
        "font.family": "serif", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.5,
        "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.0,
        "ytick.major.size": 2.0, "xtick.minor.size": 1.2, "ytick.minor.size": 1.2,
        "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
        "savefig.dpi": 300, "pdf.compression": 9})
    return plt


def fmt(v, p=None):
    return f"{round(v, 3):g}".replace("-", "$-$")


def nice(lo, hi, nbins=2):
    """At most nbins + 1 round tick values in [lo, hi]."""
    from matplotlib.ticker import MaxNLocator
    t = MaxNLocator(nbins=nbins, steps=[1, 2, 2.5, 5, 10]).tick_values(lo, hi)
    return [v for v in t if lo - 1e-9 <= v <= hi + 1e-9]








# ------------------------------------------------------------------ plotting
def panel_points(ax, X, w, dom, norm, ms, cmap):
    o = np.argsort(-w, kind="stable")                    # small weights (dense regions) on top
    return ax.scatter(X[o, 0], X[o, 1], s=ms, c=w[o], cmap=cmap, norm=norm, lw=0,
                      rasterized=True)


def panel_hist(ah, c, dom, n, cmax, plt):
    edges = np.linspace(dom[0, 0], dom[0, 1], N_SLABS + 1)
    ah.stairs(c, edges, fill=True, color="#257DE0", alpha=0.35, lw=0)
    ah.stairs(c, edges, color="#257DE0", lw=0.7)
    ah.axhline(n / N_SLABS, color="k", lw=0.6, ls=(0, (3, 2)))
    ah.set_xlim(dom[0]); ah.set_ylim(0, 1.05 * cmax)


def style_axes(ax, dom, nb_t=2, nb_x=2):
    ax.set_xlim(dom[0]); ax.set_ylim(dom[1])
    ax.set_xticks(nice(*dom[0], nb_t)); ax.set_yticks(nice(*dom[1], nb_x))
    ax.xaxis.set_major_formatter(fmt)
    ax.yaxis.set_major_formatter(fmt)
    ax.tick_params(pad=1.5)


def colour_norm(D, benchmarks):
    from matplotlib.colors import LogNorm
    ws = [D[f"{b}__{s}__w"] for b in benchmarks for s, _ in RULES]
    return LogNorm(min(w.min() for w in ws), max(w.max() for w in ws))


def colourbar(fig, sc, rect, plt):
    cax = fig.add_axes(rect)
    cb = fig.colorbar(sc, cax=cax)
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(labelsize=7, length=1.8, width=0.4, which="both", pad=1)
    cb.set_label(r"weight $\omega$", fontsize=8, labelpad=1)
    return cb


def plot_paper(D, out, norm_benchmarks):
    plt = setup_tex()
    n = int(D["n"])
    norm = colour_norm(D, norm_benchmarks)
    cmap = weight_cmap()
    W = 6.5
    lm, rm = 0.66, 0.56
    ncol = len(RULES)
    colw = (W - lm - rm) / ncol
    pw = colw - 0.1
    ph, hh, gap_ph, gap_rows = 0.74, 0.34, 0.05, 0.36
    top, bottom = 0.19, 0.30
    nrow = len(PAPER_ROWS)
    H = top + nrow * (ph + gap_ph + hh) + (nrow - 1) * gap_rows + bottom
    fig = plt.figure(figsize=(W, H))
    ms = 0.15
    cmax = max(D[f"{b}__{s}__counts"].max() for b in PAPER_ROWS for s, _ in RULES)
    y = H - top
    sc, ys = None, []
    for r, b in enumerate(PAPER_ROWS):
        dom = D[f"{b}__dom"]
        y_pts = y - ph
        y_hist = y_pts - gap_ph - hh
        ys.append(y_pts)
        for i, (rule, label) in enumerate(RULES):
            x0 = lm + i * colw
            ax = fig.add_axes([x0 / W, y_pts / H, pw / W, ph / H])
            sc = panel_points(ax, D[f"{b}__{rule}__x"], D[f"{b}__{rule}__w"], dom, norm, ms, cmap)
            style_axes(ax, dom)
            ax.set_xticklabels([])
            if i == 0:
                ax.set_ylabel(r"$x$", labelpad=1)
            else:
                ax.set_yticklabels([])
            if r == 0:
                ax.set_title(label, pad=3)
            ah = fig.add_axes([x0 / W, y_hist / H, pw / W, hh / H])
            panel_hist(ah, D[f"{b}__{rule}__counts"], dom, n, cmax, plt)
            ah.set_xticks(nice(*dom[0]))
            ah.xaxis.set_major_formatter(fmt)
            ah.tick_params(pad=1.5)
            ah.yaxis.set_major_locator(plt.MaxNLocator(2, integer=True))
            ah.set_xlabel(r"$t$", labelpad=1)
            if i == 0:
                ah.set_ylabel("points per\ntime interval", labelpad=2, linespacing=1.0,
                              fontsize=7)
            else:
                ah.set_yticklabels([])
        name = dict(BENCHMARKS)[b]
        fig.text(0.03 / W, (y_pts + ph / 2) / H, name, rotation=90, ha="left", va="center",
                 fontsize=8)
        y = y_hist - gap_rows
    colourbar(fig, sc, [(W - rm + 0.1) / W, ys[-1] / H, 0.07 / W, (ys[0] + ph - ys[-1]) / H], plt)
    pdf, png = os.path.join(out, "rule_sets.pdf"), os.path.join(out, "rule_sets.png")
    fig.savefig(pdf)
    plt.close(fig)
    subprocess.run(["gs", "-q", "-sDEVICE=png16m", "-r200", "-o", png, pdf], check=True)
    return W, H, norm


def plot_repo(D, out, b, norm_benchmarks):
    plt = setup_tex()
    n = int(D["n"])
    norm = colour_norm(D, norm_benchmarks)
    cmap = weight_cmap()
    dom = D[f"{b}__dom"]
    W = 6.5
    lm, rm = 0.62, 0.62
    ncol, nrow = 2, 3
    colw = (W - lm - rm) / ncol
    pw = colw - 0.12
    ph, hh, gap_ph, gap_rows = 1.30, 0.48, 0.06, 0.50
    top, bottom = 0.22, 0.32
    H = top + nrow * (ph + gap_ph + hh) + (nrow - 1) * gap_rows + bottom
    fig = plt.figure(figsize=(W, H))
    ms = 0.5
    cmax = max(D[f"{b}__{s}__counts"].max() for s, _ in RULES)
    sc, y_top_pts, y_bot_pts = None, None, None
    for k, (rule, label) in enumerate(RULES):
        r, i = divmod(k, ncol)
        y_pts = H - top - r * (ph + gap_ph + hh + gap_rows) - ph
        y_hist = y_pts - gap_ph - hh
        y_top_pts = y_pts + ph if y_top_pts is None else y_top_pts
        y_bot_pts = y_pts
        x0 = lm + i * colw
        ax = fig.add_axes([x0 / W, y_pts / H, pw / W, ph / H])
        sc = panel_points(ax, D[f"{b}__{rule}__x"], D[f"{b}__{rule}__w"], dom, norm, ms, cmap)
        style_axes(ax, dom, nb_t=4, nb_x=4)
        ax.set_xticklabels([])
        if i == 0:
            ax.set_ylabel(r"$x$", labelpad=1)
        else:
            ax.set_yticklabels([])
        ax.set_title(label, pad=3)
        ah = fig.add_axes([x0 / W, y_hist / H, pw / W, hh / H])
        panel_hist(ah, D[f"{b}__{rule}__counts"], dom, n, cmax, plt)
        ah.set_xticks(nice(*dom[0], 4))
        ah.xaxis.set_major_formatter(fmt)
        ah.tick_params(pad=1.5)
        ah.yaxis.set_major_locator(plt.MaxNLocator(3, integer=True))
        ah.set_xlabel(r"$t$", labelpad=1)
        if i == 0:
            ah.set_ylabel("points per\ntime interval", labelpad=2, linespacing=1.0, fontsize=7)
        else:
            ah.set_yticklabels([])
    colourbar(fig, sc, [(W - rm + 0.12) / W, y_bot_pts / H, 0.08 / W,
                        (y_top_pts - y_bot_pts) / H], plt)
    name = dict(BENCHMARKS)[b]
    pdf = os.path.join(out, f"rule_sets_{name}.pdf")
    png = os.path.join(out, f"rule_sets_{name}.png")
    fig.savefig(pdf)
    plt.close(fig)
    subprocess.run(["gs", "-q", "-sDEVICE=png16m", "-r200", "-o", png, pdf], check=True)
    return W, H, norm


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="folder of rule_sets_data.npz and the figures")
    ap.add_argument("--norm", default="all", choices=["all", "figure"],
                    help="colour scale over all four benchmarks (one colour per weight in every "
                         "figure) or over the panels of each figure")
    args = ap.parse_args()
    out = os.path.abspath(args.out)
    D = dict(np.load(os.path.join(out, "rule_sets_data.npz")))
    allb = [b for b, _ in BENCHMARKS]
    W, H, norm = plot_paper(D, out, allb if args.norm == "all" else list(PAPER_ROWS))
    print(f"rule_sets.pdf: {W} x {H:.2f} in, omega scale {norm.vmin:.4g}..{norm.vmax:.4g}")
    for b, name in BENCHMARKS:
        W, H, norm = plot_repo(D, out, b, allb if args.norm == "all" else [b])
        print(f"rule_sets_{name}.pdf: {W} x {H:.2f} in, omega scale {norm.vmin:.4g}..{norm.vmax:.4g}")
    for b, name in BENCHMARKS:
        for s, _ in RULES:
            c, w = D[f"{b}__{s}__counts"], D[f"{b}__{s}__w"]
            print(f"  {name:8s} {LABEL_PLAIN[s]:18s} intervals {c.min()}..{c.max()} "
                  f"(argmax {c.argmax()}) w {w.min():.4g}..{w.max():.4g}")


if __name__ == "__main__":
    main()
