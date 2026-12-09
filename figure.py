
import os

import matplotlib.pyplot as plt
import pandas as pd

INK, MUTED = "#1a1a1a", "#7a7a7a"
SETS = {   #
    "isotropic": ("isotropic Gaussian", MUTED, "o"),
    "full_sum": ("full Minkowski sum", "#2c5f9e", "s"),
    "full_sum_a0.1": ("full sum, peaked mixing", "#c0583a", "D"),
    "sparse_sum": ("sparse sum (2 of 12 tiles)", "#2a8a6a", "^"),
    "mixture": ("12 clusters", "#c9962c", "v"),
    "simplex_a0.1": ("simplex, corners sampled", "#8c3f88", "P"),
    "simplex_a1": ("simplex, corners not sampled", "#8a8f2a", "X"),
}
REAL, LN_GAUSS = "#a51c30", "#3a3a3a"   

plt.rcParams.update({"font.family": "serif",
                     "font.serif": ["Linux Libertine O", "Libertinus Serif", "Times New Roman", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 7, "axes.edgecolor": INK,
                     "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in",
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "legend.fontsize": 6,
                     "lines.linewidth": 1.0, "lines.markersize": 3.2})

interp = pd.read_csv("results/interp_d64.csv")
interp_dino = pd.read_csv("results/interp_dino.csv")
aa = pd.read_csv("results/aa.csv")
aa_dino = pd.read_csv("results/aa_dino.csv")
blocks = pd.read_csv("results/blocks.csv").set_index("set")
blocks["ratio"] = blocks.score / blocks.null_score

fig, ax = plt.subplots(2, 3, figsize=(7, 4.8), layout="constrained")


def line(a, d, x, y, label, colour, marker="o", ls="-", band=None):
    a.plot(d[x], d[y], ls, color=colour, marker=marker, label=label)
    if band is not None:
        a.fill_between(d[x], band[0], band[1], color=colour, alpha=0.15, lw=0)


def mean_sd(d, by):   
    g = d.groupby(by).ratio
    return g.mean().reset_index().assign(lo=g.mean().values - g.std().values, hi=g.mean().values + g.std().values)


def median_iqr(d):   
    g = d.groupby("p").gap
    return g.median().reset_index().assign(lo=g.quantile(.25).values, hi=g.quantile(.75).values)



for name in ["full_sum", "full_sum_a0.1", "sparse_sum", "mixture"]:
    label, c, m = SETS[name]
    d = mean_sd(interp[(interp.dataset == name) & (interp.norm == "raw")], "n")
    line(ax[0, 0], d, "n", "ratio", label, c, m, band=(d.lo, d.hi))
d = mean_sd(interp[(interp.dataset == "full_sum") & (interp.norm == "ln")], "n")
line(ax[0, 0], d, "n", "ratio", "full sum after LayerNorm", SETS["full_sum"][1], "s", "--")

for v, ls in [("post", "-"), ("pre", "--")]:
    d = mean_sd(interp_dino[(interp_dino.version == v) & (interp_dino.set == "real") & (interp_dino.pairs == "across")], "n")
    line(ax[1, 0], d, "n", "ratio", f"DINOv2, {v}-norm", REAL, "o", ls, band=(d.lo, d.hi))
for s, label, c in [("gauss", "matched Gaussian", MUTED), ("ln_gauss", "Gaussian + DINOv2 LayerNorm", LN_GAUSS)]:
    d = mean_sd(interp_dino[(interp_dino.version == "post") & (interp_dino.set == s)], "n")
    line(ax[1, 0], d, "n", "ratio", label, c, "o")

for a in ax[:, 0]:
    a.set_xscale("log")
    a.set_xlabel("number of points n")
    a.set_ylabel("midpoint / held-out distance")
    a.axhline(1, color="#c2c2c2", lw=0.8)


for name in ["full_sum", "full_sum_a0.1", "mixture", "simplex_a0.1", "simplex_a1"]:
    label, c, m = SETS[name]
    d = median_iqr(aa[(aa.dataset == name) & (aa.norm == "raw")])
    line(ax[0, 1], d, "p", "gap", label, c, m)
d = median_iqr(aa[(aa.dataset == "simplex_a0.1") & (aa.norm == "ln")])
line(ax[0, 1], d, "p", "gap", "simplex after LayerNorm", SETS["simplex_a0.1"][1], "P", "--")

for v, s, label, c, ls in [("post", "real", "DINOv2, post-norm", REAL, "-"),
                           ("post", "ln_gauss", "Gaussian + DINOv2 LayerNorm", LN_GAUSS, "-"),
                           ("pre", "real", "DINOv2, pre-norm", REAL, "--"),
                           ("pre", "gauss", "matched Gaussian, pre-norm", MUTED, "--")]:
    d = median_iqr(aa_dino[(aa_dino.version == v) & (aa_dino.set == s)])
    line(ax[1, 1], d, "p", "gap", label, c, "o", ls, band=(d.lo, d.hi))

for a in ax[:, 1]:
    a.set_xticks([3, 5, 10, 20])
    a.set_xlabel("number of archetypes p")
    a.set_ylabel("convexity gap")
    a.set_ylim(0, 1)


for a, highlight in [(ax[0, 2], False), (ax[1, 2], True)]:
    for name in ["isotropic", "full_sum", "full_sum_a0.1", "sparse_sum", "mixture"]:
        label, c, m = SETS[name]
        r = blocks.loc[name]
        a.scatter(r.ratio, r.blocks_per_point, s=18, marker=m, label=None if highlight else label,
                  color="none" if highlight else c, edgecolor=MUTED if highlight else c)
    a.set_xscale("log")
    a.set_xlabel("block score / shuffled-null score")
    a.set_ylabel("blocks used per point")
for v, m in [("pre", "o"), ("post", "s")]:
    r = blocks.loc[f"dino_{v}"]
    ax[1, 2].scatter(r.ratio, r.blocks_per_point, s=24, marker=m, color=REAL, label=f"DINOv2, {v}-norm")

titles = [["A. Interpolation", "B. Archetypal analysis", "C. Co-activation blocks"],
          ["DINOv2 vs surrogates", "DINOv2 vs surrogates", "DINOv2 (synthetic in grey)"]]
for i in range(2):
    for j in range(3):
        ax[i, j].set_title(titles[i][j], loc="left", color=INK, fontsize=7.5)

handles, labels = [], []
for a in ax[0]:
    for h, l in zip(*a.get_legend_handles_labels()):
        if l not in labels:
            handles.append(h)
            labels.append(l)
fig.legend(handles, labels, loc="outside upper center", ncol=4)
for a, loc in zip(ax[1], ["upper left", "upper left", "center right"]):
    a.legend(loc=loc)

os.makedirs("figures", exist_ok=True)
fig.savefig("figures/fig17_tests.pdf")
fig.savefig("figures/fig17_tests.png", dpi=200)
