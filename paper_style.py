"""Figure 17 drawn the way the paper draw it
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.sparse.csgraph import dijkstra
from scipy.spatial.distance import squareform
from sklearn.neighbors import NearestNeighbors, kneighbors_graph

from blocks import codes
from data import gaussian_like

TOKENS = sys.argv[1] if len(sys.argv) > 1 else "tokens"
N_PAIRS = 50
T = np.linspace(0, 1, 21)

LINE, GRAPH, AA_C, MUTED = "#2d4a5c", "#45a6ec", "#3a32a8", "#7a7a7a"
HEAT = plt.get_cmap("viridis").copy()
HEAT.set_bad(HEAT(0))
rng = np.random.default_rng(0)

real = np.load(f"{TOKENS}/postnorm_50.npy").reshape(-1, 768).astype(np.float64)
gauss = gaussian_like(real, len(real), rng)


def paths(X):
    
    nn = NearestNeighbors(n_neighbors=1).fit(X)
    G = kneighbors_graph(X, 10, mode="distance")
    G = G.maximum(G.T)
    a = rng.choice(len(X), N_PAIRS, replace=False)
    b = (a + rng.integers(1, len(X), N_PAIRS)) % len(X)
    dist, pred = dijkstra(G, indices=a, return_predecessors=True)
    line, graph = [], []
    for i in range(N_PAIRS):
        if not np.isfinite(dist[i, b[i]]):
            continue
        path = [b[i]]
        while path[-1] != a[i]:
            path.append(pred[i, path[-1]])
        P = X[path[::-1]]
        seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
        s = np.concatenate([[0], np.cumsum(seg)]) / seg.sum()
        k = np.clip(np.searchsorted(s, T, side="right") - 1, 0, len(seg) - 1)
        u = ((T - s[k]) / (s[k + 1] - s[k]))[:, None]
        graph.append(nn.kneighbors(P[k] + u * (P[k + 1] - P[k]))[0][:, 0])
        line.append(nn.kneighbors(X[a[i]] + T[:, None] * (X[b[i]] - X[a[i]]))[0][:, 0])
    return np.array(line), np.array(graph)


def coactivation(A):
    
    C = A.T @ A
    norm = np.sqrt(np.diag(C)) + 1e-12
    C = C / np.outer(norm, norm)
    order = leaves_list(linkage(squareform(1 - C, checks=False), "average"))
    C = C[order][:, order]
    np.fill_diagonal(C, np.nan)
    return C


A = codes(real)
mats = [coactivation(A), coactivation(np.column_stack([rng.permutation(a) for a in A.T]))]
curves = [paths(real), paths(gauss)]
aa = pd.read_csv("results/aa_dino.csv")
aa = aa[aa.version == "post"].groupby(["set", "p"])[["pca", "aa", "kmeans"]]

plt.rcParams.update({"font.family": "serif",
                     "font.serif": ["Linux Libertine O", "Libertinus Serif", "Times New Roman", "DejaVu Serif"],
                     "font.size": 7, "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in",
                     "axes.spines.top": False, "axes.spines.right": False,
                     "lines.linewidth": 1.0, "lines.markersize": 3.2})
fig, ax = plt.subplots(2, 3, figsize=(7, 4.2), layout="constrained")
names = [("A. Interpolation, DINOv2", "B. Archetypal analysis, DINOv2", "C. Co-activation, DINOv2"),
         ("Control: matched Gaussian", "Control: per-image Gaussian", "Control: shuffled codes")]
for row in range(2):
    a = ax[row, 0]
    for (y, label, c) in [(curves[row][0], "linear interp.", LINE), (curves[row][1], "graph interp.", GRAPH)]:
        a.plot(T, y.mean(axis=0), color=c, label=label)
        a.fill_between(T, *np.percentile(y, [25, 75], axis=0), color=c, alpha=0.15, lw=0)
    a.set_xlabel("position along the path t")
    a.set_ylabel("distance to the nearest token")

    a = ax[row, 1]
    med, q1, q3 = aa.median().loc[["real", "gauss"][row]], aa.quantile(.25).loc[["real", "gauss"][row]], aa.quantile(.75).loc[["real", "gauss"][row]]
    a.plot(med.index, med.aa, color=AA_C, marker="o", label="archetypal analysis (p)")
    a.fill_between(med.index, q1.aa, q3.aa, color=AA_C, alpha=0.15, lw=0)
    a.plot(med.index, med.pca, "--", color=MUTED, label="PCA (p - 1), lower bound")
    a.plot(med.index, med.kmeans, ":", color=MUTED, label="k-means (p), upper bound")
    a.set_xticks([3, 5, 10, 20])
    a.set_xlabel("number of archetypes p")
    a.set_ylabel("fraction of variance unexplained")

    a = ax[row, 2]
    im = a.imshow(mats[row], cmap=HEAT, vmin=0, vmax=np.nanpercentile(mats[0], 99))
    a.set_xticks([])
    a.set_yticks([])
    a.set_xlabel("archetypes, reordered by clustering")

    for j in range(3):
        ax[row, j].set_title(names[row][j], loc="left", fontsize=7.5)
    for j in range(2):
        ax[row, j].legend(frameon=False, fontsize=6)
fig.colorbar(im, ax=ax[:, 2], shrink=0.6, label="co-activation (cosine)")
for j in range(2):  
    lo = min(ax[0, j].get_ylim()[0], ax[1, j].get_ylim()[0])
    hi = max(ax[0, j].get_ylim()[1], ax[1, j].get_ylim()[1])
    ax[0, j].set_ylim(lo, hi)
    ax[1, j].set_ylim(lo, hi)

os.makedirs("figures", exist_ok=True)
fig.savefig("figures/fig17_paper_style.pdf")
fig.savefig("figures/fig17_paper_style.png", dpi=200)