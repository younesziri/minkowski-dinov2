"""toy figure: the three facts behind the critique of Figure 177, drawn in 2d

"""
import os

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import ConvexHull
from sklearn.cluster import KMeans

from aa import aa_fit, sq_error
from data import layernorm

DATA, PICK, GREY, PAPER = "#2c5f9e", "#c0583a", "#555555", "#f3efe8"
plt.rcParams.update({"font.family": "serif", "font.size": 7, "axes.labelsize": 6.5, "mathtext.fontset": "stix",
                     "font.serif": ["Linux Libertine O", "Libertinus Serif", "Times New Roman", "DejaVu Serif"]})
rng = np.random.default_rng(0)


T1 = np.array([[np.cos(a), np.sin(a)] for a in np.pi / 2 + 2 * np.pi * np.arange(3) / 3])
T2 = -0.6 * T1
sums = (T1[:, None] + T2[None]).reshape(-1, 2)
hull = sums[ConvexHull(sums).vertices]
pairs = [(k, l) for k in range(9) for l in range(k + 1, 9)]
gap = [np.min(np.linalg.norm(sums - (sums[k] + sums[l]) / 2, axis=1)) / np.linalg.norm(sums[k] - sums[l]) for k, l in pairs]
ends = sums[list(pairs[int(np.argmax(gap))])]


def full_sum(n, alpha):
    return rng.dirichlet([alpha] * 3, n) @ T1 + rng.dirichlet([alpha] * 3, n) @ T2


fig, ax = plt.subplots(1, 4, figsize=(7, 2.6), layout="constrained")

for a, alpha, title, lesson in [
        (ax[0], 1.0, "(a) Sum of two triangles,\neven mixing", "midpoint of a chord:\namong the data"),
        (ax[1], 0.005, "(b) Same sum,\npeaked mixing", "midpoint far from the data,\nyet inside the convex set")]:
    X = full_sum(400, alpha)
    a.fill(*hull.T, color=PAPER, ec=GREY, lw=0.6)
    a.scatter(*X.T, s=2, color=DATA)
    i, j = (np.argmin(np.linalg.norm(X - e, axis=1)) for e in ends)
    m = (X[i] + X[j]) / 2
    r = np.min(np.linalg.norm(np.delete(X, [i, j], axis=0) - m, axis=1))
    a.plot(*np.array([X[i], X[j]]).T, color=PICK, lw=1)
    a.add_patch(plt.Circle(m, r, fill=False, ls="--", color=PICK, lw=0.8))
    a.scatter(*m, s=12, color=PICK, zorder=3)
    a.set_title(title, loc="left")
    a.set_xlabel(lesson)

a = ax[0]
for T, name, xy in [(T1, "$T_1$", (0.08, 1.02)), (T2, "$T_2$", (0.08, -0.78))]:
    a.fill(*T.T, fill=False, ec="#1a1a1a", lw=1.1, ls="--", zorder=2)
    a.text(*xy, name, fontsize=7.5, zorder=4, bbox=dict(facecolor=PAPER, edgecolor="none", pad=0.6))
a.text(0.62, 1.22, "$T_1 \\oplus T_2$", fontsize=7.5)

# ayerNorm in R^3, drawn in the plane x + y + z = 0
U = np.linalg.qr(np.array([[1, -1, 0], [1, 1, -2]]).T)[0]
corners = np.array([[2, 0.3], [-0.5, 1.8], [0.6, 0.4]]) @ U.T + 2
X3 = rng.dirichlet([1, 1, 1], 300) @ corners
before = (X3 - X3.mean(axis=1, keepdims=True)) @ U
after = layernorm(X3) @ U
a = ax[2]
a.add_patch(plt.Circle((0, 0), np.sqrt(3), fill=False, ls="--", color=GREY, lw=0.6))
a.scatter(*before.T, s=2, color="#bdb8b0", label="centred tokens")
a.scatter(*after.T, s=2, color=DATA, label="after LayerNorm")
i, j = np.argmin(after[:, 0]), np.argmax(after[:, 0])
a.plot(*after[[i, j]].T, color=PICK, lw=1)
a.scatter(*after[[i, j]].mean(axis=0), s=12, color=PICK, zorder=3)
a.set_title("(c) LayerNorm puts tokens\non a circle", loc="left")
a.set_xlabel("midpoint of two tokens:\noff the circle, not a token")
a.legend(loc="center", frameon=False, fontsize=6, markerscale=3, handletextpad=0.2)

X = full_sum(300, 0.005)
mu = X.mean(axis=0)
fits = []   # k-means start plus random starts, keep the best
A = np.eye(6)[KMeans(6, n_init=10, random_state=0).fit(X - mu).labels_]
fits.append(aa_fit(X - mu, A, A.T / A.sum(axis=0)[:, None], n_iter=5000))
for _ in range(10):
    B = np.eye(len(X))[rng.choice(len(X), 6, replace=False)]
    fits.append(aa_fit(X - mu, np.full((len(X), 6), 1 / 6), B, n_iter=5000))
A, B = min(fits, key=lambda f: sq_error(X - mu, *f))
a = ax[3]
a.fill(*hull.T, color=PAPER, ec=GREY, lw=0.6)
a.scatter(*X.T, s=2, color="#9fb3cc")
for T in (T1, T2):
    a.fill(*T.T, fill=False, ec=GREY, lw=0.8, ls="--")
a.scatter(*np.vstack([T1, T2]).T, s=14, facecolor="white", edgecolor=GREY, zorder=3, label="tile corners")
a.scatter(*(B @ (X - mu) + mu).T, s=14, color=PICK, zorder=3, label="AA archetypes")
a.set_title("(d) Archetypal analysis\non the peaked sum", loc="left")
a.set_xlabel("orange: archetypes (sum's corners)\nhollow: the tiles' corners")

for a in ax:
    a.margins(0.06)
    a.set_box_aspect(1)
    a.set_aspect("equal", adjustable="datalim")
    a.set_xticks([])
    a.set_yticks([])
    for s in a.spines.values():
        s.set_visible(False)

fig.align_titles()
fig.align_xlabels()
os.makedirs("figures", exist_ok=True)
fig.savefig("figures/toy.pdf")
fig.savefig("figures/toy.png", dpi=300)
