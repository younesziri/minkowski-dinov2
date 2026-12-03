"""Panel B: is one image's point cloud more simplex-like than low rank alone explains?

For p archetypes, errors as the fraction of variance unexplained (FVU):
  PCA with p-1 components  <=  archetypal analysis with p  <=  k-means with p
  gap = (AA - PCA) / (k-means - PCA)     0: a perfect simplex,  1: no better than clustering

Run:  python aa.py   ->  results/aa.csv
"""
import csv
import os

import numpy as np
from sklearn.cluster import KMeans

from data import SYNTHETIC, layernorm

PS = [3, 5, 10, 20]
N_IMAGES = 5                    # 20 for the final numbers
N, D = 256, 768                 # one "image": 256 tokens in 768 dimensions
SEEDS = [0]                     # [0, 1, 2] for the final numbers
N_ITER = 1000


def simplex_rows(Y):
    """Project each row of Y onto the probability simplex."""
    U = -np.sort(-Y, axis=1)
    css = np.cumsum(U, axis=1) - 1
    r = (U - css / np.arange(1, Y.shape[1] + 1) > 0).sum(axis=1)
    theta = css[np.arange(len(Y)), r - 1] / r
    return np.maximum(Y - theta[:, None], 0)


def aa_fit(X, A, B, n_iter=N_ITER):
    """Archetypal analysis: X ~ A @ (B @ X), rows of A and B on the simplex.
    Alternating projected gradient with step 1/L, so the error never increases."""
    LX = np.linalg.norm(X, 2) ** 2
    for _ in range(n_iter):
        Z = B @ X                                                   # archetypes
        A = simplex_rows(A - (A @ Z - X) @ Z.T / np.linalg.norm(Z @ Z.T, 2))
        R = A @ (B @ X) - X
        B = simplex_rows(B - A.T @ R @ X.T / (np.linalg.norm(A.T @ A, 2) * LX))
    return np.sum((A @ (B @ X) - X) ** 2)


def three_errors(X, p, rng):
    """FVU of PCA(p-1), AA(p) and k-means(p) for one image."""
    U, S, _ = np.linalg.svd(X - X.mean(axis=0), full_matrices=False)
    X = U * S                       # same cloud, rotated into 256 coordinates: exact and 3x faster
    total = np.sum(X ** 2)
    pca = np.sum(S[p - 1:] ** 2) / total

    km = KMeans(p, n_init=10, random_state=0).fit(X)
    kmeans = km.inertia_ / total

    # start 1: the k-means solution (one-hot codes, archetypes = cluster means)
    A = np.eye(p)[km.labels_]
    B = A.T / A.sum(axis=0)[:, None]
    warm = aa_fit(X, A, B)
    # start 2: random tokens as archetypes, uniform codes
    B = np.eye(len(X))[rng.choice(len(X), p, replace=False)]
    cold = aa_fit(X, np.full((len(X), p), 1 / p), B)
    aa = min(warm, cold) / total

    assert pca <= aa + 1e-9 and aa <= kmeans + 1e-9, (pca, aa, kmeans)
    return pca, aa, kmeans


if __name__ == "__main__":
    rows = []
    for name, make in SYNTHETIC.items():
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            for image in range(N_IMAGES):
                X = make(N, D, rng)                                 # fresh archetypes per image
                for norm in ["raw", "ln"]:
                    for p in PS:
                        pca, aa, kmeans = three_errors(layernorm(X) if norm == "ln" else X, p, rng)
                        gap = (aa - pca) / (kmeans - pca)
                        rows.append(dict(dataset=name, norm=norm, seed=seed, image=image, p=p,
                                         pca=pca, aa=aa, kmeans=kmeans, gap=gap))
            for norm in ["raw", "ln"]:
                gaps = [np.median([r["gap"] for r in rows if r["dataset"] == name
                                   and r["norm"] == norm and r["p"] == p]) for p in PS]
                print(f"{name:14s} {norm:3s}  median gap at p = {PS}: " + "  ".join(f"{g:.2f}" for g in gaps))

    os.makedirs("results", exist_ok=True)
    with open("results/aa.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
