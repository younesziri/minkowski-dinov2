"""Panel B: archetypal analysis (AA) per image, between its two bounds.

PCA(p-1) <= AA(p) <= k-means(p), errors as fraction of variance unexplained
gap = (AA - PCA) / (k-means - PCA): 0 for a perfect simplex, 1 for no better than clustering
"""
import csv
import os

import numpy as np
from sklearn.cluster import KMeans

from data import SYNTHETIC, layernorm

PS = [3, 5, 10, 20]
N_IMAGES = 20
N, D = 256, 768
SEEDS = [0]


def simplex_rows(Y):
    # projection of each row onto the probability simplex (sort-based)
    U = -np.sort(-Y, axis=1)
    css = np.cumsum(U, axis=1) - 1
    r = (U - css / np.arange(1, Y.shape[1] + 1) > 0).sum(axis=1)
    theta = css[np.arange(len(Y)), r - 1] / r
    return np.maximum(Y - theta[:, None], 0)


def aa_fit(X, A, B, n_iter=1000):
    # X ~ A @ B @ X with rows of A and B on the simplex.
    # Projected gradient with step 1/L, so the error can only go down.
    LX = np.linalg.norm(X, 2) ** 2
    for _ in range(n_iter):
        Z = B @ X
        A = simplex_rows(A - (A @ Z - X) @ Z.T / np.linalg.norm(Z @ Z.T, 2))
        B = simplex_rows(B - A.T @ (A @ Z - X) @ X.T / (np.linalg.norm(A.T @ A, 2) * LX))
    return A, B


def sq_error(X, A, B):
    return np.sum((A @ (B @ X) - X) ** 2)


def three_errors(X, p, rng):
    U, S, _ = np.linalg.svd(X - X.mean(axis=0), full_matrices=False)
    X = U * S       # same points in 256 coordinates instead of 768
    total = np.sum(X ** 2)
    pca = np.sum(S[p - 1:] ** 2) / total

    km = KMeans(p, n_init=10, random_state=0).fit(X)
    kmeans = km.inertia_ / total

    # two starts for AA: the k-means solution, and random points
    A = np.eye(p)[km.labels_]
    warm = sq_error(X, *aa_fit(X, A, A.T / A.sum(axis=0)[:, None]))
    B = np.eye(len(X))[rng.choice(len(X), p, replace=False)]
    cold = sq_error(X, *aa_fit(X, np.full((len(X), p), 1 / p), B))
    aa = min(warm, cold) / total

    assert pca <= aa + 1e-9 and aa <= kmeans + 1e-9, (pca, aa, kmeans)
    return pca, aa, kmeans


if __name__ == "__main__":
    rows = []
    for name, make in SYNTHETIC.items():
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            for image in range(N_IMAGES):
                X = make(N, D, rng)
                for norm in ["raw", "ln"]:
                    for p in PS:
                        pca, aa, kmeans = three_errors(layernorm(X) if norm == "ln" else X, p, rng)
                        rows.append(dict(dataset=name, norm=norm, seed=seed, image=image, p=p, pca=pca,
                                         aa=aa, kmeans=kmeans, gap=(aa - pca) / (kmeans - pca)))
            for norm in ["raw", "ln"]:
                gaps = [np.median([r["gap"] for r in rows if r["dataset"] == name
                                   and r["norm"] == norm and r["p"] == p]) for p in PS]
                print(name, norm, "gap at p =", PS, np.round(gaps, 2))

    os.makedirs("results", exist_ok=True)
    with open("results/aa.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)