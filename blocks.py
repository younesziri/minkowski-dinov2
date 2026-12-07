"""Panel C: block structure in archetype co-activation, against a shuffled null.
python blocks.py path/to/tokens
"""
import csv
import os
import sys

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.cluster import KMeans

from aa import aa_fit
from data import SYNTHETIC

TOKENS = sys.argv[1] if len(sys.argv) > 1 else "tokens"
P = 100             # archetypes
N_BLOCKS = 10
N, D = 12_800, 768  # 50 DINOv2 images


def codes(X):
    # one global AA fit, started from k-means; returns each point's convex code
    X = X - X.mean(axis=0)
    A = np.eye(P)[KMeans(P, n_init=3, random_state=0).fit(X).labels_]
    return aa_fit(X, A, A.T / A.sum(axis=0)[:, None])[0]


def blocks(A):
    # cosine co-activation between archetypes, clustered into blocks
    C = A.T @ A
    norm = np.sqrt(np.diag(C)) + 1e-12
    C = C / np.outer(norm, norm)
    labels = fcluster(linkage(squareform(1 - C, checks=False), "average"), N_BLOCKS, "maxclust")
    same = labels[:, None] == labels[None, :]
    score = C[same & ~np.eye(P, dtype=bool)].mean() / (C[~same].mean() + 1e-12)
    return score, labels


rng = np.random.default_rng(0)
sets = {name: SYNTHETIC[name](N, D, rng) for name in ["isotropic", "mixture", "full_sum", "full_sum_a0.1", "sparse_sum"]}
for v in ["pre", "post"]:
    sets[f"dino_{v}"] = np.load(f"{TOKENS}/{v}norm_50.npy").reshape(-1, D).astype(np.float64)

rows = []
for name, X in sets.items():
    A = codes(X)
    score, labels = blocks(A)
    null, _ = blocks(np.column_stack([rng.permutation(a) for a in A.T]))   # same usage, no co-activation
    mass = A @ np.eye(N_BLOCKS)[labels - 1]                                 # code mass of each block
    per_point = (mass > 0.1).sum(axis=1).mean()
    rows.append(dict(set=name, score=score, null_score=null, blocks_per_point=per_point))
    print(name, "score", round(score, 2), "null", round(null, 2), "blocks per point", round(per_point, 2))

os.makedirs("results", exist_ok=True)
with open("results/blocks.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)
