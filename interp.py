"""Panel A on the synthetic sets: midpoint distance / held-out distance.
python interp.py [d]   (d = 64 by default)
"""
import csv
import os
import sys

import numpy as np
from sklearn.neighbors import NearestNeighbors

from data import SYNTHETIC, layernorm

SIZES = [10_000, 50_000, 200_000, 1_000_000]
SEEDS = [0, 1, 2]


def chord_stats(nn, ref, test, a, b, group=None):
    # nearest neighbour of the midpoint outside the groups of a and b
    # (by default each point is its own group, so only a and b are skipped)
    if group is None:
        group = np.arange(len(ref))
    dist, ind = nn.kneighbors((ref[a] + ref[b]) / 2, n_neighbors=2 * np.bincount(group).max() + 1)
    ok = (group[ind] != group[a][:, None]) & (group[ind] != group[b][:, None])
    mid = dist[np.arange(len(a)), ok.argmax(axis=1)]
    half = np.linalg.norm(ref[a] - ref[b], axis=1) / 2

    heldout = nn.kneighbors(test, n_neighbors=1)[0][:, 0]
    return dict(saturation=np.median(mid / half), mid=np.median(mid),
                heldout=np.median(heldout), ratio=np.median(mid) / np.median(heldout))


def interp_stats(X, rng, n_pairs=500, n_test=500):
    idx = rng.permutation(len(X))
    test, ref = X[idx[:n_test]], X[idx[n_test:]]
    a = rng.integers(len(ref), size=n_pairs)
    b = (a + rng.integers(1, len(ref), size=n_pairs)) % len(ref)
    return chord_stats(NearestNeighbors(n_neighbors=3).fit(ref), ref, test, a, b)


if __name__ == "__main__":
    D = int(sys.argv[1]) if len(sys.argv) > 1 else 64
    rows = []
    for name, make in SYNTHETIC.items():
        for seed in SEEDS:
            for n in SIZES:
                rng = np.random.default_rng(seed)
                X = make(n + 500, D, rng).astype(np.float32)
                for norm in ["raw", "ln"]:
                    r = interp_stats(layernorm(X) if norm == "ln" else X, rng)
                    rows.append(dict(dataset=name, norm=norm, seed=seed, n=n, **r))
                    print(name, norm, seed, n, round(r["saturation"], 2), round(r["ratio"], 2))

    os.makedirs("results", exist_ok=True)
    with open(f"results/interp_d{D}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)