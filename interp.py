"""Panel A: do chord midpoints stay as close to the data as fresh samples do?

For a pair of tokens a, b with chord length L and midpoint m:
  mid        = distance from m to the nearest token other than a and b
  saturation = mid / (L/2)        (1: the midpoint is as far from the data as the endpoints)
Calibration:
  heldout    = distance from a fresh sample to its nearest token
  ratio      = median(mid) / median(heldout)
Convex support: ratio stays flat (or falls) as n grows.  Holes: ratio grows with n.

Run:  python interp.py        ->  results/interp_d64.csv
      python interp.py 768    ->  results/interp_d768.csv   (the confirmation run)
"""
import csv
import os
import sys

import numpy as np
from sklearn.neighbors import NearestNeighbors

from data import SYNTHETIC, layernorm

SIZES = [10_000, 50_000, 200_000]
SEEDS = [0, 1, 2]
D = int(sys.argv[1]) if len(sys.argv) > 1 else 64


def interp_stats(X, rng, n_pairs=500, n_test=500):
    idx = rng.permutation(len(X))
    test, ref = X[idx[:n_test]], X[idx[n_test:]]
    nn = NearestNeighbors(n_neighbors=3).fit(ref)

    a = rng.integers(len(ref), size=n_pairs)
    b = (a + rng.integers(1, len(ref), size=n_pairs)) % len(ref)    # b != a
    dist, ind = nn.kneighbors((ref[a] + ref[b]) / 2)
    not_endpoint = (ind != a[:, None]) & (ind != b[:, None])
    mid = dist[np.arange(n_pairs), not_endpoint.argmax(axis=1)]     # first neighbour that is not a or b
    half = np.linalg.norm(ref[a] - ref[b], axis=1) / 2

    heldout = nn.kneighbors(test, n_neighbors=1)[0][:, 0]
    return dict(saturation=np.median(mid / half), mid=np.median(mid),
                heldout=np.median(heldout), ratio=np.median(mid) / np.median(heldout))


if __name__ == "__main__":
    rows = []
    for name, make in SYNTHETIC.items():
        for seed in SEEDS:
            for n in SIZES:
                rng = np.random.default_rng(seed)
                X = make(n + 500, D, rng).astype(np.float32)      # float32 halves memory
                for norm in ["raw", "ln"]:
                    r = interp_stats(layernorm(X) if norm == "ln" else X, rng)
                    rows.append(dict(dataset=name, norm=norm, seed=seed, n=n, **r))
                    print(f"{name:14s} {norm:3s} seed {seed} n {n:7d}  "
                          f"saturation {r['saturation']:.2f}  ratio {r['ratio']:.2f}")

    os.makedirs("results", exist_ok=True)
    with open(f"results/interp_d{D}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
