"""Panel A on DINOv2 tokens and Gaussian surrogates.
python interp_dino.py path/to/tokens   (needs ~50 GB of RAM for the 1M size)
"""
import csv
import os
import sys

import numpy as np
from sklearn.neighbors import NearestNeighbors

from data import gaussian_like, layernorm
from interp import chord_stats

TOKENS = sys.argv[1] if len(sys.argv) > 1 else "tokens"
N_IMAGES = [40, 200, 800, 4000]     # 10k to 1M tokens
N_TEST = 50
SEEDS = [0, 1, 2]

tokens = {v: np.load(f"{TOKENS}/{v}norm.npy", mmap_mode="r") for v in ["pre", "post"]}
gamma, beta = np.load(f"{TOKENS}/ln_gamma.npy"), np.load(f"{TOKENS}/ln_beta.npy")


def flat(v, imgs):
    return tokens[v][np.sort(imgs)].reshape(-1, 768).astype(np.float32)


rows = []
for seed in SEEDS:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(tokens["pre"]))
    test_imgs, train_imgs = perm[:N_TEST], perm[N_TEST:]
    fit = {v: flat(v, train_imgs[:200]) for v in tokens}

    for k in N_IMAGES:
        n = 256 * k
        i, j = rng.integers(k, size=500), rng.integers(1, k, size=500)
        p, q, r = rng.integers(256, size=500), rng.integers(1, 256, size=500), rng.integers(256, size=500)
        within = (256 * i + p, 256 * i + (p + q) % 256)
        across = (256 * i + p, 256 * ((i + j) % k) + r)
        test_idx = rng.integers(256 * N_TEST, size=500)

        for v in ["pre", "post"]:
            ref = flat(v, train_imgs[:k])
            test = flat(v, test_imgs)[test_idx]
            nn = NearestNeighbors(n_neighbors=3).fit(ref)
            img = np.repeat(np.arange(k), 256)   # skip the endpoints' whole images
            results = [("real", "within", chord_stats(nn, ref, test, *within, group=img)),
                       ("real", "across", chord_stats(nn, ref, test, *across, group=img))]

            for name in ["gauss", "ln_gauss"] if v == "post" else ["gauss"]:
                if name == "gauss":
                    S = gaussian_like(fit[v], n + 500, rng).astype(np.float32)
                else:   # fitted before the norm, then DINOv2's LayerNorm
                    S = layernorm(gaussian_like(fit["pre"], n + 500, rng).astype(np.float32), gamma, beta)
                a = rng.integers(n, size=500)
                b = (a + rng.integers(1, n, size=500)) % n
                nn = NearestNeighbors(n_neighbors=3).fit(S[500:])
                results.append((name, "across", chord_stats(nn, S[500:], S[:500], a, b)))

            for name, pairs, r in results:
                rows.append(dict(version=v, set=name, pairs=pairs, seed=seed, n=n, **r))
                print(v, name, pairs, seed, n, round(r["saturation"], 2), round(r["ratio"], 2))

os.makedirs("results", exist_ok=True)
with open("results/interp_dino.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)