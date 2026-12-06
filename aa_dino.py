"""Panel B on DINOv2: each image against its own Gaussian surrogate.
python aa_dino.py path/to/tokens
"""
import csv
import os
import sys

import numpy as np

from aa import PS, three_errors
from data import gaussian_like_image, layernorm

TOKENS = sys.argv[1] if len(sys.argv) > 1 else "tokens"
N_IMAGES = 50

pre = np.load(f"{TOKENS}/prenorm_50.npy").astype(np.float64)
post = np.load(f"{TOKENS}/postnorm_50.npy").astype(np.float64)
gamma, beta = np.load(f"{TOKENS}/ln_gamma.npy"), np.load(f"{TOKENS}/ln_beta.npy")

rng = np.random.default_rng(0)
rows = []
for image in range(N_IMAGES):
    sets = {
        ("pre", "real"): pre[image],
        ("pre", "gauss"): gaussian_like_image(pre[image], rng),
        ("post", "real"): post[image],
        ("post", "gauss"): gaussian_like_image(post[image], rng),
        # fitted before the norm, then DINOv2's LayerNorm
        ("post", "ln_gauss"): layernorm(gaussian_like_image(pre[image], rng), gamma, beta),
    }
    for (v, name), X in sets.items():
        for p in PS:
            pca, aa, kmeans = three_errors(X, p, rng)
            rows.append(dict(version=v, set=name, image=image, p=p, pca=pca, aa=aa,
                             kmeans=kmeans, gap=(aa - pca) / (kmeans - pca)))
    print(image + 1, "/", N_IMAGES)

for v, name in sets:
    gaps = [np.median([r["gap"] for r in rows if (r["version"], r["set"], r["p"]) == (v, name, p)]) for p in PS]
    print(v, name, "gap at p =", PS, np.round(gaps, 2))

os.makedirs("results", exist_ok=True)
with open("results/aa_dino.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)
