import numpy as np


def isotropic(n, d, rng):
    return rng.standard_normal((n, d))


def mixture(n, d, rng, k=12):
    centres = 3 * rng.standard_normal((k, d))
    return centres[rng.integers(k, size=n)] + rng.standard_normal((n, d))


def full_sum(n, d, rng, tiles=3, corners=4, alpha=1.0):
    # every point takes one convex mixture from every tile; small alpha = peaked mixing
    A = rng.standard_normal((tiles, corners, d))
    X = np.zeros((n, d))
    for t in range(tiles):
        X += rng.dirichlet(np.full(corners, alpha), size=n) @ A[t]
    return X


def sparse_sum(n, d, rng, tiles=12, corners=4, active=2):
    # same, but each point only uses `active` tiles
    A = rng.standard_normal((tiles, corners, d))
    X = np.zeros((n, d))
    for i in range(n):
        for t in rng.choice(tiles, size=active, replace=False):
            X[i] += rng.dirichlet(np.ones(corners)) @ A[t]
    return X


def noisy_simplex(n, d, rng, alpha=1.0, corners=10, noise=0.25):
    # small alpha puts the points near the corners
    A = rng.standard_normal((corners, d))
    X = rng.dirichlet(np.full(corners, alpha), size=n) @ A
    return X + noise * X.std() * rng.standard_normal((n, d))


SYNTHETIC = {
    "isotropic": isotropic,
    "mixture": mixture,
    "full_sum": full_sum,
    "full_sum_a0.1": lambda n, d, rng: full_sum(n, d, rng, alpha=0.1),
    "sparse_sum": sparse_sum,
    "simplex_a0.1": lambda n, d, rng: noisy_simplex(n, d, rng, alpha=0.1),
    "simplex_a0.3": lambda n, d, rng: noisy_simplex(n, d, rng, alpha=0.3),
    "simplex_a1": lambda n, d, rng: noisy_simplex(n, d, rng, alpha=1.0),
}


def layernorm(X, gamma=1, beta=0, eps=1e-6):
    X = X - X.mean(axis=1, keepdims=True)
    return X / np.sqrt((X ** 2).mean(axis=1, keepdims=True) + eps) * gamma + beta


def gaussian_like(X, n, rng):
    return rng.multivariate_normal(X.mean(axis=0), np.cov(X, rowvar=False), size=n, method="eigh")


def gaussian_like_image(X, rng):
    # same mean and covariance as X, exactly: keep S and Vt, replace U by a random basis
    mu = X.mean(axis=0)
    _, S, Vt = np.linalg.svd(X - mu, full_matrices=False)
    z = rng.standard_normal((len(X), len(S)))
    Q = np.linalg.qr(z - z.mean(axis=0))[0]
    return mu + (Q * S) @ Vt