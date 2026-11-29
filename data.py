"""Synthetic point sets with known geometry, LayerNorm projection, Gaussian surrogates.

Every generator has the signature  f(n, d, rng) -> array of shape (n, d).
"""
import numpy as np


def random_basis(d, r, rng):
    """d x r matrix with orthonormal columns: a random r-dim subspace of R^d."""
    return np.linalg.qr(rng.standard_normal((d, r)))[0]


# ---------- synthetic sets ----------

def isotropic(n, d, rng):
    """No structure at all: the floor."""
    return rng.standard_normal((n, d))


def low_rank(n, d, rng, r=9):
    """Gaussian on a random 9-dim subspace: low rank, no polytope."""
    return rng.standard_normal((n, r)) @ random_basis(d, r, rng).T


def mixture(n, d, rng, k=12):
    """12 well-separated clusters with unit Gaussian noise: clusters, no tiles."""
    centres = 3 * rng.standard_normal((k, d))
    labels = rng.integers(k, size=n)
    return centres[labels] + rng.standard_normal((n, d))


def full_sum(n, d, rng, tiles=3, corners=4):
    """Minkowski sum: every point adds one Dirichlet mixture from EVERY tile."""
    A = rng.standard_normal((tiles, corners, d))           # archetypes
    X = np.zeros((n, d))
    for t in range(tiles):
        X += rng.dirichlet(np.ones(corners), size=n) @ A[t]
    return X


def sparse_sum(n, d, rng, tiles=12, corners=4, active=2):
    """Sum of tiles, but each point uses only `active` of them."""
    A = rng.standard_normal((tiles, corners, d))
    X = np.zeros((n, d))
    for i in range(n):
        for t in rng.choice(tiles, size=active, replace=False):
            X[i] += rng.dirichlet(np.ones(corners)) @ A[t]
    return X


def noisy_simplex(n, d, rng, corners=10, noise=0.25):
    """One tile: Dirichlet mixtures of 10 archetypes, plus Gaussian noise whose
    std is 25% of the signal's per-coordinate std."""
    A = rng.standard_normal((corners, d))
    X = rng.dirichlet(np.ones(corners), size=n) @ A
    return X + noise * X.std() * rng.standard_normal((n, d))


def curved_sheet(n, d, rng):
    """Swiss roll (a smooth, connected 2-D surface) rotated into R^d: no archetypes."""
    u = rng.uniform(1.5 * np.pi, 4.5 * np.pi, n)
    v = rng.uniform(0, 10, n)
    roll = np.stack([u * np.cos(u), u * np.sin(u), v], axis=1)
    return roll @ random_basis(d, 3, rng).T


SYNTHETIC = {
    "isotropic": isotropic,
    "low_rank": low_rank,
    "mixture": mixture,
    "full_sum": full_sum,
    "sparse_sum": sparse_sum,
    "noisy_simplex": noisy_simplex,
    "curved_sheet": curved_sheet,
}


# ---------- LayerNorm ----------

def layernorm(X, gamma=None, beta=None, eps=1e-6):
    """Centre each row, divide by its std, then apply gamma and beta if given.
    Without gamma/beta this is the 'LayerNorm-projected copy' of a set."""
    Y = X - X.mean(axis=1, keepdims=True)
    Y = Y / np.sqrt((Y ** 2).mean(axis=1, keepdims=True) + eps)
    if gamma is not None:
        Y = Y * gamma
    if beta is not None:
        Y = Y + beta
    return Y


# ---------- surrogates ----------

def gaussian_like(X, n, rng):
    """n samples from a Gaussian with the mean and covariance of X."""
    return rng.multivariate_normal(X.mean(axis=0), np.cov(X, rowvar=False),
                                   size=n, method="eigh")


def gaussian_like_image(X, rng):
    """Per-image surrogate: same mean, covariance and rank as one image's tokens.
    With Xc = U S Vt, sample  mu + z S Vt / sqrt(n-1),  z standard normal."""
    n = len(X)
    mu = X.mean(axis=0)
    _, S, Vt = np.linalg.svd(X - mu, full_matrices=False)
    z = rng.standard_normal((n, len(S)))
    return mu + (z * S) @ Vt / np.sqrt(n - 1)
