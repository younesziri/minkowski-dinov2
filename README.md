# mrh: testing Figure 17 of "Into the Rabbit Hull" against null models

The paper's only empirical evidence for the Minkowski Representation Hypothesis (MRH)
is Figure 17. A diagnostic is evidence only if it looks different when MRH is false.
We run the paper's diagnostics on synthetic data with known geometry (calibration),
then on DINOv2 tokens next to Gaussian surrogates with the same mean and covariance.

## Setup (Mac)

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

## Files

- `data.py`: synthetic sets, layernorm projection, Gaussian surrogates
- `interp.py`: Panel A. Is the midpoint of two tokens as close to the data as a fresh
  token is? ratio = midpoint distance / held-out distance, at n = 10k, 50k, 200k.
  ~1 and flat: convex support. Growing with n: holes.
- `aa.py`: Panel B. Per image, archetypal analysis (AA) against its two bounds,
  PCA(p-1) <= AA(p) <= k-means(p). gap = (AA - PCA) / (k-means - PCA):
  0 = a perfect simplex, 1 = no better than clustering.
- `results/`: one CSV per script

## Status

- Stage 1 (synthetic calibration): done for panels A and B, seed 0 / 5 images.
  - A: convex sets give ratio ~0.85-0.95, flat; sparse tiles and clusters give 1.9-3.5.
    LayerNorm opens holes in convex sets. Panel A can only rule out the full-sum form of MRH.
  - B: a simplex shows an elbow at p = 10 only if its corners are sampled (alpha = 0.1).
    LayerNorm erases the elbow. A true Minkowski sum shows no elbow either.
- Next: `extract.py` (DINOv2 tokens, pre- and post-norm), then both panels on DINOv2.
- Panel C (blocks) is argued in the write-up, not run.

## Protocol

Euclidean distance, seeds 0 (development) and 0, 1, 2 (final), d = 64 for panel A,
d = 768 with 256 points per image for panel B, p in {3, 5, 10, 20},
errors as the fraction of variance unexplained.