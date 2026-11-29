# mrh: testing Figure 17 of "Into the Rabbit Hull" against null models

Do the three Figure 17 diagnostics (interpolation, archetypal analysis, blocks)
give a different answer when the data has no Minkowski structure?

## Setup (Mac)

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

## Files

- `data.py`: synthetic sets, LayerNorm projection, Gaussian surrogates

Coming next: `interp.py` (panel A), `aa.py` (panel B), `blocks.py` (panel C).

## Protocol

k = 10 (sensitivity 5, 8, 10, 20), Euclidean distance (cosine as a check),
seeds 0, 1, 2, d = 64 for panels A and C, d = 768 with 256 points per image
for panel B, p in {3, 5, 10, 20, 30}, errors as fraction of variance unexplained.
