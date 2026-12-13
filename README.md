# Testing the Minkowski Representation Hypothesis in DINOv2
 
Interpretability research increasingly makes claims about the *geometry* of neural representations: concepts as directions, as polytopes, as manifolds. These claims usually rest on a few geometric diagnostics. This project asks a simple question: **do those diagnostics actually detect the structure they are meant to detect?**
 
We study a recent example, the **Minkowski Representation Hypothesis (MRH)** proposed in *Into the Rabbit Hull* (Fel et al., ICLR 2026). It states that a DINOv2 token is a sum of points taken from a few convex "tiles". Its empirical support relies on three diagnostics, the panels of the paper's Figure 17:
 
- **A. Interpolation:** midpoints between tokens stay close to the data;
- **B. Archetypal analysis:** a few archetypes per image reconstruct the tokens well;
- **C. Co-activation:** archetypes form blocks when reordered.
 
**Contributions**
 
1. **Calibration.** I run the three diagnostics on synthetic data with known geometry. The interpolation test responds to clumping, not convexity: a true Minkowski sum can look like noise or like clusters, depending on how its tiles are sampled.
2. **Controls on DINOv2.** DINOv2 tokens are compared with surrogates that have no Minkowski structure: Gaussians with the same mean and covariance, the same after LayerNorm, and shuffled codes.
3. **Bounds for archetypal analysis.** AA is placed between two references, PCA with p − 1 components and k-means with p centers, instead of being compared with a globally trained SAE. With these bounds, the data show that DINOv2 tokens differ from their Gaussian counterpart mostly because they are much easier to cluster.
4. **Theory.** I point out an ambiguity in the hypothesis's definition, show that its attention argument holds even for untrained weights and that LayerNorm is not affine, and give a counterexample to one step of a proof.
 
**Takeaway:** the diagnostics cannot distinguish convex Minkowski structure from simple clustering. Testing the hypothesis needs experiments where it predicts something different.
 
Code and experiments by Younes Ziri. This repository accompanies a course report for Geometric Data Analysis (MVA, ENS Paris-Saclay, 2026), written with Gaspard Botté.
 
## What is in here
 
### 1. Calibration on synthetic data (`data.py`, `interp.py`, `aa.py`)
 
The synthetic sets have known structure: isotropic noise, a Gaussian mixture, a full Minkowski sum of simplices (even or peaked mixing), a sparse sum (a few active tiles per point), and noisy simplices. Each one can also be passed through LayerNorm.
 
- **Panel A** (`interp.py`): the ratio of the midpoint distance to the held-out distance, for n from 10k to 1M points, 3 seeds, d = 64.
  - A full Minkowski sum with even mixing is **flat** (about 0.93), like plain noise.
  - The same sum with peaked mixing **rises** (2.7 to 4.1), like clusters and sparse sums.
  - So the panel measures clumping, not convexity.
- **Panel B** (`aa.py`): archetypal analysis (AA) on each image, placed between two bounds,
 
  $$\text{PCA}(p-1) \le \text{AA}(p) \le \text{k-means}(p),$$
 
  with errors as the fraction of variance unexplained.
  - AA finds a simplex only when its corners are actually sampled.
  - LayerNorm erases the elbow, and a true Minkowski sum shows none.
 
<p align="center"><img src="figures/toy.png" width="90%"></p>
 
*The same effects in two dimensions. The hexagon is the Minkowski sum of the two dashed triangles. (a) With even mixing, the midpoint of two points lands near other points. (b) With peaked mixing, the points form clusters and the midpoint is far from all of them, although it is still inside the convex set. (c) LayerNorm sends the points onto a circle. (d) AA with six archetypes finds the hexagon's corners.*
 
### 2. DINOv2 tokens (`extract.py`, `interp_dino.py`, `aa_dino.py`, `blocks.py`)
 
- **Data:** DINOv2-B/14 with registers, the last layer, the 256 patch tokens of 5,000 ImageNet validation images (5 per class), saved before and after the final LayerNorm.
- **Controls:**
  - a Gaussian with the same mean and covariance, both global and per image (the per-image version matches the moments exactly);
  - a Gaussian passed through DINOv2's own LayerNorm;
  - codes shuffled between tokens (for panel C).
- **Panel A:** the ratio rises slowly with n for DINOv2 (0.89 to 1.06 after LayerNorm, 0.86 to 1.02 before), while the Gaussian controls stay flat at about 0.85. Image-mates are excluded when measuring distances.
- **Panel B:** at p = 10, PCA leaves 27% of the variance, AA 33% and k-means 39%. For the per-image Gaussian, AA leaves 46% and k-means 62%. Its PCA is identical by construction, so the whole difference lies in k-means. AA is closer to PCA than for the Gaussian in 96–100% of images.
- **Panel C:** with 100 archetypes on 50 images, the co-activation blocks are 3–4 times stronger than in the shuffled control. They are real, but clustered data produce blocks too.
 
<p align="center"><img src="figures/fig17_paper_style.png" width="90%"></p>
 
*Figure 17 of the paper redrawn with DINOv2 tokens (top) and controls without Minkowski structure (bottom). Lines show the mean over 50 random pairs of tokens (A) and the median over images (B); shaded bands show the 25th to 75th percentiles.*
 
### 3. Figures
 
- `toy_figure.py`: the four 2D toy panels (even vs peaked mixing, LayerNorm, AA).
- `paper_style.py`: Figure 17 redrawn (DINOv2 on top, controls below)
- `figure.py`: a fuller quantitative figure (calibration and DINOv2).
 
## Future work
 
- running the same panels on a ViT with random weights (the attention argument for the MRH holds for any weights);
- a Gaussian-mixture control fitted to the tokens;
- training an SAE to compare against directly.
 
## References
 
- T. Fel et al. *Into the Rabbit Hull: From Task-Relevant Concepts in DINO to Minkowski Geometry.* ICLR 2026.
- M. Oquab et al. *DINOv2: Learning Robust Visual Features without Supervision.* TMLR 2024.
- A. Cutler and L. Breiman. *Archetypal Analysis.* Technometrics 1994.
- M. Mørup and L. K. Hansen. *Archetypal analysis for machine learning and data mining.* Neurocomputing 2012.