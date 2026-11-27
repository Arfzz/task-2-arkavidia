---
name: macro-f1-ensembler
description: >-
  Calibrates multi-family pure-vision probability matrices via Leave-Cluster-Out
  OOF log-loss, blends orthogonal families, applies bimodality-safe multi-view
  kNN graph label propagation, and optimizes tightly regularized Expected
  Macro-F1 multipliers for the single (1) final submission. Use in Phase 4 to 5.
---

# Transductive Pure-Vision Ensembling & Macro-F1 Optimization

> **FAQ Compliance Gates**:
> - **FAQ #1**: Only **1 (ONE)** final submission may be selected on Kaggle — optimize for maximum Private LB stability, NOT brittle overfitting!
> - **FAQ #6**: Zero manual per-sample validation labels; calibrate and tune strictly using Leave-Cluster-Out Event-GroupKFold OOF metrics and regularized Expected Macro F1.
> - **FAQ #7/#16**: Never tune `CLUSTER_TO_CLASS` mappings via Public LB trial-and-error.

## Step 1: Audit All Pure-Vision Probability Matrices

Load every candidate `cache/preds/<exp_id>/probs.npy`:
1. Assert shape `(3180, 6)`, finite values, canonical order `["Earthquake", "Explosion", "Fire", "Hurricane", "Tsunami", "Volcano"]`, exact `sample_submission.csv` row alignment, and verified pure-vision provenance in `meta.json`.
2. Compute the pairwise prediction agreement & probability correlation matrix across orthogonal families (`Siamese DINOv3-SAT`, `Siamese ConvNeXt-IN22k`, `Siamese Swin/DINOv2`, `Optuna Physics-GBDT`, `Over-Cluster Soft Prior`). Drop redundant clones that fail to improve Leave-Cluster-Out Macro F1.

## Step 2: Temperature Calibration (Leave-Cluster-Out OOF Log-Loss)

For each model family $m$, fit scalar temperature $T_m > 0$:
`P_cal_m = softmax(log(clip(P_m, 1e-6, 1.0)) / T_m)`
minimizing Leave-Cluster-Out OOF log-loss on high-purity clusters so overconfident neural nets do not drown out calibrated GBDT/cluster signals.

## Step 3: Orthogonal Geometric (Log-Linear) Blending

Compare linear vs geometric/log-linear blends on nested 5-Fold Event-GroupKFold CV (via Optuna / SciPy SLSQP with light entropy regularization favoring balanced multi-family weights):
```python
P_blend = softmax(sum(alpha_m * np.log(np.clip(P_cal_m, 1e-6, 1.0)) for m in models))
```

## Step 4: Bimodality-Safe Multi-View Graph Label Propagation

Build sparse row-normalized kNN affinity matrix $W$ (`k=20`, cosine temperature-sharpened) combining geographic pre-event structure AND dense disaster change:
$$W = \text{row\_norm}\!\big(0.55\,S_{\text{geo}}(\text{pre}) + 0.45\,S_{\text{chg}}(\text{DINOv3-SAT } f_{\text{chg}} + \text{physics})\big)$$
1. Run Personalized PageRank (`15` steps, conservative `alpha_lp` in `[0.20, 0.45]`):
   ```python
   P_prop = P_blend.copy()
   for _ in range(15):
       P_prop = (1.0 - alpha_lp) * P_blend + alpha_lp * (W @ P_prop)
   ```
2. Apply micro-cluster soft consensus **ONLY** on unimodal fine clusters (`leiden_fine`, size $\ge 5$, runner-up ratio $r_C = \bar{p}_{C,(2)} / \bar{p}_{C,(1)} < 0.25$):
   - Pure cluster: conservative $\beta_C \in [0.25, 0.45]$.
   - Bimodal/compound cluster ($r_C \ge 0.25$): $\beta_C \le 0.08$ (never collapse mixed disasters!).

## Step 5: Tightly Regularized Expected Macro-F1 Multipliers

Under Macro F1, optimize class multipliers `w = [w_0, ..., w_5]` ($\hat{y}_i = \arg\max_k (w_k P_{\text{smooth}}[i, k])$) to maximize **Expected Macro F1** across all 3,180 calibrated probability rows:
$$\mathbb{E}[F1_k] = \frac{2\sum_{i:\hat{y}_i=k} P_{i,k}}{\sum_{i:\hat{y}_i=k} 1 + \sum_{i=1}^{3180} P_{i,k}}$$
Maximize $\frac{1}{6}\sum_k \mathbb{E}[F1_k] - \lambda_{\text{reg}} \sum_k (\log w_k)^2$ with **tight Private-LB-safe bounds** `w_k in [0.65, 1.55]`!
- Cross-check that `w` improves **Leave-Cluster-Out Macro F1** (especially on rare classes `Explosion`, `Volcano`, `Tsunami`) AND keeps `Earthquake` predicted share consistent with the official ~22% prior anchor.

## Step 6: Export Single Final Submission & Run Gatekeeper

1. Save calibrated ensemble probabilities to `cache/preds/exp07_final_ensemble/probs.npy` + `meta.json`.
2. Export final CSV to `submissions/sub_exp07_final.csv` and run `.agents/skills/submission-verifier/scripts/verify_submission.py` plus the `qa-submission-auditor` FAQ Compliance Audit before selecting it as the **1 final submission** on Kaggle.
