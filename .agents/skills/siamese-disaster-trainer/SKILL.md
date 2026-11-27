---
name: siamese-disaster-trainer
description: >-
  Trains 5-fold Event-Cluster GroupKFold pure-vision Siamese dual-encoder
  classifiers (DINOv3-SAT, pure ImageNet ConvNeXt/Swin, DINOv2-Reg4) and
  Optuna-tuned Physics+Diff GBDTs strictly on competition data pseudo-labels
  and optional competition-only pre/post SSL (zero external data, zero
  CLIP/VLM, zero manual sample labels). Use during Phase 3.
---

# Pure-Vision Siamese & Transductive Self-Trainer

> **FAQ Compliance Gates**:
> - **FAQ #2/#3/#4**: Pure-vision backbones ONLY (`DINOv3-SAT`, `DINOv3-LVD`, `DINOv2-Reg4`, ImageNet `ConvNeXt`/`Swin`). NEVER use `.clip_laion2b`, `CLIP`, `SigLIP`, `RemoteCLIP`, or VLMs!
> - **FAQ #5/#10/#11**: Competition data ONLY! ZERO external labeled datasets (`xBD`, `BRIGHT`), ZERO synthetic data.
> - **FAQ #6**: ZERO manual per-sample labels! All targets come strictly from model-generated clusters + automated physical rules.
> - **FAQ #12**: `Optuna` is ALLOWED; `AutoGluon`/`H2O`/`auto-sklearn` are BANNED.

## 1. Pure-Vision Siamese Architecture Blueprint (`src/05_train_siamese_pure_vision.py`)

Use shared-weight pure-vision backbones across at least 3 distinct inductive biases:
1. **Satellite ViT SSL**: `facebook/dinov3-vitl16-pretrain-sat493m` (with dense patch-change attention pooling!)
2. **Pure-Vision CNN**: `convnext_large.fb_in22k_ft_in1k_384` (or `facebook/convnext-large-384-22k-1k`)
3. **Hierarchical ViT / Natural SSL**: `swin_large_patch4_window12_384.ms_in22k_ft_in1k` or `facebook/dinov2-with-registers-large`

**Multi-Interaction Change Fusion Head**:
```python
f_pre = backbone(x_pre)
f_post = backbone(x_post)
# For ViTs with patch tokens, also append change-weighted patch diff f_chg!
z = torch.cat([f_pre, f_post, f_post - f_pre, (f_post - f_pre).abs(), f_pre * f_post], dim=1)
logits = head(z)  # LayerNorm -> Dropout(0.3) -> Linear(5*D, 512) -> GELU -> Dropout(0.2) -> Linear(512, 6)
```

## 2. Optional Competition-Only Pre/Post SSL Adaptation (FAQ #5)

Before supervised pseudo-label fine-tuning, optionally run lightweight self-supervised contrastive/BYOL adaptation on all 3,180 unlabeled competition pairs (positive pairs = independently photometrically jittered views of the same `(pre, post)` pair) to align backbone features to the competition's aerial sensors and altitudes.

## 3. Paired Augmentation Pipeline (FAQ #13)

1. **Synchronized Spatial Transforms** (`albumentations` `additional_targets={'post': 'image'}`):
   - Random HFlip (`p=0.5`), VFlip (`p=0.5`), Rot90 (`p=0.5`), RandomResizedCrop (`scale=(0.75, 1.0)`).
2. **Independent Photometric Transforms** (applied SEPARATELY to `pre` and `post`):
   - Brightness/contrast jitter (`limit=0.15`, `p=0.5`), mild gamma/color jitter (`p=0.3`), light blur/JPEG compression (`p=0.2`).
   - Teaches invariance to seasonal exposure shifts without erasing physical disaster changes!

## 4. Strict 5-Fold Event-Cluster GroupKFold Training & Loss

1. Load `groupkfold_5` from `cache/clusters/event_clusters.parquet` (grouped strictly by coarse geographic region `leiden_coarse`).
2. Train fold $k$ ONLY on clean pseudo-label tiles from folds $\ne k$; evaluate **Leave-Cluster-Out Macro F1** strictly on high-purity assigned tiles in unseen fold $k$!
3. Loss function:
   - `0.70 * ConfidenceWeightedClassBalancedSoftCE + 0.30 * DifferentiableSoftMacroF1Loss`
   - Use inverse-sqrt class weights $c_k = (N / (6 N_k))^{0.5}$ so rare classes (`Explosion`, `Volcano`, `Tsunami`) receive strong gradients.
4. Optimizer & TTA:
   - `AdamW`, differential LR (backbone `1e-5` to `2e-5`, head `3e-4`), cosine schedule with warmup, `bf16`/`fp16` AMP, grad clip `1.0`, EMA weights.
   - Generate OOF probabilities for ALL 3,180 tiles using **4-way Dihedral TTA** (orig, hflip, vflip, rot90).

## 5. Orthogonal Tabular Physics + Diff GBDT (`src/06_train_optuna_gbdt.py`)

1. Concatenate PCA/SVD components of `DINOv3-SAT` (`f_chg`, `f_post_damaged`), `DINOv2` `f_chg`, `ConvNeXt` diff, `dinov3_sat_patch_stats.parquet` (radial concentration, peakness), and all Domain-Physics indicators from `physics_forensics.parquet`.
2. Train 5-Fold `Event-GroupKFold` **`LightGBM`** + **`CatBoost`** models, tuning depth/learning_rate/reg/class_weight with **Optuna** (FAQ #12) on Leave-Cluster-Out Macro F1!

## 6. Round-2 Iterative Refinement & Export

- After Round 1, blend calibrated OOF probabilities across all families + Graph LP to expand clean soft targets into previously `UNASSIGNED` tiles, then run Round-2 5-fold Event-GroupKFold fine-tuning.
- Export `(3180, 6)` `float32` `probs.npy` + `meta.json` (exact model provenance, library versions, GPU hardware, seed, per-class Leave-Cluster-Out F1) under `cache/preds/<exp_id>/`, and log in [docs/EXPERIMENT_LOG.md](../../../docs/EXPERIMENT_LOG.md).
