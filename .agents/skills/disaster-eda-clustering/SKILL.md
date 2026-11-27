---
name: disaster-eda-clustering
description: >-
  Audits the 3,180 pre/post aerial image pairs, extracts cached pure-vision
  dense patch-change embeddings from DINOv3-SAT, DINOv2-Reg4, and ImageNet
  ConvNeXt/Swin (zero CLIP/VLM), builds coarse Event-GroupKFold splits and fine
  micro-clusters, and renders 3-panel centroid contact sheets. Use in Phase 0-2.
---

# Pure-Vision EDA, Dense Extraction & Event Over-Clustering

> **FAQ Compliance Gate**: Use ONLY pure-vision pretrained models (FAQ #2). NEVER load CLIP, SigLIP, RemoteCLIP, VLMs, or `.clip_laion2b` weights (FAQ #3, #4).

## Step 1: Dataset Integrity Audit (`src/01_extract_pure_vision.py`)

For every `Id` in `sample_submission.csv` (preserving exact row order!):
1. Verify `Fenomena/<Id>/pre.jpg` and `post.jpg` open cleanly as RGB images; log any corrupt, grayscale, or mismatched-size pairs.
2. Record `(W_pre, H_pre, W_post, H_post)`, aspect ratios, and JPEG file sizes into `cache/manifest.parquet`.

## Step 2: Pure-Vision Multi-Backbone Dense Embedding Extraction

Run on Cloud GPU (`fp16`/`bf16`, `torch.no_grad()`, 4-way Dihedral TTA: orig, hflip, vflip, rot90):
1. **`DINOv3-SAT`** (`facebook/dinov3-vitl16-pretrain-sat493m`, explicitly approved in FAQ #2):
   - Extract L2-normalized `[CLS]` / mean-patch embeddings: `dinov3_sat_pre.npy`, `dinov3_sat_post.npy`.
   - Extract spatial patch token grids $P_{\text{pre}}(h,w)$ and $P_{\text{post}}(h,w)$, compute dense cosine-change map:
     $$D(h,w) = 1 - \cos\!\big(P_{\text{pre}}(h,w),\; P_{\text{post}}(h,w)\big)$$
   - Compute attention weights $a(h,w) = \text{softmax}(D(h,w)/\tau)$ and export:
     - `dinov3_sat_chg_weighted.npy`: $\sum a(h,w)(P_{\text{post}}(h,w) - P_{\text{pre}}(h,w))$ (isolates damaged pixels from static background!).
     - `dinov3_sat_post_damaged.npy`: $\sum a(h,w) P_{\text{post}}(h,w)$ (characterizes the damaged terrain: rubble vs water vs char vs ash!).
     - `dinov3_sat_patch_stats.parquet`: `chg_mean`, `chg_p90`, `chg_max`, `chg_area_frac`, peak location `(h*, w*)`, and **`radial_concentration_index`** (spatial kurtosis + inner-vs-outer ring ratio around `(h*, w*)` -> primary `Explosion` vs `Earthquake` discriminator!).
2. **`DINOv2-Large-Reg4`** (`facebook/dinov2-with-registers-large`) or **`DINOv3-LVD`** (`facebook/dinov3-vitl16-pretrain-lvd1689m`):
   - Export `pre`, `post`, and `chg_weighted` embeddings.
3. **`ConvNeXt-Large (Pure ImageNet-22k)`** (`convnext_large.fb_in22k_ft_in1k_384` or `facebook/convnext-large-384-22k-1k` — VERIFY zero `.clip`/`.laion` tags!):
   - Export `pre` and `post` pooled feature vectors for CNN inductive-bias diversity.
4. Assert shapes `(3180, D)`, finite values, and exact ID alignment with `sample_submission.csv`; log exact model IDs, versions, library versions, and GPU hardware (FAQ #2, #14).

## Step 3: Two-Stage Hierarchical Event Over-Clustering (`src/03_overclustering_and_sheets.py`)

1. **Coarse Geographic Event Regions (`leiden_coarse`)**:
   - Build `v_geo = L2_norm([0.60 * dinov3_sat_pre, 0.25 * dinov2_pre, 0.15 * convnext_pre])`.
   - Mutual kNN (`k=20`, cosine) -> Leiden (`res=0.8`) -> uncovers geographic disaster regions.
   - Generate balanced 5-fold **`groupkfold_5`** splits grouped strictly by `leiden_coarse` (prevents geographic leakage in all downstream CV!).
2. **Fine-Grained Disaster Micro-Clusters (`leiden_fine`)** (FAQ #7: no limit on cluster count or minimum size!):
   - Build `v_event = L2_norm([0.30 * v_geo, 0.35 * dinov3_sat_chg_weighted, 0.20 * dinov3_sat_post_damaged, 0.15 * scaled_physics_features])`.
   - Run fine Leiden / hierarchical clustering targeting **40 to 120 tight micro-clusters** so compound disasters (`Earthquake + Tsunami`) separate cleanly and tiny rare-class events (`Explosion`, `Volcano`) stay isolated.
   - Sub-split any micro-cluster showing bimodal change-feature distributions.
3. **Cross-Backbone Structural Validation**:
   - Compute NMI & ARI comparing clusters derived from `DINOv3-SAT` vs `DINOv2` vs `ConvNeXt-IN22k` and log in `docs/EXPERIMENT_LOG.md`.
4. Save `cache/clusters/event_clusters.parquet` (`Id`, `leiden_coarse`, `leiden_fine`, `groupkfold_5`, `centroid_dist`, top-20 kNN indices & cosine weights).

## Step 4: 3-Panel Centroid Contact Sheets (FAQ #7 & #9)

For every `leiden_fine` micro-cluster $c$, render `cache/clusters/contact_sheets/cluster_<c>.png` containing:
- The **8 to 12 centroid-nearest samples**, each shown as `PRE | POST | DINOv3-SAT D(h,w) HEATMAP`,
- Title header with cluster size $n_c$, mean cosine compactness, and automated physical feature summary (`char`, `ash`, `water_adj`, `ExG_drop`, `blue_tarp`, `radial_peakness`, `cloud_ratio`).
