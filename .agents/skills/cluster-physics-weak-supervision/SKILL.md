---
name: cluster-physics-weak-supervision
description: >-
  Implements unchanged-patch illumination calibration, automated Domain-Physics
  weak-supervision rules (FAQ #8/#16), transparent per-cluster centroid mapping
  (FAQ #7), Physics-Cluster consistency checks, and clean class-adaptive
  pseudo-label construction for Kaggle Task-2 Datavidia 11.0 (zero VLMs/CLIP,
  zero manual per-sample labels). Use during Phase 2.
---

# Domain-Physics Weak Supervision & Per-Cluster Mapping

> **FAQ Compliance Gates**:
> - **FAQ #3/#4/#15**: ZERO VLMs, ZERO CLIP/SigLIP/RemoteCLIP, ZERO text-prompt zero-shot.
> - **FAQ #6**: ZERO manual per-sample labeling for any purpose (not even validation!).
> - **FAQ #7**: Cluster-to-class mapping is strictly **per cluster**, written explicitly as a Python `dict` in notebook + explained in write-up, with ZERO per-sample overrides and ZERO LB trial-and-error.
> - **FAQ #8/#16**: Physical weak-supervision rules execute uniformly across all 3,180 samples with ZERO `Id` hardcoding.

## Step 1: Unchanged-Patch Illumination Calibration (`src/02_physics_weak_supervision.py`)

Standard whole-image histogram matching fails when large areas burn or flood. Instead:
1. Load the dense `DINOv3-SAT` patch-change map $D(h,w)$ from Phase 1.
2. Mask the **lowest-25% change patches** (physically unchanged anchor regions).
3. Match `post.jpg` channel median and IQR in RGB and CIELAB to `pre.jpg` using ONLY those unchanged anchor pixels!
4. Result: Sun-angle, seasonal brightness, and white-balance shifts cancel cleanly while true physical color changes (black char, grey ash, muddy water, blue tarps) stay intact.

## Step 2: Automated 6-Class Physical Disaster Indicators

Compute uniformly across all 3,180 pairs (and specifically weighted by damaged mask $D(h,w) > \theta$):
1. **`Fire` Score**:
   - `delta_L_damaged` (strong darkening in CIELAB $L^*$), `char_dark_ratio` (low $L^*$, low $G$, dark brown/black pixels), `delta_ExG` (severe Excess Greenness $2G - R - B$ collapse), sharp fire-perimeter edge contrast.
2. **`Volcano` Score**:
   - Global/broad chroma desaturation (`delta_chroma << 0`) shifting pixels uniformly into matte mid-grey/taupe (`L* in [30, 72]`, `chroma < 12`, strictly excluding bright opaque white clouds `L* > 85`!), high spatial smoothness of chromatic shift.
3. **`Tsunami` Score**:
   - Pre-event contiguous ocean/coastal water mask (`dark blue/teal low-texture water` in `pre`), shoreline boundary shift, and high `D(h,w)` concentrated within a coastal band bordering `pre` water (`coastal_damage_ratio`).
4. **`Hurricane` Score**:
   - Broad distributed vegetation loss (`delta_ExG < 0` across canopy without blackened charring), **HSV blue repair tarp spike** (`H in [195, 240] deg`, `S > 0.45`, `V > 0.35` appearing in `post`!), scattered inland water/debris pockets.
5. **`Explosion` Score**:
   - High **`radial_concentration_index`** and spatial kurtosis of `D(h,w)` (intense localized destruction peaking at `(h*, w*)` and decaying radially outward while perimeter stays intact), high structural edge disruption inside blast core without fire charring or coastal scouring.
6. **`Earthquake` Score**:
   - Broad multi-quadrant high-frequency structural rubble/edge disruption (`delta_edge_energy`, broad `D(h,w)`) with mostly upright/intact green vegetation (`|delta_ExG|` modest), low radial kurtosis, low char/ash/coastal ratios.
7. **`bright_cloud_ratio` Confounder**:
   - Fraction of opaque bright white pixels (`L* > 85`, `chroma < 8`) + dark drop-shadows in `pre` or `post`.

Standardize indicators (robust z-score across the 3,180 pairs) and map via transparent, documented domain weights into a calibrated `(3180, 6)` weak-supervision posterior `cache/preds/exp01_physics_weak/probs.npy`.

## Step 3: Transparent Per-Cluster Centroid Mapping (`src/04_cluster_mapping_and_pseudolabels.py`)

1. Review the automated **Centroid Contact Sheets** (`cache/clusters/contact_sheets/cluster_<c>.png`) alongside each micro-cluster's automated mean `P_phys` profile (FAQ #7 & #9).
2. Author an explicit dictionary `CLUSTER_TO_CLASS: dict[int, str | None]` and `CLUSTER_RATIONALE: dict[int, str]` saved to `cache/clusters/cluster_to_class.json` and embedded directly in the final notebook:
   - Assign pure, unmistakable micro-clusters to one of the 6 exact labels (`Earthquake`, `Explosion`, `Fire`, `Hurricane`, `Tsunami`, `Volcano`).
   - Explicitly assign noisy, cloudy, or visually mixed micro-clusters to `None` (`UNASSIGNED`) so they NEVER poison pseudo-label training and are resolved cleanly by Stage 4 Siamese & Graph models!
   - **STRICT CHECK**: Zero per-sample corrections; zero `Id` keys; zero LB trial-and-error edits!

## Step 4: Physics-Cluster Consistency & Clean Pseudo-Label Export

1. Compute **Physics-Rule <-> Cluster Consistency Macro F1 & Cohen's Kappa** across all assigned micro-clusters. Investigate any systematic mismatch by checking whether a physical formula has a cloud/shadow bug or a micro-cluster is compound/bimodal.
2. Build the automated Round-1 clean pseudo-label pool for Phase 3 Siamese & GBDT training:
   - Include tiles in assigned clusters (`CLUSTER_TO_CLASS[c] is not None`) whose `centroid_dist` is within the top 80% to 85% *within each class* (class-adaptive selection so rare classes keep balanced support!) and `bright_cloud_ratio < 0.25`.
   - Export soft targets (`0.85 * smoothed_cluster_prior + 0.15 * P_phys`) + sample confidence weights `w_i`.
3. Generate baseline `cache/preds/exp02_overcluster_lp/probs.npy` (propagating pure cluster assignments into `UNASSIGNED` tiles via the multi-view kNN graph + physics prior) and log metrics in [docs/EXPERIMENT_LOG.md](../../../docs/EXPERIMENT_LOG.md).
