# Pure-Vision Strategy Playbook: Winning Task-2 Datavidia 11.0 (0.86 -> 0.93+ Macro F1)

100% compliant with Official FAQ #1 to #17: **Zero VLMs, Zero CLIP/SigLIP/RemoteCLIP, Zero External Labeled Datasets, Zero Manual Per-Sample Labels, 1 Final Submission.**

---

## Core Insight: Why Naive 6-Cluster Pure-Vision Stalls at ~0.65 to 0.78, While Grandmaster Pure-Vision Hits 0.90 to 0.94+

When VLMs and CLIP are banned, most teams extract global `[CLS]` features from DINOv2 and run `K-Means(K=6)`. That fails badly for 4 reasons:
1. **Geography Dominates Disaster**: Global `pre` or `post` features group by biome/city/sensor instead of disaster type, merging `Earthquake + Tsunami` in the same country while separating `Earthquake` in two different continents.
2. **Global Pooling Dilutes Localized Disasters**: A localized `Explosion` crater or narrow `Tsunami` shoreline occupies only 10% to 30% of the tile; global average pooling washes out the damage signal.
3. **Seasonal & Sun-Angle Shifts Mimic Damage**: Un-normalized RGB/feature differences confuse winter browning with `Fire` or bright haze/clouds with `Volcano` ash.
4. **Noisy/Cloudy Tiles Corrupt Cluster Boundaries**: Forcing every single tile directly via coarse clustering leaves ambiguous boundary tiles misclassified and collapses rare-class Macro F1.

Our **5-Pillar Pure-Vision Architecture** solves all four mathematically within FAQ #2, #5, #7, #8, #12, #13, and #16.

---

## Pillar 1: Multi-Backbone Pure-Vision Dense Patch-Change Representation (FAQ #2)

### Compliant Pure-Vision Backbone Suite (Zero Text Pretraining!)
Extract cached features once on Cloud GPU with **4-way Dihedral TTA** (original, hflip, vflip, rot90):
1. **`DINOv3-SAT`** (`facebook/dinov3-vitl16-pretrain-sat493m`, and `vit7b` if A100 available): Explicitly highlighted in FAQ #2! Self-supervised purely on 493M satellite images, giving unmatched aerial terrain, urban rubble, coastline, and burn-scar representations.
2. **`DINOv3-LVD` & `DINOv2-Large-Reg4`** (`facebook/dinov3-vitl16-pretrain-lvd1689m`, `facebook/dinov2-with-registers-large`): Pure-vision SSL on natural images; strong structural & object-level collapse perception.
3. **`ConvNeXt-Large (ImageNet-22k pure vision)`** (`facebook/convnext-large-384-22k-1k` or `timm` `convnext_large.fb_in22k_ft_in1k_384`, **NEVER `convnext_large_mlp.clip_laion2b`!**): Convolutional local texture bias (crisp rubble, charred texture, ash grain).
4. **`Swin-Large (ImageNet-22k pure vision)`** (`swin_large_patch4_window12_384.ms_in22k_ft_in1k`) or **`SatMAE` / `Scale-MAE`** (pure satellite SSL): Hierarchical multi-scale diversity.

### Dense Patch-Level Change Tensor (Key Breakthrough!)
For ViT backbones (`DINOv3-SAT`, `DINOv2-Reg4`), do NOT throw away the spatial patch grid $P_{\text{pre}}(h,w), P_{\text{post}}(h,w) \in \mathbb{R}^D$:
1. **Dense Structural Change Map**:
   $$D(h,w) = 1 - \cos\!\big(P_{\text{pre}}(h,w),\; P_{\text{post}}(h,w)\big)$$
   Because DINOv2/DINOv3 patch features are highly invariant to mild lighting shifts, $D(h,w)$ lights up strictly where physical terrain or structures changed!
2. **Change-Weighted Damage Embedding** (isolates the disaster pixels from unchanged background!):
   $$a(h,w) = \text{softmax}\!\left(\frac{D(h,w)}{\tau}\right), \qquad f_{\text{chg}} = \sum_{h,w} a(h,w)\,\big(P_{\text{post}}(h,w) - P_{\text{pre}}(h,w)\big)$$
   Also compute `f_post_damaged = sum(a * P_post)` (what the damaged zone *looks like* now: rubble vs water vs black char vs grey ash!).
3. **Spatial Damage Geometry Stats** extracted directly from $D(h,w)$:
   - `chg_mean`, `chg_p90`, `chg_max`, `chg_area_frac` (fraction of patches with $D > \theta$).
   - **`radial_concentration_index`**: Locate peak damage patch $(h^*, w^*)$ and compute correlation/ratio between $D(h,w)$ near $(h^*, w^*)$ vs outer rings, plus spatial kurtosis of $D(h,w)$. High localized radial peakness is the textbook physical signature of **`Explosion`** vs widespread **`Earthquake`**!

---

## Pillar 2: Automated Domain-Physics Weak Supervision (FAQ #8 & #16)

Build an interpretable, fully automated physical indicator engine (`src/02_physics_weak_supervision.py`) executed uniformly on all 3,180 pairs (ZERO `Id` hardcoding!).

### Step 2A: Unchanged-Patch Illumination Calibration
Using the **lowest-25% change patches** from `DINOv3-SAT`'s $D(h,w)$ as unchanged reference anchors, match `post` channel median and IQR to `pre` in RGB and CIELAB space! This cancels global seasonal/exposure shift far more cleanly than naive whole-image histogram matching (which gets distorted when half the image burns or floods).

### Step 2B: Class-Specific Physical Indicators
Compute normalized physical scores across all 3,180 pairs (and specifically inside the damaged mask $D(h,w) > \theta$):
1. **`Fire` Physics**:
   - Strong darkening inside changed zone (`delta_L_damaged << 0`), sharp dark charred hue (`low L, low G, dark brown/black`), massive vegetation loss (`delta_ExG << 0`, `ExG = 2G - R - B`), high fire-perimeter gradient between changed and unchanged vegetation.
2. **`Volcano` Physics**:
   - Global/broad chroma/saturation collapse (`delta_chroma << 0`) shifting roofs, roads, and vegetation uniformly toward matte mid-grey/taupe (`L in [0.30, 0.72]`, NOT bright white clouds!), low color variance inside changed region, high spatial smoothness of color shift.
3. **`Tsunami` Physics**:
   - Large contiguous dark-blue/teal water body in `pre` (coastline presence), high `D(h,w)` concentrated specifically within a narrow distance band bordering the `pre` water mask, shoreline boundary displacement, and high bare-ground/mud sediment shift adjacent to water.
4. **`Hurricane` Physics**:
   - Broad scattered vegetation greenness loss (`delta_ExG < 0` across distributed green patches without charred blackening), **blue repair tarp detector** (post pixels spiking in HSV blue hue `H in [195, 240], S > 0.45, V > 0.35` inside previously roofed areas!), scattered standing inland water pockets.
5. **`Explosion` Physics**:
   - Extreme **`radial_concentration_index`** and spatial kurtosis of $D(h,w)$ (intense localized obliteration radiating from one center `(h*, w*)` while outer perimeter stays intact), high structural edge/texture destruction inside center without wildfire charring or coastline scouring.
6. **`Earthquake` Physics**:
   - Broad, non-radial urban structural destruction (high `D(h,w)` + Sobel/Laplacian high-frequency rubble increase across multiple grid quadrants) while vegetation canopy remains largely intact (`|delta_ExG|` small), without global matte-ash desaturation or blackened burn scars.
7. **Cloud/Haze Confounder Flag**:
   - Detect opaque bright-white patches (`L > 0.85, chroma < 0.08`) + adjacent dark hard drop-shadows so cloudy tiles are down-weighted during clustering & pseudo-label selection (preventing cloud -> `Volcano` false positives!).

Combine these physical indicators into a clean, documented **Weak-Supervision Prior Matrix** $P_{\text{phys}} \in \mathbb{R}^{3180 \times 6}$ (100% allowed by FAQ #8 & #16!).

---

## Pillar 3: Two-Stage Hierarchical Over-Clustering & Centroid Mapping (FAQ #7)

FAQ #7 explicitly permits model-generated clusters with **NO limit on cluster count or minimum size**, mapped **per cluster** via an explicit dictionary in the notebook + write-up justification (zero per-sample edits, zero LB trial-and-error).

### Stage 3A: Coarse Geographic Event Clustering (`leiden_coarse`)
- Feature vector: `v_geo = L2_norm([0.60 * DINOv3_SAT_pre, 0.25 * DINOv2_pre, 0.15 * ConvNeXt_pre])` (plus sensor resolution/aspect ratio metadata check).
- Run mutual kNN (`k=20`) + Leiden (`res=0.8`) -> uncovers the real-world geographic disaster regions (e.g., 15 to 45 regions).
- **Purpose**: Defines leakage-free **`Event-Cluster GroupKFold`** splits for all downstream validation and training!

### Stage 3B: Fine-Grained Disaster Micro-Clustering (`leiden_fine` / Hierarchical Ward / GMM)
- Feature vector combining region context + localized physical disaster signature:
  `v_event = L2_norm([0.30 * v_geo, 0.35 * f_chg_dinov3_sat, 0.20 * f_post_damaged_dinov3_sat, 0.15 * scaled_physics_features])`
- Over-cluster into **40 to 120 tight, pure micro-clusters** (using fine Leiden resolution + sub-splitting any cluster whose `DINOv3-SAT` change distribution or physics profile is bimodal!).
- **Why Over-Clustering Beats Coarse Clustering**:
  - Compound disasters in the same region (e.g., coastal `Tsunami` + inland `Earthquake`) automatically separate into distinct micro-clusters!
  - Rare classes (e.g., a 35-sample `Explosion` event or 50-sample `Volcano` event) form their own crisp pure micro-clusters instead of getting absorbed into majority classes!
  - Ambiguous/cloudy/unchanged tiles naturally separate into noisy micro-clusters that can be tagged **`UNASSIGNED`** (excluded from Round-1 pseudo-label training and resolved cleanly by Stage 4 Siamese classifiers!).

### Stage 3C: Transparent Per-Cluster Centroid Mapping (FAQ #7 Protocol)
1. For each micro-cluster $c$, automatically generate a **Centroid Contact Sheet** (`cache/clusters/contact_sheets/cluster_<c>.png`) displaying:
   - The **8 to 12 tiles nearest to cluster centroid** (3 panels per tile: `PRE | POST | DINOv3 CHANGE MAP`),
   - The cluster's automated **Domain-Physics profile** (`P_phys` mean, `radial_peakness`, `char_ratio`, `ash_ratio`, `water_adj`, `blue_tarp_score`, cluster size).
2. Inspect each cluster's centroid sheet + physical profile (FAQ #7 & #9) to assign the cluster to one of the 6 classes — OR mark low-purity/cloudy/ambiguous micro-clusters as `UNASSIGNED` (`None`).
3. Write the explicit `CLUSTER_TO_CLASS: dict[int, str | None]` directly in the notebook alongside a concise physical/visual justification table for Write-Up 1.
4. **Hard Rules**: ZERO per-sample label overrides! ZERO LB trial-and-error tweaking of the dictionary!

---

## Pillar 4: Competition-Only Pure-Vision SSL & Transductive Siamese Self-Training (FAQ #5 & #13)

Even with clean micro-clusters, ~10% to 20% of tiles are cloudy, subtle, boundary-zone, or in `UNASSIGNED` micro-clusters. Training diverse pure-vision classifiers on high-purity clusters generalizes disaster physics across regions and resolves every hard tile cleanly!

### Step 4A: Clean Pseudo-Label Pool Construction (Zero Manual Sample Labels!)
- Select training samples strictly via automated algorithmic criteria:
  - Sample belongs to a high-purity assigned micro-cluster (`CLUSTER_TO_CLASS[c] is not None`),
  - Sample distance to cluster centroid is within top 80%–85% *per class* (class-adaptive threshold so rare classes `Explosion`, `Volcano`, `Tsunami` keep strong representation!),
  - Low cloud-confounder score (`bright_cloud_ratio < 0.25`).
- Assign soft targets blending cluster prior + automated physics posterior (`0.80 * one_hot(cluster_class) + 0.20 * P_phys` or label-smoothed soft targets with confidence weight `w_i`).

### Step 4B: Optional Self-Supervised Pre/Post Adaptation (FAQ #5)
- Lightweight unsupervised contrastive/BYOL/SimSiam adaptation of a pure-vision backbone on the 3,180 competition pairs (pulling augmented views of the same `(pre, post)` pair together while contrasting across pairs) to specialize features specifically to the competition's aerial sensors and altitudes.

### Step 4C: 5-Fold Event-Cluster GroupKFold Orthogonal Pure-Vision Families
Train **4 genuinely distinct pure-vision model families** (every tile's OOF prediction comes from a fold model that NEVER saw its coarse geographic cluster `leiden_coarse`!):
1. **Family 1 — Siamese `DINOv3-SAT` (`vitl16-pretrain-sat493m`)**:
   - Shared backbone + Dense Patch-Change Attention Head (uses `[f_pre, f_post, f_post - f_pre, |f_post - f_pre|, f_chg]`!).
2. **Family 2 — Siamese `ConvNeXt-Large` (pure ImageNet-22k)**:
   - Strong convolutional local texture & rubble/char inductive bias.
3. **Family 3 — Siamese `Swin-Large` (pure ImageNet-22k) or `DINOv2-Large-Reg4`**:
   - Hierarchical / natural-SSL diversity.
4. **Family 4 — Tabular Physics + Multi-Backbone Change GBDT (`LightGBM` + `CatBoost`)**:
   - Features: PCA/SVD components of `DINOv3-SAT` `f_chg` & `f_post_damaged`, `DINOv2` `f_chg`, `ConvNeXt` diff, plus ALL Domain-Physics indicators (`radial_concentration_index`, `char_ratio`, `ash_uniformity`, `water_adj`, `blue_tarp_score`, `delta_ExG`, cloud ratio).
   - Hyperparameters tuned with **Optuna** (explicitly allowed by FAQ #12!) maximizing 5-Fold Event-GroupKFold Macro F1.

### Paired Augmentation & Macro-F1 Loss (FAQ #13)
- **Synchronized Spatial**: Identical HFlip, VFlip, Rot90, RandomResizedCrop (`0.75..1.0`) applied to both `pre` and `post`.
- **Independent Photometric**: Brightness/contrast/gamma jitter applied *independently* to `pre` and `post` so models ignore exposure/seasonal shift!
- **Loss**: `0.70 * ClassBalancedSoftCE + 0.30 * DifferentiableSoftMacroF1Loss` (with inverse-sqrt class weights so rare classes get strong gradients).
- **Inference TTA**: 4-way Dihedral TTA (orig, hflip, vflip, rot90) on every fold!

### Round-2 Iterative Self-Training
- Blend calibrated Round-1 OOF probabilities across all 4 families + Graph Propagation -> expand high-confidence soft pseudo-labels cleanly into previously `UNASSIGNED` tiles -> run Round-2 5-fold GroupKFold training for a crisp +0.02 to +0.04 Macro F1 lift!

---

## Pillar 5: Multi-View Graph Propagation & Expected Macro-F1 Optimization (Single Final Submission!)

Because FAQ #1 allows **ONLY 1 (SATU)** final submission, post-processing must prioritize **stability and Private LB generalization** over aggressive tuning:

1. **Temperature Calibration**: Calibrate each model family $m$ via Leave-Cluster-Out OOF log-loss so no single overconfident model dominates.
2. **Geometric / Log-Linear Ensemble Blend**:
   $$P_{\text{ens}} = \text{softmax}\!\left(\sum_{m} \alpha_m \log\!\big(\text{clip}(P_{\text{cal},m}, 10^{-6}, 1)\big)\right)$$
   Combine orthogonal pure-vision families (`Siamese DINOv3-SAT` + `Siamese ConvNeXt-IN22k` + `Siamese Swin/DINOv2` + `Optuna Physics-GBDT` + `Over-Cluster Soft Prior`).
3. **Bimodality-Safe Multi-View Graph Label Propagation**:
   Run Personalized PageRank (`15` steps, conservative `alpha_lp` in `[0.20, 0.45]`) over the dual-view sparse kNN affinity matrix $W = 0.55\,S_{\text{geo}}(\text{pre}) + 0.45\,S_{\text{chg}}(\text{DINOv3-SAT } f_{\text{chg}} + \text{physics})$.
   - Apply soft cluster consensus **ONLY** on unimodal pure micro-clusters (`runner_up_ratio < 0.25`); keep bimodal/compound regions governed by per-tile Siamese + local `f_chg` neighbors!
4. **Regularized Expected Macro-F1 Class Multipliers**:
   Optimize `w = [w_0, ..., w_5]` bounded tightly in `[0.65, 1.55]` with strong L2 regularization toward `1.0` to maximize **Expected Macro F1** across the calibrated `(3180, 6)` probability matrix:
   $$\mathbb{E}[F1_k] = \frac{2\sum_{i:\hat{y}_i=k} P_{i,k}}{\sum_{i:\hat{y}_i=k} 1 + \sum_{i=1}^{3180} P_{i,k}}$$
   Cross-check that multipliers improve Leave-Cluster-Out Macro F1 AND keep `Earthquake` predicted share near the official ~22% anchor while maintaining healthy recall on `Explosion`, `Volcano`, and `Tsunami`.
