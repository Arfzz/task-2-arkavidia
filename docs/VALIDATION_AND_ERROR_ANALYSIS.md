# Label-Free Validation & Error Analysis Protocol (100% FAQ #6 Compliant)

> **CRITICAL RULE (FAQ #6)**: Manually labeling ANY individual sample — even a small local validation set (`gold_val.csv`) — is **STRICTLY FORBIDDEN** (*"Memberi label secara manual pada sampel, berapa pun jumlahnya dan untuk tujuan apa pun, termasuk pelanggaran aturan 'mengisi label secara manual'"*).
>
> Accordingly, this repository uses **ZERO manual per-sample labels**. All model selection, hyperparameter tuning, calibration, and error analysis rely exclusively on **FAQ-compliant Label-Free, Physics-Consistency, and Event-GroupKFold Pseudo-CV** metrics.

---

## 1. Five-Layer FAQ-Compliant Validation Harness

### Layer 1: Multi-Backbone Unsupervised Cluster Geometry (Phase 1 to 2)
Evaluate embedding & clustering quality BEFORE touching any class names:
1. **Intrinsic Cluster Metrics**: Cosine Silhouette score, Davies-Bouldin index, and local kNN density consistency in `DINOv3-SAT` change space.
2. **Cross-Backbone Structural Agreement (NMI / ARI)**:
   - Measure Normalized Mutual Information (NMI) and Adjusted Rand Index (ARI) between clusters built independently from **`DINOv3-SAT`** vs **`DINOv2-Large`** vs **`ConvNeXt-IN22k`**.
   - High NMI/ARI proves discovered Event Clusters reflect genuine physical/geographic structure rather than single-model artifacts.
3. **Centroid-to-Boundary Coherence**: Check whether intra-cluster cosine distance distributions are unimodal (pure single disaster) or multimodal (compound disaster needing finer sub-clustering!).

### Layer 2: Physics-Rule <-> Cluster Alignment Score (FAQ #7 vs #8/#16 Cross-Check)
Because **Domain-Physics Weak Supervision** ($P_{\text{phys}}$, pure pixel/spectral/radial formulas) and **Over-Cluster Centroid Mapping** (`CLUSTER_TO_CLASS`, built from `DINOv3-SAT` clustering) use **completely independent mechanisms**:
- Compute **Macro F1** and **Cohen's Kappa** between automated $P_{\text{phys}}$ and `CLUSTER_TO_CLASS` across all assigned micro-clusters!
- A systematic disagreement on a specific cluster immediately flags either:
  - A flaw in a physical rule (e.g., clouds mimicking ash), OR
  - A compound-disaster micro-cluster that should be sub-split or marked `UNASSIGNED`!

### Layer 3: Event-Cluster GroupKFold Pseudo-CV (Primary Model Selection Metric for Phase 3 to 4)
When training pure-vision Siamese networks (`DINOv3-SAT`, `ConvNeXt-IN22k`, `Swin-IN22k`) and Optuna-tuned `LightGBM/CatBoost`:
- Group all samples strictly by **coarse geographic region** (`leiden_coarse`) into 5 folds (`StratifiedGroupKFold(n_splits=5)`).
- Evaluate every fold model on **held-out geographic regions** that it NEVER saw during training (using only the high-purity assigned micro-clusters in the held-out fold as automated evaluation targets!).
- **Why this works without leakage**: A model that merely memorizes regional background texture collapses on unseen `leiden_coarse` folds; only models that genuinely learn **cross-region disaster physics** (rubble, radial craters, burn scars, grey ash, blue tarps, coastal scouring) achieve high **Leave-Cluster-Out Macro F1**!
- Track **ALL 6 per-class Leave-Cluster-Out F1 scores** (`EQ`, `EX`, `FI`, `HU`, `TS`, `VO`) plus **OOF Log-Loss** (used to fit temperature calibration $T_m$).

### Layer 4: Inter-Family Orthogonality & Label-Free Health Checks (All 3,180 Rows)
Before blending or submitting, verify across all 3,180 predictions:
1. **Pairwise Family Diversity Matrix**: Check prediction agreement & probability correlation across `Siamese DINOv3-SAT`, `Siamese ConvNeXt-IN22k`, `Siamese Swin/DINOv2`, `Physics-GBDT`, and `Graph Propagation`. Genuine diversity (pairwise agreement ~0.85 to 0.94 rather than 0.99) maximizes ensemble generalization on the single final submission.
2. **Expected Macro F1** (on calibrated probabilities): Verify smooth probability calibration (healthy entropy, no collapsed 0.9999 confidence spikes) and verify Expected Macro F1 lift from regularized class multipliers.
3. **Official `Earthquake ~22%` Anchor & Rare-Class Floor**:
   - Official all-`Earthquake` baseline (`~0.06` Macro F1) implies `Earthquake` true share ≈ **22%** (~635 to 765 rows).
   - Flag immediate review if `Earthquake` falls outside `[15%, 30%]` or any rare class (`Explosion`, `Volcano`, `Tsunami`) collapses below `< 1%` without clear cluster-size evidence.

### Layer 5: Disciplined Public LB Sanity Verification (ZERO LB Trial-and-Error!)
- **HARD RULE (FAQ #7 & #16)**: NEVER use Public LB scores to tweak or trial-and-error `CLUSTER_TO_CLASS` mappings or physical rules!
- Use sparse Public LB submissions purely to verify that major pipeline milestones (e.g., Phase 2 Baseline -> Phase 3 Siamese Ensemble -> Phase 4 Graph + Expected Macro-F1 Ensemble) correlate monotonically with Leave-Cluster-Out Macro F1 and inter-family consensus.

---

## 2. Cluster-Level Forensic Error Analysis Playbook (FAQ #9 Compliant)

Per FAQ #9, viewing images and cluster contact sheets to diagnose algorithmic weaknesses is permitted as long as **ZERO per-sample labels are recorded, set, or corrected**.

When diagnosing confusion between model families (e.g., `Siamese ConvNeXt` vs `Siamese DINOv3-SAT` vs `Physics-GBDT`):
1. **Never fix individual tiles** — always diagnose the **systemic feature or architectural root cause**:
   - **`Earthquake` vs `Explosion` disagreement**: Check if `radial_concentration_index` of `DINOv3-SAT` dense patch map $D(h,w)$ properly separates localized blast craters from multi-block urban rubble; refine the automated radial feature or increase input resolution (`384px` / `518px`).
   - **`Earthquake` vs `Hurricane` disagreement**: Check if `delta_ExG` (vegetation canopy loss) and HSV blue-tarp detector are capturing wind damage; verify independent photometric jitter isn't washing out green-to-brown canopy shifts.
   - **`Hurricane` vs `Tsunami` disagreement**: Check if coastal water adjacency feature accurately distinguishes scoured shoreline strips from inland wind damage, and verify coastal micro-clusters aren't over-merged with inland regions.
   - **`Fire` vs `Volcano` + Cloud artifacts**: Check if bright white opaque clouds (`L > 0.85, low chroma`) are leaking into `Volcano` ash scores; strengthen the automated cloud mask and unchanged-patch illumination calibration.
2. **Re-run the automated pipeline end-to-end** after fixing the systemic feature/architecture/clustering logic, and log the exact change in [EXPERIMENT_LOG.md](./EXPERIMENT_LOG.md).
