# Experiment Log & Provenance Ledger: Task-2 Datavidia 11.0

> **Rules**:
> 1. Log ONLY verified numbers produced by code (never fabricate metrics).
> 2. Zero manual per-sample labels (FAQ #6): report **Leave-Cluster-Out Event-GroupKFold Macro F1**, **Physics-Cluster Kappa**, **Expected Macro F1**, and **Earthquake %** sanity anchor.
> 3. Only **1 (ONE)** final submission may be selected on Kaggle (FAQ #1).
> 4. Log exact pure-vision model provenance, library versions, seeds, and hardware (FAQ #2 & #14) to feed Write-Up 1 (FAQ #17).

---

## 1. Leaderboard Anchor & Target Ladder

| Benchmark | Macro F1 | Notes |
| :--- | :---: | :--- |
| Official All-`Earthquake` Sample Baseline | `~0.06` | Implies true `Earthquake` prior ≈ `~22%` (~635 to 765 / 3,180) |
| Current Top 10 Public LB Threshold | `~0.86` | Rising; aim `>= 0.90+` for secure Top 10 finish |
| Target Safe Zone (Single Final Selection) | `>= 0.90` | Pure-Vision `DINOv3-SAT` + Over-Clustering + Siamese + Physics-GBDT + Graph LP |

---

## 2. Pure-Vision Model Provenance & Environment Log (Required by FAQ #2 & #14)

| Model Tag | Source / Repo ID | Version / Commit | Pretraining Type (Verify Pure Vision!) | Modifications | Hardware / Lib Versions |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `dinov3_sat` | `facebook/dinov3-vitl16-pretrain-sat493m` | TBD | Pure SSL (SAT-493M satellite, zero text) | Dense patch-change pooling + Siamese fusion head | TBD |
| `dinov2_reg4` | `facebook/dinov2-with-registers-large` | TBD | Pure SSL (LVD-142M, zero text) | Dense patch-change pooling | TBD |
| `convnext_in22k` | `convnext_large.fb_in22k_ft_in1k_384` | TBD | Pure ImageNet-22k/1k (zero text/CLIP) | Siamese 5-way change fusion head | TBD |
| `swin_in22k` | `swin_large_patch4_window12_384.ms_in22k_ft_in1k` | TBD | Pure ImageNet-22k/1k (zero text/CLIP) | Siamese 5-way change fusion head | TBD |

---

## 3. Experiment Ledger

| Exp ID | Date / Time | Pure-Vision Model Family | Key Hypothesis / Change | Leave-Cluster-Out Macro F1 | Per-Class LCO F1 (`EQ / EX / FI / HU / TS / VO`) | Physics-Cluster Kappa | Earthquake % | Public LB Macro F1 | Status | Artifact Path |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `exp00` | TBD | Audit + Dense Extraction | `DINOv3-SAT` + `DINOv2-Reg4` + `ConvNeXt-IN22k` embeddings & $D(h,w)$ | - | - | - | - | - | `PENDING` | `cache/embeddings/` |
| `exp01` | TBD | Physics Weak Supervision | Unchanged-patch calibrated physical rules for all 6 classes (FAQ #8/#16) | - | - | - | - | - | `PENDING` | `cache/preds/exp01_physics_weak/` |
| `exp02` | TBD | Fine Over-Clustering + LP | Hierarchical `leiden_fine` centroid dict (FAQ #7) + kNN Graph LP | - | - | - | - | - | `PENDING` | `cache/preds/exp02_overcluster_lp/` |
| `exp03` | TBD | Siamese `DINOv3-SAT` | 5-Fold Event-GroupKFold Siamese + dense patch-change head + 4x TTA | - | - | - | - | - | `PENDING` | `cache/preds/exp03_siamese_dinov3_sat/` |
| `exp04` | TBD | Siamese `ConvNeXt-IN22k` | 5-Fold Event-GroupKFold pure-vision CNN diversity branch | - | - | - | - | - | `PENDING` | `cache/preds/exp04_siamese_convnext_in22k/` |
| `exp05` | TBD | Siamese `Swin` / `DINOv2` | 5-Fold Event-GroupKFold 3rd vision backbone (optional SSL pre/post adapt) | - | - | - | - | - | `PENDING` | `cache/preds/exp05_siamese_swin_or_dinov2/` |
| `exp06` | TBD | Optuna Physics + Diff GBDT | 5-Fold Event-GroupKFold `LightGBM` + `CatBoost` tuned with Optuna (FAQ #12) | - | - | - | - | - | `PENDING` | `cache/preds/exp06_optuna_physics_gbdt/` |
| `exp07` | TBD | Full Pure-Vision Ensemble | Calibrated log-linear blend + bimodality-safe Graph LP + Expected Macro-F1 opt | - | - | - | - | - | `PENDING` | `submissions/sub_exp07_final.csv` |

---

## 4. Submission History (Max 1 Final Selection on Kaggle!)

| Sub # | Timestamp | Exp ID | File | LCO Macro F1 | Public LB F1 | Class Counts (`EQ / EX / FI / HU / TS / VO`) | Verifier + FAQ Audit Pass? | Final Selected (1 only)? |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 1 | - | - | - | - | - | - | - | - |

---

## 5. Cluster Mapping & Forensic Discovery Notes (For Write-Up 1)

*(Record here: number of coarse geographic regions, number of fine micro-clusters, cross-backbone NMI/ARI, bimodal/compound clusters discovered, physical justification summary for `CLUSTER_TO_CLASS`, and systemic error fixes.)*
