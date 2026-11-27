# Compute, Compliant Pure-Vision Registry & Pipeline Architecture

## 1. Verified FAQ #2 Pure-Vision Model Registry (ZERO Text/CLIP/VLM!)

Every pretrained model used in this project MUST be documented with exact **source, version, pretraining dataset, and modifications** (required by FAQ #2 & #14 for notebook & Write-Up 1).

### APPROVED Pure-Vision Models (Zero Text Supervision)

| Role | Model Name | Exact HuggingFace / `timm` Identifier | Pretraining Paradigm (Pure Vision) | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Primary Satellite SSL** | `DINOv3-SAT-Large` | `facebook/dinov3-vitl16-pretrain-sat493m` *(or `dinov3-vit7b16-pretrain-sat493m` on A100)* | Pure SSL on 493M satellite images (explicitly approved in FAQ #2!) | Best backbone for geographic clustering + dense patch-change map $D(h,w)$ |
| **Secondary Natural SSL** | `DINOv3-LVD-Large` | `facebook/dinov3-vitl16-pretrain-lvd1689m` | Pure SSL on LVD-1689M natural images | Strong structural collapse & object-level cues |
| **Backup / Fast SSL** | `DINOv2-Large-Reg4` | `facebook/dinov2-with-registers-large` | Pure SSL on LVD-142M natural images | Clean artifact-free patch tokens (registers eliminate high-norm noise patches!) |
| **CNN Diversity** | `ConvNeXt-Large-IN22k` | `timm`: `convnext_large.fb_in22k_ft_in1k_384` *(or HF `facebook/convnext-large-384-22k-1k`)* | Pure ImageNet-22k -> 1k supervised | Strong local rubble/char/ash texture bias |
| **Hierarchical ViT** | `Swin-Large-IN22k` | `timm`: `swin_large_patch4_window12_384.ms_in22k_ft_in1k` | Pure ImageNet-22k -> 1k supervised | Shifted-window multi-scale spatial diversity |
| **Optional Sat SSL** | `Scale-MAE` / `SatMAE` | Public HF/GitHub weights (verify pure SSL, zero text!) | Pure Masked Autoencoder on fMoW satellite imagery | Additional satellite-domain diversity |

### STRICTLY BANNED Weight Traps (NEVER LOAD!)
- **ALL** `CLIP`, `OpenCLIP`, `SigLIP`, `SigLIP2`, `RemoteCLIP`, `GeoRSCLIP`, `SkyCLIP`, `EVA-CLIP` models (FAQ #3).
- **ALL** VLMs (`Qwen-VL`, `InternVL`, `Gemma-3-Vision`, `Llama-Vision`, `Gemini`, `GPT-4o`, `Claude`) (FAQ #4).
- **CRITICAL `timm` TRAP**: Any `timm` tag containing `.clip`, `.laion`, `.openai`, `.siglip`, `.dfn`, `.metaclip`, or `.merged2b` (for example `convnext_large_mlp.clip_laion2b_soup_ft_in12k_in1k_384` and `eva02_large_patch14_448.mim_m38m_ft_in22k_in1k` if MIM distilled from CLIP!) — **VERIFY the model card before loading every single weight!**

---

## 2. Environment Reality & Split-Compute Strategy

- **Local Machine (Windows)**: No NVIDIA GPU and no system Python on `PATH`. Use locally for authoring clean scripts/notebooks, reviewing contact sheets/logs, and organizing Write-Up 1 materials.
- **Cloud GPU (Kaggle Notebooks T4x2 / P100 or Google Colab L4 / A100)**:
  - **One-time Dense Pure-Vision Embedding Extraction** (6,360 images x 4-way Dihedral TTA): ~8 to 20 min per backbone on T4/L4; save once to Kaggle Dataset / Google Drive (`cache/embeddings/`).
  - **Domain-Physics Engine + Hierarchical Over-Clustering**: < 2 min on CPU/GPU once embeddings are cached!
  - **5-Fold Event-GroupKFold Siamese Training**: ~20 to 40 min per backbone with `bf16`/`fp16` AMP and cached tensors/images.
  - **Optuna Physics+Diff GBDT + Graph Propagation + Expected Macro-F1 Opt**: < 5 min on CPU!

---

## 3. Artifact Caching & File Contracts

```text
cache/
├── manifest.parquet                      # Id, pre_path, post_path, W, H, file_sizes, integrity flags
├── embeddings/
│   ├── dinov3_sat_pre.npy                # (3180, D) float32 L2-norm, aligned to sample_submission
│   ├── dinov3_sat_post.npy               # (3180, D) float32 L2-norm
│   ├── dinov3_sat_chg_weighted.npy       # (3180, D) change-weighted dense patch diff embedding!
│   ├── dinov3_sat_post_damaged.npy       # (3180, D) change-weighted damaged-zone post embedding!
│   ├── dinov3_sat_patch_stats.parquet    # chg_mean, chg_p90, chg_max, radial_concentration_index, peak_xy
│   ├── dinov2_reg4_pre.npy / _post.npy / _chg_weighted.npy
│   ├── convnext_in22k_pre.npy / _post.npy
│   └── swin_in22k_pre.npy / _post.npy
├── features/
│   └── physics_forensics.parquet         # Unchanged-patch calibrated RGB/LAB/ExG/char/ash/water/tarp/cloud
├── clusters/
│   ├── event_clusters.parquet            # Id, leiden_coarse, leiden_fine, groupkfold_5, centroid_dist, knn
│   ├── cluster_to_class.json             # Explicit documented dict + justification per cluster (FAQ #7)
│   └── contact_sheets/                   # Centroid 3-panel (PRE|POST|DINOv3-CHANGE) mosaics per cluster
└── preds/
    ├── exp01_physics_weak/               # Automated physical rules posterior (FAQ #8/#16)
    ├── exp02_overcluster_lp/             # Fine micro-clusters + kNN graph propagation (FAQ #7)
    ├── exp03_siamese_dinov3_sat/         # 5-fold Event-GroupKFold Siamese DINOv3-SAT
    ├── exp04_siamese_convnext_in22k/     # 5-fold Event-GroupKFold Siamese ConvNeXt-IN22k
    ├── exp05_siamese_swin_or_dinov2/     # 5-fold Event-GroupKFold Siamese Swin/DINOv2
    ├── exp06_optuna_physics_gbdt/        # 5-fold Event-GroupKFold Optuna LightGBM + CatBoost
    └── exp07_final_ensemble/             # Calibrated blend + Graph LP + Expected Macro-F1 opt
```

### Alignment Invariant (Zero-Bug Rule)
Every `.npy` array of shape `(3180, ...)` MUST match `sample_submission["Id"].tolist()` exactly:
```python
assert len(ids) == 3180 and ids == sample_sub["Id"].tolist()
assert probs.shape == (3180, 6) and np.isfinite(probs).all()
assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-3)
```

---

## 4. Modular Pipeline Scripts (`src/`) & Reproducibility (FAQ #14 & #17)

1. `src/01_extract_pure_vision.py`: Audits `Fenomena/`, extracts cached global + dense patch-change embeddings & radial peakness stats from `DINOv3-SAT`, `DINOv2-Reg4`, `ConvNeXt-IN22k`, `Swin-IN22k`.
2. `src/02_physics_weak_supervision.py`: Unchanged-patch illumination calibration + automated physical change indicators + weak-supervision probability matrix (`exp01_physics_weak`).
3. `src/03_overclustering_and_sheets.py`: Builds `leiden_coarse` (for `Event-GroupKFold`) + `leiden_fine` micro-clusters (`40..120`), computes cross-backbone NMI/ARI, and exports centroid 3-panel contact sheets + per-cluster physics profiles.
4. `src/04_cluster_mapping_and_pseudolabels.py`: Applies explicit documented `CLUSTER_TO_CLASS` dict (FAQ #7), cross-checks Physics-Cluster Kappa, and constructs clean class-adaptive pseudo-labels (`UNASSIGNED` & high-cloud tiles held out cleanly).
5. `src/05_train_siamese_pure_vision.py`: 5-Fold Event-Cluster GroupKFold Siamese training (plus optional competition-only pre/post SSL adaptation) with synchronized spatial + independent photometric augmentations and 4-way Dihedral TTA.
6. `src/06_train_optuna_gbdt.py`: 5-Fold Event-Cluster GroupKFold `LightGBM` + `CatBoost` on PCA(patch-change embeddings) + Domain-Physics indicators tuned via **Optuna** (FAQ #12).
7. `src/07_ensemble_graph_macrof1.py`: Temperature calibration, log-linear multi-family blending, bimodality-safe multi-view Graph Label Propagation, regularized Expected Macro-F1 multiplier optimization -> exports final submission CSV.
8. `.agents/skills/submission-verifier/scripts/verify_submission.py`: Mandatory final gatekeeper before upload.

### Reproducibility & Write-Up 1 Logging (FAQ #2, #14, #17)
Every training/inference notebook MUST print and save to `meta.json`:
- `SEED = 42` (`random`, `numpy`, `torch`, `torch.cuda.manual_seed_all`),
- Exact versions of `python`, `torch`, `timm`, `transformers`, `lightgbm`, `catboost`, `optuna`, `igraph`/`leidenalg`,
- GPU model name & VRAM (`torch.cuda.get_device_name(0)`),
- Exact pretrained weight IDs, sources, versions, and architecture modifications.
- Keep concise summary tables ready for **Write-Up 1** (combined Task 1 + Task 2 in ONE document, max 8 pages excluding cover, appendix, bibliography).
