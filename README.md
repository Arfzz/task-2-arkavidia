# Task-2 Datavidia 11.0 (Arkavidia 11.0): World Phenomena

100% FAQ-compliant **Pure-Vision** pipeline targeting **Top 10 (>= 0.90+ Macro F1)** on Kaggle Task-2 Datavidia 11.0: classifying **3,180 unlabeled pre/post aerial image pairs** into 6 disaster classes (`Earthquake`, `Explosion`, `Fire`, `Hurricane`, `Tsunami`, `Volcano`).

## Compliance Summary (Official FAQ #1 to #17)
- **Pure-Vision Pretrained Models Only (FAQ #2, #3, #4, #15)**: `DINOv3-SAT`, `DINOv2-Reg4`, pure ImageNet `ConvNeXt-Large`, pure ImageNet `Swin-Large`. Zero VLMs, zero CLIP/SigLIP/RemoteCLIP, zero `.clip_laion2b` weights.
- **Competition Data Only (FAQ #5, #10, #11)**: Zero external labeled datasets (`xBD`/`BRIGHT`), zero synthetic labeled datasets.
- **Zero Manual Per-Sample Labels (FAQ #6, #7, #8, #9, #16)**: Zero per-sample labeling (not even for validation). Uses transparent per-cluster naming (`CLUSTER_TO_CLASS` dict), automated Domain-Physics Weak Supervision, and Leave-Cluster-Out Event-GroupKFold Pseudo-CV.
- **Reproducible Single Final Submission (FAQ #1, #12, #14)**: Optuna hyperparameter tuning (no full AutoML), pinned seeds, full model/hardware provenance logging, verified by `verify_submission.py`.

## Quick Start (Kaggle GPU / Colab GPU)

```bash
git clone https://github.com/Arfzz/task-2-arkavidia.git
cd task-2-arkavidia
pip install -r requirements.txt
```

Or open [notebooks/01_eda_and_pipeline_runner.ipynb](./notebooks/01_eda_and_pipeline_runner.ipynb) directly on Kaggle/Colab.

### Pipeline Execution Order

```bash
# Phase 0: Dataset integrity audit + visual EDA grids + summary report
python src/00_eda_audit.py --data-dir /kaggle/input/task-2-datavidia-11-0

# Phase 1: Pure-vision dense patch-change & global embedding extraction (GPU)
python src/01_extract_pure_vision.py --data-dir /kaggle/input/task-2-datavidia-11-0 --models dinov2_reg4 convnext_in22k swin_in22k
# (Add dinov3_sat when HF_TOKEN is configured for facebook/dinov3-vitl16-pretrain-sat493m)

# Phase 2A: Unchanged-patch illumination calibration + Domain-Physics Weak Supervision (FAQ #8/#16)
python src/02_physics_weak_supervision.py --data-dir /kaggle/input/task-2-datavidia-11-0

# Phase 2B: Two-stage geographic + fine disaster over-clustering + 3-panel centroid contact sheets (FAQ #7)
python src/03_overclustering_and_sheets.py --data-dir /kaggle/input/task-2-datavidia-11-0 --fine-res 1.8

# Phase 2C: Apply explicit CLUSTER_TO_CLASS dict (or auto physics-cluster baseline) + clean pseudo-labels
python src/04_cluster_mapping_and_pseudolabels.py

# Phase 3A: 5-Fold Event-GroupKFold Pure-Vision Siamese training (GPU)
python src/05_train_siamese_pure_vision.py --data-dir /kaggle/input/task-2-datavidia-11-0 --backbone dinov2_reg4 --exp-id exp03_siamese_dinov2_reg4
python src/05_train_siamese_pure_vision.py --data-dir /kaggle/input/task-2-datavidia-11-0 --backbone convnext_in22k --exp-id exp04_siamese_convnext_in22k

# Phase 3B: 5-Fold Event-GroupKFold Optuna Physics + Diff GBDT (FAQ #12)
python src/06_train_optuna_gbdt.py --n-trials 30

# Phase 4-5: Calibration + Log-Linear Blend + Bimodality-Safe Graph LP + Expected Macro-F1 Opt
python src/07_ensemble_graph_macrof1.py --data-dir /kaggle/input/task-2-datavidia-11-0

# Mandatory Pre-Upload Gatekeeper
python .agents/skills/submission-verifier/scripts/verify_submission.py \
  --sub submissions/sub_exp07_final.csv \
  --sample /kaggle/input/task-2-datavidia-11-0/sample_submission.csv \
  --clusters cache/clusters/event_clusters.parquet
```

## Key Documentation
- Mission & 24h roadmap: [goals.md](./goals.md)
- Operating protocol & compliance firewall: [AGENTS.md](./AGENTS.md)
- Competition spec & FAQ matrix: [docs/COMPETITION_SPEC.md](./docs/COMPETITION_SPEC.md)
- Pure-Vision 5-pillar strategy: [docs/STRATEGY_PLAYBOOK.md](./docs/STRATEGY_PLAYBOOK.md)
- Label-free validation protocol: [docs/VALIDATION_AND_ERROR_ANALYSIS.md](./docs/VALIDATION_AND_ERROR_ANALYSIS.md)
- Model registry & pipeline schema: [docs/COMPUTE_AND_PIPELINE.md](./docs/COMPUTE_AND_PIPELINE.md)
- Experiment ledger: [docs/EXPERIMENT_LOG.md](./docs/EXPERIMENT_LOG.md)
