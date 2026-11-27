# AGENTS.md: Task-2 Datavidia 11.0 Operating Protocol (100% FAQ-Compliant)

This workspace targets **Top 10 on Kaggle Task-2 Datavidia 11.0 (World Phenomena)**, classifying **3,180 unlabeled pre/post aerial image pairs** into 6 disaster classes evaluated by **Macro F1-score**, with **1 final submission** selected.

Read [goals.md](./goals.md) and [docs/COMPETITION_SPEC.md](./docs/COMPETITION_SPEC.md) before starting any major task.

---

## 1. Non-Negotiable Competition Compliance Firewall (FAQ #1 to #17)

Violating ANY rule below risks disqualification. Every agent MUST enforce these hard gates:

1. **PURE-VISION MODELS ONLY (FAQ #2, #3, #4, #15)**:
   - **ALLOWED**: Public pure-vision models trained without text/prompts: **`DINOv3-SAT`**, **`DINOv3`**, **`DINOv2`**, **`MAE`/`SatMAE`/`Scale-MAE`**, and pure-vision ImageNet-supervised **`ConvNeXt`**, **`Swin`**, **`ResNet`**, **`ViT`**.
   - **STRICTLY FORBIDDEN**:
     - ANY VLM (`Qwen-VL`, `InternVL`, `Gemini Vision`, `GPT-4o`, `Claude`, `LLaVA`, etc.) at ANY stage (including feature extraction, pseudo-labeling, or cluster naming).
     - ANY image-text contrastive model (`CLIP`, `SigLIP`, `RemoteCLIP`, `GeoRSCLIP`, `EVA-CLIP`, `OpenCLIP`), NOT EVEN their image encoder, embeddings, or hidden layers!
     - **CRITICAL `timm` TRAP**: NEVER load `timm` backbones with `.clip_laion2b`, `.laion`, `.openai`, `.siglip`, or `.dfn` tags (e.g., `convnext_large_mlp.clip_laion2b...` is FORBIDDEN!). Use ONLY pure-vision ImageNet or pure-vision SSL tags (e.g., `.fb_in22k_ft_in1k_384`, `.ms_in22k_ft_in1k`, `facebook/dinov3-vitl16-pretrain-sat493m`, `facebook/dinov2-large`).
2. **NO EXTERNAL OR SYNTHETIC DATA (FAQ #5, #10, #11)**:
   - **FORBIDDEN**: `xBD`, `BRIGHT`, `Maxar`, or ANY external labeled dataset (not even for validation, hyperparameter tuning, or image matching), and ANY procedural synthetic labeled dataset.
   - **ALLOWED**: Clustering, self-supervised learning on the 3,180 competition pairs, transductive pseudo-labeling from competition data, and standard image augmentations on competition data (FAQ #5, #13).
3. **ZERO MANUAL PER-SAMPLE LABELING (FAQ #6, #7, #8, #9, #16)**:
   - **FORBIDDEN**: Manually labeling ANY individual sample (even 1 sample!) for training, validation, or pseudo-labeling, OR correcting individual sample predictions, OR hardcoding `Id` strings in rules.
   - **ALLOWED**:
     - Visual EDA & checking clustering reasonableness without recording per-sample labels (FAQ #9).
     - **Per-cluster class naming** (`CLUSTER_TO_CLASS` dict written explicitly in notebook + explained in write-up) on model-generated clusters (no limit on cluster count or minimum size; zero per-sample overrides; zero LB trial-and-error) (FAQ #7).
     - **Automated Domain-Physics Weak Supervision rules** applied uniformly across all 3,180 samples (and optionally used to train downstream classifiers), documented in notebook & write-up (FAQ #8, #16).
4. **NO FULL AUTOML (FAQ #12)**:
   - **FORBIDDEN**: `AutoGluon`, `H2O AutoML`, `auto-sklearn`.
   - **ALLOWED**: `Optuna` and similar hyperparameter search tools.
5. **SINGLE FINAL SUBMISSION & REPRODUCIBILITY (FAQ #1, #14, #17)**:
   - Only **1 (ONE)** final submission can be selected on Kaggle.
   - Pin random seeds, record exact model sources/versions/modifications, library versions, and GPU hardware in [docs/EXPERIMENT_LOG.md](./docs/EXPERIMENT_LOG.md) so the notebook reproduces results and feeds **Write-Up 1** (combined Task 1 + Task 2, max 8 pages).

---

## 2. Engineering Invariants & Schema Contract

1. **Exact Label & Format Integrity**:
   - Canonical alphabetical class order across ALL `(3180, 6)` `float32` probability matrices (`probs.npy`):
     ```python
     CLASSES = [
         "Earthquake",  # 0
         "Explosion",   # 1
         "Fire",        # 2
         "Hurricane",   # 3
         "Tsunami",     # 4
         "Volcano",     # 5
     ]
     ```
   - Every submission CSV MUST have exact 3,180 rows matching `sample_submission.csv` IDs with zero duplicates/missing values and MUST pass `.agents/skills/submission-verifier/scripts/verify_submission.py`.
2. **Probability-First & Leakage-Free Validation**:
   - Export `(3180, 6)` `float32` `probs.npy` + `meta.json` (model provenance, versions, seed, Leave-Cluster-Out Macro F1, timestamp) under `cache/preds/<exp_id>/`.
   - All supervised/transductive models MUST train and evaluate using **Event-Cluster GroupKFold** (grouped by coarse geographic `leiden_coarse` cluster).
3. **Hardware Awareness**:
   - Local Windows host has **no NVIDIA GPU** and no system Python on `PATH`. Author clean modular Python scripts/notebooks here; run GPU extraction/training on Kaggle GPU (T4x2/P100) or Colab (L4/A100), caching `.npy`/`.parquet` outputs cleanly.

---

## 3. Workspace Skills Routing

Activate the matching workspace skill in `.agents/skills/` before running work in its domain:

| Task Domain | Workspace Skill |
| :--- | :--- |
| Sprint planning, subagent coordination, compliance & write-up governance | `.agents/skills/competition-orchestrator/SKILL.md` |
| Image audit, pure-vision `DINOv3-SAT`/`DINOv2`/`ConvNeXt-IN22k` dense extraction, over-clustering | `.agents/skills/disaster-eda-clustering/SKILL.md` |
| Domain-physics weak supervision rules, cluster centroid contact sheets, `CLUSTER_TO_CLASS` protocol | `.agents/skills/cluster-physics-weak-supervision/SKILL.md` |
| Pure-vision Siamese dual-encoder training, pre/post SSL, Event-GroupKFold self-training | `.agents/skills/siamese-disaster-trainer/SKILL.md` |
| Probability calibration, graph propagation, blending, Expected Macro-F1 optimization | `.agents/skills/macro-f1-ensembler/SKILL.md` |
| Strict pre-upload submission verification, prior sanity, FAQ compliance audit | `.agents/skills/submission-verifier/SKILL.md` |

---

## 4. Specialist Agent Roster (Subagent / Swarm Setup)

Load prompt blueprints from `.agents/agents/` when delegating via `define_subagent` + `invoke_subagent` (or `/teamwork`):

1. **`eda-clustering-specialist`** (`.agents/agents/eda-clustering-agent.md`): Dataset audit, dense pure-vision `DINOv3-SAT`/`DINOv2`/`ConvNeXt-IN22k` embedding & patch-change extraction, hierarchical geographic + fine-grained over-clustering.
2. **`physics-weak-supervision-specialist`** (`.agents/agents/physics-weak-supervision-agent.md`): Illumination-normalized physical change indicators (char, ash, coastal water, vegetation/blue-tarp, radial blast peakness, urban rubble), automated weak-supervision scoring, and centroid contact-sheet reporting for FAQ #7/#8/#16.
3. **`siamese-vision-specialist`** (`.agents/agents/siamese-vision-agent.md`): Pure-vision Siamese dual-encoder architectures (`DINOv3-SAT`, `ConvNeXt-IN22k`, `Swin-IN22k`, `DINOv2`), competition-only pre/post SSL, Event-GroupKFold transductive self-training, Optuna-tuned Physics-GBDT.
4. **`ensemble-macrof1-specialist`** (`.agents/agents/ensemble-macrof1-agent.md`): Temperature calibration, bimodality-safe multi-view kNN graph propagation, orthogonal pure-vision blending, and regularized Expected Macro-F1 multiplier optimization for the single final submission.
5. **`qa-submission-auditor`** (`.agents/agents/qa-submission-auditor.md`): Independent red-team auditor enforcing FAQ #1 to #17 compliance (zero CLIP/VLM/external data/manual sample labels/Id hardcoding), leakage checks, and `verify_submission.py` gatekeeping.
