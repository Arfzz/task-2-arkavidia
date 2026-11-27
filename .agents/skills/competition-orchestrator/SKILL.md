---
name: competition-orchestrator
description: >-
  Orchestrates the 24-hour Top-10 pure-vision sprint for Kaggle Task-2
  Datavidia 11.0 (World Phenomena) under FAQ #1 to #17 compliance. Use when
  planning milestones, spawning specialist subagents, reviewing experiment
  progress, preparing Write-Up 1 materials, or enforcing final submission gates.
---

# Competition Orchestrator: Task-2 Datavidia 11.0 (FAQ-Compliant)

Use this runbook to coordinate the multi-agent pure-vision workflow while guaranteeing zero FAQ violations and maximum Macro F1 for the **single (1)** final submission.

## 1. Session Startup Checklist

1. Read [goals.md](../../../goals.md), [docs/COMPETITION_SPEC.md](../../../docs/COMPETITION_SPEC.md), and [docs/EXPERIMENT_LOG.md](../../../docs/EXPERIMENT_LOG.md).
2. Verify active phase and cached artifacts under `cache/` (`embeddings/`, `features/`, `clusters/`, `preds/`).
3. Enforce the **FAQ Compliance Firewall** on every single task:
   - Pure-vision public models ONLY (`DINOv3-SAT`, `DINOv3`, `DINOv2`, `MAE`/`SatMAE`, ImageNet `ConvNeXt`/`Swin`).
   - ZERO VLM / CLIP / SigLIP / RemoteCLIP / `.clip_laion2b` weights.
   - ZERO external labeled datasets (`xBD`, `BRIGHT`), ZERO synthetic data, ZERO manual per-sample labels, ZERO `Id` hardcoding, ZERO full AutoML (`AutoGluon`/`H2O`/`auto-sklearn`).

## 2. Spawning Specialist Subagents

Load exact prompts from `.agents/agents/` and activate only the specialists needed for the active phase:

| Phase | Specialist Blueprints | Parallelizable? |
| :--- | :--- | :--- |
| Phase 0 to 1 | `eda-clustering-agent.md` | Single focus (GPU dense extraction) |
| Phase 2 | `physics-weak-supervision-agent.md` + `eda-clustering-agent.md` (over-clustering) | Yes (parallel) |
| Phase 3 | `siamese-vision-agent.md` (ViT + CNN + Optuna GBDT branches) | Yes (parallel by model family) |
| Phase 4 to 5 | `ensemble-macrof1-agent.md` + `qa-submission-auditor.md` | Sequential with mandatory FAQ + QA audit |

Always pass exact file contracts (`cache/preds/<exp_id>/probs.npy`, canonical alphabetical class order `["Earthquake", "Explosion", "Fire", "Hurricane", "Tsunami", "Volcano"]`, and provenance logging fields).

## 3. Milestone Go / No-Go Gate

Before uploading ANY submission CSV to Kaggle:
1. Run `qa-submission-auditor` FAQ compliance scan across `src/` and `notebooks/`.
2. Run `.agents/skills/submission-verifier/scripts/verify_submission.py`.
3. Confirm Leave-Cluster-Out Macro F1 improved over the current best, Physics-Cluster Kappa is healthy, and all 6 per-class counts pass sanity (including `Earthquake ~22%` anchor and rare-class recall).
4. Record verified metrics, model provenance, library versions, GPU hardware, and seeds in [docs/EXPERIMENT_LOG.md](../../../docs/EXPERIMENT_LOG.md) (FAQ #2, #14).

## 4. Final Hour Protocol (Single Final Submission + Write-Up 1)

1. Select the **SINGLE (1)** highest-confidence, best-generalizing pure-vision ensemble submission on Kaggle (FAQ #1).
2. Verify end-to-end reproducibility of the final notebook (FAQ #14).
3. Export a concise **Task-2 Write-Up Pack** (model provenance table, automated physics rules summary, explicit `CLUSTER_TO_CLASS` dict + rationales, Leave-Cluster-Out ablation table) ready to merge into **Write-Up 1** (combined Task 1 + Task 2, max 8 pages excluding cover, appendix, and references, FAQ #17).
