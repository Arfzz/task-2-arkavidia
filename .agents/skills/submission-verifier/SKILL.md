---
name: submission-verifier
description: >-
  Validates any candidate Kaggle submission CSV for Task-2 Datavidia 11.0 and
  audits codebase/notebooks for FAQ #1 to #17 compliance: exact 3,180 rows, ID
  parity, exact-case 6 labels, Earthquake ~22% prior sanity, diff vs previous
  submission, cluster purity, and zero banned CLIP/VLM/external-data/hardcoding
  checks. Mandatory before upload.
---

# Submission Verifier & FAQ Compliance Gatekeeper

**MANDATORY**: Run BOTH the CSV integrity script AND the FAQ #1 to #17 compliance scan before uploading ANY submission to Kaggle (remember FAQ #1: only **1 final submission** can be selected!).

## 1. Run Submission CSV Gatekeeper

```powershell
python .agents/skills/submission-verifier/scripts/verify_submission.py `
  --sub submissions/sub_exp07_final.csv `
  --sample data/sample_submission.csv `
  --prev submissions/sub_prev_best.csv `
  --clusters cache/clusters/event_clusters.parquet
```

### Hard-Fail Checks (Exit Code != 0 -> BLOCK UPLOAD)
1. Exact header `Id,Phenomenon`, exact **3,180** rows, zero empty/NaN values, zero duplicate IDs.
2. Every `Phenomenon` strictly in `{"Earthquake", "Explosion", "Fire", "Hurricane", "Tsunami", "Volcano"}` (exact case).
3. Exact ID parity with `sample_submission.csv` when `--sample` is supplied.

### Soft-Warning Checks (Must Resolve or Document Before Upload)
1. **Rare-Class Collapse**: Any class has `0` predictions (`-0.1667` Macro F1 penalty!) or `< 15` predictions (`< 0.5%`).
2. **Earthquake Anchor Drift**: Official `0.06` all-`Earthquake` baseline implies ~22% prior; warns if outside `[14%, 32%]`.
3. **Diff Volatility** (`--prev`): Inspect top class-to-class flip transitions.
4. **Cluster Coherence** (`--clusters`): Inspect lowest-purity micro-clusters for systematic feature or clustering bugs (never fix per sample — fix systemically!).

## 2. Mandatory FAQ #1 to #17 Codebase Compliance Scan

Before final upload, audit `src/` and `notebooks/` to confirm **ZERO** matches for banned patterns:

```powershell
Select-String -Path "src\*.py","notebooks\*.ipynb" -Pattern "clip_laion|open_clip|siglip|RemoteCLIP|GeoRSCLIP|Qwen.*VL|InternVL|llava|gemini|openai|anthropic|autogluon|autosklearn|h2o|xBD|xview2|BRIGHT|gold_val" -CaseSensitive:$false
```

Also verify manually:
- [ ] **FAQ #2**: Every pretrained backbone is pure-vision public weights, with source, version, and modifications explicitly documented in notebook & `docs/EXPERIMENT_LOG.md`.
- [ ] **FAQ #6/#7/#8/#16**: Zero manual per-sample labels, zero per-sample corrections, zero hardcoded 12-char `Id` strings in code; `CLUSTER_TO_CLASS` dict and automated physical rules are explicitly written in notebook & explained for Write-Up 1.
- [ ] **FAQ #14**: Random seeds, library versions, and GPU hardware are logged and notebook runs end-to-end reproducibly.
- [ ] **FAQ #1**: Confirm the single (1) strongest verified submission is selected on Kaggle.
