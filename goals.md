# GOALS.md: Task-2 Datavidia 11.0 (Arkavidia 11.0) - World Phenomena

## 1. Mission Objective

- **Competition**: Task-2 Datavidia 11.0: World Phenomena (`kaggle.com/competitions/task-2-datavidia-11-0`)
- **Primary Goal**: Break into and securely hold **Top 10 on the Final Private Leaderboard** with a **100% FAQ-compliant, reproducible Pure-Vision pipeline**.
- **Final Selection Limit (FAQ #1)**: **ONLY 1 (SATU)** final submission may be selected on Kaggle. Every modeling and post-processing decision must maximize Private LB robustness, not lucky Public LB variance.
- **Current Benchmark**: Top 10 Public LB is around **0.86 Macro F1** and actively climbing.
- **Target Score**:
  - **Milestone 1 (Baseline Anchor)**: `>= 0.78 Macro F1` (`DINOv3-SAT` + `DINOv2` Event Clustering + Domain-Physics Weak Supervision)
  - **Milestone 2 (Competitive Contender)**: `>= 0.86 Macro F1` (Fine-grained Over-Clustering + Centroid Mapping + Multi-Backbone Pure-Vision Feature Ensemble)
  - **Milestone 3 (Top 10 Safe Zone)**: `>= 0.90 Macro F1` (5-Fold Event-GroupKFold Pure-Vision Siamese Self-Training + Transductive Graph Propagation + Expected Macro-F1 Optimization)
  - **Stretch / Podium Target**: `>= 0.93+ Macro F1` (Multi-family Pure-Vision Ensemble: `DINOv3-SAT` + `DINOv2-Reg4` + `ConvNeXt-IN22k` + `Swin-IN22k` + Physics-GBDT + Self-Supervised Pre/Post Adaptation)

---

## 2. Hard Rules & Compliance Reality (FAQ #1 to #17)

Every decision in this repository MUST obey the official FAQ without exception:

- **STRICTLY ALLOWED**:
  - **Pure-vision pretrained models** with public weights and zero text/prompt pretraining (FAQ #2): e.g., **`DINOv3-SAT`** (satellite SSL!), **`DINOv3`**, **`DINOv2`**, **`MAE`/`SatMAE`**, and ImageNet-supervised **`ConvNeXt`**, **`Swin`**, **`ResNet`**, **`ViT`**.
  - **Clustering, self-supervised learning on competition pairs** (e.g., pre/post contrastive learning), and **transductive pseudo-labeling** generated purely from competition data (FAQ #5).
  - **Per-cluster manual class naming** based on observing cluster samples/centroids, with NO limit on cluster count or minimum cluster size, written explicitly as a `dict` in the notebook and justified in the write-up, with ZERO per-sample overrides and ZERO LB trial-and-error (FAQ #7).
  - **Code-based Domain-Physics Weak Supervision** rules (vegetation loss, brightness/char shift, water/shoreline emergence, radial concentration) executed automatically across all samples with zero `Id` hardcoding, including using their outputs to train classifiers (FAQ #8, #16).
  - **Visual EDA & cluster reasonableness checks** without recording or changing per-sample labels (FAQ #9).
  - **Data augmentations** on competition images (FAQ #13) and **Optuna** hyperparameter search (FAQ #12).
- **STRICTLY BANNED (INSTANT DISQUALIFICATION RISK)**:
  - **ZERO VLMs** anywhere in the pipeline (not even intermediate features, pseudo-labels, or cluster naming) (FAQ #4).
  - **ZERO vision-language encoders** (`CLIP`, `SigLIP`, `RemoteCLIP`, `GeoRSCLIP`, `EVA-CLIP`, or `timm` weights pretrained with CLIP/LAION text like `.clip_laion2b`), NOT EVEN their image encoder/embeddings (FAQ #3, #15).
  - **ZERO external labeled datasets** (`xBD`, `BRIGHT`, `Maxar` labeled data), not even for validation, hyperparameter tuning, or image matching (FAQ #11).
  - **ZERO synthetic procedural labeled data** (FAQ #10).
  - **ZERO manual per-sample labeling** of ANY count for ANY purpose, including validation sets (FAQ #6).
  - **ZERO full AutoML frameworks** (`AutoGluon`, `H2O AutoML`, `auto-sklearn`) (FAQ #12).
  - **ZERO `Id` hardcoding** or LB-guided cluster-mapping trial-and-error (FAQ #7, #8, #16).

---

## 3. Problem Mathematics & Competitive Edge

1. **Zero Labeled Training Data**: All **3,180 pre/post pairs** are unlabeled test samples.
2. **Equal-Weight 6-Class Macro F1**: `Earthquake`, `Explosion`, `Fire`, `Hurricane`, `Tsunami`, `Volcano` each carry **16.67% (1/6)** weight. Protecting rare classes (`Explosion`, `Volcano`, `Tsunami`) is the highest-leverage driver of Macro F1.
3. **Official `Earthquake` Prior Anchor (~22%)**: All-`Earthquake` baseline scores **~0.06 Macro F1** -> $F1_{\text{EQ}} \approx 0.36 \implies p_{\text{EQ}} \approx 22\%$ (~635 to 765 samples). Use this strictly as a sanity anchor against class collapse or severe prior drift.
4. **Why Pure-Vision Over-Clustering + Dense Patch Change Wins**:
   - The 3,180 pairs come from a finite set of real-world disaster regions (*"beberapa wilayah yang berbeda-beda"*).
   - **`DINOv3-SAT`** (trained self-supervised on 493M satellite images, explicitly cited in FAQ #2!) + **`DINOv2-Large`** produce razor-sharp spatial patch tokens $P_{\text{pre}}(h,w)$ and $P_{\text{post}}(h,w)$.
   - Computing the **dense patch-level cosine-change map** $D(h,w) = 1 - \cos(P_{\text{pre}}(h,w), P_{\text{post}}(h,w))$ isolates true disaster change from unchanged background, seasonal lighting, and clouds, while directly quantifying **radial blast concentration** (`Explosion` vs `Earthquake`)!
   - Combining fine-grained algorithmic over-clustering (FAQ #7: no cluster count or min-size limit!) with automated physical indicators (FAQ #8/#16) isolates even tiny rare-class events (`Explosion`, `Volcano`, `Tsunami`) cleanly, then feeds multi-family pure-vision Siamese self-training (FAQ #5) to resolve every cloudy, subtle, or boundary tile!

---

## 4. Phased 24-Hour Execution Roadmap

### Phase 0: Environment & Compliance Lock (Hours 0 to 1.5)
- [ ] Download `Fenomena/` (3,180 folders) and `sample_submission.csv` to Cloud GPU workspace (Kaggle T4x2/P100 or Colab L4/A100).
- [ ] Pin exact Pure-Vision Model Registry (verify ZERO CLIP/VLM/text pretraining in every single model card & weight tag!).
- [ ] Run dataset audit & illumination-normalized Domain-Physics feature extraction (`src/01_audit_and_physics.py`).

### Phase 1: Pure-Vision Multi-Backbone Dense Embedding Extraction (Hours 1.5 to 4.5)
- [ ] Extract and cache `pre.jpg` + `post.jpg` global AND **change-weighted dense patch embeddings** + 4-way Dihedral TTA from pure-vision encoders:
  1. **`DINOv3-SAT`** (satellite SSL, primary representation)
  2. **`DINOv3-LVD` / `DINOv2-Large-Reg4`** (natural SSL)
  3. **`ConvNeXt-Large (ImageNet-22k pure vision)`** (CNN texture diversity)
  4. *(Optional 4th)* **`SatMAE` / `Scale-MAE`** or **`Swin-Large (ImageNet-22k pure vision)`**
- [ ] Save all L2-normalized embeddings & dense change-map spatial stats to `cache/embeddings/`.

### Phase 2: Dual-Space Over-Clustering & Physics Weak Supervision (Hours 4.5 to 9)
- [ ] Run **Domain-Physics Weak Supervision Engine** (`src/03_physics_weak_supervision.py`, FAQ #8/#16): automated, interpretable physical scoring for all 6 classes (charred burn scar, matte grey ash coating, coastal scouring/water emergence, vegetation defoliation + blue tarp hue, radial change peakness, broad urban structural edge change).
- [ ] Run **Two-Stage Hierarchical / Fine-Grained Over-Clustering** (`src/04_event_overclustering.py`, FAQ #7):
  - Coarse geographic regions (`f_pre`) for leakage-free `Event-GroupKFold` splits.
  - Fine-grained disaster micro-clusters (`f_pre` + `change_weighted_diff` + `physics_features`, e.g., 40 to 120 pure micro-clusters) so compound disasters (`Earthquake + Tsunami`) split cleanly and rare classes (`Explosion`, `Volcano`) stay isolated.
- [ ] Generate **Centroid Contact Sheets** (top-12 centroid-nearest `PRE | POST | DINOv3-CHANGE-MAP` panels + cluster physics summary) per micro-cluster.
- [ ] Build explicit, documented `CLUSTER_TO_CLASS` mapping dict (FAQ #7) for clearly pure clusters; leave noisy/ambiguous micro-clusters as `UNASSIGNED` for downstream transductive classifiers!
- [ ] Ship **Submission #1** (Over-Clustering + Physics Weak Supervision + Graph Propagation baseline) -> Target: **>= 0.82 to 0.86 Macro F1**.

### Phase 3: Pure-Vision SSL & Multi-Family Transductive Self-Training (Hours 9 to 18)
- [ ] *(Optional High-Gain Step, FAQ #5)*: Run lightweight self-supervised pre/post contrastive adaptation on the 3,180 competition pairs.
- [ ] Generate **High-Purity Consensus Pseudo-Labels** (agreement between pure cluster mapping + Domain-Physics Weak Supervision, using class-adaptive confidence thresholds so rare classes stay balanced; ZERO manual per-sample labels!).
- [ ] Train 5-Fold **Event-Cluster GroupKFold** orthogonal model families:
  1. **Siamese `DINOv3-SAT` / `DINOv2-Large`** (ViT global & patch-change fusion)
  2. **Siamese `ConvNeXt-Large (ImageNet-22k)`** (CNN local rubble/char/texture fusion)
  3. **Siamese `Swin-Large (ImageNet-22k)`** (Hierarchical shifted-window fusion)
  4. **Physics + Embedding-Diff GBDT (`LightGBM` + `CatBoost`)** tuned with **Optuna** (FAQ #12)
- [ ] Run Round-2 transductive pseudo-label refinement using calibrated Round-1 OOF ensemble probabilities.
- [ ] Ship **Submission #2** (Multi-Family Pure-Vision Siamese + Physics-GBDT Ensemble) -> Target: **>= 0.88 Macro F1**.

### Phase 4: Graph Label Propagation, Expected Macro-F1 Opt & Write-Up Packaging (Hours 18 to 23)
- [ ] Temperature-calibrate every pure-vision model family using Leave-Cluster-Out OOF log-loss.
- [ ] Blend orthogonal families (geometric/log-linear blend) + apply **Bimodality-Safe Multi-View Graph Label Propagation** (Personalized PageRank over `DINOv3-SAT` + `DINOv2` + `Physics` kNN graph).
- [ ] Optimize regularized **Expected Macro-F1 Class Multipliers** (`w_0..w_5` bounded near `1.0`) cross-checked on Leave-Cluster-Out Pseudo-CV and `Earthquake ~22%` prior sanity.
- [ ] Ship **Submission #3 / #4** (Final Calibrated Pure-Vision Ensemble) -> Target: **>= 0.90 to 0.93+ Macro F1**.

### Phase 5: Single Final Submission Lock & Reproducibility Audit (Hour 23 to 24)
- [ ] Run `qa-submission-auditor` full **FAQ Compliance Audit** (verify zero banned models/data/hardcoding) + `verify_submission.py`.
- [ ] Select the **SINGLE (1) highest-confidence, most robust final submission** on Kaggle (FAQ #1).
- [ ] Export exact model provenance table (sources, versions, modifications), explicit `CLUSTER_TO_CLASS` dict + justifications, physics rule formulas, library versions, GPU hardware, and seeds for **Write-Up 1** (combined Task 1 + Task 2, max 8 pages, FAQ #17).

---

## 5. Non-Negotiable Kill Criteria & Guardrails

1. **Compliance Beats Score**: Any model, weight, or shortcut that violates FAQ #1 to #16 is **immediately rejected**, regardless of LB gain.
2. **Never Over-Trust Coarse Clusters**: Check intra-cluster change-feature bimodality before propagating labels; compound disasters must be separated via fine micro-clustering + dense patch-change embeddings.
3. **Never Starve Rare Classes**: Monitor all 6 per-class Leave-Cluster-Out F1 scores and predicted counts after every stage. If any class drops below 1% predicted count without strong visual cluster evidence, diagnose calibration immediately.
4. **No LB Mapping Overfitting**: NEVER tweak `CLUSTER_TO_CLASS` based on Public LB score fluctuations (explicitly banned by FAQ #7 and #16!).
5. **Reproducibility First (FAQ #14)**: Pin seeds, log PyTorch/timm/transformers/GPU versions, and verify notebook end-to-end executability for the single chosen submission.

---

## 6. Key Files & Navigation

- Operating rules & compliance firewall: [AGENTS.md](./AGENTS.md)
- Task specification & complete FAQ rules matrix: [docs/COMPETITION_SPEC.md](./docs/COMPETITION_SPEC.md)
- Pure-Vision 5-Pillar technical playbook: [docs/STRATEGY_PLAYBOOK.md](./docs/STRATEGY_PLAYBOOK.md)
- Label-free & Leave-Cluster-Out validation protocol: [docs/VALIDATION_AND_ERROR_ANALYSIS.md](./docs/VALIDATION_AND_ERROR_ANALYSIS.md)
- Compute, compliant model registry & pipeline architecture: [docs/COMPUTE_AND_PIPELINE.md](./docs/COMPUTE_AND_PIPELINE.md)
- Experiment ledger & provenance log: [docs/EXPERIMENT_LOG.md](./docs/EXPERIMENT_LOG.md)
- Specialist agent blueprints: [.agents/agents/](./.agents/agents/)
- Workspace skills: [.agents/skills/](./.agents/skills/)
