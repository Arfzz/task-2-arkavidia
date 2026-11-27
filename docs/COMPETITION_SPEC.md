# Competition Specification & Official FAQ Rules: Task-2 Datavidia 11.0

Sources: `TaskGuidelines/` competition screenshots (`kaggle.com/competitions/task-2-datavidia-11-0`) + Official Competition FAQ (Day 1 & Day 2, items #1 to #17).

---

## 1. Overview & Dataset Structure

- **Host**: Datavidia (Arkavidia 11.0, IF ITB)
- **Task**: Multi-class classification of **3,180 unlabeled paired pre/post aerial/satellite images** into 6 disaster phenomenon classes.
- **Zero Training Labels**: Every sample in `Fenomena/` is an unlabeled test sample (`Seluruh sampel berstatus uji`).
- **Real-World Imaging Challenges**: Varying altitude/viewing angle, cloud/haze cover, lighting/seasonal shift between `pre.jpg` and `post.jpg`, and overlapping visual damage signatures between **Earthquake**, **Explosion**, and **Hurricane**.
- **Regional Grouping Signal**: *"Citra dihimpun dari beberapa wilayah yang berbeda-beda."* Folder `Id` (12 random chars) carries zero metadata; all spatial/event grouping comes purely from image pixels.
- **Files**: 6,361 files (~1.6 GB): `Fenomena/<Id>/{pre.jpg, post.jpg}` (3,180 folders) + `sample_submission.csv`.

---

## 2. Target Classes & Pure-Vision Physical Rubrics

| Class ID (Canonical) | Exact Label String | Official Description | Physical & Patch-Change Signatures (`pre` -> `post`) | Main Confusers & Physical Discriminators |
| :---: | :--- | :--- | :--- | :--- |
| 0 | `Earthquake` | Guncangan akibat pelepasan energi di kerak bumi; sering meninggalkan pola kerusakan yang membentang luas | Broad urban structural collapse/rubble across multiple blocks; high structural edge/texture delta on built-up patches; dry debris; trees mostly upright/green. | **`Explosion`** (broad spatial change spread vs tight single-point radial blast peak), **`Hurricane`** (intact vegetation canopy vs widespread canopy loss & blue tarps). |
| 1 | `Explosion` | Ledakan besar yang merusak area di sekitar titik kejadian secara radiatif | Localized single-point blast crater/epicenter (port, industrial, warehouse, dense block) with radial decay of patch-change intensity from peak center `(cx, cy)` outward; intact perimeter. | **`Earthquake`** (high radial concentration / kurtosis of `DINOv3-SAT` change map vs uniform multi-block change), **`Fire`** (structural shattering vs organic vegetation burn boundary). |
| 2 | `Fire` | Kebakaran pada vegetasi, lahan, atau bangunan; meninggalkan area terbakar yang gelap dan gersang | Strong reflectance darkening (`delta_L << 0`), charred dark brown/black burn scars with sharp irregular fire-front perimeter, severe vegetation greenness drop (`delta_ExG << 0`), white ash footprints of burned homes. | **`Volcano`** (dark charred organic fire boundary vs uniform matte mid-grey/taupe tephra coating across roofs/roads/vegetation). |
| 3 | `Hurricane` | Badai tropis berputar dengan angin kencang; merontokkan vegetasi dan merusak struktur secara tersebar | Widespread vegetation thinning/downed trees (`delta_ExG < 0` across green canopy), scattered roof damage, **blue repair tarps** (distinct HSV blue hue spike in `post`), inland/coastal standing flood pockets. | **`Earthquake`** (vegetation loss + tarps + scattered roofs vs pancaked buildings with green trees), **`Tsunami`** (inland scattered damage vs swept-bare coastal strip bordering ocean). |
| 4 | `Tsunami` | Gelombang laut besar yang menggenangi daratan; mengubah garis pantai dan menyeret material | Ocean/coastline/bay present in `pre` (or shared geographic event cluster); altered/retreated shoreline; coastal band completely scoured bare of structures; muddy sediment/debris line pushed inland from water. | **`Hurricane`** (high patch change strictly concentrated along coastal strip + shoreline shift vs broad inland wind damage). |
| 5 | `Volcano` | Aktivitas letusan gunung api; material vulkanik menutupi permukiman dan lahan sekitar | Uniform matte grey/taupe/brown volcanic tephra/ash blanket lowering color saturation globally across roofs, roads, and vegetation; channelized pyroclastic/lahar flows burying settlements; dark lava lobes. | **`Fire`** (uniform desaturated grey ash blanket & flow channels vs blackened charred wildfire scars); **Clouds** (bright white opaque patches with hard shadows, NOT ash). |

---

## 3. Evaluation Metric & Official Prior Anchor

$$\text{Macro F1} = \frac{1}{6}\sum_{k=1}^{6} F1_k, \qquad F1_k = \frac{2\,TP_k}{2\,TP_k + FP_k + FN_k}$$

- **Equal-Weight Rare-Class Leverage**: Each class equals **16.67%** of the final score regardless of frequency.
- **Official Baseline Deduction**: All-`Earthquake` submission scores **~0.06 Macro F1** -> $F1_{\text{EQ}} \approx 0.36 = \frac{2p}{1+p} \implies p_{\text{EQ}} \approx 0.22$ (~635 to 765 rows out of 3,180).
- **Format Contract**: Header `Id,Phenomenon`, exact 3,180 rows, exact IDs from `sample_submission.csv`, exact case-sensitive strings, zero duplicates/NaNs.

---

## 4. Official FAQ Rules Matrix (Verified Compliance Reference)

| FAQ # | Rule Topic | Official Verdict | Mandatory Workspace Enforcement |
| :---: | :--- | :--- | :--- |
| **#1** | Final Submissions | **1 (ONE)** final submission only | Optimize for rock-solid Private LB generalization; select 1 best submission. |
| **#2** | Pretrained Pure-Vision Models | **ALLOWED** (no prompt/text, public weights, cite source/version/mods) | Use `DINOv3-SAT`, `DINOv3`, `DINOv2`, `MAE`/`SatMAE`, ImageNet `ConvNeXt`/`Swin`/`ResNet`/`ViT`. Log provenance in notebook & `EXPERIMENT_LOG.md`. |
| **#3** | Image-Text Encoders (`CLIP`, `SigLIP`, `RemoteCLIP`) | **STRICTLY BANNED** (even image encoder / embeddings / hidden layers only!) | Zero `CLIP`/`SigLIP`/`RemoteCLIP`/`EVA-CLIP`/`.clip_laion2b` weights anywhere in code. |
| **#4** | VLMs (even intermediate) | **STRICTLY BANNED** at every pipeline stage | Zero VLM calls for features, pseudo-labels, or cluster naming. AI used only for brainstorming/coding. |
| **#5** | Clustering, SSL, Pseudo-Labeling on Test Images | **ALLOWED** if generated automatically by model from competition data only | Run clustering, pre/post SSL, and transductive pseudo-labeling purely on `Fenomena/`. |
| **#6** | Manual Per-Sample Labeling (even for validation!) | **STRICTLY BANNED** for any sample count and any purpose | **ZERO** manual per-sample labels, **ZERO** `gold_val.csv`. Use label-free + cluster-level validation only! |
| **#7** | Manual Per-Cluster Class Naming | **ALLOWED** (no limit on cluster count or min size!) | Clusters MUST be model-generated; decision strictly per cluster (zero per-sample edits); explicit `CLUSTER_TO_CLASS` dict in notebook + written justification; zero LB trial-and-error. |
| **#8, #16** | Domain-Physics Weak Supervision Rules | **ALLOWED** (and can train downstream classifiers!) | Automated physical rules executed uniformly on all 3,180 samples; zero `Id` hardcoding; zero LB trial-and-error; documented in notebook & write-up. |
| **#9** | Viewing Test Images for EDA / Cluster Check | **ALLOWED** | Inspect images/centroid grids for EDA & cluster sanity without recording/changing per-sample labels. |
| **#10** | Procedural Synthetic Labeled Data | **STRICTLY BANNED** | Zero synthetic disaster generators. |
| **#11** | External Labeled Datasets (`xBD`, `BRIGHT`, etc.) | **STRICTLY BANNED** (even for validation, HP tuning, or matching) | Zero external dataset downloads or references. |
| **#12** | Hyperparameter Search vs AutoML | **Optuna ALLOWED**; AutoML (`AutoGluon`, `H2O`, `auto-sklearn`) **BANNED** | Use Optuna freely for GBDT/blending/clustering hyperparameters; zero AutoML frameworks. |
| **#13** | Image Augmentation | **ALLOWED** | Use synchronized spatial + independent photometric augmentations on competition pairs. |
| **#14** | Reproducibility | Small GPU float variance OK; must stay close to chosen submission | Pin seeds, log exact library versions & GPU hardware in notebook + `EXPERIMENT_LOG.md`. |
| **#15** | Zero-Shot Text/Prompt Classification | **STRICTLY BANNED** | Map model outputs to classes strictly via FAQ #7 (cluster naming) and FAQ #8/#16 (physical rules). |
| **#17** | Write-Up 1 Format | **1 combined document** for Task 1 + Task 2 (max 8 pages excl. cover, appendix, refs) | Keep concise provenance tables, cluster-mapping rationales, and physics rules ready for a ~3–4 page Task-2 section. |
