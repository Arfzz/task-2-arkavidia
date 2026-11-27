#!/usr/bin/env python3
"""Phase 3B: Optuna-Tuned 5-Fold Event-GroupKFold Physics + Embedding-Diff GBDT (FAQ #12 Compliant).

Combines:
- PCA/SVD components of pure-vision dense patch-change embeddings (DINOv3-SAT, DINOv2-Reg4, ConvNeXt-IN22k)
- All unchanged-patch calibrated Domain-Physics indicators & spatial radial blast concentration stats
Tunes LightGBM (+ optional CatBoost blend) strictly via Optuna (allowed per FAQ #12; zero AutoML)
on 5-Fold Event-Cluster GroupKFold Leave-Cluster-Out Macro F1.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import f1_score

from config import (
    CLASSES,
    SEED,
    resolve_cache_dir,
    save_prediction_bundle,
    seed_everything,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)


def build_feature_matrix(cache_dir: Path, n_svd: int = 32) -> tuple[np.ndarray, list[str]]:
    emb_dir = cache_dir / "embeddings"
    phys_df = pd.read_parquet(cache_dir / "features" / "physics_forensics.parquet")
    num_cols = [c for c in phys_df.columns if c != "Id" and np.issubdtype(phys_df[c].dtype, np.number)]
    x_phys = np.nan_to_num(phys_df[num_cols].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    feat_blocks = [x_phys]
    feat_names = list(num_cols)

    for key in ("dinov3_sat", "dinov3_lvd", "dinov2_reg4", "dinov2_base_reg4", "convnext_in22k", "swin_in22k"):
        p_pre = emb_dir / f"{key}_pre.npy"
        p_post = emb_dir / f"{key}_post.npy"
        if not (p_pre.exists() and p_post.exists()):
            continue

        e_pre = np.load(p_pre).astype(np.float32)
        e_post = np.load(p_post).astype(np.float32)
        p_chg = emb_dir / f"{key}_chg_weighted.npy"
        p_dmg = emb_dir / f"{key}_post_damaged.npy"
        e_diff = np.load(p_chg).astype(np.float32) if p_chg.exists() else (e_post - e_pre)

        k_dim = min(n_svd, e_diff.shape[1] - 1)
        svd_diff = TruncatedSVD(n_components=k_dim, random_state=SEED).fit_transform(e_diff).astype(np.float32)
        feat_blocks.append(svd_diff)
        feat_names.extend([f"{key}_diff_svd_{i}" for i in range(k_dim)])

        if p_dmg.exists():
            e_dmg = np.load(p_dmg).astype(np.float32)
            svd_dmg = TruncatedSVD(n_components=min(24, e_dmg.shape[1] - 1), random_state=SEED).fit_transform(e_dmg).astype(np.float32)
            feat_blocks.append(svd_dmg)
            feat_names.extend([f"{key}_dmg_svd_{i}" for i in range(svd_dmg.shape[1])])

        # Scalar cosine change magnitude between pre & post
        cos_sim = (e_pre * e_post).sum(axis=1, keepdims=True) / (
            np.linalg.norm(e_pre, axis=1, keepdims=True) * np.linalg.norm(e_post, axis=1, keepdims=True) + 1e-8
        )
        feat_blocks.append((1.0 - cos_sim).astype(np.float32))
        feat_names.append(f"{key}_global_cos_change")

    return np.concatenate(feat_blocks, axis=1), feat_names


def run_lgb_cv(
    X: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    is_clean: np.ndarray,
    sample_w: np.ndarray,
    params: dict,
) -> tuple[np.ndarray, float]:
    oof = np.zeros((len(X), len(CLASSES)), dtype=np.float32)
    for fold in range(5):
        tr_idx = np.where((folds != fold) & is_clean & (y >= 0))[0]
        va_idx = np.where(folds == fold)[0]
        ev_idx = np.where((folds == fold) & (y >= 0))[0]

        counts = np.array([max(int((y[tr_idx] == c).sum()), 1) for c in range(len(CLASSES))], dtype=np.float32)
        cls_w = np.sqrt(counts.sum() / (len(CLASSES) * counts))
        w_tr = sample_w[tr_idx] * cls_w[y[tr_idx]]

        model = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=len(CLASSES),
            random_state=SEED + fold,
            n_jobs=-1,
            verbosity=-1,
            **params,
        )
        fit_kwargs = {}
        if len(ev_idx) > 0:
            fit_kwargs["eval_set"] = [(X[ev_idx], y[ev_idx])]
            fit_kwargs["callbacks"] = [lgb.early_stopping(40, verbose=False)]
        model.fit(X[tr_idx], y[tr_idx], sample_weight=w_tr, **fit_kwargs)
        oof[va_idx] = model.predict_proba(X[va_idx]).astype(np.float32)

    ev_all = y >= 0
    score = float(f1_score(y[ev_all], oof[ev_all].argmax(axis=1), average="macro"))
    return oof, score


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3B Optuna-Tuned Physics + Diff GBDT.")
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--pseudo-file", type=Path, default=None)
    parser.add_argument("--n-trials", type=int, default=30)
    parser.add_argument("--n-svd", type=int, default=32)
    parser.add_argument("--exp-id", default="exp06_optuna_physics_gbdt")
    args = parser.parse_args()

    seed_everything(SEED)
    cache_dir = resolve_cache_dir(args.cache_dir)
    pseudo_path = args.pseudo_file or (cache_dir / "pseudolabels" / "round1_pseudo.parquet")
    pseudo_df = pd.read_parquet(pseudo_path)

    ids = pseudo_df["Id"].tolist()
    y = pseudo_df["pseudo_class_idx"].to_numpy(dtype=np.int32)
    folds = pseudo_df["groupkfold_5"].to_numpy(dtype=np.int32)
    is_clean = pseudo_df["is_clean_train"].to_numpy(dtype=bool)
    sample_w = pseudo_df["sample_weight"].to_numpy(dtype=np.float32)

    X, feat_names = build_feature_matrix(cache_dir, n_svd=args.n_svd)
    print(f"[GBDT] Feature matrix shape: {X.shape} ({len(feat_names)} features). Running Optuna ({args.n_trials} trials) ...")

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": 600,
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.08, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 63),
            "max_depth": trial.suggest_int("max_depth", 4, 9),
            "min_child_samples": trial.suggest_int("min_child_samples", 12, 60),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.50, 0.95),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 20.0, log=True),
        }
        _, score = run_lgb_cv(X, y, folds, is_clean, sample_w, params)
        return score

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=args.n_trials)

    best_params = {"n_estimators": 800, **study.best_params}
    oof_lgb, score_lgb = run_lgb_cv(X, y, folds, is_clean, sample_w, best_params)
    oof_final = oof_lgb.copy()
    models_blended = ["LightGBM"]

    # Optional CatBoost blend for extra tree-structure diversity
    try:
        from catboost import CatBoostClassifier

        oof_cb = np.zeros_like(oof_lgb)
        for fold in range(5):
            tr_idx = np.where((folds != fold) & is_clean & (y >= 0))[0]
            va_idx = np.where(folds == fold)[0]
            ev_idx = np.where((folds == fold) & (y >= 0))[0]
            cb = CatBoostClassifier(
                loss_function="MultiClass",
                auto_class_weights="SqrtBalanced",
                iterations=800,
                learning_rate=0.04,
                depth=6,
                l2_leaf_reg=5.0,
                random_seed=SEED + fold,
                verbose=0,
            )
            cb.fit(X[tr_idx], y[tr_idx], eval_set=(X[ev_idx], y[ev_idx]) if len(ev_idx) > 0 else None, early_stopping_rounds=50)
            oof_cb[va_idx] = cb.predict_proba(X[va_idx]).astype(np.float32)

        ev_all = y >= 0
        score_cb = float(f1_score(y[ev_all], oof_cb[ev_all].argmax(axis=1), average="macro"))
        oof_blend = 0.5 * oof_lgb + 0.5 * oof_cb
        score_blend = float(f1_score(y[ev_all], oof_blend[ev_all].argmax(axis=1), average="macro"))
        print(f"[GBDT] LGBM LCO F1={score_lgb:.4f} | CatBoost LCO F1={score_cb:.4f} | 50/50 Blend={score_blend:.4f}")
        if score_blend >= score_lgb:
            oof_final = oof_blend
            models_blended.append("CatBoost")
    except Exception as exc:
        print(f"[GBDT] CatBoost skipped ({exc}); using Optuna-tuned LightGBM.")

    ev_all = y >= 0
    overall_f1 = float(f1_score(y[ev_all], oof_final[ev_all].argmax(axis=1), average="macro"))
    per_cls_f1 = f1_score(y[ev_all], oof_final[ev_all].argmax(axis=1), labels=list(range(len(CLASSES))), average=None, zero_division=0)

    save_prediction_bundle(
        exp_dir=cache_dir / "preds" / args.exp_id,
        ids=ids,
        probs=oof_final,
        meta={
            "exp_id": args.exp_id,
            "models": models_blended,
            "n_features": int(X.shape[1]),
            "optuna_trials": args.n_trials,
            "best_lgb_params": best_params,
            "overall_lco_macro_f1": round(overall_f1, 4),
            "per_class_lco_f1": {CLASSES[i]: round(float(per_cls_f1[i]), 4) for i in range(len(CLASSES))},
        },
    )
    print(f"[GBDT] Saved {args.exp_id} | Overall LCO Macro F1={overall_f1:.4f} | Per-class={dict(zip(CLASSES, np.round(per_cls_f1, 4)))}")


if __name__ == "__main__":
    main()
