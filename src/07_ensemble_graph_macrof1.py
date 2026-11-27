#!/usr/bin/env python3
"""Phase 4-5: Temperature Calibration, Log-Linear Blend, Bimodality-Safe Graph LP & Expected Macro-F1 Opt.

Designed specifically for FAQ #1 (SINGLE final submission) & FAQ #6 (zero manual per-sample validation):
1. Loads all selected pure-vision probability matrices from cache/preds/.
2. Prints pairwise model diversity & Leave-Cluster-Out Macro F1 diagnostics.
3. Fits per-model scalar temperature T_m minimizing Leave-Cluster-Out OOF log-loss.
4. Blends orthogonal families via geometric (log-linear) pooling.
5. Applies Personalized PageRank over the multi-view kNN graph + bimodality-safe micro-cluster soft smoothing
   (disables strong cluster smoothing whenever runner-up ratio r_C >= 0.25 to protect compound disasters!).
6. Optimizes tightly bounded, L2-regularized Expected Macro-F1 multipliers w_k in [0.65, 1.55].
7. Writes submissions/sub_exp07_final.csv and runs verify_submission.py automatically.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.metrics import f1_score, log_loss

from config import (
    CLASSES,
    SEED,
    load_prediction_bundle,
    load_sample_submission,
    resolve_cache_dir,
    resolve_data_dir,
    save_prediction_bundle,
    seed_everything,
    write_submission_csv,
)


def apply_temperature(probs: np.ndarray, temp: float) -> np.ndarray:
    logits = np.log(np.clip(probs.astype(np.float64), 1e-6, 1.0))
    return softmax(logits / max(temp, 0.05), axis=1).astype(np.float32)


def fit_temperature(probs: np.ndarray, y_eval: np.ndarray, eval_mask: np.ndarray) -> float:
    if eval_mask.sum() < 20:
        return 1.0
    p_ev = probs[eval_mask]
    y_ev = y_eval[eval_mask]

    def loss_fn(t_arr: np.ndarray) -> float:
        cal = apply_temperature(p_ev, float(t_arr[0]))
        return float(log_loss(y_ev, cal, labels=list(range(len(CLASSES)))))

    res = minimize(loss_fn, x0=np.array([1.0]), bounds=[(0.25, 4.0)], method="L-BFGS-B")
    return float(res.x[0])


def expected_macro_f1(probs: np.ndarray, multipliers: np.ndarray) -> float:
    pred = (probs * multipliers[None, :]).argmax(axis=1)
    f1s = []
    for k in range(probs.shape[1]):
        mask = pred == k
        e_tp = float(probs[mask, k].sum())
        pred_pos = float(mask.sum())
        true_pos = float(probs[:, k].sum())
        f1s.append((2.0 * e_tp) / (pred_pos + true_pos + 1e-9))
    return float(np.mean(f1s))


def optimize_expected_macro_f1_multipliers(
    probs: np.ndarray,
    reg_lambda: float = 0.04,
    bounds: tuple[float, float] = (0.65, 1.55),
) -> np.ndarray:
    """Coordinate-ascent regularized Expected Macro-F1 multiplier search (Private-LB safe!)."""
    w = np.ones(probs.shape[1], dtype=np.float64)
    grid = np.linspace(bounds[0], bounds[1], 37)

    def objective(cand_w: np.ndarray) -> float:
        return expected_macro_f1(probs, cand_w) - reg_lambda * float(np.sum(np.log(cand_w) ** 2))

    best_obj = objective(w)
    for _ in range(4):
        improved = False
        for k in range(probs.shape[1]):
            best_wk = w[k]
            for val in grid:
                cand = w.copy()
                cand[k] = val
                obj = objective(cand)
                if obj > best_obj + 1e-6:
                    best_obj = obj
                    best_wk = val
                    improved = True
            w[k] = best_wk
        # Normalize geometric mean to 1.0 (scale-invariant argmax)
        w = w / np.exp(np.mean(np.log(w)))
        w = np.clip(w, bounds[0], bounds[1])
        if not improved:
            break
    return w


def bimodality_safe_graph_smooth(
    probs: np.ndarray,
    w_graph: sparse.csr_matrix,
    leiden_fine: np.ndarray,
    alpha_lp: float = 0.30,
    beta_pure: float = 0.35,
    beta_mixed: float = 0.05,
    runner_thresh: float = 0.25,
) -> tuple[np.ndarray, int, int]:
    # Step A: Personalized PageRank over multi-view kNN graph
    p_prop = probs.astype(np.float64).copy()
    for _ in range(15):
        p_prop = (1.0 - alpha_lp) * probs + alpha_lp * (w_graph @ p_prop)
    p_prop = p_prop / np.clip(p_prop.sum(axis=1, keepdims=True), 1e-8, None)

    # Step B: Micro-cluster soft consensus gated by bimodality check
    p_out = p_prop.copy()
    n_pure, n_mixed = 0, 0
    for cid in np.unique(leiden_fine):
        m_idx = np.where(leiden_fine == cid)[0]
        if len(m_idx) < 5:
            continue
        conf = p_prop[m_idx].max(axis=1, keepdims=True)
        p_bar = (p_prop[m_idx] * conf).sum(axis=0) / (conf.sum() + 1e-8)
        top2 = np.sort(p_bar)[::-1][:2]
        runner_ratio = float(top2[1] / (top2[0] + 1e-8))
        if runner_ratio < runner_thresh:
            beta = beta_pure
            n_pure += 1
        else:
            beta = beta_mixed
            n_mixed += 1
        blended = (np.clip(p_prop[m_idx], 1e-6, 1.0) ** (1.0 - beta)) * (np.clip(p_bar[None, :], 1e-6, 1.0) ** beta)
        p_out[m_idx] = blended / np.clip(blended.sum(axis=1, keepdims=True), 1e-8, None)

    return p_out.astype(np.float32), n_pure, n_mixed


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 4-5 Pure-Vision Ensemble & Expected Macro-F1 Optimizer.")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--exps", nargs="+", default=None, help="Experiment folders under cache/preds/ to blend (default: auto-discover).")
    parser.add_argument("--alpha-lp", type=float, default=0.30)
    parser.add_argument("--beta-pure", type=float, default=0.35)
    parser.add_argument("--reg-lambda", type=float, default=0.04)
    parser.add_argument("--out-sub", type=Path, default=Path("submissions/sub_exp07_final.csv"))
    args = parser.parse_args()

    seed_everything(SEED)
    data_dir = resolve_data_dir(args.data_dir)
    cache_dir = resolve_cache_dir(args.cache_dir)
    preds_root = cache_dir / "preds"

    sample_df = load_sample_submission(data_dir)
    ids = sample_df["Id"].tolist()

    clusters_df = pd.read_parquet(cache_dir / "clusters" / "event_clusters.parquet")
    leiden_fine = clusters_df["leiden_fine"].to_numpy(dtype=np.int32)
    w_graph = sparse.load_npz(cache_dir / "clusters" / "knn_graph.npz")

    pseudo_path = cache_dir / "pseudolabels" / "round1_pseudo.parquet"
    if pseudo_path.exists():
        pseudo_df = pd.read_parquet(pseudo_path)
        y_eval = pseudo_df["pseudo_class_idx"].to_numpy(dtype=np.int32)
        eval_mask = y_eval >= 0
    else:
        y_eval = np.full(len(ids), -1, dtype=np.int32)
        eval_mask = np.zeros(len(ids), dtype=bool)

    if args.exps:
        exp_names = args.exps
    else:
        exp_names = sorted(
            [
                d.name
                for d in preds_root.iterdir()
                if d.is_dir() and (d / "probs.npy").exists() and not d.name.startswith("exp07_") and d.name != "exp01_physics_weak"
            ]
        )
    if not exp_names:
        raise FileNotFoundError(f"No prediction bundles found under {preds_root}.")

    print(f"[Ensemble] Blending {len(exp_names)} pure-vision families: {exp_names}")
    cal_models: dict[str, np.ndarray] = {}
    temps: dict[str, float] = {}
    raw_weights: dict[str, float] = {}

    for name in exp_names:
        probs, _ = load_prediction_bundle(preds_root / name, expected_ids=ids)
        t_m = fit_temperature(probs, y_eval, eval_mask)
        p_cal = apply_temperature(probs, t_m)
        cal_models[name] = p_cal
        temps[name] = round(t_m, 4)
        lco_f1 = float(f1_score(y_eval[eval_mask], p_cal[eval_mask].argmax(axis=1), average="macro")) if eval_mask.any() else 0.5
        # Reward stronger Leave-Cluster-Out families while keeping genuine multi-family diversity
        raw_weights[name] = max(lco_f1, 0.25) ** 2
        print(f"  - {name:<32s} | T={t_m:.3f} | LCO Macro F1={lco_f1:.4f}")

    # Pairwise diversity matrix
    if len(exp_names) >= 2:
        print("\n[Ensemble] Pairwise Argmax Agreement Matrix:")
        preds_map = {k: v.argmax(axis=1) for k, v in cal_models.items()}
        for i, k1 in enumerate(exp_names):
            row_str = " ".join(f"{(preds_map[k1] == preds_map[k2]).mean():.3f}" for k2 in exp_names)
            print(f"  {k1:<28s}: {row_str}")

    w_sum = sum(raw_weights.values())
    weights = {k: v / w_sum for k, v in raw_weights.items()}
    print(f"\n[Ensemble] Normalized log-linear blend weights: { {k: round(v, 3) for k, v in weights.items()} }")

    log_blend = np.zeros((len(ids), len(CLASSES)), dtype=np.float64)
    for name, alpha in weights.items():
        log_blend += alpha * np.log(np.clip(cal_models[name].astype(np.float64), 1e-6, 1.0))
    p_blend = softmax(log_blend, axis=1).astype(np.float32)

    p_smooth, n_pure, n_mixed = bimodality_safe_graph_smooth(
        probs=p_blend,
        w_graph=w_graph,
        leiden_fine=leiden_fine,
        alpha_lp=args.alpha_lp,
        beta_pure=args.beta_pure,
    )

    exp_f1_before = expected_macro_f1(p_smooth, np.ones(len(CLASSES)))
    multipliers = optimize_expected_macro_f1_multipliers(p_smooth, reg_lambda=args.reg_lambda)
    exp_f1_after = expected_macro_f1(p_smooth, multipliers)

    lco_before = float(f1_score(y_eval[eval_mask], p_smooth[eval_mask].argmax(axis=1), average="macro")) if eval_mask.any() else 0.0
    lco_after = (
        float(f1_score(y_eval[eval_mask], (p_smooth[eval_mask] * multipliers[None, :]).argmax(axis=1), average="macro"))
        if eval_mask.any()
        else 0.0
    )

    print(f"[Ensemble] Graph LP + Cluster Smooth (pure={n_pure}, mixed/guarded={n_mixed})")
    print(f"[Ensemble] Expected Macro F1: {exp_f1_before:.4f} -> {exp_f1_after:.4f} | LCO Macro F1: {lco_before:.4f} -> {lco_after:.4f}")
    print(f"[Ensemble] Regularized Macro-F1 multipliers: { {CLASSES[i]: round(float(multipliers[i]), 3) for i in range(len(CLASSES))} }")

    # Save calibrated probabilities + final submission CSV
    p_final_scaled = p_smooth * multipliers[None, :]
    p_final_scaled = (p_final_scaled / p_final_scaled.sum(axis=1, keepdims=True)).astype(np.float32)

    save_prediction_bundle(
        exp_dir=preds_root / "exp07_final_ensemble",
        ids=ids,
        probs=p_final_scaled,
        meta={
            "exp_id": "exp07_final_ensemble",
            "blended_families": exp_names,
            "blend_weights": {k: round(float(v), 4) for k, v in weights.items()},
            "temperatures": temps,
            "alpha_lp": args.alpha_lp,
            "beta_pure": args.beta_pure,
            "pure_clusters": n_pure,
            "mixed_guarded_clusters": n_mixed,
            "multipliers": {CLASSES[i]: round(float(multipliers[i]), 4) for i in range(len(CLASSES))},
            "expected_macro_f1_before": round(exp_f1_before, 4),
            "expected_macro_f1_after": round(exp_f1_after, 4),
            "lco_macro_f1_after": round(lco_after, 4),
        },
    )

    write_submission_csv(args.out_sub, ids=ids, probs=p_smooth, multipliers=multipliers)
    print(f"[Ensemble] Exported final submission to {args.out_sub}")

    verifier = Path(".agents/skills/submission-verifier/scripts/verify_submission.py")
    if verifier.exists():
        cmd = [
            sys.executable,
            str(verifier),
            "--sub",
            str(args.out_sub),
            "--sample",
            str(data_dir / "sample_submission.csv"),
            "--clusters",
            str(cache_dir / "clusters" / "event_clusters.parquet"),
        ]
        subprocess.run(cmd, check=False)


if __name__ == "__main__":
    main()
