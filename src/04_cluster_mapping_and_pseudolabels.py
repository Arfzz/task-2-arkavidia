#!/usr/bin/env python3
"""Phase 2C: Per-Cluster Class Mapping (FAQ #7), Physics Consistency Check & Clean Pseudo-Label Pool.

- Loads explicit per-cluster dict cache/clusters/cluster_to_class.json (if present, FAQ #7),
  OR runs in --auto-physics-mode (100% automated cluster-mean physics consensus, FAQ #8/#16)
  to anchor a zero-human baseline immediately.
- ZERO per-sample edits, ZERO manual per-sample labels, ZERO Id hardcoding.
- Computes Physics-Rule <-> Cluster Consistency (Cohen's Kappa & Macro F1).
- Propagates pure cluster priors into UNASSIGNED clusters via multi-view kNN graph -> exp02_overcluster_lp.
- Exports clean class-adaptive Round-1 pseudo-labels -> cache/pseudolabels/round1_pseudo.parquet.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import cohen_kappa_score, f1_score

from config import (
    CLASS_TO_IDX,
    CLASSES,
    SEED,
    load_prediction_bundle,
    resolve_cache_dir,
    save_prediction_bundle,
    seed_everything,
)


def load_cluster_mapping(
    cls_dir: Path,
    leiden_fine: np.ndarray,
    phys_probs: np.ndarray,
    auto_physics_mode: bool,
    min_auto_prob: float,
) -> tuple[dict[int, str | None], str]:
    manual_path = cls_dir / "cluster_to_class.json"
    if manual_path.exists() and not auto_physics_mode:
        raw = json.loads(manual_path.read_text(encoding="utf-8"))
        mapping: dict[int, str | None] = {}
        for k, v in raw.items():
            cls_name = v.get("class") if isinstance(v, dict) else v
            if cls_name is not None and cls_name not in CLASS_TO_IDX:
                raise ValueError(f"Invalid class '{cls_name}' for cluster {k}; allowed: {CLASSES}")
            mapping[int(k)] = cls_name
        return mapping, "explicit_faq7_cluster_dict"

    # 100% automated fallback (FAQ #8/#16): map high-confidence micro-clusters by mean physics posterior
    mapping = {}
    for cid in np.unique(leiden_fine):
        m_idx = np.where(leiden_fine == cid)[0]
        p_mean = phys_probs[m_idx].mean(axis=0)
        top_idx = int(np.argmax(p_mean))
        if float(p_mean[top_idx]) >= min_auto_prob:
            mapping[int(cid)] = CLASSES[top_idx]
        else:
            mapping[int(cid)] = None
    return mapping, "automated_faq8_cluster_physics"


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2C Per-Cluster Mapping & Clean Pseudo-Label Builder.")
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--auto-physics-mode", action="store_true", help="Auto-map clusters via mean physics posterior.")
    parser.add_argument("--min-auto-prob", type=float, default=0.28, help="Min mean physics prob in --auto-physics-mode.")
    parser.add_argument("--keep-top-frac", type=float, default=0.82, help="Per-class compactness fraction for clean pseudo-labels.")
    parser.add_argument("--max-cloud", type=float, default=0.25, help="Exclude heavily clouded tiles from Round-1 pseudo-labels.")
    parser.add_argument("--alpha-lp", type=float, default=0.45, help="Label propagation smoothing factor for UNASSIGNED tiles.")
    args = parser.parse_args()

    seed_everything(SEED)
    cache_dir = resolve_cache_dir(args.cache_dir)
    cls_dir = cache_dir / "clusters"
    pseudo_dir = cache_dir / "pseudolabels"
    pseudo_dir.mkdir(parents=True, exist_ok=True)

    clusters_df = pd.read_parquet(cls_dir / "event_clusters.parquet")
    ids = clusters_df["Id"].tolist()
    leiden_fine = clusters_df["leiden_fine"].to_numpy(dtype=np.int32)
    centroid_dist = clusters_df["centroid_dist"].to_numpy(dtype=np.float32)

    phys_probs, _ = load_prediction_bundle(cache_dir / "preds" / "exp01_physics_weak", expected_ids=ids)
    phys_df = pd.read_parquet(cache_dir / "features" / "physics_forensics.parquet")
    max_cloud = phys_df["max_cloud_ratio"].to_numpy(dtype=np.float32)

    mapping, source_mode = load_cluster_mapping(
        cls_dir=cls_dir,
        leiden_fine=leiden_fine,
        phys_probs=phys_probs,
        auto_physics_mode=args.auto_physics_mode,
        min_auto_prob=args.min_auto_prob,
    )

    n = len(ids)
    assigned_idx = np.full(n, -1, dtype=np.int32)
    base_probs = phys_probs.copy().astype(np.float64)

    for i in range(n):
        cls_name = mapping.get(int(leiden_fine[i]), None)
        if cls_name is not None:
            c_idx = CLASS_TO_IDX[cls_name]
            assigned_idx[i] = c_idx
            # Soft cluster prior blended with automated physics posterior (smooth, avoids brittle 0/1)
            oh = np.full(len(CLASSES), 0.02, dtype=np.float64)
            oh[c_idx] = 1.0 - 0.02 * (len(CLASSES) - 1)
            base_probs[i] = 0.85 * oh + 0.15 * phys_probs[i]

    assigned_mask = assigned_idx >= 0
    assigned_pct = 100.0 * assigned_mask.mean()

    # Layer 2 Validation: Physics-Rule <-> Cluster Consistency
    phys_pred = phys_probs.argmax(axis=1)
    kappa = float(cohen_kappa_score(assigned_idx[assigned_mask], phys_pred[assigned_mask])) if assigned_mask.sum() > 10 else 0.0
    phys_f1 = float(f1_score(assigned_idx[assigned_mask], phys_pred[assigned_mask], average="macro")) if assigned_mask.sum() > 10 else 0.0

    # Propagate pure cluster priors into UNASSIGNED tiles via multi-view kNN graph
    w_joint = sparse.load_npz(cls_dir / "knn_graph.npz")
    p_prop = base_probs.copy()
    for _ in range(15):
        p_next = (1.0 - args.alpha_lp) * base_probs + args.alpha_lp * (w_joint @ p_prop)
        # Keep strongly assigned pure clusters anchored while letting UNASSIGNED tiles absorb neighbor consensus
        p_prop = np.where(assigned_mask[:, None], 0.70 * base_probs + 0.30 * p_next, p_next)
    p_prop = p_prop / np.clip(p_prop.sum(axis=1, keepdims=True), 1e-8, None)

    save_prediction_bundle(
        exp_dir=cache_dir / "preds" / "exp02_overcluster_lp",
        ids=ids,
        probs=p_prop.astype(np.float32),
        meta={
            "exp_id": "exp02_overcluster_lp",
            "mapping_source": source_mode,
            "assigned_tile_pct": round(float(assigned_pct), 2),
            "physics_cluster_kappa": round(kappa, 4),
            "physics_cluster_macro_f1": round(phys_f1, 4),
            "alpha_lp": args.alpha_lp,
        },
    )

    # Build clean class-adaptive Round-1 pseudo-label pool for Phase 3 Siamese & GBDT training
    is_clean = np.zeros(n, dtype=bool)
    sample_weight = np.zeros(n, dtype=np.float32)

    for c_idx in range(len(CLASSES)):
        c_members = np.where((assigned_idx == c_idx) & (max_cloud < args.max_cloud))[0]
        if len(c_members) == 0:
            # Fallback if a rare class has cloudy members: keep its cleanest tiles regardless of cloud cap
            c_members = np.where(assigned_idx == c_idx)[0]
        if len(c_members) == 0:
            continue
        thresh = float(np.quantile(centroid_dist[c_members], args.keep_top_frac))
        selected = c_members[centroid_dist[c_members] <= thresh]
        is_clean[selected] = True
        # Compactness-based confidence weight in [0.6, 1.0]
        d_sel = centroid_dist[selected]
        w_sel = 1.0 - 0.4 * ((d_sel - d_sel.min()) / (d_sel.max() - d_sel.min() + 1e-5))
        sample_weight[selected] = w_sel.astype(np.float32)

    pseudo_df = clusters_df.copy()
    pseudo_df["pseudo_class_idx"] = assigned_idx
    pseudo_df["is_clean_train"] = is_clean
    pseudo_df["sample_weight"] = sample_weight
    for c_idx, c_name in enumerate(CLASSES):
        pseudo_df[f"soft_{c_name}"] = p_prop[:, c_idx].astype(np.float32)

    pseudo_df.to_parquet(pseudo_dir / "round1_pseudo.parquet", index=False)

    clean_counts = {CLASSES[c]: int(((assigned_idx == c) & is_clean).sum()) for c in range(len(CLASSES))}
    print(f"[Pseudo] Mode={source_mode} | Assigned={assigned_pct:.1f}% | Physics-Cluster Kappa={kappa:.4f} | MacroF1={phys_f1:.4f}")
    print(f"[Pseudo] Clean Round-1 pseudo-label counts ({int(is_clean.sum())} total): {clean_counts}")


if __name__ == "__main__":
    main()
