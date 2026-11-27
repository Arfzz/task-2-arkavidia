#!/usr/bin/env python3
"""Phase 2B: Two-Stage Hierarchical Event Over-Clustering & 3-Panel Centroid Contact Sheets (FAQ #7).

1. Stage A (Coarse Geographic Regions): Clusters L2-normalized pre-event embeddings from available
   pure-vision backbones -> leiden_coarse -> balanced 5-fold Event-GroupKFold splits (zero regional leakage).
2. Stage B (Fine Disaster Micro-Clusters): Clusters joint [v_geo, f_chg, f_post_damaged, physics] into
   40..120 tight pure micro-clusters (FAQ #7: no limit on cluster count or minimum cluster size!).
3. Computes cross-backbone structural agreement (NMI/ARI) and intrinsic Silhouette score.
4. Saves cache/clusters/event_clusters.parquet, knn_graph.npz, cluster_profiles.csv,
   cluster_to_class_template.json, and 3-panel centroid contact sheets (PRE | POST | D(h,w) HEATMAP).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy import sparse
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import RobustScaler

from config import (
    CLASSES,
    SEED,
    collect_runtime_provenance,
    load_prediction_bundle,
    resolve_cache_dir,
    seed_everything,
)


def l2_norm(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.clip(norms, 1e-8, None)).astype(np.float32)


def build_knn_affinity(x: np.ndarray, k: int = 20, temp: float = 0.10) -> tuple[sparse.csr_matrix, np.ndarray, np.ndarray]:
    nn = NearestNeighbors(n_neighbors=min(k + 1, len(x)), metric="cosine", n_jobs=-1)
    nn.fit(x)
    dists, idxs = nn.kneighbors(x)
    # Drop self-neighbor at index 0
    dists = dists[:, 1:]
    idxs = idxs[:, 1:]
    sims = np.clip(1.0 - dists, 0.0, 1.0)
    weights = np.exp(sims / max(temp, 1e-3))
    weights = weights / (weights.sum(axis=1, keepdims=True) + 1e-8)

    n = len(x)
    rows = np.repeat(np.arange(n), idxs.shape[1])
    cols = idxs.ravel()
    w_mat = sparse.csr_matrix((weights.ravel(), (rows, cols)), shape=(n, n), dtype=np.float32)
    return w_mat, idxs, sims


def cluster_graph_leiden(w_mat: sparse.csr_matrix, resolution: float, seed: int = SEED) -> np.ndarray:
    """Run Leiden community detection on symmetrized sparse kNN graph (fallback: cosine Ward/Average)."""
    sym = 0.5 * (w_mat + w_mat.T)
    try:
        import igraph as ig
        import leidenalg

        coo = sparse.triu(sym, k=1).tocoo()
        edges = list(zip(coo.row.tolist(), coo.col.tolist()))
        g = ig.Graph(n=sym.shape[0], edges=edges, directed=False)
        g.es["weight"] = coo.data.astype(float).tolist()
        part = leidenalg.find_partition(
            g,
            leidenalg.RBConfigurationVertexPartition,
            weights="weight",
            resolution_parameter=resolution,
            seed=seed,
        )
        return np.array(part.membership, dtype=np.int32)
    except ImportError:
        n_clusters = max(8, int(round(30 * resolution)))
        print(f"[Cluster] leidenalg/igraph not installed; using AgglomerativeClustering(n_clusters={n_clusters}).")
        dense_dist = 1.0 - np.clip(sym.toarray(), 0.0, 1.0)
        np.fill_diagonal(dense_dist, 0.0)
        model = AgglomerativeClustering(n_clusters=n_clusters, metric="precomputed", linkage="average")
        return model.fit_predict(dense_dist).astype(np.int32)


def assign_balanced_group_folds(groups: np.ndarray, n_splits: int = 5) -> np.ndarray:
    """Assign coarse geographic clusters greedily into balanced 5 folds (zero same-region leakage)."""
    unique_g, counts = np.unique(groups, return_counts=True)
    order = np.argsort(-counts)
    fold_sizes = np.zeros(n_splits, dtype=np.int64)
    group_to_fold: dict[int, int] = {}
    for idx in order:
        g = int(unique_g[idx])
        c = int(counts[idx])
        target_fold = int(np.argmin(fold_sizes))
        group_to_fold[g] = target_fold
        fold_sizes[target_fold] += c
    return np.array([group_to_fold[int(g)] for g in groups], dtype=np.int32)


def render_centroid_sheet(
    cluster_id: int,
    member_indices: np.ndarray,
    centroid_dists: np.ndarray,
    manifest_df: pd.DataFrame,
    dmaps: np.ndarray | None,
    phys_summary: str,
    out_path: Path,
    top_k: int = 9,
) -> None:
    order = np.argsort(centroid_dists)[: min(top_k, len(member_indices))]
    chosen = member_indices[order]
    ncols = 3
    nrows = int(np.ceil(len(chosen) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 5.0, nrows * 2.1), squeeze=False)
    fig.suptitle(
        f"Cluster {cluster_id} (n={len(member_indices)}) | {phys_summary}",
        fontsize=10.5,
        fontweight="bold",
    )
    for plot_i, sample_idx in enumerate(chosen):
        ax = axes[plot_i // ncols][plot_i % ncols]
        row = manifest_df.iloc[int(sample_idx)]
        im0 = np.asarray(Image.open(row["pre_path"]).convert("RGB").resize((224, 224)))
        im1 = np.asarray(Image.open(row["post_path"]).convert("RGB").resize((224, 224)))
        if dmaps is not None:
            dm = cv2.resize(dmaps[int(sample_idx)].astype(np.float32), (224, 224), interpolation=cv2.INTER_CUBIC)
        else:
            dm = np.abs(im1.astype(np.float32) - im0.astype(np.float32)).mean(axis=-1)
        dm_u8 = np.clip((dm / (np.percentile(dm, 99) + 1e-5)) * 255.0, 0, 255).astype(np.uint8)
        heat = cv2.cvtColor(cv2.applyColorMap(dm_u8, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
        ax.imshow(np.concatenate([im0, im1, heat], axis=1))
        ax.set_title(f"rank={plot_i + 1} | dist={centroid_dists[order[plot_i]]:.3f}", fontsize=8)
        ax.axis("off")

    for plot_i in range(len(chosen), nrows * ncols):
        axes[plot_i // ncols][plot_i % ncols].axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2B Hierarchical Over-Clustering & Centroid Contact Sheets.")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--k-neighbors", type=int, default=20)
    parser.add_argument("--coarse-res", type=float, default=0.8, help="Leiden resolution for geographic GroupKFold.")
    parser.add_argument("--fine-res", type=float, default=2.2, help="Leiden resolution for fine pure micro-clusters.")
    parser.add_argument("--render-sheets", action="store_true", default=True, help="Generate centroid contact sheets.")
    parser.add_argument("--max-sheets", type=int, default=120)
    args = parser.parse_args()

    seed_everything(SEED)
    cache_dir = resolve_cache_dir(args.cache_dir)
    emb_dir = cache_dir / "embeddings"
    cls_dir = cache_dir / "clusters"
    sheets_dir = cls_dir / "contact_sheets"
    cls_dir.mkdir(parents=True, exist_ok=True)
    sheets_dir.mkdir(parents=True, exist_ok=True)

    manifest_df = pd.read_parquet(cache_dir / "manifest.parquet")
    ids = manifest_df["Id"].tolist()

    # Load all available pure-vision embeddings automatically
    pre_blocks = []
    chg_blocks = []
    dmg_blocks = []
    per_backbone_pre: dict[str, np.ndarray] = {}
    dmaps: np.ndarray | None = None

    priority_weights = [
        ("dinov3_sat", 0.55),
        ("dinov3_lvd", 0.20),
        ("dinov2_reg4", 0.35),
        ("dinov2_base_reg4", 0.25),
        ("convnext_in22k", 0.20),
        ("swin_in22k", 0.15),
    ]
    used_models = []
    for key, w in priority_weights:
        p_pre = emb_dir / f"{key}_pre.npy"
        p_post = emb_dir / f"{key}_post.npy"
        if p_pre.exists() and p_post.exists():
            e_pre = l2_norm(np.load(p_pre))
            e_post = l2_norm(np.load(p_post))
            per_backbone_pre[key] = e_pre
            pre_blocks.append(np.sqrt(w) * e_pre)
            used_models.append(key)

            p_chg = emb_dir / f"{key}_chg_weighted.npy"
            p_dmg = emb_dir / f"{key}_post_damaged.npy"
            if p_chg.exists():
                chg_blocks.append(np.sqrt(w) * l2_norm(np.load(p_chg)))
            else:
                chg_blocks.append(np.sqrt(w) * l2_norm(e_post - e_pre))
            if p_dmg.exists():
                dmg_blocks.append(np.sqrt(w) * l2_norm(np.load(p_dmg)))

            if dmaps is None and (emb_dir / f"{key}_change_maps.npy").exists():
                dmaps = np.load(emb_dir / f"{key}_change_maps.npy")

    if not pre_blocks:
        raise FileNotFoundError(f"No cached embeddings found in {emb_dir}. Run src/01_extract_pure_vision.py first.")

    print(f"[Cluster] Loaded pure-vision embeddings for: {used_models}")
    v_geo = l2_norm(np.concatenate(pre_blocks, axis=1))
    v_chg = l2_norm(np.concatenate(chg_blocks, axis=1))

    # Include Domain-Physics features in Stage B event clustering if available
    phys_path = cache_dir / "features" / "physics_forensics.parquet"
    phys_df = pd.read_parquet(phys_path) if phys_path.exists() else None
    event_parts = [0.35 * v_geo, 0.45 * v_chg]
    if dmg_blocks:
        event_parts.append(0.25 * l2_norm(np.concatenate(dmg_blocks, axis=1)))
    if phys_df is not None:
        num_cols = [c for c in phys_df.columns if c != "Id" and np.issubdtype(phys_df[c].dtype, np.number)]
        x_phys = np.nan_to_num(phys_df[num_cols].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        x_phys_scaled = l2_norm(np.clip(RobustScaler().fit_transform(x_phys), -4.0, 4.0))
        event_parts.append(0.20 * x_phys_scaled)
    v_event = l2_norm(np.concatenate(event_parts, axis=1))

    # Stage A: Coarse Geographic Clustering -> Event-Cluster GroupKFold
    w_geo, _, _ = build_knn_affinity(v_geo, k=args.k_neighbors, temp=0.10)
    leiden_coarse = cluster_graph_leiden(w_geo, resolution=args.coarse_res, seed=SEED)
    groupkfold_5 = assign_balanced_group_folds(leiden_coarse, n_splits=5)

    # Stage B: Fine Disaster Micro-Clustering (FAQ #7: no limit on cluster count or min size)
    w_chg, _, _ = build_knn_affinity(v_event, k=args.k_neighbors, temp=0.10)
    w_joint = (0.55 * w_geo + 0.45 * w_chg).tocsr()
    # Row-normalize joint graph for downstream Personalized PageRank Label Propagation
    row_sums = np.asarray(w_joint.sum(axis=1)).ravel()
    w_joint = sparse.diags(1.0 / np.clip(row_sums, 1e-8, None)) @ w_joint
    sparse.save_npz(cls_dir / "knn_graph.npz", w_joint.astype(np.float32))

    leiden_fine = cluster_graph_leiden(w_chg, resolution=args.fine_res, seed=SEED)

    # Compute cosine distance of every sample to its fine micro-cluster centroid
    centroid_dists = np.zeros(len(ids), dtype=np.float32)
    for cid in np.unique(leiden_fine):
        m_idx = np.where(leiden_fine == cid)[0]
        centroid = l2_norm(v_event[m_idx].mean(axis=0, keepdims=True))[0]
        centroid_dists[m_idx] = 1.0 - (v_event[m_idx] @ centroid)

    # Cross-backbone structural agreement (Layer 1 Label-Free Validation!)
    cross_metrics: dict[str, float] = {}
    bb_keys = list(per_backbone_pre.keys())
    if len(bb_keys) >= 2:
        bb_labels = {}
        for k in bb_keys:
            wk, _, _ = build_knn_affinity(per_backbone_pre[k], k=args.k_neighbors, temp=0.10)
            bb_labels[k] = cluster_graph_leiden(wk, resolution=args.coarse_res, seed=SEED)
        for i in range(len(bb_keys)):
            for j in range(i + 1, len(bb_keys)):
                k1, k2 = bb_keys[i], bb_keys[j]
                cross_metrics[f"nmi_{k1}_vs_{k2}"] = round(float(normalized_mutual_info_score(bb_labels[k1], bb_labels[k2])), 4)
                cross_metrics[f"ari_{k1}_vs_{k2}"] = round(float(adjusted_rand_score(bb_labels[k1], bb_labels[k2])), 4)

    sil_coarse = float(silhouette_score(v_geo, leiden_coarse, metric="cosine")) if len(np.unique(leiden_coarse)) > 1 else 0.0
    sil_fine = float(silhouette_score(v_event, leiden_fine, metric="cosine")) if len(np.unique(leiden_fine)) > 1 else 0.0

    cluster_df = pd.DataFrame(
        {
            "Id": ids,
            "leiden_coarse": leiden_coarse,
            "leiden_fine": leiden_fine,
            "groupkfold_5": groupkfold_5,
            "centroid_dist": centroid_dists,
        }
    )
    cluster_df.to_parquet(cls_dir / "event_clusters.parquet", index=False)

    # Load physics weak-supervision probs if available to profile every micro-cluster
    phys_probs = None
    phys_pred_dir = cache_dir / "preds" / "exp01_physics_weak"
    if (phys_pred_dir / "probs.npy").exists():
        phys_probs, _ = load_prediction_bundle(phys_pred_dir, expected_ids=ids)

    profile_rows = []
    template_mapping: dict[str, dict[str, object]] = {}
    unique_fine = sorted(np.unique(leiden_fine).tolist(), key=lambda c: -int((leiden_fine == c).sum()))

    for cid in unique_fine:
        m_idx = np.where(leiden_fine == cid)[0]
        mean_dist = float(centroid_dists[m_idx].mean())
        top_phys_cls = "UNKNOWN"
        top_phys_prob = 0.0
        runner_ratio = 1.0
        summary_txt = f"compact={1.0 - mean_dist:.2f}"

        if phys_probs is not None:
            p_mean = phys_probs[m_idx].mean(axis=0)
            ord_c = np.argsort(-p_mean)
            top_phys_cls = CLASSES[int(ord_c[0])]
            top_phys_prob = float(p_mean[ord_c[0]])
            runner_ratio = float(p_mean[ord_c[1]] / (p_mean[ord_c[0]] + 1e-6))
            summary_txt = f"phys={top_phys_cls}({top_phys_prob:.2f}) | r2/r1={runner_ratio:.2f} | compact={1.0 - mean_dist:.2f}"

        rec = {
            "cluster_id": int(cid),
            "size": int(len(m_idx)),
            "mean_centroid_dist": round(mean_dist, 4),
            "top_physics_class": top_phys_cls,
            "top_physics_prob": round(top_phys_prob, 4),
            "physics_runner_ratio": round(runner_ratio, 4),
        }
        if phys_df is not None:
            for col in ("char_dark_ratio", "matte_grey_ash_ratio", "pre_water_ratio", "blue_tarp_delta", "max_cloud_ratio"):
                if col in phys_df.columns:
                    rec[col] = round(float(phys_df.iloc[m_idx][col].mean()), 4)
        profile_rows.append(rec)

        template_mapping[str(cid)] = {
            "class": None,  # Fill strictly per cluster after inspecting centroid contact sheet (FAQ #7)
            "auto_physics_suggestion": top_phys_cls,
            "size": int(len(m_idx)),
            "rationale": "",
        }

        if args.render_sheets and len(profile_rows) <= args.max_sheets:
            render_centroid_sheet(
                cluster_id=int(cid),
                member_indices=m_idx,
                centroid_dists=centroid_dists[m_idx],
                manifest_df=manifest_df,
                dmaps=dmaps,
                phys_summary=summary_txt,
                out_path=sheets_dir / f"cluster_{int(cid):03d}_n{len(m_idx)}.png",
            )

    pd.DataFrame(profile_rows).to_csv(cls_dir / "cluster_profiles.csv", index=False)
    (cls_dir / "cluster_to_class_template.json").write_text(json.dumps(template_mapping, indent=2), encoding="utf-8")

    diag = collect_runtime_provenance(
        {
            "used_pure_vision_models": used_models,
            "n_coarse_clusters": int(len(np.unique(leiden_coarse))),
            "n_fine_clusters": int(len(unique_fine)),
            "silhouette_coarse_cosine": round(sil_coarse, 4),
            "silhouette_fine_cosine": round(sil_fine, 4),
            "cross_backbone_agreement": cross_metrics,
        }
    )
    (cls_dir / "clustering_diagnostics.json").write_text(json.dumps(diag, indent=2), encoding="utf-8")

    print(
        f"[Cluster] Coarse={diag['n_coarse_clusters']} (sil={sil_coarse:.3f}) | "
        f"Fine={diag['n_fine_clusters']} (sil={sil_fine:.3f}) | Cross-backbone={cross_metrics}"
    )
    print(f"[Cluster] Inspect contact sheets in {sheets_dir} and save FAQ #7 dict to {cls_dir / 'cluster_to_class.json'}")


if __name__ == "__main__":
    main()
