#!/usr/bin/env python3
"""Phase 0 EDA & Dataset Integrity Audit for Task-2 Datavidia 11.0 (FAQ #9 Compliant).

Audits all 3,180 pre/post aerial image pairs in Fenomena/:
- Verifies file integrity, resolution/channel consistency, size mismatches, file-size ratios.
- Extracts quick exploratory statistics (brightness, ExG vegetation delta, pixel diff, cloud proxy).
- Saves cache/manifest.parquet, cache/eda/eda_summary.json, cache/eda/eda_report.md,
  distribution plots, and unlabeled visual EDA grids (zero per-sample labels recorded).
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from config import (
    SEED,
    collect_runtime_provenance,
    load_sample_submission,
    resolve_cache_dir,
    resolve_data_dir,
    seed_everything,
)


def audit_single_pair(item: tuple[str, Path]) -> dict[str, Any]:
    rid, fenomena_dir = item
    folder = fenomena_dir / rid
    pre_path = folder / "pre.jpg"
    post_path = folder / "post.jpg"

    rec: dict[str, Any] = {
        "Id": rid,
        "pre_path": str(pre_path),
        "post_path": str(post_path),
        "pre_exists": pre_path.exists(),
        "post_exists": post_path.exists(),
        "corrupt": False,
        "w_pre": 0,
        "h_pre": 0,
        "w_post": 0,
        "h_post": 0,
        "mode_pre": "",
        "mode_post": "",
        "bytes_pre": pre_path.stat().st_size if pre_path.exists() else 0,
        "bytes_post": post_path.stat().st_size if post_path.exists() else 0,
    }
    if not (rec["pre_exists"] and rec["post_exists"]):
        rec["corrupt"] = True
        return rec

    try:
        with Image.open(pre_path) as im_pre, Image.open(post_path) as im_post:
            rec["w_pre"], rec["h_pre"] = im_pre.size
            rec["w_post"], rec["h_post"] = im_post.size
            rec["mode_pre"] = im_pre.mode
            rec["mode_post"] = im_post.mode

            arr_pre = np.asarray(im_pre.convert("RGB").resize((256, 256)), dtype=np.float32) / 255.0
            arr_post = np.asarray(im_post.convert("RGB").resize((256, 256)), dtype=np.float32) / 255.0
    except Exception:
        rec["corrupt"] = True
        return rec

    rec["size_mismatch"] = (rec["w_pre"] != rec["w_post"]) or (rec["h_pre"] != rec["h_post"])
    rec["aspect_ratio"] = rec["w_pre"] / max(rec["h_pre"], 1)
    rec["bytes_ratio"] = rec["bytes_post"] / max(rec["bytes_pre"], 1)

    # Quick exploratory photometric & change stats
    r0, g0, b0 = arr_pre[..., 0], arr_pre[..., 1], arr_pre[..., 2]
    r1, g1, b1 = arr_post[..., 0], arr_post[..., 1], arr_post[..., 2]

    lum_pre = 0.299 * r0 + 0.587 * g0 + 0.114 * b0
    lum_post = 0.299 * r1 + 0.587 * g1 + 0.114 * b1
    exg_pre = 2.0 * g0 - r0 - b0
    exg_post = 2.0 * g1 - r1 - b1

    rec["lum_pre_mean"] = float(lum_pre.mean())
    rec["lum_post_mean"] = float(lum_post.mean())
    rec["lum_delta"] = float(lum_post.mean() - lum_pre.mean())
    rec["exg_pre_mean"] = float(exg_pre.mean())
    rec["exg_post_mean"] = float(exg_post.mean())
    rec["exg_delta"] = float(exg_post.mean() - exg_pre.mean())

    # Robust z-normalized absolute diff so global brightness shift does not dominate EDA diff
    norm_post = (arr_post - arr_post.mean(axis=(0, 1), keepdims=True)) / (
        arr_post.std(axis=(0, 1), keepdims=True) + 1e-5
    )
    norm_pre = (arr_pre - arr_pre.mean(axis=(0, 1), keepdims=True)) / (
        arr_pre.std(axis=(0, 1), keepdims=True) + 1e-5
    )
    diff_map = np.abs(norm_post - norm_pre).mean(axis=-1)
    rec["norm_diff_mean"] = float(diff_map.mean())
    rec["norm_diff_p95"] = float(np.percentile(diff_map, 95))

    # Bright white opaque cloud proxy (high luminance + very low RGB channel spread)
    spread_pre = arr_pre.max(axis=-1) - arr_pre.min(axis=-1)
    spread_post = arr_post.max(axis=-1) - arr_post.min(axis=-1)
    rec["cloud_proxy_pre"] = float(((lum_pre > 0.85) & (spread_pre < 0.08)).mean())
    rec["cloud_proxy_post"] = float(((lum_post > 0.85) & (spread_post < 0.08)).mean())

    # Dark blue/teal water proxy in pre image
    rec["water_proxy_pre"] = float(((b0 > r0 + 0.03) & (lum_pre < 0.45)).mean())

    return rec


def render_pair_grid(df_subset: pd.DataFrame, out_path: Path, title: str, ncols: int = 4) -> None:
    n = len(df_subset)
    if n == 0:
        return
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 5.2, nrows * 2.2), squeeze=False)
    fig.suptitle(title, fontsize=13, fontweight="bold")

    for idx, (_, row) in enumerate(df_subset.iterrows()):
        ax = axes[idx // ncols][idx % ncols]
        try:
            im0 = np.asarray(Image.open(row["pre_path"]).convert("RGB").resize((224, 224)))
            im1 = np.asarray(Image.open(row["post_path"]).convert("RGB").resize((224, 224)))
            diff = np.abs(im1.astype(np.float32) - im0.astype(np.float32)).mean(axis=-1)
            diff_u8 = np.clip((diff / (np.percentile(diff, 99) + 1e-5)) * 255.0, 0, 255).astype(np.uint8)
            heat = cv2.cvtColor(cv2.applyColorMap(diff_u8, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
            panel = np.concatenate([im0, im1, heat], axis=1)
            ax.imshow(panel)
            ax.set_title(
                f"{row['Id']} | {row['w_pre']}x{row['h_pre']} | dExG={row['exg_delta']:+.2f} | cld={row['cloud_proxy_post']:.2f}",
                fontsize=7.5,
            )
        except Exception as exc:
            ax.text(0.5, 0.5, f"Error: {exc}", ha="center", va="center", fontsize=8)
        ax.axis("off")

    for idx in range(n, nrows * ncols):
        axes[idx // ncols][idx % ncols].axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def plot_eda_distributions(df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fig.suptitle("Task-2 Datavidia 11.0 - Phase 0 Exploratory Distributions (3,180 Pairs)", fontsize=13, fontweight="bold")

    res_counts = (df["w_pre"].astype(str) + "x" + df["h_pre"].astype(str)).value_counts().head(10)
    axes[0, 0].barh(res_counts.index[::-1], res_counts.values[::-1], color="#2a6f97")
    axes[0, 0].set_title("Top Image Resolutions (pre.jpg)")

    axes[0, 1].hist(df["lum_delta"], bins=50, color="#468faf", edgecolor="none")
    axes[0, 1].axvline(0, color="red", linestyle="--", linewidth=1)
    axes[0, 1].set_title("Luminance Shift (post - pre)")

    axes[0, 2].hist(df["exg_delta"], bins=50, color="#2d6a4f", edgecolor="none")
    axes[0, 2].axvline(0, color="red", linestyle="--", linewidth=1)
    axes[0, 2].set_title("Vegetation ExG Shift (post - pre)")

    axes[1, 0].hist(df["norm_diff_mean"], bins=50, color="#e76f51", edgecolor="none")
    axes[1, 0].set_title("Normalized Structural Diff Mean")

    axes[1, 1].hist(np.maximum(df["cloud_proxy_pre"], df["cloud_proxy_post"]), bins=50, color="#6c757d", edgecolor="none")
    axes[1, 1].set_title("Max Cloud Proxy Ratio (pre/post)")

    axes[1, 2].hist(df["water_proxy_pre"], bins=50, color="#0077b6", edgecolor="none")
    axes[1, 2].set_title("Pre-Event Coastal/Water Proxy Ratio")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 0 EDA and Integrity Audit for Task-2 Datavidia 11.0.")
    parser.add_argument("--data-dir", type=Path, default=None, help="Competition data dir with Fenomena/ and sample_submission.csv.")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Cache output directory (default: cache/).")
    parser.add_argument("--workers", type=int, default=8, help="Parallel IO worker threads.")
    args = parser.parse_args()

    seed_everything(SEED)
    data_dir = resolve_data_dir(args.data_dir)
    cache_dir = resolve_cache_dir(args.cache_dir)
    eda_dir = cache_dir / "eda"
    eda_dir.mkdir(parents=True, exist_ok=True)

    sample_df = load_sample_submission(data_dir)
    ids = sample_df["Id"].tolist()
    fenomena_dir = data_dir / "Fenomena"
    if not fenomena_dir.exists():
        raise FileNotFoundError(f"Fenomena directory not found at {fenomena_dir}")

    print(f"[EDA] Auditing {len(ids)} image pairs from {fenomena_dir} ...")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        records = list(tqdm(pool.map(audit_single_pair, [(rid, fenomena_dir) for rid in ids]), total=len(ids)))

    manifest = pd.DataFrame(records)
    assert manifest["Id"].tolist() == ids, "Manifest ID order drifted from sample_submission.csv!"
    manifest.to_parquet(cache_dir / "manifest.parquet", index=False)

    valid = manifest[~manifest["corrupt"]]
    res_dist = (valid["w_pre"].astype(str) + "x" + valid["h_pre"].astype(str)).value_counts().to_dict()
    summary = collect_runtime_provenance(
        {
            "total_pairs": int(len(manifest)),
            "corrupt_or_missing_pairs": int(manifest["corrupt"].sum()),
            "size_mismatches": int(valid["size_mismatch"].sum()),
            "unique_resolutions": int(len(res_dist)),
            "top_resolutions": dict(list(res_dist.items())[:10]),
            "non_rgb_pre": int((valid["mode_pre"] != "RGB").sum()),
            "non_rgb_post": int((valid["mode_post"] != "RGB").sum()),
            "high_cloud_pairs_gt_025": int((np.maximum(valid["cloud_proxy_pre"], valid["cloud_proxy_post"]) > 0.25).sum()),
            "strong_darkening_pairs": int((valid["lum_delta"] < -0.10).sum()),
            "strong_veg_loss_pairs": int((valid["exg_delta"] < -0.10).sum()),
            "coastal_candidate_pairs": int((valid["water_proxy_pre"] > 0.15).sum()),
            "norm_diff_quantiles": {
                f"q{q}": round(float(np.percentile(valid["norm_diff_mean"], q)), 4) for q in (5, 25, 50, 75, 95)
            },
        }
    )
    (eda_dir / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Save concise Markdown report for quick review & Write-Up 1 EDA notes
    report_lines = [
        "# Phase 0 EDA Audit Report - Task-2 Datavidia 11.0",
        "",
        f"- **Total Pairs Audited**: {summary['total_pairs']}",
        f"- **Corrupt / Missing Pairs**: {summary['corrupt_or_missing_pairs']}",
        f"- **Pre/Post Dimension Mismatches**: {summary['size_mismatches']}",
        f"- **Unique Resolutions**: {summary['unique_resolutions']} (Top: `{summary['top_resolutions']}`)",
        f"- **High-Cloud Candidate Pairs (>25% bright opaque pixels)**: {summary['high_cloud_pairs_gt_025']}",
        f"- **Strong Darkening Pairs (`lum_delta < -0.10`, Fire candidates)**: {summary['strong_darkening_pairs']}",
        f"- **Strong Vegetation Drop Pairs (`exg_delta < -0.10`, Fire/Hurricane candidates)**: {summary['strong_veg_loss_pairs']}",
        f"- **Coastal Water Candidate Pairs (`water_proxy_pre > 0.15`, Tsunami/Hurricane candidates)**: {summary['coastal_candidate_pairs']}",
        f"- **Normalized Diff Quantiles**: `{summary['norm_diff_quantiles']}`",
        "",
        "Generated artifacts: `cache/manifest.parquet`, `cache/eda/eda_overview_plots.png`, "
        "`cache/eda/eda_random_grid.png`, `cache/eda/eda_extreme_shifts_grid.png`.",
    ]
    (eda_dir / "eda_report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    if len(valid) > 0:
        plot_eda_distributions(valid, eda_dir / "eda_overview_plots.png")
        rng = np.random.default_rng(SEED)
        rand_idx = rng.choice(len(valid), size=min(16, len(valid)), replace=False)
        render_pair_grid(
            valid.iloc[rand_idx],
            eda_dir / "eda_random_grid.png",
            "Visual EDA (FAQ #9): 16 Random Pairs (PRE | POST | Raw Diff Heatmap)",
        )
        extreme = pd.concat(
            [
                valid.nsmallest(4, "lum_delta"),
                valid.nsmallest(4, "exg_delta"),
                valid.nlargest(4, "water_proxy_pre"),
                valid.nlargest(4, "norm_diff_p95"),
            ]
        ).drop_duplicates(subset=["Id"])
        render_pair_grid(
            extreme.head(16),
            eda_dir / "eda_extreme_shifts_grid.png",
            "Visual EDA (FAQ #9): Extreme Physical Shifts (Darkening / Veg Drop / Coastal / High Diff)",
        )

    print(f"[EDA] Done. Corrupt={summary['corrupt_or_missing_pairs']}, Resolutions={summary['unique_resolutions']}")
    print(f"[EDA] Report written to {eda_dir / 'eda_report.md'}")


if __name__ == "__main__":
    main()
