#!/usr/bin/env python3
"""Phase 2A: Unchanged-Patch Illumination Calibration & Domain-Physics Weak Supervision (FAQ #8/#16).

Executes uniformly across all 3,180 pairs with ZERO Id hardcoding and ZERO manual per-sample labels:
1. Calibrates post.jpg to pre.jpg using the lowest-25% change anchor patches (cancels sun/exposure shifts).
2. Computes interpretable physical disaster indicators for all 6 classes:
   - Fire: blackened/charred reflectance drop inside damaged zone + sharp fire-front + severe ExG drop.
   - Volcano: global matte mid-grey/taupe desaturation (excluding bright white clouds!) + ash smoothness.
   - Tsunami: pre-event coastal water presence + shoreline shift + high change bordering water.
   - Hurricane: broad distributed vegetation loss + post-event HSV blue repair tarp spike + inland water.
   - Explosion: high radial_concentration_index + spatial kurtosis of change map (localized blast epicenter).
   - Earthquake: widespread non-radial high-frequency rubble/edge destruction with intact vegetation.
3. Saves cache/features/physics_forensics.parquet and cache/preds/exp01_physics_weak/{probs.npy, meta.json}.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from scipy.special import softmax
from tqdm import tqdm

from config import (
    CLASSES,
    SEED,
    load_sample_submission,
    resolve_cache_dir,
    resolve_data_dir,
    save_prediction_bundle,
    seed_everything,
)


def robust_calibrate_post(pre_rgb: np.ndarray, post_rgb: np.ndarray, unchanged_mask: np.ndarray) -> np.ndarray:
    """Match post RGB median & IQR to pre RGB using ONLY physically unchanged anchor pixels."""
    if unchanged_mask.sum() < 64:
        unchanged_mask = np.ones(pre_rgb.shape[:2], dtype=bool)
    cal = np.empty_like(post_rgb, dtype=np.float32)
    for ch in range(3):
        p0 = pre_rgb[..., ch][unchanged_mask]
        p1 = post_rgb[..., ch][unchanged_mask]
        med0, med1 = float(np.median(p0)), float(np.median(p1))
        iqr0 = float(np.percentile(p0, 75) - np.percentile(p0, 25))
        iqr1 = float(np.percentile(p1, 75) - np.percentile(p1, 25))
        scale = np.clip((iqr0 + 1e-4) / (iqr1 + 1e-4), 0.55, 1.80)
        cal[..., ch] = np.clip((post_rgb[..., ch] - med1) * scale + med0, 0.0, 1.0)
    return cal


def compute_physics_single(args_tuple: tuple[int, str, str, str, np.ndarray | None]) -> dict[str, Any]:
    idx, rid, pre_path, post_path, dmap_patch = args_tuple
    size = 256
    im0 = np.asarray(Image.open(pre_path).convert("RGB").resize((size, size)), dtype=np.float32) / 255.0
    im1_raw = np.asarray(Image.open(post_path).convert("RGB").resize((size, size)), dtype=np.float32) / 255.0

    # Upsample dense ViT patch change map if available; else fallback to normalized pixel structural diff
    if dmap_patch is not None:
        dmap = cv2.resize(dmap_patch.astype(np.float32), (size, size), interpolation=cv2.INTER_CUBIC)
        dmap = np.clip(dmap, 0.0, None)
    else:
        n0 = (im0 - im0.mean(axis=(0, 1), keepdims=True)) / (im0.std(axis=(0, 1), keepdims=True) + 1e-5)
        n1 = (im1_raw - im1_raw.mean(axis=(0, 1), keepdims=True)) / (im1_raw.std(axis=(0, 1), keepdims=True) + 1e-5)
        dmap = np.abs(n1 - n0).mean(axis=-1)

    q25 = float(np.percentile(dmap, 25))
    q75 = float(np.percentile(dmap, 75))
    unchanged_mask = dmap <= q25
    damaged_mask = dmap >= max(q75, float(dmap.mean() + 0.5 * dmap.std()))

    # Step 1: Unchanged-patch illumination calibration
    im1 = robust_calibrate_post(im0, im1_raw, unchanged_mask)

    # Convert calibrated RGB to CIELAB & HSV
    u8_0 = np.clip(im0 * 255.0, 0, 255).astype(np.uint8)
    u8_1 = np.clip(im1 * 255.0, 0, 255).astype(np.uint8)
    lab0 = cv2.cvtColor(u8_0, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab1 = cv2.cvtColor(u8_1, cv2.COLOR_RGB2LAB).astype(np.float32)
    hsv0 = cv2.cvtColor(u8_0, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv1 = cv2.cvtColor(u8_1, cv2.COLOR_RGB2HSV).astype(np.float32)

    # OpenCV LAB scales: L in [0,255] -> [0,100]; a,b centered at 128
    L0 = lab0[..., 0] * (100.0 / 255.0)
    L1 = lab1[..., 0] * (100.0 / 255.0)
    chroma0 = np.sqrt((lab0[..., 1] - 128.0) ** 2 + (lab0[..., 2] - 128.0) ** 2)
    chroma1 = np.sqrt((lab1[..., 1] - 128.0) ** 2 + (lab1[..., 2] - 128.0) ** 2)

    # Cloud/haze confounder mask (opaque bright white pixels)
    cloud0 = (L0 > 85.0) & (chroma0 < 9.0)
    cloud1 = (L1 > 85.0) & (chroma1 < 9.0)
    clear_mask = ~(cloud0 | cloud1)
    dmg_clear = damaged_mask & clear_mask
    if dmg_clear.sum() < 32:
        dmg_clear = damaged_mask

    # Vegetation index (Excess Greenness)
    exg0 = 2.0 * im0[..., 1] - im0[..., 0] - im0[..., 2]
    exg1 = 2.0 * im1[..., 1] - im1[..., 0] - im1[..., 2]
    delta_exg = exg1 - exg0
    veg_pre_mask = (exg0 > 0.06) & clear_mask

    # 1. Fire indicators: charred darkening + severe vegetation loss + crisp dark burn boundary
    delta_L = L1 - L0
    delta_L_dmg = float(delta_L[dmg_clear].mean())
    char_mask = (L1 < 30.0) & (delta_L < -10.0) & (chroma1 < 22.0) & clear_mask
    char_dark_ratio = float(char_mask.mean())
    char_in_dmg = float(char_mask[dmg_clear].mean())
    delta_exg_mean = float(delta_exg[clear_mask].mean()) if clear_mask.any() else 0.0
    delta_exg_dmg = float(delta_exg[dmg_clear].mean())

    # 2. Volcano indicators: global matte mid-grey/taupe tephra desaturation (excluding bright clouds!)
    delta_chroma_global = float((chroma1 - chroma0)[clear_mask].mean()) if clear_mask.any() else 0.0
    matte_ash_mask = (L1 >= 28.0) & (L1 <= 74.0) & (chroma1 < 11.0) & ((chroma0 - chroma1) > 4.0) & clear_mask
    matte_grey_ash_ratio = float(matte_ash_mask.mean())
    ash_smoothness = float(1.0 / (chroma1[dmg_clear].std() + 1.0))

    # 3. Tsunami / Coastal indicators: contiguous dark-blue/teal water body + high change bordering water
    # OpenCV Hue in [0,180]; blue/teal water sits roughly in [85, 132] with low-to-mid luminance
    water0 = ((hsv0[..., 0] >= 82) & (hsv0[..., 0] <= 135) & (hsv0[..., 2] < 165) & (im0[..., 2] >= im0[..., 0])) | (
        (L0 < 26.0) & (im0[..., 2] > im0[..., 0] + 0.02)
    )
    water1 = ((hsv1[..., 0] >= 82) & (hsv1[..., 0] <= 135) & (hsv1[..., 2] < 165) & (im1[..., 2] >= im1[..., 0])) | (
        (L1 < 26.0) & (im1[..., 2] > im1[..., 0] + 0.02)
    )
    water0_u8 = water0.astype(np.uint8)
    # Keep large contiguous water regions (>2% of image) as coastline proxy
    num_lbl, lbl_map, stats, _ = cv2.connectedComponentsWithStats(water0_u8, connectivity=8)
    large_water0 = np.zeros_like(water0_u8)
    for k in range(1, num_lbl):
        if stats[k, cv2.CC_STAT_AREA] >= int(0.02 * size * size):
            large_water0[lbl_map == k] = 1
    coastal_band = cv2.dilate(large_water0, np.ones((35, 35), np.uint8)) - large_water0
    coastal_band_bool = coastal_band > 0
    inland_bool = (large_water0 == 0) & (~coastal_band_bool)

    pre_water_ratio = float(large_water0.mean())
    water_delta = float(water1.mean() - water0.mean())
    if coastal_band_bool.sum() > 64 and inland_bool.sum() > 64:
        coastal_damage_ratio = float(dmap[coastal_band_bool].mean() / (dmap[inland_bool].mean() + 1e-4))
    else:
        coastal_damage_ratio = 0.0
    shoreline_shift = float(np.abs(water1.astype(np.float32) - water0.astype(np.float32)).mean())

    # 4. Hurricane indicators: distributed canopy thinning + HSV blue repair tarps + scattered standing water
    blue_tarp0 = (hsv0[..., 0] >= 96) & (hsv0[..., 0] <= 125) & (hsv0[..., 1] > 115) & (hsv0[..., 2] > 95)
    blue_tarp1 = (hsv1[..., 0] >= 96) & (hsv1[..., 0] <= 125) & (hsv1[..., 1] > 115) & (hsv1[..., 2] > 95)
    blue_tarp_post_ratio = float(blue_tarp1.mean())
    blue_tarp_delta = float(blue_tarp1.mean() - blue_tarp0.mean())
    veg_pre_frac = float(veg_pre_mask.mean())
    distributed_canopy_loss = float((-delta_exg[veg_pre_mask]).clip(0, None).mean()) if veg_pre_mask.sum() > 64 else 0.0

    # 5. Explosion vs Earthquake structural indicators: high-freq rubble edge delta + spatial radial concentration
    gray0 = cv2.cvtColor(u8_0, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gray1 = cv2.cvtColor(u8_1, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    edge0 = np.abs(cv2.Laplacian(gray0, cv2.CV_32F, ksize=3))
    edge1 = np.abs(cv2.Laplacian(gray1, cv2.CV_32F, ksize=3))
    edge_energy_delta = float((edge1 - edge0)[dmg_clear].mean())
    edge_ratio_dmg = float((edge1[dmg_clear].mean() + 1e-4) / (edge0[dmg_clear].mean() + 1e-4))

    # 4x4 grid Gini / spatial peakness on dmap (computed even if ViT patch_stats not passed)
    grid4 = cv2.resize(dmap, (4, 4), interpolation=cv2.INTER_AREA).ravel()
    grid4_pos = np.clip(grid4, 1e-6, None)
    grid4_peak_ratio = float(grid4_pos.max() / (grid4_pos.mean() + 1e-6))
    grid4_std_ratio = float(grid4_pos.std() / (grid4_pos.mean() + 1e-6))

    return {
        "Id": rid,
        "delta_L_dmg": delta_L_dmg,
        "char_dark_ratio": char_dark_ratio,
        "char_in_dmg": char_in_dmg,
        "delta_exg_mean": delta_exg_mean,
        "delta_exg_dmg": delta_exg_dmg,
        "veg_pre_frac": veg_pre_frac,
        "delta_chroma_global": delta_chroma_global,
        "matte_grey_ash_ratio": matte_grey_ash_ratio,
        "ash_smoothness": ash_smoothness,
        "pre_water_ratio": pre_water_ratio,
        "water_delta": water_delta,
        "coastal_damage_ratio": coastal_damage_ratio,
        "shoreline_shift": shoreline_shift,
        "blue_tarp_post_ratio": blue_tarp_post_ratio,
        "blue_tarp_delta": blue_tarp_delta,
        "distributed_canopy_loss": distributed_canopy_loss,
        "edge_energy_delta": edge_energy_delta,
        "edge_ratio_dmg": edge_ratio_dmg,
        "dmap_mean": float(dmap.mean()),
        "dmap_p95": float(np.percentile(dmap, 95)),
        "grid4_peak_ratio": grid4_peak_ratio,
        "grid4_std_ratio": grid4_std_ratio,
        "bright_cloud_ratio_pre": float(cloud0.mean()),
        "bright_cloud_ratio_post": float(cloud1.mean()),
        "max_cloud_ratio": float(max(cloud0.mean(), cloud1.mean())),
    }


def robust_z(series: pd.Series) -> np.ndarray:
    x = series.to_numpy(dtype=np.float64)
    med = np.median(x)
    mad = np.median(np.abs(x - med)) * 1.4826
    scale = mad if mad > 1e-5 else (np.std(x) + 1e-5)
    return np.clip((x - med) / scale, -4.0, 4.0)


def score_physics_weak_supervision(df: pd.DataFrame) -> np.ndarray:
    """Transparent, automated FAQ #8/#16 physical rule scoring across all 3,180 samples.

    Canonical class order:
      0: Earthquake, 1: Explosion, 2: Fire, 3: Hurricane, 4: Tsunami, 5: Volcano
    """
    z_char = robust_z(df["char_dark_ratio"]) + 0.8 * robust_z(df["char_in_dmg"]) - 0.7 * robust_z(df["delta_L_dmg"])
    z_veg_drop = -robust_z(df["delta_exg_dmg"]) + 0.6 * robust_z(df["distributed_canopy_loss"])
    z_ash = robust_z(df["matte_grey_ash_ratio"]) - 0.8 * robust_z(df["delta_chroma_global"]) + 0.4 * robust_z(df["ash_smoothness"])
    z_coast = 0.9 * robust_z(df["pre_water_ratio"]) + 0.9 * robust_z(df["coastal_damage_ratio"]) + 0.6 * robust_z(df["shoreline_shift"])
    z_tarp = robust_z(df["blue_tarp_delta"]) + 0.5 * robust_z(df["blue_tarp_post_ratio"])
    z_rubble = robust_z(df["edge_energy_delta"]) + 0.5 * robust_z(df["dmap_mean"])

    if "radial_concentration_index" in df.columns:
        z_radial = 1.0 * robust_z(df["radial_concentration_index"]) + 0.7 * robust_z(df["spatial_kurtosis"]) - 0.5 * robust_z(df["quadrant_entropy"])
    else:
        z_radial = 1.0 * robust_z(df["grid4_peak_ratio"]) + 0.7 * robust_z(df["grid4_std_ratio"])

    z_cloud = np.clip(robust_z(df["max_cloud_ratio"]), 0.0, 4.0)

    logits = np.zeros((len(df), len(CLASSES)), dtype=np.float64)
    # 0: Earthquake -> broad structural rubble, non-radial, low char/ash/coastal, intact canopy
    logits[:, 0] = 0.9 * z_rubble - 0.55 * z_radial - 0.50 * z_char - 0.45 * z_ash - 0.45 * z_coast - 0.35 * z_veg_drop
    # 1: Explosion -> sharp radial blast concentration + localized rubble, non-coastal, non-wildfire
    logits[:, 1] = 1.15 * z_radial + 0.55 * z_rubble - 0.40 * z_coast - 0.35 * z_ash - 0.30 * z_veg_drop
    # 2: Fire -> charred dark burn scar + strong vegetation collapse, non-coastal
    logits[:, 2] = 1.10 * z_char + 0.70 * z_veg_drop - 0.45 * z_coast - 0.30 * z_ash
    # 3: Hurricane -> distributed vegetation canopy loss + blue repair tarps + inland water
    logits[:, 3] = 0.85 * z_veg_drop + 0.90 * z_tarp + 0.35 * robust_z(df["water_delta"]) - 0.55 * z_char - 0.40 * z_ash
    # 4: Tsunami -> coastal water presence + coastal-band scouring + shoreline shift
    logits[:, 4] = 1.25 * z_coast - 0.45 * z_char - 0.35 * z_ash
    # 5: Volcano -> uniform matte grey ash desaturation (penalize bright cloud artifacts!)
    logits[:, 5] = 1.15 * z_ash - 0.55 * z_cloud - 0.40 * z_coast - 0.25 * z_tarp

    # Smooth temperature so weak-supervision probabilities remain calibrated (never overconfident)
    probs = softmax(logits / 1.8, axis=1).astype(np.float32)
    return probs


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2A Domain-Physics Weak Supervision Engine.")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--patch-model", default="dinov3_sat", help="Preferred ViT key for dense change maps (fallback: dinov2_reg4).")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    seed_everything(SEED)
    data_dir = resolve_data_dir(args.data_dir)
    cache_dir = resolve_cache_dir(args.cache_dir)
    feat_dir = cache_dir / "features"
    feat_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = cache_dir / "manifest.parquet"
    if manifest_path.exists():
        manifest_df = pd.read_parquet(manifest_path)
    else:
        sample_df = load_sample_submission(data_dir)
        fenomena = data_dir / "Fenomena"
        manifest_df = pd.DataFrame(
            {
                "Id": sample_df["Id"].tolist(),
                "pre_path": [str(fenomena / rid / "pre.jpg") for rid in sample_df["Id"]],
                "post_path": [str(fenomena / rid / "post.jpg") for rid in sample_df["Id"]],
            }
        )

    ids = manifest_df["Id"].tolist()

    # Load dense ViT patch change maps if extracted in Phase 1
    dmaps: np.ndarray | None = None
    patch_stats_df: pd.DataFrame | None = None
    used_patch_source = "pixel_fallback"
    for cand in (args.patch_model, "dinov3_sat", "dinov2_reg4", "dinov3_lvd", "dinov2_base_reg4"):
        p_map = cache_dir / "embeddings" / f"{cand}_change_maps.npy"
        p_stat = cache_dir / "embeddings" / f"{cand}_patch_stats.parquet"
        if p_map.exists():
            dmaps = np.load(p_map)
            used_patch_source = cand
            if p_stat.exists():
                patch_stats_df = pd.read_parquet(p_stat)
            break

    print(f"[Physics] Computing illumination-calibrated physical indicators (change-map source: {used_patch_source}) ...")
    tasks = [
        (i, row["Id"], row["pre_path"], row["post_path"], dmaps[i] if dmaps is not None else None)
        for i, (_, row) in enumerate(manifest_df.iterrows())
    ]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        records = list(tqdm(pool.map(compute_physics_single, tasks), total=len(tasks)))

    phys_df = pd.DataFrame(records)
    if patch_stats_df is not None:
        phys_df = phys_df.merge(patch_stats_df, on="Id", how="left")
    assert phys_df["Id"].tolist() == ids, "Physics DataFrame ID alignment broken!"

    phys_df.to_parquet(feat_dir / "physics_forensics.parquet", index=False)

    probs = score_physics_weak_supervision(phys_df)
    save_prediction_bundle(
        exp_dir=cache_dir / "preds" / "exp01_physics_weak",
        ids=ids,
        probs=probs,
        meta={
            "exp_id": "exp01_physics_weak",
            "method": "FAQ #8/#16 Automated Domain-Physics Weak Supervision (unchanged-patch calibrated)",
            "change_map_source": used_patch_source,
        },
    )
    preds = [CLASSES[i] for i in probs.argmax(axis=1)]
    counts = {c: preds.count(c) for c in CLASSES}
    print(f"[Physics] Saved physics_forensics.parquet ({phys_df.shape}) and exp01_physics_weak.")
    print(f"[Physics] Automated weak-supervision argmax counts: {counts}")


if __name__ == "__main__":
    main()
