#!/usr/bin/env python3
"""Phase 1 Pure-Vision Multi-Backbone Dense Patch-Change Extractor (FAQ #2 Compliant).

Extracts and caches:
- Global L2-normalized pre/post embeddings with optional 4-way Dihedral TTA.
- For ViT backbones (DINOv3-SAT, DINOv3-LVD, DINOv2-Reg4):
  * Dense cosine patch-change maps D(h,w) = 1 - cos(P_pre(h,w), P_post(h,w))
  * Change-weighted damage embedding f_chg = sum(softmax(D/tau) * (P_post - P_pre))
  * Change-weighted damaged-zone post embedding f_post_damaged = sum(softmax(D/tau) * P_post)
  * Spatial damage geometry statistics including radial_concentration_index (Explosion vs Earthquake)

STRICTLY ENFORCES FAQ #2/#3/#4: Pure-vision public models ONLY (zero CLIP/SigLIP/VLM).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from config import (
    PURE_VISION_MODELS,
    SEED,
    PureVisionModelSpec,
    assert_pure_vision_model_id,
    collect_runtime_provenance,
    load_sample_submission,
    resolve_cache_dir,
    resolve_data_dir,
    seed_everything,
)


class PairImageDataset(Dataset):
    def __init__(self, manifest_df: pd.DataFrame, transform) -> None:
        self.pre_paths = manifest_df["pre_path"].tolist()
        self.post_paths = manifest_df["post_path"].tolist()
        self.ids = manifest_df["Id"].tolist()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, idx: int):
        im_pre = Image.open(self.pre_paths[idx]).convert("RGB")
        im_post = Image.open(self.post_paths[idx]).convert("RGB")
        return self.ids[idx], self.transform(im_pre), self.transform(im_post)


def apply_dihedral(x: torch.Tensor, mode: int) -> torch.Tensor:
    if mode == 0:
        return x
    if mode == 1:
        return torch.flip(x, dims=[-1])
    if mode == 2:
        return torch.flip(x, dims=[-2])
    if mode == 3:
        return torch.rot90(x, k=1, dims=[-2, -1])
    raise ValueError(f"Unsupported dihedral mode {mode}")


def invert_dihedral_map(m: torch.Tensor, mode: int) -> torch.Tensor:
    if mode == 0:
        return m
    if mode == 1:
        return torch.flip(m, dims=[-1])
    if mode == 2:
        return torch.flip(m, dims=[-2])
    if mode == 3:
        return torch.rot90(m, k=-1, dims=[-2, -1])
    raise ValueError(f"Unsupported dihedral mode {mode}")


def compute_spatial_change_stats(change_maps: np.ndarray, ids: list[str]) -> pd.DataFrame:
    """Extract spatial geometry & radial blast concentration stats from D(h,w) maps."""
    n, hp, wp = change_maps.shape
    yy, xx = np.meshgrid(np.linspace(0.0, 1.0, hp), np.linspace(0.0, 1.0, wp), indexing="ij")
    rows = []

    for i in range(n):
        d = change_maps[i].astype(np.float32)
        flat = d.ravel()
        mean_v = float(flat.mean())
        std_v = float(flat.std() + 1e-6)
        p90_v = float(np.percentile(flat, 90))
        max_v = float(flat.max())

        peak_idx = int(np.argmax(flat))
        py, px = divmod(peak_idx, wp)
        py_norm = py / max(hp - 1, 1)
        px_norm = px / max(wp - 1, 1)

        # Radial decay from peak change center (high value = localized Explosion epicenter)
        dist = np.sqrt((yy - py_norm) ** 2 + (xx - px_norm) ** 2)
        inner_mask = dist <= 0.25
        outer_mask = dist >= 0.45
        inner_mean = float(d[inner_mask].mean()) if inner_mask.any() else mean_v
        outer_mean = float(d[outer_mask].mean()) if outer_mask.any() else mean_v
        radial_ratio = inner_mean / (outer_mean + 1e-4)

        # Spatial kurtosis (peaked localized hotspot vs uniform spread)
        centered = (flat - mean_v) / std_v
        kurtosis = float(np.mean(centered**4))

        # 2x2 quadrant change distribution entropy (low = localized, high = uniform broad event)
        mh, mw = hp // 2, wp // 2
        quads = np.array(
            [
                d[:mh, :mw].mean(),
                d[:mh, mw:].mean(),
                d[mh:, :mw].mean(),
                d[mh:, mw:].mean(),
            ],
            dtype=np.float64,
        )
        q_prob = np.clip(quads, 1e-6, None)
        q_prob = q_prob / q_prob.sum()
        quad_entropy = float(-(q_prob * np.log(q_prob)).sum() / np.log(4.0))

        rows.append(
            {
                "Id": ids[i],
                "chg_mean": mean_v,
                "chg_std": std_v,
                "chg_p90": p90_v,
                "chg_max": max_v,
                "chg_area_frac_025": float((flat > 0.25).mean()),
                "chg_area_frac_040": float((flat > 0.40).mean()),
                "peak_y": float(py_norm),
                "peak_x": float(px_norm),
                "inner_mean": inner_mean,
                "outer_mean": outer_mean,
                "radial_concentration_index": float(radial_ratio),
                "spatial_kurtosis": kurtosis,
                "quadrant_entropy": quad_entropy,
            }
        )
    return pd.DataFrame(rows)


def load_pure_vision_encoder(spec: PureVisionModelSpec, device: torch.device):
    assert_pure_vision_model_id(spec.model_id)

    if spec.backend == "hf":
        from torchvision import transforms
        from transformers import AutoImageProcessor, AutoModel

        processor = AutoImageProcessor.from_pretrained(spec.model_id)
        mean = getattr(processor, "image_mean", [0.485, 0.456, 0.406])
        std = getattr(processor, "image_std", [0.229, 0.224, 0.225])
        transform = transforms.Compose(
            [
                transforms.Resize((spec.img_size, spec.img_size), interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ]
        )
        model = AutoModel.from_pretrained(spec.model_id).to(device).eval()
        return model, transform

    if spec.backend == "timm":
        import timm
        from timm.data import create_transform, resolve_model_data_config

        model = timm.create_model(spec.model_id, pretrained=True, num_classes=0).to(device).eval()
        data_cfg = resolve_model_data_config(model)
        data_cfg["input_size"] = (3, spec.img_size, spec.img_size)
        transform = create_transform(**data_cfg, is_training=False)
        return model, transform

    raise ValueError(f"Unsupported backend: {spec.backend}")


@torch.no_grad()
def forward_hf_vit(model, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    out = model(pixel_values=x)
    hidden = out.last_hidden_state  # (B, 1 + num_reg + N_patches, D)
    num_reg = int(getattr(model.config, "num_register_tokens", 0) or 0)
    cls_tok = hidden[:, 0, :]
    patch_toks = hidden[:, 1 + num_reg :, :]
    global_feat = 0.5 * F.normalize(cls_tok, dim=-1) + 0.5 * F.normalize(patch_toks.mean(dim=1), dim=-1)
    global_feat = F.normalize(global_feat, dim=-1)
    patch_toks = F.normalize(patch_toks, dim=-1)
    return global_feat, patch_toks


@torch.no_grad()
def extract_for_model(
    spec: PureVisionModelSpec,
    manifest_df: pd.DataFrame,
    out_dir: Path,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    tta_modes: int,
    temp_attn: float,
) -> None:
    print(f"\n[Extract] Loading pure-vision model '{spec.key}' -> {spec.model_id} (backend={spec.backend})")
    model, transform = load_pure_vision_encoder(spec, device)
    dataset = PairImageDataset(manifest_df, transform)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    ids_out: list[str] = []
    pre_list: list[np.ndarray] = []
    post_list: list[np.ndarray] = []
    chg_weighted_list: list[np.ndarray] = []
    post_damaged_list: list[np.ndarray] = []
    change_maps_list: list[np.ndarray] = []

    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    use_amp = device.type == "cuda"

    for batch_ids, x_pre, x_post in tqdm(loader, desc=f"Extracting {spec.key}"):
        x_pre = x_pre.to(device, non_blocking=True)
        x_post = x_post.to(device, non_blocking=True)
        bsz = x_pre.shape[0]

        g_pre_acc = None
        g_post_acc = None
        chg_w_acc = None
        post_dmg_acc = None
        dmap_acc = None

        for mode in range(tta_modes):
            xp = apply_dihedral(x_pre, mode)
            xq = apply_dihedral(x_post, mode)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                if spec.backend == "hf" and spec.has_patch_tokens:
                    gp, pp = forward_hf_vit(model, xp)
                    gq, pq = forward_hf_vit(model, xq)

                    # Dense cosine-change map D(h,w) = 1 - cos(P_pre, P_post)
                    n_patches = pp.shape[1]
                    grid = int(round(math.sqrt(n_patches)))
                    assert grid * grid == n_patches, f"Non-square patch grid: {n_patches}"
                    cos_sim = (pp * pq).sum(dim=-1)  # (B, N)
                    d_flat = (1.0 - cos_sim).clamp(min=0.0, max=2.0)

                    attn = torch.softmax(d_flat / temp_attn, dim=-1).unsqueeze(-1)  # (B, N, 1)
                    chg_w = F.normalize((attn * (pq - pp)).sum(dim=1), dim=-1)
                    post_dmg = F.normalize((attn * pq).sum(dim=1), dim=-1)

                    d_grid = invert_dihedral_map(d_flat.view(bsz, grid, grid), mode)

                    chg_w_acc = chg_w.float() if chg_w_acc is None else chg_w_acc + chg_w.float()
                    post_dmg_acc = post_dmg.float() if post_dmg_acc is None else post_dmg_acc + post_dmg.float()
                    dmap_acc = d_grid.float() if dmap_acc is None else dmap_acc + d_grid.float()
                else:
                    gp = F.normalize(model(xp), dim=-1)
                    gq = F.normalize(model(xq), dim=-1)

            g_pre_acc = gp.float() if g_pre_acc is None else g_pre_acc + gp.float()
            g_post_acc = gq.float() if g_post_acc is None else g_post_acc + gq.float()

        pre_norm = F.normalize(g_pre_acc / tta_modes, dim=-1).cpu().numpy().astype(np.float32)
        post_norm = F.normalize(g_post_acc / tta_modes, dim=-1).cpu().numpy().astype(np.float32)

        ids_out.extend(list(batch_ids))
        pre_list.append(pre_norm)
        post_list.append(post_norm)

        if chg_w_acc is not None:
            chg_weighted_list.append(F.normalize(chg_w_acc / tta_modes, dim=-1).cpu().numpy().astype(np.float32))
            post_damaged_list.append(F.normalize(post_dmg_acc / tta_modes, dim=-1).cpu().numpy().astype(np.float32))
            change_maps_list.append((dmap_acc / tta_modes).cpu().numpy().astype(np.float16))

    assert ids_out == manifest_df["Id"].tolist(), "Extracted IDs drifted from manifest order!"

    pre_arr = np.concatenate(pre_list, axis=0)
    post_arr = np.concatenate(post_list, axis=0)
    assert np.isfinite(pre_arr).all() and np.isfinite(post_arr).all()

    np.save(out_dir / f"{spec.key}_pre.npy", pre_arr)
    np.save(out_dir / f"{spec.key}_post.npy", post_arr)
    np.save(out_dir / "ids.npy", np.array(ids_out, dtype="<U32"))

    extra_meta = {
        "model_key": spec.key,
        "model_id": spec.model_id,
        "backend": spec.backend,
        "img_size": spec.img_size,
        "tta_modes": tta_modes,
        "pretraining_note": spec.pretraining_note,
        "embedding_dim": int(pre_arr.shape[1]),
        "has_patch_tokens": spec.has_patch_tokens,
    }

    if chg_weighted_list:
        chg_arr = np.concatenate(chg_weighted_list, axis=0)
        dmg_arr = np.concatenate(post_damaged_list, axis=0)
        dmaps = np.concatenate(change_maps_list, axis=0)
        np.save(out_dir / f"{spec.key}_chg_weighted.npy", chg_arr)
        np.save(out_dir / f"{spec.key}_post_damaged.npy", dmg_arr)
        np.save(out_dir / f"{spec.key}_change_maps.npy", dmaps)

        patch_stats = compute_spatial_change_stats(dmaps, ids_out)
        patch_stats.to_parquet(out_dir / f"{spec.key}_patch_stats.parquet", index=False)
        extra_meta["patch_grid"] = list(dmaps.shape[1:])

    provenance = collect_runtime_provenance(extra_meta)
    (out_dir / f"provenance_{spec.key}.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(f"[Extract] Saved {spec.key} embeddings {pre_arr.shape} to {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1 Pure-Vision Dense Feature Extraction.")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument(
        "--models",
        nargs="+",
        default=["dinov2_reg4", "convnext_in22k"],
        choices=list(PURE_VISION_MODELS.keys()),
        help="Pure-vision model keys to extract (add dinov3_sat when HF_TOKEN is configured).",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--tta", type=int, default=4, choices=[1, 2, 4], help="Dihedral TTA views (1, 2, or 4).")
    parser.add_argument("--temp-attn", type=float, default=0.15, help="Softmax temperature for change-weighted pooling.")
    args = parser.parse_args()

    seed_everything(SEED)
    data_dir = resolve_data_dir(args.data_dir)
    cache_dir = resolve_cache_dir(args.cache_dir)
    emb_dir = cache_dir / "embeddings"
    emb_dir.mkdir(parents=True, exist_ok=True)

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

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Extract] Running on device: {device}")

    for key in args.models:
        spec = PURE_VISION_MODELS[key]
        try:
            extract_for_model(
                spec=spec,
                manifest_df=manifest_df,
                out_dir=emb_dir,
                device=device,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                tta_modes=args.tta,
                temp_attn=args.temp_attn,
            )
        except Exception as exc:
            if spec.gated:
                print(
                    f"[WARNING] Failed loading gated model '{spec.model_id}': {exc}\n"
                    "          Ensure HF_TOKEN is set and access is approved on Hugging Face, "
                    "or proceed with ungated models (dinov2_reg4, convnext_in22k, swin_in22k)."
                )
            else:
                raise


if __name__ == "__main__":
    main()
