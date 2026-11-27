#!/usr/bin/env python3
"""Phase 3A: 5-Fold Event-Cluster GroupKFold Pure-Vision Siamese Trainer (FAQ #2/#5/#13 Compliant).

- Pure-vision public backbones ONLY (guarded by assert_pure_vision_model_id):
  DINOv3-SAT, DINOv2-Reg4, pure ImageNet ConvNeXt-Large, pure ImageNet Swin-Large.
- Shared-weight Siamese encoder with 5-way change interaction head:
  [f_pre, f_post, f_post - f_pre, |f_post - f_pre|, f_pre * f_post].
- Synchronized spatial augmentations + INDEPENDENT photometric jitter on pre & post (FAQ #13).
- Class-balanced Soft CE + Differentiable Soft Macro-F1 Loss for rare-class recall.
- Strict 5-Fold Event-Cluster GroupKFold (leiden_coarse) + 4-way Dihedral TTA OOF predictions.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import albumentations as A
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from config import (
    CLASSES,
    PURE_VISION_MODELS,
    SEED,
    PureVisionModelSpec,
    assert_pure_vision_model_id,
    resolve_cache_dir,
    save_prediction_bundle,
    seed_everything,
)


class SiamesePairDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        img_size: int,
        is_train: bool = True,
        mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
        std: tuple[float, float, float] = (0.229, 0.224, 0.225),
    ) -> None:
        self.pre_paths = df["pre_path"].tolist()
        self.post_paths = df["post_path"].tolist()
        self.soft_targets = df[[f"soft_{c}" for c in CLASSES]].to_numpy(dtype=np.float32)
        self.weights = df["sample_weight"].to_numpy(dtype=np.float32)
        self.is_train = is_train
        self.mean = np.array(mean, dtype=np.float32).reshape(3, 1, 1)
        self.std = np.array(std, dtype=np.float32).reshape(3, 1, 1)

        if is_train:
            self.spatial = A.Compose(
                [
                    A.RandomResizedCrop(size=(img_size, img_size), scale=(0.78, 1.0), ratio=(0.9, 1.1), p=1.0),
                    A.HorizontalFlip(p=0.5),
                    A.VerticalFlip(p=0.5),
                    A.RandomRotate90(p=0.5),
                ],
                additional_targets={"post": "image"},
            )
            # Independent photometric jitter on pre & post -> invariance to seasonal exposure shifts!
            self.photo = A.Compose(
                [
                    A.RandomBrightnessContrast(brightness_limit=0.14, contrast_limit=0.14, p=0.5),
                    A.RandomGamma(gamma_limit=(88, 112), p=0.3),
                    A.GaussianBlur(blur_limit=(3, 3), p=0.15),
                ]
            )
        else:
            self.spatial = A.Compose(
                [A.Resize(height=img_size, width=img_size)],
                additional_targets={"post": "image"},
            )
            self.photo = None

    def __len__(self) -> int:
        return len(self.pre_paths)

    def _to_tensor(self, img: np.ndarray) -> torch.Tensor:
        x = img.astype(np.float32).transpose(2, 0, 1) / 255.0
        x = (x - self.mean) / self.std
        return torch.from_numpy(x)

    def __getitem__(self, idx: int):
        im0 = np.asarray(Image.open(self.pre_paths[idx]).convert("RGB"))
        im1 = np.asarray(Image.open(self.post_paths[idx]).convert("RGB"))
        aug = self.spatial(image=im0, post=im1)
        im0, im1 = aug["image"], aug["post"]
        if self.photo is not None:
            im0 = self.photo(image=im0)["image"]
            im1 = self.photo(image=im1)["image"]
        return (
            self._to_tensor(im0),
            self._to_tensor(im1),
            torch.from_numpy(self.soft_targets[idx]),
            torch.tensor(self.weights[idx], dtype=torch.float32),
        )


class PureVisionSiameseNet(nn.Module):
    def __init__(self, spec: PureVisionModelSpec, num_classes: int = 6, dropout: float = 0.30) -> None:
        super().__init__()
        assert_pure_vision_model_id(spec.model_id)
        self.spec = spec

        if spec.backend == "hf":
            from transformers import AutoModel

            self.encoder = AutoModel.from_pretrained(spec.model_id)
            feat_dim = int(self.encoder.config.hidden_size)
        elif spec.backend == "timm":
            import timm

            self.encoder = timm.create_model(spec.model_id, pretrained=True, num_classes=0)
            feat_dim = int(self.encoder.num_features)
        else:
            raise ValueError(f"Unsupported backend {spec.backend}")

        self.head = nn.Sequential(
            nn.LayerNorm(feat_dim * 5),
            nn.Dropout(dropout),
            nn.Linear(feat_dim * 5, 512),
            nn.GELU(),
            nn.Dropout(dropout * 0.65),
            nn.Linear(512, num_classes),
        )

    def encode_single(self, x: torch.Tensor) -> torch.Tensor:
        if self.spec.backend == "hf":
            hidden = self.encoder(pixel_values=x).last_hidden_state
            num_reg = int(getattr(self.encoder.config, "num_register_tokens", 0) or 0)
            cls_tok = hidden[:, 0, :]
            patch_mean = hidden[:, 1 + num_reg :, :].mean(dim=1)
            return 0.5 * cls_tok + 0.5 * patch_mean
        return self.encoder(x)

    def forward(self, x_pre: torch.Tensor, x_post: torch.Tensor) -> torch.Tensor:
        f0 = self.encode_single(x_pre)
        f1 = self.encode_single(x_post)
        diff = f1 - f0
        z = torch.cat([f0, f1, diff, diff.abs(), f0 * f1], dim=1)
        return self.head(z)


def combined_macro_f1_loss(
    logits: torch.Tensor,
    soft_targets: torch.Tensor,
    sample_weights: torch.Tensor,
    class_weights: torch.Tensor,
) -> torch.Tensor:
    log_probs = F.log_softmax(logits, dim=-1)
    probs = log_probs.exp()

    # Weighted soft cross-entropy with inverse-sqrt class balance
    ce_per_sample = -(soft_targets * class_weights[None, :] * log_probs).sum(dim=-1)
    ce_loss = (ce_per_sample * sample_weights).sum() / (sample_weights.sum() + 1e-6)

    # Differentiable Soft Macro-F1 Loss across batch
    w = sample_weights[:, None]
    tp = (w * probs * soft_targets).sum(dim=0)
    fp = (w * probs * (1.0 - soft_targets)).sum(dim=0)
    fn = (w * (1.0 - probs) * soft_targets).sum(dim=0)
    soft_f1 = (2.0 * tp + 1e-4) / (2.0 * tp + fp + fn + 1e-4)
    f1_loss = 1.0 - soft_f1.mean()

    return 0.70 * ce_loss + 0.30 * f1_loss


@torch.no_grad()
def predict_tta(model: nn.Module, loader: DataLoader, device: torch.device, use_amp: bool, amp_dtype, tta: int = 4) -> np.ndarray:
    model.eval()
    all_probs = []
    for x0, x1, _, _ in loader:
        x0 = x0.to(device, non_blocking=True)
        x1 = x1.to(device, non_blocking=True)
        prob_acc = None
        for mode in range(tta):
            if mode == 0:
                a0, a1 = x0, x1
            elif mode == 1:
                a0, a1 = torch.flip(x0, dims=[-1]), torch.flip(x1, dims=[-1])
            elif mode == 2:
                a0, a1 = torch.flip(x0, dims=[-2]), torch.flip(x1, dims=[-2])
            else:
                a0, a1 = torch.rot90(x0, 1, dims=[-2, -1]), torch.rot90(x1, 1, dims=[-2, -1])
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                p = torch.softmax(model(a0, a1), dim=-1)
            prob_acc = p.float() if prob_acc is None else prob_acc + p.float()
        all_probs.append((prob_acc / tta).cpu().numpy())
    return np.concatenate(all_probs, axis=0).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3A 5-Fold Event-GroupKFold Pure-Vision Siamese Trainer.")
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--backbone", default="dinov2_reg4", choices=list(PURE_VISION_MODELS.keys()))
    parser.add_argument("--exp-id", default=None, help="Output experiment folder under cache/preds/.")
    parser.add_argument("--pseudo-file", type=Path, default=None, help="Pseudo-label parquet (default: round1_pseudo.parquet).")
    parser.add_argument("--img-size", type=int, default=None, help="Override backbone default resolution.")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr-backbone", type=float, default=1.5e-5)
    parser.add_argument("--lr-head", type=float, default=3e-4)
    parser.add_argument("--freeze-epochs", type=int, default=1, help="Warmup epochs with frozen backbone.")
    parser.add_argument("--tta", type=int, default=4, choices=[1, 2, 4])
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()

    seed_everything(SEED)
    cache_dir = resolve_cache_dir(args.cache_dir)
    spec = PURE_VISION_MODELS[args.backbone]
    assert_pure_vision_model_id(spec.model_id)

    img_size = args.img_size or spec.img_size
    exp_id = args.exp_id or f"exp_siamese_{spec.key}"
    pseudo_path = args.pseudo_file or (cache_dir / "pseudolabels" / "round1_pseudo.parquet")

    manifest_df = pd.read_parquet(cache_dir / "manifest.parquet")[["Id", "pre_path", "post_path"]]
    pseudo_df = pd.read_parquet(pseudo_path)
    df = manifest_df.merge(pseudo_df, on="Id", how="inner")
    assert len(df) == len(manifest_df), "Row count mismatch between manifest and pseudo-labels!"
    ids = df["Id"].tolist()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    oof_probs = np.zeros((len(df), len(CLASSES)), dtype=np.float32)
    fold_scores = []

    for fold in range(5):
        seed_everything(SEED + fold)
        train_mask = (df["groupkfold_5"] != fold) & (df["is_clean_train"])
        val_mask = df["groupkfold_5"] == fold
        eval_mask = val_mask & (df["pseudo_class_idx"] >= 0)

        train_df = df[train_mask].reset_index(drop=True)
        val_df = df[val_mask].reset_index(drop=True)
        print(f"\n[Siamese {spec.key}] Fold {fold} | train_clean={len(train_df)} | val_all={len(val_df)} | val_eval={int(eval_mask.sum())}")

        # Inverse-sqrt class weights from clean training pseudo-labels
        y_tr = train_df["pseudo_class_idx"].to_numpy()
        counts = np.array([max(int((y_tr == c).sum()), 1) for c in range(len(CLASSES))], dtype=np.float32)
        cls_w = np.sqrt(counts.sum() / (len(CLASSES) * counts))
        cls_w = cls_w / cls_w.mean()
        cls_w_t = torch.tensor(cls_w, dtype=torch.float32, device=device)

        train_ds = SiamesePairDataset(train_df, img_size=img_size, is_train=True)
        val_ds = SiamesePairDataset(val_df, img_size=img_size, is_train=False)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True, drop_last=True)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size * 2, shuffle=False, num_workers=args.num_workers, pin_memory=True)

        model = PureVisionSiameseNet(spec, num_classes=len(CLASSES)).to(device)
        optimizer = torch.optim.AdamW(
            [
                {"params": model.encoder.parameters(), "lr": args.lr_backbone, "weight_decay": 1e-2},
                {"params": model.head.parameters(), "lr": args.lr_head, "weight_decay": 1e-2},
            ]
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
        scaler = torch.cuda.amp.GradScaler(enabled=(use_amp and amp_dtype == torch.float16))

        best_f1 = -1.0
        best_val_probs = None
        val_eval_local = df.loc[val_mask, "pseudo_class_idx"].to_numpy()
        has_eval = val_eval_local >= 0

        for epoch in range(args.epochs):
            freeze = epoch < args.freeze_epochs
            for p in model.encoder.parameters():
                p.requires_grad = not freeze

            model.train()
            loss_sum = 0.0
            for x0, x1, y_soft, sw in tqdm(train_loader, desc=f"F{fold} E{epoch + 1}/{args.epochs}", leave=False):
                x0 = x0.to(device, non_blocking=True)
                x1 = x1.to(device, non_blocking=True)
                y_soft = y_soft.to(device, non_blocking=True)
                sw = sw.to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    logits = model(x0, x1)
                    loss = combined_macro_f1_loss(logits, y_soft, sw, cls_w_t)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                loss_sum += float(loss.item())

            scheduler.step()
            val_probs = predict_tta(model, val_loader, device, use_amp, amp_dtype, tta=1)
            f1 = float(f1_score(val_eval_local[has_eval], val_probs[has_eval].argmax(axis=1), average="macro")) if has_eval.any() else 0.0
            print(f"  Epoch {epoch + 1}: train_loss={loss_sum / max(len(train_loader), 1):.4f} | LCO_MacroF1={f1:.4f}")
            if f1 >= best_f1:
                best_f1 = f1
                best_val_probs = val_probs
                best_state = {k: v.cpu() for k, v in model.state_dict().items()}

        # Reload best fold checkpoint and run 4-way Dihedral TTA for final OOF probabilities
        if args.tta > 1:
            model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
            best_val_probs = predict_tta(model, val_loader, device, use_amp, amp_dtype, tta=args.tta)
            best_f1 = float(f1_score(val_eval_local[has_eval], best_val_probs[has_eval].argmax(axis=1), average="macro")) if has_eval.any() else best_f1

        oof_probs[val_mask.to_numpy()] = best_val_probs
        fold_scores.append(round(best_f1, 4))
        print(f"  [Fold {fold} Best TTA LCO Macro F1]: {best_f1:.4f}")

    # Overall Leave-Cluster-Out Macro F1 across all assigned high-purity tiles
    eval_all = df["pseudo_class_idx"].to_numpy() >= 0
    y_true = df["pseudo_class_idx"].to_numpy()[eval_all]
    y_pred = oof_probs[eval_all].argmax(axis=1)
    overall_f1 = float(f1_score(y_true, y_pred, average="macro"))
    per_cls_f1 = f1_score(y_true, y_pred, labels=list(range(len(CLASSES))), average=None, zero_division=0)

    save_prediction_bundle(
        exp_dir=cache_dir / "preds" / exp_id,
        ids=ids,
        probs=oof_probs,
        meta={
            "exp_id": exp_id,
            "model_key": spec.key,
            "model_id": spec.model_id,
            "pretraining_note": spec.pretraining_note,
            "img_size": img_size,
            "epochs": args.epochs,
            "tta": args.tta,
            "fold_lco_macro_f1": fold_scores,
            "overall_lco_macro_f1": round(overall_f1, 4),
            "per_class_lco_f1": {CLASSES[i]: round(float(per_cls_f1[i]), 4) for i in range(len(CLASSES))},
        },
    )
    print(f"\n[Siamese {spec.key}] Overall Leave-Cluster-Out Macro F1 = {overall_f1:.4f}")
    print(f"[Siamese {spec.key}] Per-class LCO F1: {dict(zip(CLASSES, np.round(per_cls_f1, 4)))}")


if __name__ == "__main__":
    main()
