"""Central configuration, compliance firewall, and IO contracts for Task-2 Datavidia 11.0."""

from __future__ import annotations

import json
import os
import platform
import random
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SEED = 42
EXPECTED_ROWS = 3180

# Canonical alphabetical class order across ALL (3180, 6) probability matrices
CLASSES: tuple[str, ...] = (
    "Earthquake",  # 0
    "Explosion",   # 1
    "Fire",        # 2
    "Hurricane",   # 3
    "Tsunami",     # 4
    "Volcano",     # 5
)
CLASS_TO_IDX: dict[str, int] = {c: i for i, c in enumerate(CLASSES)}
IDX_TO_CLASS: dict[int, str] = {i: c for i, c in enumerate(CLASSES)}

# FAQ #3/#4/#15 Compliance Firewall: banned model/weight substrings
BANNED_MODEL_SUBSTRINGS: tuple[str, ...] = (
    "clip",
    "siglip",
    "laion",
    "openai",
    "dfn",
    "metaclip",
    "merged2b",
    "qwen",
    "internvl",
    "llava",
    "gemini",
    "claude",
    "gpt",
    "remoteclip",
    "georsclip",
    "skyclip",
)


@dataclass(frozen=True)
class PureVisionModelSpec:
    key: str
    backend: str  # "hf" or "timm"
    model_id: str
    img_size: int
    has_patch_tokens: bool
    pretraining_note: str
    gated: bool = False


# Verified 100% Pure-Vision Model Registry (FAQ #2 compliant: zero text/prompt pretraining)
PURE_VISION_MODELS: dict[str, PureVisionModelSpec] = {
    "dinov3_sat": PureVisionModelSpec(
        key="dinov3_sat",
        backend="hf",
        model_id="facebook/dinov3-vitl16-pretrain-sat493m",
        img_size=384,
        has_patch_tokens=True,
        pretraining_note="Pure-vision SSL on SAT-493M satellite imagery (explicitly approved in FAQ #2)",
        gated=True,
    ),
    "dinov3_lvd": PureVisionModelSpec(
        key="dinov3_lvd",
        backend="hf",
        model_id="facebook/dinov3-vitl16-pretrain-lvd1689m",
        img_size=384,
        has_patch_tokens=True,
        pretraining_note="Pure-vision SSL on LVD-1689M natural imagery (zero text)",
        gated=True,
    ),
    "dinov2_reg4": PureVisionModelSpec(
        key="dinov2_reg4",
        backend="hf",
        model_id="facebook/dinov2-with-registers-large",
        img_size=336,
        has_patch_tokens=True,
        pretraining_note="Pure-vision SSL on LVD-142M with register tokens (ungated, zero text)",
        gated=False,
    ),
    "dinov2_base_reg4": PureVisionModelSpec(
        key="dinov2_base_reg4",
        backend="hf",
        model_id="facebook/dinov2-with-registers-base",
        img_size=336,
        has_patch_tokens=True,
        pretraining_note="Pure-vision SSL on LVD-142M base variant with registers (ungated, zero text)",
        gated=False,
    ),
    "convnext_in22k": PureVisionModelSpec(
        key="convnext_in22k",
        backend="timm",
        model_id="convnext_large.fb_in22k_ft_in1k_384",
        img_size=384,
        has_patch_tokens=False,
        pretraining_note="Pure-vision supervised ImageNet-22k -> ImageNet-1k CNN (zero text/CLIP)",
        gated=False,
    ),
    "swin_in22k": PureVisionModelSpec(
        key="swin_in22k",
        backend="timm",
        model_id="swin_large_patch4_window12_384.ms_in22k_ft_in1k",
        img_size=384,
        has_patch_tokens=False,
        pretraining_note="Pure-vision supervised ImageNet-22k -> ImageNet-1k hierarchical ViT (zero text)",
        gated=False,
    ),
}


def assert_pure_vision_model_id(model_id: str) -> None:
    """Block any model or weight tag associated with text/CLIP/VLM pretraining (FAQ #2/#3/#4)."""
    lowered = model_id.lower()
    for banned in BANNED_MODEL_SUBSTRINGS:
        if banned in lowered:
            raise ValueError(
                f"FAQ COMPLIANCE VIOLATION: Model '{model_id}' matched banned substring '{banned}'. "
                "Only pure-vision models without text/prompt pretraining are allowed (FAQ #2/#3/#4)."
            )


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def resolve_data_dir(cli_data_dir: str | Path | None = None) -> Path:
    """Resolve competition data root containing Fenomena/ and sample_submission.csv."""
    if cli_data_dir is not None:
        return Path(cli_data_dir)
    candidates = [
        Path("/kaggle/input/task-2-datavidia-11-0"),
        Path("/kaggle/input/competitions/task-2-datavidia-11-0"),
        Path("/content/data"),
        Path("data"),
        Path("."),
    ]
    for path in candidates:
        if (path / "sample_submission.csv").exists() or (path / "Fenomena").exists():
            return path
    return Path("data")


def resolve_cache_dir(cli_cache_dir: str | Path | None = None) -> Path:
    path = Path(cli_cache_dir) if cli_cache_dir is not None else Path("cache")
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_sample_submission(data_dir: Path) -> pd.DataFrame:
    sample_path = data_dir / "sample_submission.csv"
    if not sample_path.exists():
        raise FileNotFoundError(
            f"sample_submission.csv not found in {data_dir}. Pass --data-dir pointing to competition files."
        )
    df = pd.read_csv(sample_path)
    if list(df.columns) != ["Id", "Phenomenon"]:
        raise ValueError(f"Unexpected sample_submission columns: {list(df.columns)}")
    if len(df) != EXPECTED_ROWS:
        raise ValueError(f"Expected {EXPECTED_ROWS} rows in sample_submission.csv, got {len(df)}")
    df["Id"] = df["Id"].astype(str).str.strip()
    return df


def collect_runtime_provenance(extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """Collect reproducible software/hardware provenance required by FAQ #2 and #14."""
    info: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "seed": SEED,
        "libraries": {},
        "gpu": "cpu_only",
    }
    for lib_name in ("numpy", "pandas", "scipy", "sklearn", "torch", "timm", "transformers", "lightgbm", "catboost", "optuna"):
        try:
            mod = __import__(lib_name)
            info["libraries"][lib_name] = getattr(mod, "__version__", "unknown")
        except ImportError:
            pass
    try:
        import torch

        if torch.cuda.is_available():
            info["gpu"] = {
                "count": torch.cuda.device_count(),
                "name": torch.cuda.get_device_name(0),
                "cuda_version": torch.version.cuda,
            }
    except ImportError:
        pass
    if extra:
        info.update(extra)
    return info


def save_prediction_bundle(
    exp_dir: Path,
    ids: list[str],
    probs: np.ndarray,
    meta: dict[str, Any],
) -> None:
    """Save validated (3180, 6) float32 probabilities + IDs + provenance metadata."""
    exp_dir.mkdir(parents=True, exist_ok=True)
    probs_f32 = np.asarray(probs, dtype=np.float32)
    if len(ids) != EXPECTED_ROWS:
        raise ValueError(f"Expected {EXPECTED_ROWS} IDs, got {len(ids)}")
    if probs_f32.shape != (EXPECTED_ROWS, len(CLASSES)):
        raise ValueError(f"Expected shape ({EXPECTED_ROWS}, {len(CLASSES)}), got {probs_f32.shape}")
    if not np.isfinite(probs_f32).all():
        raise ValueError("Non-finite values found in probs array.")

    row_sums = probs_f32.sum(axis=1, keepdims=True)
    if (row_sums <= 0).any():
        raise ValueError("Found zero or negative probability row sum.")
    probs_f32 = probs_f32 / row_sums

    np.save(exp_dir / "probs.npy", probs_f32)
    np.save(exp_dir / "ids.npy", np.array(ids, dtype="<U32"))

    preds = [CLASSES[int(idx)] for idx in probs_f32.argmax(axis=1)]
    dist = {c: int(preds.count(c)) for c in CLASSES}
    full_meta = collect_runtime_provenance(
        {
            "classes": list(CLASSES),
            "predicted_counts": dist,
            "earthquake_pct": round(100.0 * dist["Earthquake"] / EXPECTED_ROWS, 2),
            **meta,
        }
    )
    (exp_dir / "meta.json").write_text(json.dumps(full_meta, indent=2), encoding="utf-8")


def load_prediction_bundle(exp_dir: Path, expected_ids: list[str] | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    probs = np.load(exp_dir / "probs.npy").astype(np.float32)
    ids = np.load(exp_dir / "ids.npy").astype(str).tolist()
    meta = json.loads((exp_dir / "meta.json").read_text(encoding="utf-8"))
    if expected_ids is not None and ids != expected_ids:
        raise ValueError(f"ID alignment mismatch in {exp_dir}!")
    if probs.shape != (EXPECTED_ROWS, len(CLASSES)) or not np.isfinite(probs).all():
        raise ValueError(f"Corrupt probability matrix in {exp_dir}!")
    return probs, meta


def write_submission_csv(out_path: Path, ids: list[str], probs: np.ndarray, multipliers: np.ndarray | None = None) -> pd.DataFrame:
    """Export Kaggle submission CSV using canonical class order and optional Macro-F1 multipliers."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    scores = probs.astype(np.float64)
    if multipliers is not None:
        scores = scores * np.asarray(multipliers, dtype=np.float64)[None, :]
    pred_idx = scores.argmax(axis=1)
    df = pd.DataFrame({"Id": ids, "Phenomenon": [CLASSES[int(i)] for i in pred_idx]})
    df.to_csv(out_path, index=False)
    return df
