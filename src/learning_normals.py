from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from gamnet import GamNetNormalConfig, estimate_normals


DEFAULT_GAMNET_CHECKPOINT = Path(__file__).resolve().parent / "gamnet" / "checkpoints" / "ckpt_300.pt"
GAMNET_CHECKPOINT_DIR = DEFAULT_GAMNET_CHECKPOINT.parent


def estimate_fine_grained_normals(
    points: np.ndarray,
    patch_size: int = 700,
    checkpoint: str | None = None,
    batch_size: int = 128,
    random_state: int = 42,
    sample_size: int = 1200,
    encode_knn: int = 16,
    gpu: int = 0,
    orient_positive_z: bool = False,
    orient_outward: bool = False,
    orient_toward_point: tuple[float, float, float] | None = None,
    orient_away_from_point: tuple[float, float, float] | None = None,
    logger: Optional[object] = None,
) -> np.ndarray:
    """Estimate normals with the bundled GAM-Net inference module.

    No PCA or geometry-rule normal-estimation fallback is used here. When
    --normal-estimation True is selected, normals must come from GAM-Net.
    """
    config = GamNetNormalConfig(
        checkpoint=_resolve_checkpoint(checkpoint),
        patch_size=patch_size,
        sample_size=sample_size,
        encode_knn=encode_knn,
        batch_size=batch_size,
        gpu=gpu,
        orient_positive_z=orient_positive_z,
        orient_outward=orient_outward,
        orient_toward_point=orient_toward_point,
        orient_away_from_point=orient_away_from_point,
        random_state=random_state,
    )
    return estimate_normals(points, config, logger=logger)


def _resolve_checkpoint(checkpoint: str | None) -> Path:
    if not checkpoint:
        return DEFAULT_GAMNET_CHECKPOINT

    path = Path(checkpoint)
    if path.exists() or path.is_absolute():
        return path

    bundled = GAMNET_CHECKPOINT_DIR / path
    if bundled.exists():
        return bundled

    return path
