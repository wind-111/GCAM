from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import scipy.spatial as spatial


@dataclass(frozen=True)
class GamNetNormalConfig:
    checkpoint: str | Path
    patch_size: int = 700
    sample_size: int = 1200
    encode_knn: int = 16
    batch_size: int = 128
    gpu: int = 0
    orient_positive_z: bool = False
    orient_outward: bool = False
    orient_toward_point: tuple[float, float, float] | None = None
    orient_away_from_point: tuple[float, float, float] | None = None
    random_state: int = 42


def estimate_normals(points: np.ndarray, config: GamNetNormalConfig, logger: Any | None = None) -> np.ndarray:
    """Run the GAM-Net normal-estimation inference path.

    This function does not fall back to PCA, plane fitting, or other geometric
    normal estimators. The SVD transform in patch construction is only the
    coordinate alignment used by the original GAM-Net inference pipeline.
    """
    import torch

    from .network import Network

    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError("GAM-Net normal inference expects an (N, 3+) point array.")
    points = points[:, :3]
    if len(points) < 3:
        raise ValueError("At least three points are required to estimate normals.")
    if config.patch_size < 4 or config.patch_size % 4 != 0:
        raise ValueError("GAM-Net patch_size must be at least 4 and divisible by 4.")
    if config.sample_size < 4 or config.sample_size % 4 != 0:
        raise ValueError("GAM-Net sample_size must be at least 4 and divisible by 4.")
    if config.encode_knn < 1 or config.encode_knn >= config.patch_size:
        raise ValueError("GAM-Net encode_knn must be in [1, patch_size).")

    checkpoint = Path(config.checkpoint)
    if not checkpoint.exists():
        raise FileNotFoundError(
            f"GAM-Net checkpoint not found: {checkpoint}. "
            "Put your trained ckpt_*.pt file in src/gamnet/checkpoints or pass --normal-checkpoint."
        )

    device = torch.device(f"cuda:{config.gpu}" if torch.cuda.is_available() and config.gpu >= 0 else "cpu")
    _log(logger, f"GAM-Net inference: using device={device}, checkpoint={checkpoint}.")
    model = Network(
        num_pat=config.patch_size,
        num_sam=config.sample_size,
        encode_knn=config.encode_knn,
    ).to(device)
    _log(logger, "GAM-Net inference: loading checkpoint.")
    state = torch.load(checkpoint, map_location=device)
    model.load_state_dict(_extract_state_dict(state))
    model.eval()

    normals = _infer_points(points, model, device, config, logger=logger)
    if config.orient_outward:
        normals = _orient_outward(points, normals)
        _log(logger, "GAM-Net inference: oriented normals outward from point-cloud centroid.")
    if config.orient_toward_point is not None:
        reference = np.asarray(config.orient_toward_point, dtype=np.float32)
        normals = _orient_toward_point(points, normals, reference)
        _log(logger, f"GAM-Net inference: oriented normals toward point {reference.tolist()}.")
    if config.orient_away_from_point is not None:
        reference = np.asarray(config.orient_away_from_point, dtype=np.float32)
        normals = _orient_away_from_point(points, normals, reference)
        _log(logger, f"GAM-Net inference: oriented normals away from point {reference.tolist()}.")
    if config.orient_positive_z:
        normals[normals[:, 2] < 0] *= -1.0
        _log(logger, "GAM-Net inference: oriented normals to positive z.")
    return _normalize(normals).astype(float, copy=False)


def _extract_state_dict(state: Any) -> dict:
    if isinstance(state, dict):
        for key in ("model_state_dict", "state_dict"):
            if key in state:
                return state[key]
    return state


def _infer_points(points: np.ndarray, model, device, config: GamNetNormalConfig, logger: Any | None = None) -> np.ndarray:
    _log(logger, f"GAM-Net inference: building KDTree for {len(points)} points.")
    tree = spatial.cKDTree(points)
    rng = np.random.default_rng(config.random_state)
    normals = np.empty((len(points), 3), dtype=np.float32)
    total_batches = (len(points) + config.batch_size - 1) // config.batch_size
    batch_index = 0
    start_time = perf_counter()
    _log(
        logger,
        "GAM-Net inference: started "
        f"(points={len(points)}, patch_size={config.patch_size}, sample_size={config.sample_size}, "
        f"batch_size={config.batch_size}, batches={total_batches}).",
    )

    batch_patch: list[np.ndarray] = []
    batch_sample: list[np.ndarray] = []
    batch_trans: list[np.ndarray] = []
    batch_ids: list[int] = []

    for idx in range(len(points)):
        patch, trans = _make_patch(points, tree, idx, config.patch_size)
        sample = _make_global_sample(points, idx, config.sample_size, rng)
        batch_patch.append(patch)
        batch_sample.append(sample)
        batch_trans.append(trans)
        batch_ids.append(idx)
        if len(batch_patch) == config.batch_size:
            batch_index += 1
            _flush_batch(model, device, batch_patch, batch_sample, batch_trans, batch_ids, normals)
            _progress(logger, "gamnet_inference_batches", batch_index, total_batches, "GAM-Net normal inference batches")
            batch_patch, batch_sample, batch_trans, batch_ids = [], [], [], []

    if batch_patch:
        batch_index += 1
        _flush_batch(model, device, batch_patch, batch_sample, batch_trans, batch_ids, normals)
        _progress(logger, "gamnet_inference_batches", batch_index, total_batches, "GAM-Net normal inference batches", force=True)
    _log(logger, f"GAM-Net inference: finished in {perf_counter() - start_time:.3f} s.")
    return _normalize(normals)


def _make_patch(
    points: np.ndarray,
    tree: spatial.cKDTree,
    idx: int,
    patch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    k = min(patch_size, len(points))
    _, ids = tree.query(points[idx], k=k)
    ids = np.atleast_1d(ids)
    patch = points[ids] - points[idx]
    scale = float(np.max(np.linalg.norm(patch, axis=1)))
    patch = patch / max(scale, 1e-12)
    if len(patch) < patch_size:
        pad = np.zeros((patch_size - len(patch), 3), dtype=np.float32)
        patch = np.vstack((patch, pad))

    centered = patch - patch.mean(axis=0, keepdims=True)
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    trans = vh.T.astype(np.float32)
    patch = patch @ trans
    return patch.astype(np.float32), trans


def _make_global_sample(
    points: np.ndarray,
    idx: int,
    sample_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    centered = points - points[idx]
    scale = float(np.max(np.linalg.norm(centered, axis=1)))
    centered = centered / max(scale, 1e-12)
    if len(points) >= sample_size:
        ids = rng.choice(len(points), size=sample_size, replace=False)
        if idx not in ids:
            ids[0] = idx
        sample = centered[ids]
    else:
        pad = np.zeros((sample_size - len(points), 3), dtype=np.float32)
        sample = np.vstack((centered, pad))
    return sample.astype(np.float32)


def _flush_batch(
    model,
    device,
    patches: list[np.ndarray],
    samples: list[np.ndarray],
    transforms: list[np.ndarray],
    ids: list[int],
    normals: np.ndarray,
) -> None:
    import torch

    pcl_pat = torch.from_numpy(np.stack(patches)).to(device)
    pcl_sample = torch.from_numpy(np.stack(samples)).to(device)
    trans = torch.from_numpy(np.stack(transforms)).to(device)
    with torch.no_grad():
        pred, _, _, qstn = model(pcl_pat, pcl_sample=pcl_sample)
        pred = torch.bmm(pred.unsqueeze(1), qstn.transpose(2, 1)).squeeze(1)
        pred = torch.bmm(pred.unsqueeze(1), trans.transpose(2, 1)).squeeze(1)
    normals[np.asarray(ids, dtype=int)] = pred.cpu().numpy()


def _normalize(values: np.ndarray) -> np.ndarray:
    return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)


def _orient_outward(points: np.ndarray, normals: np.ndarray) -> np.ndarray:
    center = points.mean(axis=0, keepdims=True)
    outward = points - center
    flip = np.sum(normals * outward, axis=1) < 0
    oriented = normals.copy()
    oriented[flip] *= -1.0
    return _normalize(oriented)


def _orient_toward_point(points: np.ndarray, normals: np.ndarray, reference: np.ndarray) -> np.ndarray:
    direction = reference.reshape(1, 3) - points
    flip = np.sum(normals * direction, axis=1) < 0
    oriented = normals.copy()
    oriented[flip] *= -1.0
    return _normalize(oriented)


def _orient_away_from_point(points: np.ndarray, normals: np.ndarray, reference: np.ndarray) -> np.ndarray:
    direction = points - reference.reshape(1, 3)
    flip = np.sum(normals * direction, axis=1) < 0
    oriented = normals.copy()
    oriented[flip] *= -1.0
    return _normalize(oriented)


def _log(logger: Any | None, message: str) -> None:
    if logger is not None:
        logger.info(message)


def _progress(
    logger: Any | None,
    key: str,
    current: int,
    total: int,
    message: str,
    force: bool = False,
) -> None:
    if logger is not None:
        logger.progress(key, current, total, message, force=force)
