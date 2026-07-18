from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.spatial import cKDTree

from geometry import normalize_vectors
from models import DownsampleResult, ExtractionConfig


def voxel_downsample_pipeline(
    points: np.ndarray,
    config: ExtractionConfig,
    normals: Optional[np.ndarray] = None,
    logger: Optional[object] = None,
) -> DownsampleResult:
    """Downsample a point cloud with one global voxel size.

    Each occupied voxel is represented by the centroid of all points inside it.
    """
    points = np.asarray(points, dtype=float)
    voxel_size = float(config.voxel_size)
    _log(logger, f"Voxel downsampling: input_points={len(points)}, voxel_size={voxel_size:g}.")

    sampled, inverse = voxel_downsample_with_inverse(points, voxel_size)
    ratio = len(sampled) / max(len(points), 1)
    _log(logger, f"Voxel downsampling: output_points={len(sampled)} ({ratio:.2%}).")

    if normals is None:
        curvature = np.zeros(len(sampled), dtype=float)
        normal_gradient = np.zeros(len(sampled), dtype=float)
        importance = np.zeros(len(sampled), dtype=float)
        feature_source = "none"
    else:
        _log(
            logger,
            "Voxel downsampling: computing curvature and normal-gradient "
            f"from input normals (k={config.normal_feature_k}).",
        )
        raw_curvature, raw_normal_gradient = input_normal_geometric_features(
            points,
            normals,
            k=config.normal_feature_k,
        )
        curvature = _aggregate_scalar_by_inverse(raw_curvature, inverse, len(sampled))
        normal_gradient = _aggregate_scalar_by_inverse(raw_normal_gradient, inverse, len(sampled))
        importance = _normalize01(curvature) + _normalize01(normal_gradient)
        feature_source = "input_normals"

    report = [
        {
            "method": "voxel",
            "voxel_size": voxel_size,
            "normal_feature_k": int(config.normal_feature_k),
            "feature_source": feature_source,
            "input_points": int(len(points)),
            "point_count": int(len(sampled)),
            "retention": float(ratio),
            "compression": float(1.0 - ratio),
        }
    ]
    return DownsampleResult(
        points=sampled,
        curvature=curvature,
        normal_gradient=normal_gradient,
        importance=importance,
        report=report,
    )


def voxel_downsample(points: np.ndarray, voxel_size: float) -> np.ndarray:
    centroids, _ = voxel_downsample_with_inverse(points, voxel_size)
    return centroids


def voxel_downsample_with_inverse(points: np.ndarray, voxel_size: float) -> tuple[np.ndarray, np.ndarray]:
    points = np.asarray(points, dtype=float)
    if voxel_size <= 0 or len(points) == 0:
        return points.copy(), np.arange(len(points), dtype=int)

    voxel_ids = np.floor(points / float(voxel_size)).astype(np.int64)
    unique_ids, inverse = np.unique(voxel_ids, axis=0, return_inverse=True)
    centroids = np.zeros((len(unique_ids), 3), dtype=float)
    np.add.at(centroids, inverse, points)
    counts = np.bincount(inverse)
    centroids /= counts[:, None]
    return centroids, inverse


def input_normal_geometric_features(
    points: np.ndarray,
    normals: np.ndarray,
    k: int = 30,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute non-PCA local features using the normals supplied by the input file.

    Curvature is a point-to-local-tangent-plane residual measured against each
    input normal. Normal gradient is the sign-invariant local normal variation.
    """
    points = np.asarray(points, dtype=float)
    normals = normalize_vectors(normals)
    if len(points) != len(normals):
        raise ValueError("points and normals must have the same length for input-normal feature computation.")
    if len(points) == 0:
        return np.zeros(0, dtype=float), np.zeros(0, dtype=float)
    if len(points) == 1:
        return np.zeros(1, dtype=float), np.zeros(1, dtype=float)

    query_k = min(max(int(k), 1) + 1, len(points))
    tree = cKDTree(points)
    _, indices = tree.query(points, k=query_k)
    if indices.ndim == 1:
        indices = indices[:, None]
    neighbor_indices = indices[:, 1:] if indices.shape[1] > 1 else indices

    curvature = np.zeros(len(points), dtype=float)
    normal_gradient = np.zeros(len(points), dtype=float)
    for i, neigh in enumerate(neighbor_indices):
        if len(neigh) == 0:
            continue
        offsets = points[neigh] - points[i]
        distances = np.linalg.norm(offsets, axis=1)
        scale = float(np.mean(distances[distances > 1e-12])) if np.any(distances > 1e-12) else 1.0
        plane_residual = np.abs(offsets @ normals[i])
        curvature[i] = float(np.mean(plane_residual) / max(scale, 1e-12))

        cos_abs = np.abs(np.clip(normals[neigh] @ normals[i], -1.0, 1.0))
        normal_gradient[i] = float(np.mean(1.0 - cos_abs))

    return _normalize01(curvature), _normalize01(normal_gradient)


def _aggregate_scalar_by_inverse(values: np.ndarray, inverse: np.ndarray, count: int) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    sums = np.zeros(count, dtype=float)
    np.add.at(sums, inverse, values)
    counts = np.bincount(inverse, minlength=count).astype(float)
    return sums / np.maximum(counts, 1.0)


def _normalize01(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return values.copy()
    lo = float(np.min(values))
    hi = float(np.max(values))
    if hi - lo <= 1e-12:
        return np.zeros_like(values, dtype=float)
    return (values - lo) / (hi - lo)


def _log(logger: Optional[object], message: str) -> None:
    if logger is not None:
        logger.info(message)
