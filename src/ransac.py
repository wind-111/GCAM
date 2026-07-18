from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class PlaneModel:
    normal: np.ndarray
    offset: float
    inlier_mask: np.ndarray
    rms_error: float


def fit_plane_svd(points: np.ndarray) -> tuple[np.ndarray, float]:
    centroid = points.mean(axis=0)
    centered = points - centroid
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    normal = vh[-1]
    normal = normal / np.linalg.norm(normal)
    offset = -float(np.dot(normal, centroid))
    return normal, offset


def ransac_plane(
    points: np.ndarray,
    threshold: float = 0.03,
    max_iterations: int = 300,
    random_state: Optional[int] = 42,
) -> PlaneModel:
    """Algorithm 5: robust plane fitting and inlier refinement."""
    points = np.asarray(points, dtype=float)
    if len(points) < 3:
        raise ValueError("At least three points are required to fit a plane.")

    rng = np.random.default_rng(random_state)
    best_mask = np.zeros(len(points), dtype=bool)

    for _ in range(max_iterations):
        ids = rng.choice(len(points), size=3, replace=False)
        sample = points[ids]
        normal = np.cross(sample[1] - sample[0], sample[2] - sample[0])
        norm = np.linalg.norm(normal)
        if norm < 1e-12:
            continue
        normal /= norm
        offset = -float(np.dot(normal, sample[0]))
        distances = np.abs(points @ normal + offset)
        mask = distances <= threshold
        if mask.sum() > best_mask.sum():
            best_mask = mask

    if best_mask.sum() < 3:
        best_mask[:] = True

    normal, offset = fit_plane_svd(points[best_mask])
    distances = points[best_mask] @ normal + offset
    rms_error = float(np.sqrt(np.mean(distances**2)))
    return PlaneModel(normal=normal, offset=offset, inlier_mask=best_mask, rms_error=rms_error)
