from __future__ import annotations

import numpy as np


def normalize_vectors(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=float)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)


def orient_normals_to_viewpoint(points: np.ndarray, normals: np.ndarray, viewpoint: np.ndarray | None = None) -> np.ndarray:
    points = np.asarray(points, dtype=float)
    normals = normalize_vectors(normals).copy()
    if viewpoint is None:
        viewpoint = points.mean(axis=0) + np.array([0.0, 0.0, 1.0])
    view = np.asarray(viewpoint, dtype=float)
    flip = np.sum(normals * (view[None, :] - points), axis=1) < 0
    normals[flip] *= -1.0
    return normals


def hemisphere_normalize(normals: np.ndarray) -> np.ndarray:
    normals = normalize_vectors(normals).copy()
    flip = normals[:, 2] < 0
    horizontal = np.isclose(normals[:, 2], 0.0)
    flip |= horizontal & (normals[:, 1] < 0)
    flip |= horizontal & np.isclose(normals[:, 1], 0.0) & (normals[:, 0] < 0)
    normals[flip] *= -1.0
    return normals


def normal_to_dip_direction_dip(normal: np.ndarray) -> tuple[float, float]:
    """Convert a plane normal into dip direction and dip in degrees.

    Coordinates are interpreted as x=east, y=north, z=up. Dip direction is
    clockwise from north, in the range [0, 360).
    """
    n = np.asarray(normal, dtype=float)
    n = n / np.linalg.norm(n)
    if n[2] < 0:
        n = -n

    dip = float(np.degrees(np.arccos(np.clip(n[2], -1.0, 1.0))))
    down_dip = np.array([-n[0], -n[1], 0.0])
    horizontal_norm = np.linalg.norm(down_dip)
    if horizontal_norm < 1e-12:
        dip_direction = 0.0
    else:
        down_dip /= horizontal_norm
        dip_direction = float((np.degrees(np.arctan2(down_dip[0], down_dip[1])) + 360.0) % 360.0)
    return dip_direction, dip


def approximate_patch_area(points: np.ndarray, normal: np.ndarray) -> float:
    points = np.asarray(points, dtype=float)
    if len(points) < 3:
        return 0.0

    n = np.asarray(normal, dtype=float)
    n = n / np.linalg.norm(n)
    axis = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(n, axis)
    u /= np.linalg.norm(u)
    v = np.cross(n, u)

    projected = np.column_stack((points @ u, points @ v))
    hull = _convex_hull(projected)
    if len(hull) < 3:
        return 0.0
    x = hull[:, 0]
    y = hull[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _convex_hull(points_2d: np.ndarray) -> np.ndarray:
    points = np.unique(points_2d, axis=0)
    if len(points) <= 1:
        return points
    points = points[np.lexsort((points[:, 1], points[:, 0]))]

    lower: list[np.ndarray] = []
    for p in points:
        while len(lower) >= 2 and _cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)

    upper: list[np.ndarray] = []
    for p in reversed(points):
        while len(upper) >= 2 and _cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)

    return np.asarray(lower[:-1] + upper[:-1])


def _cross(o: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    return float((a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]))
