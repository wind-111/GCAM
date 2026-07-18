from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.sparse import csr_matrix

from geometry import normalize_vectors
from models import ExtractionConfig, SpectralResult
from spectral_clustering_normal import (
    axial_normal_knn,
    normal_distance,
    normalize01,
    run_spectral_clustering_from_affinity,
    symmetrized_affinity,
)


def spectral_orientation_clustering(
    points: np.ndarray,
    normals: np.ndarray,
    curvature: np.ndarray,
    normal_gradient: np.ndarray,
    config: ExtractionConfig,
    logger: Optional[object] = None,
) -> SpectralResult:
    """Spectral clustering using normal-vector KNN and dn/dc/dg edge weights."""
    del points
    normals = normalize_vectors(np.asarray(normals, dtype=float))
    curvature = normalize01(curvature)
    normal_gradient = normalize01(normal_gradient)
    _log(
        logger,
        "Spectral clustering: building normal-multifeature affinity graph "
        f"for {len(normals)} points.",
    )
    affinity = build_normal_multifeature_affinity(normals, curvature, normal_gradient, config, logger=logger)
    return run_spectral_clustering_from_affinity(
        affinity,
        normals,
        config,
        logger=logger,
    )


def build_normal_multifeature_affinity(
    normals: np.ndarray,
    curvature: np.ndarray,
    normal_gradient: np.ndarray,
    config: ExtractionConfig,
    logger: Optional[object] = None,
) -> csr_matrix:
    normals = normalize_vectors(normals)
    curvature = normalize01(curvature)
    normal_gradient = normalize01(normal_gradient)

    n_points = len(normals)
    if n_points < 2:
        raise ValueError("Spectral clustering requires at least two points.")

    knn = int(max(1, min(config.spectral_knn, n_points - 1)))
    _log(logger, f"Spectral clustering: querying sign-invariant normal KNN graph (knn={knn}).")
    neighbor_indices = axial_normal_knn(normals, knn)

    alpha, gamma, eta = _normalized_nonspatial_weights(config)
    pair_distances: list[list[float]] = []
    sigma = np.zeros(n_points, dtype=float)

    for i in range(n_points):
        _progress(logger, "spectral_multifeature_sigma", i + 1, n_points, "Multifeature affinity local sigma")
        row_distances = []
        for j in neighbor_indices[i]:
            j = int(j)
            dn = normal_distance(normals[i], normals[j])
            dc = abs(float(curvature[i] - curvature[j]))
            dg = abs(float(normal_gradient[i] - normal_gradient[j]))
            dij = alpha * dn + gamma * dc**2 + eta * dg**2
            row_distances.append(np.sqrt(max(dij, 0.0)))
        sigma[i] = float(np.mean(row_distances)) if row_distances else 0.0
        pair_distances.append(row_distances)

    positive = sigma[sigma > 0.0]
    fallback_sigma = float(np.median(positive)) if positive.size else 1.0
    sigma = np.where(sigma > 0.0, sigma, fallback_sigma)

    rows = []
    cols = []
    values = []
    for i in range(n_points):
        _progress(logger, "spectral_multifeature_edges", i + 1, n_points, "Multifeature affinity edge weights")
        for j in neighbor_indices[i]:
            j = int(j)
            if i == j:
                continue

            dn = normal_distance(normals[i], normals[j])
            dc = abs(float(curvature[i] - curvature[j]))
            dg = abs(float(normal_gradient[i] - normal_gradient[j]))
            dij = alpha * dn + gamma * dc**2 + eta * dg**2
            wij = np.exp(-dij / max(2.0 * float(sigma[i] * sigma[j]), 1e-12))

            rows.append(i)
            cols.append(j)
            values.append(float(wij))

    affinity = symmetrized_affinity(rows, cols, values, n_points)
    _log(logger, f"Spectral clustering: multifeature affinity graph ready with {affinity.nnz} nonzero edges.")
    return affinity


def _normalized_nonspatial_weights(config: ExtractionConfig) -> tuple[float, float, float]:
    weights = np.asarray(
        [config.spectral_alpha, config.spectral_gamma, config.spectral_eta],
        dtype=float,
    )
    total = float(np.sum(weights))
    if total <= 1e-12:
        return 0.70, 0.10, 0.20
    weights = weights / total
    return tuple(float(item) for item in weights)


def _log(logger: Optional[object], message: str) -> None:
    if logger is not None:
        logger.info(message)


def _progress(
    logger: Optional[object],
    key: str,
    current: int,
    total: int,
    message: str,
) -> None:
    if logger is not None:
        logger.progress(key, current, total, message)
