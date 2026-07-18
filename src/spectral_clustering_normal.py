from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.linalg import ArpackNoConvergence, eigsh, lobpcg
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score

from geometry import normalize_vectors
from models import ExtractionConfig, SpectralResult


def spectral_orientation_clustering(
    points: np.ndarray,
    normals: np.ndarray,
    curvature: np.ndarray,
    normal_gradient: np.ndarray,
    config: ExtractionConfig,
    logger: Optional[object] = None,
) -> SpectralResult:
    """Spectral clustering using normal-vector KNN and normal-only edge weights."""
    del points, curvature, normal_gradient
    normals = normalize_vectors(np.asarray(normals, dtype=float))
    _log(logger, f"Spectral clustering: building normal-only affinity graph for {len(normals)} points.")
    affinity = build_normal_affinity(normals, config, logger=logger)
    return run_spectral_clustering_from_affinity(
        affinity,
        normals,
        config,
        logger=logger,
    )


def build_normal_affinity(
    normals: np.ndarray,
    config: ExtractionConfig,
    logger: Optional[object] = None,
) -> csr_matrix:
    normals = normalize_vectors(normals)
    n_points = len(normals)
    if n_points < 2:
        raise ValueError("Spectral clustering requires at least two points.")

    knn = int(max(1, min(config.spectral_knn, n_points - 1)))
    _log(logger, f"Spectral clustering: querying sign-invariant normal KNN graph (knn={knn}).")
    neighbor_indices = axial_normal_knn(normals, knn)

    pair_distances = []
    sigma = np.zeros(n_points, dtype=float)
    for i in range(n_points):
        _progress(logger, "spectral_sigma", i + 1, n_points, "Affinity local sigma")
        row_distances = []
        for j in neighbor_indices[i]:
            dn = normal_distance(normals[i], normals[int(j)])
            row_distances.append(np.sqrt(max(dn, 0.0)))
        sigma[i] = float(np.mean(row_distances)) if row_distances else 0.0
        pair_distances.append(row_distances)

    positive = sigma[sigma > 0.0]
    fallback_sigma = float(np.median(positive)) if positive.size else 1.0
    sigma = np.where(sigma > 0.0, sigma, fallback_sigma)

    rows = []
    cols = []
    values = []
    for i in range(n_points):
        _progress(logger, "spectral_edges", i + 1, n_points, "Affinity edge weights")
        for j in neighbor_indices[i]:
            j = int(j)
            if i == j:
                continue
            dn = normal_distance(normals[i], normals[j])
            wij = np.exp(-dn / max(2.0 * float(sigma[i] * sigma[j]), 1e-12))
            rows.append(i)
            cols.append(j)
            values.append(float(wij))

    affinity = symmetrized_affinity(rows, cols, values, n_points)
    _log(logger, f"Spectral clustering: affinity graph ready with {affinity.nnz} nonzero edges.")
    return affinity


def normal_distance(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    denom = max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-12)
    cosine = abs(np.clip(float(np.dot(a, b)) / denom, -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def axial_normal_knn(normals: np.ndarray, knn: int) -> np.ndarray:
    """Return KNN indices where n and -n are treated as the same orientation."""
    normals = normalize_vectors(normals)
    n_points = len(normals)
    knn = int(max(1, min(knn, n_points - 1)))

    augmented = np.vstack((normals, -normals))
    tree = cKDTree(augmented)
    query_count = int(min(2 * n_points, max(2 * knn + 4, knn + 2)))

    while True:
        _, augmented_indices = tree.query(normals, k=query_count)
        if augmented_indices.ndim == 1:
            augmented_indices = augmented_indices[:, None]

        neighbors = np.empty((n_points, knn), dtype=int)
        complete = True
        for i in range(n_points):
            unique = []
            seen = {i}
            for augmented_index in augmented_indices[i]:
                original_index = int(augmented_index) % n_points
                if original_index in seen:
                    continue
                seen.add(original_index)
                unique.append(original_index)
                if len(unique) == knn:
                    break
            if len(unique) < knn:
                complete = False
                break
            neighbors[i] = np.asarray(unique, dtype=int)

        if complete:
            return neighbors
        if query_count >= 2 * n_points:
            raise ValueError("Unable to find enough sign-invariant normal neighbors.")
        query_count = int(min(2 * n_points, query_count * 2))


def symmetrized_affinity(rows: list[int], cols: list[int], values: list[float], n_points: int) -> csr_matrix:
    affinity = coo_matrix((values, (rows, cols)), shape=(n_points, n_points))
    affinity = (affinity + affinity.T) * 0.5
    affinity.setdiag(0.0)
    affinity.eliminate_zeros()
    return affinity.tocsr()


def run_spectral_clustering_from_affinity(
    affinity: csr_matrix,
    normals: np.ndarray,
    config: ExtractionConfig,
    logger: Optional[object] = None,
) -> SpectralResult:
    _log(logger, "Spectral clustering: normalizing graph matrix.")
    normalized_graph, degree = normalized_graph_matrix(affinity)
    k_min, k_max = _candidate_k_range(len(normals), config)
    eigen_count = k_max + 1 if config.spectral_k is None else int(config.spectral_k)
    _log(logger, f"Spectral clustering: solving {eigen_count} largest eigenpairs.")
    eigenvalues, eigenvectors = _largest_eigenpairs(normalized_graph, eigen_count)
    _log(logger, "Spectral clustering: eigen decomposition finished.")

    if config.spectral_k is None:
        _log(logger, f"Spectral clustering: evaluating MOSCVI candidate K range {k_min}-{k_max}.")
        selected = select_k_by_moscvi(
            affinity=affinity,
            degree=degree,
            eigenvalues=eigenvalues,
            eigenvectors=eigenvectors,
            normals=normals,
            k_min=k_min,
            k_max=k_max,
            config=config,
            logger=logger,
        )
        cluster_count = selected["k"]
        labels = selected["labels"]
        membership = selected["membership"]
        centers = selected["centers"]
        embedding = selected["embedding"]
        objective = selected["objective"]
        validity_scores = selected["scores"]
    else:
        cluster_count = int(max(2, min(int(config.spectral_k), eigenvectors.shape[1], len(normals))))
        _log(logger, f"Spectral clustering: fixed K={cluster_count}; clustering spectral embedding.")
        embedding = spectral_embedding(eigenvectors, cluster_count)
        labels, membership, centers, objective = cluster_spectral_embedding(
            embedding,
            cluster_count,
            config,
            logger=logger,
            log_key=f"spectral_fixed_k{cluster_count}",
        )
        validity_scores = []

    return SpectralResult(
        labels=labels.astype(int),
        cluster_count=cluster_count,
        embedding=embedding,
        membership=membership,
        centers=centers,
        eigenvalues=eigenvalues,
        objective=objective,
        validity_scores=validity_scores,
    )


def normalized_graph_matrix(affinity: csr_matrix) -> tuple[csr_matrix, np.ndarray]:
    degree = np.asarray(affinity.sum(axis=1)).ravel()
    inv_sqrt_degree = 1.0 / np.sqrt(np.maximum(degree, 1e-12))
    normalized = affinity.multiply(inv_sqrt_degree[:, None]).multiply(inv_sqrt_degree[None, :])
    return normalized.tocsr(), degree


def select_k_by_moscvi(
    affinity: csr_matrix,
    degree: np.ndarray,
    eigenvalues: np.ndarray,
    eigenvectors: np.ndarray,
    normals: np.ndarray,
    k_min: int,
    k_max: int,
    config: ExtractionConfig,
    logger: Optional[object] = None,
) -> dict:
    candidates = []
    for k in range(k_min, k_max + 1):
        _progress(logger, "spectral_k_candidates", k - k_min + 1, k_max - k_min + 1, "MOSCVI candidate K values", force=True)
        if k + 1 > len(eigenvalues) or k > eigenvectors.shape[1]:
            break

        embedding = spectral_embedding(eigenvectors, k)
        labels, membership, centers, objective = cluster_spectral_embedding(
            embedding,
            k,
            config,
            logger=logger,
            log_key=f"spectral_k{k}",
        )
        _debug(logger, f"MOSCVI K={k}: computing graph/eigen/spherical validity metrics.")
        ncut = normalized_cut_value(affinity, degree, labels, config.moscvi_epsilon)
        q_eig = relative_eigengap_quality(eigenvalues, k, config.moscvi_epsilon)
        q_sph = spherical_separation_quality(normals, labels, config.moscvi_epsilon)
        q_pen = complexity_reward(k, k_min, k_max, config.moscvi_epsilon)
        orientation_centers = fuzzy_orientation_centers(normals, membership, config.fuzzy_m, config.moscvi_epsilon)
        si = axial_angular_silhouette_index(
            normals,
            labels,
            sample_size=config.moscvi_silhouette_sample,
            random_state=config.random_state,
        )
        chi = axial_angular_calinski_harabasz_index(normals, labels, config.moscvi_epsilon)
        dbi = axial_angular_davies_bouldin_index(normals, labels, config.moscvi_epsilon)
        xbi = axial_angular_xie_beni_index(
            normals,
            membership,
            orientation_centers,
            config.fuzzy_m,
            config.moscvi_epsilon,
        )

        candidates.append(
            {
                "k": k,
                "embedding": embedding,
                "labels": labels,
                "membership": membership,
                "centers": centers,
                "objective": objective,
                "ncut": float(ncut),
                "q_graph": 0.0,
                "q_eig": float(q_eig),
                "q_sph": float(q_sph),
                "q_pen": float(q_pen),
                "si": float(si),
                "chi": float(chi),
                "dbi": float(dbi),
                "xbi": float(xbi),
            }
        )

    if not candidates:
        raise ValueError("No valid MOSCVI candidate K values were available.")

    for index, row in enumerate(candidates):
        if index == 0:
            row["q_graph"] = 0.0
            continue
        previous_ncut = float(candidates[index - 1]["ncut"])
        current_ncut = float(row["ncut"])
        row["q_graph"] = float((previous_ncut - current_ncut) / (abs(previous_ncut) + config.moscvi_epsilon))

    _add_normalized_metrics(candidates, ("q_graph", "q_eig", "q_sph", "q_pen"), config.moscvi_epsilon)
    w_graph, w_eig, w_sph, w_pen = _normalized_moscvi_weights(config)

    for row in candidates:
        row["moscvi"] = float(
            w_graph * row["q_graph_norm"]
            + w_eig * row["q_eig_norm"]
            + w_sph * row["q_sph_norm"]
            + w_pen * row["q_pen_norm"]
        )

    _add_validity_index_norms(candidates, config.moscvi_epsilon)
    best = max(candidates, key=lambda row: (row["moscvi"], -row["k"]))
    _log(logger, f"Spectral clustering: MOSCVI best K={best['k']} with score={best['moscvi']:.4f}.")

    scores = []
    for row in candidates:
        scores.append(
            {
                "k": int(row["k"]),
                "ncut": float(row["ncut"]),
                "q_graph": float(row["q_graph"]),
                "q_eig": float(row["q_eig"]),
                "q_sph": float(row["q_sph"]),
                "q_pen": float(row["q_pen"]),
                "q_graph_norm": float(row["q_graph_norm"]),
                "q_eig_norm": float(row["q_eig_norm"]),
                "q_sph_norm": float(row["q_sph_norm"]),
                "q_pen_norm": float(row["q_pen_norm"]),
                "si": float(row["si"]),
                "chi": float(row["chi"]),
                "dbi": float(row["dbi"]),
                "xbi": float(row["xbi"]),
                "si_norm": float(row["si_norm"]),
                "chi_norm": float(row["chi_norm"]),
                "dbi_norm": float(row["dbi_norm"]),
                "xbi_norm": float(row["xbi_norm"]),
                "moscvi": float(row["moscvi"]),
                "moscvi_norm": float(row["moscvi_norm"]),
            }
        )

    return {
        "k": int(best["k"]),
        "embedding": best["embedding"],
        "labels": best["labels"],
        "membership": best["membership"],
        "centers": best["centers"],
        "objective": best["objective"],
        "scores": scores,
    }


def spectral_embedding(eigenvectors: np.ndarray, k: int) -> np.ndarray:
    embedding = np.asarray(eigenvectors[:, :k], dtype=float)
    return normalize_vectors(embedding)


def cluster_spectral_embedding(
    embedding: np.ndarray,
    k: int,
    config: ExtractionConfig,
    logger: Optional[object] = None,
    log_key: str = "spectral_cluster",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[float]]:
    if config.fuzzy:
        _debug(logger, f"Spectral clustering: fuzzy K-means started for K={k}.")
        return fuzzy_kmeans(
            embedding,
            k,
            m=config.fuzzy_m,
            max_iter=config.fuzzy_iterations,
            tol=config.fuzzy_tolerance,
            random_state=config.random_state,
            logger=logger,
            log_key=log_key,
        )

    _debug(logger, f"Spectral clustering: hard KMeans started for K={k}.")
    model = KMeans(n_clusters=k, n_init=10, random_state=config.random_state)
    labels = model.fit_predict(embedding)
    membership = np.zeros((len(labels), k), dtype=float)
    membership[np.arange(len(labels)), labels] = 1.0
    centers = normalize_vectors(model.cluster_centers_)
    objective = [float(model.inertia_)]
    return labels.astype(int), membership, centers, objective


def fuzzy_kmeans(
    data: np.ndarray,
    k: int,
    m: float = 2.0,
    max_iter: int = 100,
    tol: float = 1e-5,
    random_state: int = 42,
    logger: Optional[object] = None,
    log_key: str = "fuzzy_kmeans",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[float]]:
    data = np.asarray(data, dtype=float)
    if len(data) == 0:
        raise ValueError("Fuzzy K-means received empty data.")
    if k < 2:
        raise ValueError("k must be at least 2.")
    if k > len(data):
        raise ValueError("k cannot be larger than the number of samples.")

    rng = np.random.default_rng(random_state)
    membership = rng.random((len(data), k))
    membership = membership / np.maximum(membership.sum(axis=1, keepdims=True), 1e-12)
    centers = np.zeros((k, data.shape[1]), dtype=float)
    objective = []
    exponent = 2.0 / max(m - 1.0, 1e-12)

    for iteration in range(int(max_iter)):
        _progress(logger, log_key, iteration + 1, int(max_iter), f"Fuzzy K-means {log_key}")
        powered = membership**m
        centers = (powered.T @ data) / np.maximum(powered.sum(axis=0)[:, None], 1e-12)
        distance = np.linalg.norm(data[:, None, :] - centers[None, :, :], axis=2)
        distance = np.maximum(distance, 1e-12)
        ratio = (distance[:, :, None] / distance[:, None, :]) ** exponent
        membership = 1.0 / np.maximum(ratio.sum(axis=2), 1e-12)
        jm = float(np.sum((membership**m) * (distance**2)))
        objective.append(jm)
        if len(objective) > 1 and abs(objective[-1] - objective[-2]) < tol:
            _debug(logger, f"Fuzzy K-means {log_key} converged at iteration {iteration + 1}.")
            break

    labels = np.argmax(membership, axis=1)
    return labels.astype(int), membership, centers, objective


def normalized_cut_value(affinity: csr_matrix, degree: np.ndarray, labels: np.ndarray, epsilon: float) -> float:
    labels = np.asarray(labels, dtype=int)
    ncut = 0.0
    for label in sorted(int(item) for item in np.unique(labels) if item >= 0):
        mask = labels == label
        volume = float(np.sum(degree[mask]))
        if volume <= epsilon:
            continue
        internal = float(affinity[mask][:, mask].sum())
        cut = max(volume - internal, 0.0)
        ncut += cut / volume
    return float(ncut)


def graph_quality_ncut(affinity: csr_matrix, degree: np.ndarray, labels: np.ndarray, epsilon: float) -> float:
    ncut = normalized_cut_value(affinity, degree, labels, epsilon)
    return float(1.0 / (ncut + epsilon))


def eigengap_quality(eigenvalues: np.ndarray, k: int) -> float:
    eigenvalues = np.asarray(eigenvalues, dtype=float)
    if k < 1 or k >= len(eigenvalues):
        return 0.0
    return float(max(eigenvalues[k - 1] - eigenvalues[k], 0.0))


def relative_eigengap_quality(eigenvalues: np.ndarray, k: int, epsilon: float) -> float:
    eigenvalues = np.asarray(eigenvalues, dtype=float)
    if k < 1 or k >= len(eigenvalues):
        return 0.0
    gap = max(float(eigenvalues[k - 1] - eigenvalues[k]), 0.0)
    return float(gap / (abs(float(eigenvalues[k - 1])) + epsilon))


def spherical_separation_quality(normals: np.ndarray, labels: np.ndarray, epsilon: float) -> float:
    normals = normalize_vectors(normals)
    labels = np.asarray(labels, dtype=int)
    unique_labels = sorted(int(item) for item in np.unique(labels) if item >= 0)
    if len(unique_labels) < 2:
        return 0.0

    centers = []
    label_to_index = {}
    for label in unique_labels:
        mask = labels == label
        center = _principal_orientation(normals[mask], None, epsilon)
        label_to_index[label] = len(centers)
        centers.append(center)
    centers = np.asarray(centers, dtype=float)

    assigned_centers = centers[np.asarray([label_to_index[int(label)] for label in labels], dtype=int)]
    intra_distances = axial_angular_distance_to_matching_centers(normals, assigned_centers)
    compactness = float(np.sum(intra_distances) / max(len(normals), 1))

    center_distances = axial_angular_pairwise_distance(centers)
    center_distances[center_distances <= epsilon] = np.inf
    separation = float(np.min(center_distances))
    if not np.isfinite(separation):
        separation = 0.0

    return float(separation / (compactness + separation + epsilon))


def complexity_reward(k: int, k_min: int, k_max: int, epsilon: float, rho: float = 1.5) -> float:
    center_k = 0.5 * (float(k_min) + float(k_max))
    span = float(k_max - k_min) + epsilon
    return float(np.exp(-rho * ((float(k) - center_k) / span) ** 2))


def spherical_silhouette_quality(
    normals: np.ndarray,
    labels: np.ndarray,
    sample_size: int = 2000,
    random_state: int = 42,
) -> float:
    normals = normalize_vectors(normals)
    labels = np.asarray(labels, dtype=int)
    valid = labels >= 0
    if np.unique(labels[valid]).size < 2:
        return 0.0

    ids = np.flatnonzero(valid)
    if sample_size > 0 and len(ids) > sample_size:
        rng = np.random.default_rng(random_state)
        ids = np.sort(rng.choice(ids, size=int(sample_size), replace=False))

    sample_normals = normals[ids]
    sample_labels = labels[ids]
    cosine_distance = axial_angular_pairwise_distance(sample_normals)
    unique_labels = sorted(int(item) for item in np.unique(sample_labels) if item >= 0)
    silhouette_values = []

    for i, label in enumerate(sample_labels):
        same = sample_labels == label
        same[i] = False
        a_i = float(np.mean(cosine_distance[i, same])) if np.any(same) else 0.0
        b_i = np.inf
        for other in unique_labels:
            if other == label:
                continue
            other_mask = sample_labels == other
            if np.any(other_mask):
                b_i = min(b_i, float(np.mean(cosine_distance[i, other_mask])))
        if np.isfinite(b_i):
            silhouette_values.append((b_i - a_i) / max(a_i, b_i, 1e-12))

    if not silhouette_values:
        return 0.0
    return float((float(np.mean(silhouette_values)) + 1.0) / 2.0)


def fuzzy_centers_for_data(data: np.ndarray, membership: np.ndarray, fuzzy_m: float) -> np.ndarray:
    data = np.asarray(data, dtype=float)
    membership = np.asarray(membership, dtype=float)
    powered = membership**fuzzy_m
    return (powered.T @ data) / np.maximum(powered.sum(axis=0)[:, None], 1e-12)


def second_order_orientation_features(normals: np.ndarray) -> np.ndarray:
    return normalize_vectors(normals)


def axial_angular_silhouette_index(
    normals: np.ndarray,
    labels: np.ndarray,
    sample_size: int = 2000,
    random_state: int = 42,
) -> float:
    normals = normalize_vectors(normals)
    labels = np.asarray(labels, dtype=int)
    if not _labels_are_valid(labels, len(normals)):
        return 0.0

    ids = np.arange(len(normals))
    if sample_size > 0 and len(ids) > sample_size:
        rng = np.random.default_rng(random_state)
        ids = np.sort(rng.choice(ids, size=int(sample_size), replace=False))

    sample_normals = normals[ids]
    sample_labels = labels[ids]
    if not _labels_are_valid(sample_labels, len(sample_labels)):
        return 0.0

    distances = axial_angular_pairwise_distance(sample_normals)
    scores = []
    for i, label in enumerate(sample_labels):
        same = sample_labels == label
        same[i] = False
        a_i = float(np.mean(distances[i, same])) if np.any(same) else 0.0

        b_i = np.inf
        for other in np.unique(sample_labels):
            if other == label:
                continue
            other_mask = sample_labels == other
            if np.any(other_mask):
                b_i = min(b_i, float(np.mean(distances[i, other_mask])))

        if np.isfinite(b_i):
            scores.append((b_i - a_i) / max(a_i, b_i, 1e-12))

    if not scores:
        return 0.0
    return float(np.mean(scores))


def fuzzy_orientation_centers(
    normals: np.ndarray,
    membership: np.ndarray,
    fuzzy_m: float,
    epsilon: float,
) -> np.ndarray:
    normals = normalize_vectors(normals)
    membership = np.asarray(membership, dtype=float)
    powered = membership**fuzzy_m
    centers = []
    for weights in powered.T:
        center = _principal_orientation(normals, weights, epsilon)
        centers.append(center)
    return np.asarray(centers, dtype=float)


def hard_orientation_centers(normals: np.ndarray, labels: np.ndarray, epsilon: float) -> tuple[np.ndarray, list[int]]:
    normals = normalize_vectors(normals)
    labels = np.asarray(labels, dtype=int)
    unique_labels = sorted(int(item) for item in np.unique(labels) if item >= 0)
    centers = []
    kept_labels = []
    for label in unique_labels:
        mask = labels == label
        if np.any(mask):
            centers.append(_principal_orientation(normals[mask], None, epsilon))
            kept_labels.append(label)
    return np.asarray(centers, dtype=float), kept_labels


def axial_angular_calinski_harabasz_index(normals: np.ndarray, labels: np.ndarray, epsilon: float) -> float:
    normals = normalize_vectors(normals)
    labels = np.asarray(labels, dtype=int)
    if not _labels_are_valid(labels, len(normals)):
        return 0.0

    centers, kept_labels = hard_orientation_centers(normals, labels, epsilon)
    if len(centers) < 2:
        return 0.0

    global_center = _principal_orientation(normals[labels >= 0], None, epsilon)
    within = 0.0
    between = 0.0
    valid_count = 0
    for center, label in zip(centers, kept_labels):
        mask = labels == label
        cluster_normals = normals[mask]
        distances = axial_angular_distance_to_center(cluster_normals, center)
        within += float(np.sum(distances**2))
        center_distance = float(axial_angular_distance_to_center(center[None, :], global_center)[0])
        between += float(len(cluster_normals) * center_distance**2)
        valid_count += int(len(cluster_normals))

    k = len(centers)
    if valid_count <= k:
        return 0.0
    if within <= epsilon:
        return float(between / epsilon) if between > epsilon else 0.0
    return float((between / max(k - 1, 1)) / (within / max(valid_count - k, 1)))


def axial_angular_davies_bouldin_index(normals: np.ndarray, labels: np.ndarray, epsilon: float) -> float:
    normals = normalize_vectors(normals)
    labels = np.asarray(labels, dtype=int)
    if not _labels_are_valid(labels, len(normals)):
        return 0.0

    centers, kept_labels = hard_orientation_centers(normals, labels, epsilon)
    k = len(centers)
    if k < 2:
        return 0.0

    scatter = np.zeros(k, dtype=float)
    for idx, (center, label) in enumerate(zip(centers, kept_labels)):
        mask = labels == label
        scatter[idx] = float(np.mean(axial_angular_distance_to_center(normals[mask], center)))

    center_distances = axial_angular_pairwise_distance(centers)
    center_distances[center_distances <= epsilon] = np.inf
    ratios = (scatter[:, None] + scatter[None, :]) / center_distances
    ratios[~np.isfinite(ratios)] = -np.inf
    best = np.max(ratios, axis=1)
    best = best[np.isfinite(best)]
    if len(best) == 0:
        return 0.0
    return float(np.mean(best))


def axial_angular_xie_beni_index(
    normals: np.ndarray,
    membership: np.ndarray,
    centers: np.ndarray,
    fuzzy_m: float,
    epsilon: float,
) -> float:
    normals = normalize_vectors(normals)
    membership = np.asarray(membership, dtype=float)
    centers = normalize_vectors(centers)
    if len(normals) == 0 or len(centers) < 2:
        return 0.0

    distances = axial_angular_distance_to_centers(normals, centers)
    compactness = float(np.sum((membership**fuzzy_m) * (distances**2)))
    center_distances = axial_angular_pairwise_distance(centers)
    center_distances[center_distances <= epsilon] = np.inf
    min_center_distance_sq = float(np.min(center_distances**2))
    if not np.isfinite(min_center_distance_sq):
        return 0.0
    return float(compactness / max(len(normals) * min_center_distance_sq, epsilon))


def axial_angular_distance_to_center(normals: np.ndarray, center: np.ndarray) -> np.ndarray:
    normals = normalize_vectors(normals)
    center = normalize_vectors(np.asarray(center, dtype=float).reshape(1, -1))[0]
    cosine = np.abs(np.clip(normals @ center, -1.0, 1.0))
    return np.degrees(np.arccos(cosine))


def axial_angular_distance_to_centers(normals: np.ndarray, centers: np.ndarray) -> np.ndarray:
    normals = normalize_vectors(normals)
    centers = normalize_vectors(centers)
    cosine = np.abs(np.clip(normals @ centers.T, -1.0, 1.0))
    return np.degrees(np.arccos(cosine))


def axial_angular_distance_to_matching_centers(normals: np.ndarray, centers: np.ndarray) -> np.ndarray:
    normals = normalize_vectors(normals)
    centers = normalize_vectors(centers)
    if normals.shape != centers.shape:
        raise ValueError("normals and centers must have the same shape for row-wise angular distances.")
    cosine = np.abs(np.clip(np.sum(normals * centers, axis=1), -1.0, 1.0))
    return np.degrees(np.arccos(cosine))


def axial_angular_pairwise_distance(normals: np.ndarray) -> np.ndarray:
    normals = normalize_vectors(normals)
    cosine = np.abs(np.clip(normals @ normals.T, -1.0, 1.0))
    return np.degrees(np.arccos(cosine))


def _principal_orientation(normals: np.ndarray, weights: np.ndarray | None, epsilon: float) -> np.ndarray:
    normals = normalize_vectors(normals)
    if len(normals) == 0:
        return np.array([0.0, 0.0, 1.0], dtype=float)
    if weights is None:
        weights = np.ones(len(normals), dtype=float)
    weights = np.asarray(weights, dtype=float)
    if float(np.sum(weights)) <= epsilon:
        weights = np.ones(len(normals), dtype=float)
    scatter = (normals * weights[:, None]).T @ normals
    values, vectors = np.linalg.eigh(scatter)
    center = vectors[:, int(np.argmax(values))]
    norm = float(np.linalg.norm(center))
    if norm <= epsilon:
        return normals[0]
    return center / norm


def silhouette_index(
    data: np.ndarray,
    labels: np.ndarray,
    sample_size: int = 2000,
    random_state: int = 42,
) -> float:
    data = np.asarray(data, dtype=float)
    labels = np.asarray(labels, dtype=int)
    if not _labels_are_valid(labels, len(data)):
        return 0.0
    effective_sample_size = int(sample_size) if sample_size > 0 and len(data) > sample_size else None
    return float(
        silhouette_score(
            data,
            labels,
            metric="euclidean",
            sample_size=effective_sample_size,
            random_state=random_state,
        )
    )


def calinski_harabasz_index(data: np.ndarray, labels: np.ndarray) -> float:
    data = np.asarray(data, dtype=float)
    labels = np.asarray(labels, dtype=int)
    if not _labels_are_valid(labels, len(data)):
        return 0.0
    return float(calinski_harabasz_score(data, labels))


def davies_bouldin_index(data: np.ndarray, labels: np.ndarray) -> float:
    data = np.asarray(data, dtype=float)
    labels = np.asarray(labels, dtype=int)
    if not _labels_are_valid(labels, len(data)):
        return 0.0
    return float(davies_bouldin_score(data, labels))


def xie_beni_index(
    data: np.ndarray,
    membership: np.ndarray,
    centers: np.ndarray,
    fuzzy_m: float,
    epsilon: float,
) -> float:
    data = np.asarray(data, dtype=float)
    membership = np.asarray(membership, dtype=float)
    centers = np.asarray(centers, dtype=float)
    if len(data) == 0 or len(centers) < 2:
        return 0.0
    distances_sq = np.sum((data[:, None, :] - centers[None, :, :]) ** 2, axis=2)
    compactness = float(np.sum((membership**fuzzy_m) * distances_sq))
    center_distances_sq = np.sum((centers[:, None, :] - centers[None, :, :]) ** 2, axis=2)
    center_distances_sq[center_distances_sq <= epsilon] = np.inf
    min_center_distance_sq = float(np.min(center_distances_sq))
    if not np.isfinite(min_center_distance_sq):
        return 0.0
    return float(compactness / max(len(data) * min_center_distance_sq, epsilon))


def over_grouping_penalty(k: int, k_min: int, k_max: int, epsilon: float) -> float:
    return float((int(k) - int(k_min)) / (int(k_max) - int(k_min) + epsilon))


def _largest_eigenpairs(normalized_graph: csr_matrix, k: int) -> tuple[np.ndarray, np.ndarray]:
    n = normalized_graph.shape[0]
    k = int(max(1, min(k, n)))
    if n <= 2 or k >= n - 1:
        values, vectors = np.linalg.eigh(normalized_graph.toarray())
    else:
        ncv = int(min(n, max(4 * k + 1, 40)))
        try:
            values, vectors = eigsh(
                normalized_graph,
                k=k,
                which="LA",
                ncv=ncv,
                tol=1e-5,
                maxiter=max(20 * n, 200000),
            )
        except ArpackNoConvergence as exc:
            if exc.eigenvalues is not None and exc.eigenvectors is not None and len(exc.eigenvalues) >= k:
                values = exc.eigenvalues[:k]
                vectors = exc.eigenvectors[:, :k]
            else:
                rng = np.random.default_rng(42)
                initial = rng.normal(size=(n, k))
                values, vectors = lobpcg(
                    normalized_graph,
                    initial,
                    largest=True,
                    tol=1e-5,
                    maxiter=500,
                )
    order = np.argsort(values)[::-1]
    return values[order], vectors[:, order]


def _candidate_k_range(n_points: int, config: ExtractionConfig) -> tuple[int, int]:
    k_min = int(max(2, min(config.spectral_min_k, n_points)))
    k_max = int(max(k_min, min(config.spectral_max_k, n_points)))
    return k_min, k_max


def _normalized_moscvi_weights(config: ExtractionConfig) -> tuple[float, float, float, float]:
    weights = np.asarray(
        [
            config.moscvi_graph_weight,
            config.moscvi_eig_weight,
            config.moscvi_spherical_weight,
            config.moscvi_penalty_weight,
        ],
        dtype=float,
    )
    total = float(np.sum(weights))
    if total <= 1e-12:
        return 0.35, 0.25, 0.30, 0.10
    weights = weights / total
    return tuple(float(item) for item in weights)


def _add_normalized_metrics(candidates: list[dict], keys: tuple[str, ...], epsilon: float) -> None:
    for key in keys:
        values = np.asarray([row[key] for row in candidates], dtype=float)
        q_min = float(np.min(values))
        q_max = float(np.max(values))
        for row in candidates:
            row[key + "_norm"] = float((row[key] - q_min) / (q_max - q_min + epsilon))


def _add_validity_index_norms(candidates: list[dict], epsilon: float) -> None:
    _add_normalized_metrics(candidates, ("si", "chi", "moscvi"), epsilon)
    for key in ("dbi", "xbi"):
        values = np.asarray([row[key] for row in candidates], dtype=float)
        v_min = float(np.min(values))
        v_max = float(np.max(values))
        for row in candidates:
            row[key + "_norm"] = float((v_max - row[key]) / (v_max - v_min + epsilon))


def _labels_are_valid(labels: np.ndarray, sample_count: int) -> bool:
    if sample_count < 3:
        return False
    unique_labels = np.unique(np.asarray(labels, dtype=int))
    return 1 < unique_labels.size < sample_count


def normalize01(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    low = float(np.min(values))
    high = float(np.max(values))
    if high - low < 1e-12:
        return np.zeros_like(values)
    return (values - low) / (high - low)


def _log(logger: Optional[object], message: str) -> None:
    if logger is not None:
        logger.info(message)


def _debug(logger: Optional[object], message: str) -> None:
    if logger is not None:
        logger.debug(message)


def _progress(
    logger: Optional[object],
    key: str,
    current: int,
    total: int,
    message: str,
    force: bool = False,
) -> None:
    if logger is not None:
        logger.progress(key, current, total, message, force=force)
