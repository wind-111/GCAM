from __future__ import annotations

from typing import Optional, Tuple, Union

import numpy as np
from sklearn.cluster import DBSCAN


def idbscan(
    clusters: np.ndarray,
    eps: float,
    min_samples: int,
    min_cluster: int,
    logger: Optional[object] = None,
    return_indices: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, list[np.ndarray]]]:
    """Algorithm 4: split each orientation set into individual planes with DBSCAN.

    Input columns: x, y, z, nx, ny, nz, orientation_set_id.
    Output columns: x, y, z, nx, ny, nz, orientation_set_id, plane_id.
    """
    clusters = np.asarray(clusters, dtype=float)
    if clusters.size == 0:
        empty = np.empty((0, 8), dtype=float)
        return (empty, []) if return_indices else empty

    joints = np.unique(clusters[:, -1])
    start_plane_id = 0
    total_res = []
    plane_indices = []

    _log(logger, f"DBSCAN: splitting {len(joints)} orientation sets.")
    for joint_index, joint_id in enumerate(joints, start=1):
        _progress(logger, "dbscan_joint_sets", joint_index, len(joints), "DBSCAN orientation sets", force=True)
        condition = clusters[:, -1] == joint_id
        joint_indices = np.flatnonzero(condition)
        joint_points = clusters[condition]
        xyz = joint_points[:, 0:3]
        normals = joint_points[:, 3:6]
        _log(logger, f"DBSCAN: joint set {int(joint_id)} has {len(joint_points)} points.")

        dbscan = DBSCAN(eps=eps, min_samples=min_samples, algorithm="kd_tree")
        labels = dbscan.fit_predict(xyz)
        noise_count = int(np.sum(labels == -1))

        joint_plane_indices = []
        joint_plane_rows = []
        for label in np.unique(labels):
            if label == -1:
                continue
            local_indices = np.flatnonzero(labels == label)
            if len(local_indices) < min_cluster:
                continue
            joint_plane_indices.append(joint_indices[local_indices])
            joint_plane_rows.append(joint_points[local_indices])

        _log(
            logger,
            "DBSCAN: joint set {joint} kept {planes} clusters; noise={noise}; filtered_small_clusters={filtered}.".format(
                joint=int(joint_id),
                planes=len(joint_plane_indices),
                noise=noise_count,
                filtered=max(len([item for item in np.unique(labels) if item != -1]) - len(joint_plane_indices), 0),
            ),
        )

        for i, indices in enumerate(joint_plane_indices):
            plane_id = start_plane_id + i
            plane_rows = joint_plane_rows[i]
            plane_ids = np.full((len(indices), 1), float(plane_id))
            joint_ids = np.full((len(indices), 1), float(joint_id))
            total_res.append(np.column_stack((plane_rows[:, 0:3], plane_rows[:, 3:6], joint_ids, plane_ids)))
            plane_indices.append(indices)

        start_plane_id += len(joint_plane_indices)

    result = np.vstack(total_res) if total_res else np.empty((0, 8), dtype=float)
    return (result, plane_indices) if return_indices else result


def split_spatial_clusters(points: np.ndarray, eps: float, min_samples: int) -> np.ndarray:
    model = DBSCAN(eps=eps, min_samples=min_samples, algorithm="kd_tree")
    return model.fit_predict(np.asarray(points, dtype=float))


def _log(logger: Optional[object], message: str) -> None:
    if logger is not None:
        logger.info(message)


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
