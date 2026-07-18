from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class ExtractionConfig:
    voxel_size: float = 0.10
    normal_feature_k: int = 30
    normal_patch_size: int = 700
    normal_sample_size: int = 1200
    normal_encode_knn: int = 16
    normal_checkpoint: Optional[str] = None
    normal_batch_size: int = 128
    normal_gpu: int = 0
    normal_orient_positive_z: bool = False
    normal_orient_outward: bool = False
    normal_orient_toward_point: Optional[tuple[float, float, float]] = None
    normal_orient_away_from_point: Optional[tuple[float, float, float]] = None
    spectral_k: Optional[int] = None
    spectral_min_k: int = 2
    spectral_max_k: int = 8
    spectral_knn: int = 20
    spectral_alpha: float = 0.55
    spectral_beta: float = 0.20
    spectral_gamma: float = 0.10
    spectral_eta: float = 0.15
    spectral_graph_type: str = "normal-multifeature"
    fuzzy: bool = True
    fuzzy_m: float = 2.0
    fuzzy_iterations: int = 100
    fuzzy_tolerance: float = 1e-5
    moscvi_graph_weight: float = 0.35
    moscvi_eig_weight: float = 0.25
    moscvi_spherical_weight: float = 0.30
    moscvi_penalty_weight: float = 0.10
    moscvi_epsilon: float = 1e-12
    moscvi_silhouette_sample: int = 2000
    dbscan_eps: float = 0.25
    dbscan_min_samples: int = 20
    min_cluster_points: int = 80
    ransac_threshold: float = 0.04
    ransac_iterations: int = 300
    random_state: int = 42


@dataclass
class DownsampleResult:
    points: np.ndarray
    curvature: np.ndarray
    normal_gradient: np.ndarray
    importance: np.ndarray
    report: list[dict]


@dataclass
class SpectralResult:
    labels: np.ndarray
    cluster_count: int
    embedding: np.ndarray
    membership: np.ndarray
    centers: np.ndarray
    eigenvalues: np.ndarray
    objective: list[float]
    validity_scores: list[dict]


@dataclass
class ExtractionResult:
    raw_points: np.ndarray
    sampled_points: np.ndarray
    curvature: np.ndarray
    normal_gradient: np.ndarray
    importance: np.ndarray
    downsample_report: list[dict]
    normals: np.ndarray
    set_labels: np.ndarray
    spectral_embedding: np.ndarray
    spectral_membership: np.ndarray
    spectral_centers: np.ndarray
    spectral_eigenvalues: np.ndarray
    spectral_objective: list[float]
    validity_scores: list[dict]
    plane_labels: np.ndarray
    planes: list[dict]
    all_planes: np.ndarray
