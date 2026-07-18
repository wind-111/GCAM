from __future__ import annotations

import argparse
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree


ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from dbscan import idbscan
from downsampling import voxel_downsample_pipeline
from geometry import approximate_patch_area, normal_to_dip_direction_dip, normalize_vectors
from learning_normals import estimate_fine_grained_normals
from models import ExtractionConfig, ExtractionResult
from point_io import read_point_cloud_array, write_results_csv
from progress import ProgressLogger
from ransac import ransac_plane
from results import write_guan_outputs
from spectral_clustering_normal import spectral_orientation_clustering as normal_spectral_clustering
from spectral_clustering_normal_multifeature import (
    spectral_orientation_clustering as normal_multifeature_spectral_clustering,
)
from visualization import show_extraction_result


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Guan 2026 rock discontinuity orientation extraction pipeline."
    )
    parser.add_argument("point_cloud", help="Input .txt/.xyz/.csv file. First three columns must be x y z.")
    parser.add_argument("--delimiter", default=None, help="Column delimiter. Use ',' for CSV.")

    parser.add_argument("--voxel-size", type=float, default=0.10, help="Voxel size for direct centroid downsampling. Use 0 to disable downsampling.")
    parser.add_argument(
        "--normal-feature-k",
        type=int,
        default=30,
        help="Spatial KNN used to compute curvature and normal-gradient features from input normals.",
    )

    parser.add_argument("--normal-patch-size", type=int, default=700, help="GAM-Net local patch size.")
    parser.add_argument("--normal-sample-size", type=int, default=1200, help="GAM-Net global sample size.")
    parser.add_argument("--normal-encode-knn", type=int, default=16, help="GAM-Net encoder KNN size.")
    parser.add_argument(
        "--normal-checkpoint",
        default=None,
        help="GAM-Net ckpt_*.pt path. Defaults to src/gamnet/checkpoints/ckpt_300.pt.",
    )
    parser.add_argument("--normal-batch-size", type=int, default=128)
    parser.add_argument("--normal-gpu", type=int, default=0, help="CUDA device id for GAM-Net; use -1 for CPU.")
    parser.add_argument("--normal-orient-positive-z", action="store_true", help="Flip GAM-Net normals so nz >= 0.")
    parser.add_argument(
        "--orient-outward",
        action="store_true",
        help="Flip GAM-Net normals away from the downsampled point-cloud centroid.",
    )
    parser.add_argument(
        "--orient-toward-point",
        type=float,
        nargs=3,
        metavar=("X", "Y", "Z"),
        help="Flip GAM-Net normals to point toward the specified reference point.",
    )
    parser.add_argument(
        "--orient-away-from-point",
        type=float,
        nargs=3,
        metavar=("X", "Y", "Z"),
        help="Flip GAM-Net normals to point away from the specified reference point.",
    )
    parser.add_argument(
        "--normal-estimation",
        type=_parse_bool,
        default=True,
        help="Whether to estimate normals. Use False to read nx,ny,nz from input columns 4-6.",
    )

    parser.add_argument("--spectral-k", type=int, default=None, help="Number of orientation sets. If omitted, use MOSCVI.")
    parser.add_argument("--spectral-min-k", type=int, default=2)
    parser.add_argument("--spectral-max-k", type=int, default=8)
    parser.add_argument("--spectral-knn", type=int, default=20)
    parser.add_argument("--spectral-alpha", type=float, default=0.55, help="Normal-distance weight.")
    parser.add_argument("--spectral-beta", type=float, default=0.20, help="Spatial-distance weight.")
    parser.add_argument("--spectral-gamma", type=float, default=0.10, help="Curvature-difference weight.")
    parser.add_argument("--spectral-eta", type=float, default=0.15, help="Normal-gradient-difference weight.")
    parser.add_argument(
        "--spectral-clustering-type",
        choices=("normal-only", "normal-multifeature"),
        default="normal-multifeature",
        help="normal-only uses normal KNN and normal-only weights; normal-multifeature uses normal KNN with dn/dc/dg weights.",
    )
    parser.add_argument("--fuzzy", dest="fuzzy", action="store_true", default=True, help="Use fuzzy K-means in spectral space.")
    parser.add_argument("--hard-kmeans", dest="fuzzy", action="store_false", help="Use hard K-means in spectral space.")
    parser.add_argument("--fuzzy-m", type=float, default=2.0)
    parser.add_argument("--fuzzy-iterations", type=int, default=100)
    parser.add_argument("--fuzzy-tolerance", type=float, default=1e-5)
    parser.add_argument("--moscvi-graph-weight", type=float, default=0.35)
    parser.add_argument("--moscvi-eig-weight", type=float, default=0.25)
    parser.add_argument("--moscvi-spherical-weight", type=float, default=0.30)
    parser.add_argument("--moscvi-penalty-weight", type=float, default=0.10)
    parser.add_argument("--moscvi-silhouette-sample", type=int, default=2000)

    parser.add_argument("--dbscan-eps", type=float, default=0.25)
    parser.add_argument("--dbscan-min-samples", type=int, default=20)
    parser.add_argument("--min-cluster-points", type=int, default=80)
    parser.add_argument("--ransac-threshold", type=float, default=0.04)
    parser.add_argument("--ransac-iterations", type=int, default=300)
    parser.add_argument("--random-state", type=int, default=42)

    parser.add_argument("--output", default=None, help="Optional summary CSV output path.")
    parser.add_argument("--output-dir", default="outputs", help="Root directory for timestamped result folders.")
    parser.add_argument("--no-visualize", action="store_true", help="Do not show Open3D visualization windows.")
    parser.add_argument("--normal-vector-length", type=float, default=None, help="Length of displayed normal-vector line segments.")
    parser.add_argument("--normal-vector-every-k", type=int, default=1, help="Draw one normal vector every K downsampled points.")
    parser.add_argument("--normal-point-size", type=float, default=1.0, help="Point size in the normal-vector window.")
    parser.add_argument(
        "--log-level",
        choices=("quiet", "info", "debug"),
        default="info",
        help="Console progress logging level. Use debug for more detailed long-step tracing.",
    )
    parser.add_argument(
        "--log-interval",
        type=float,
        default=5.0,
        help="Minimum seconds between repeated progress messages from long loops.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    config = ExtractionConfig(
        voxel_size=args.voxel_size,
        normal_feature_k=args.normal_feature_k,
        normal_patch_size=args.normal_patch_size,
        normal_sample_size=args.normal_sample_size,
        normal_encode_knn=args.normal_encode_knn,
        normal_checkpoint=args.normal_checkpoint,
        normal_batch_size=args.normal_batch_size,
        normal_gpu=args.normal_gpu,
        normal_orient_positive_z=args.normal_orient_positive_z,
        normal_orient_outward=args.orient_outward,
        normal_orient_toward_point=_optional_point_tuple(args.orient_toward_point),
        normal_orient_away_from_point=_optional_point_tuple(args.orient_away_from_point),
        spectral_k=args.spectral_k,
        spectral_min_k=args.spectral_min_k,
        spectral_max_k=args.spectral_max_k,
        spectral_knn=args.spectral_knn,
        spectral_alpha=args.spectral_alpha,
        spectral_beta=args.spectral_beta,
        spectral_gamma=args.spectral_gamma,
        spectral_eta=args.spectral_eta,
        spectral_graph_type=args.spectral_clustering_type,
        fuzzy=args.fuzzy,
        fuzzy_m=args.fuzzy_m,
        fuzzy_iterations=args.fuzzy_iterations,
        fuzzy_tolerance=args.fuzzy_tolerance,
        moscvi_graph_weight=args.moscvi_graph_weight,
        moscvi_eig_weight=args.moscvi_eig_weight,
        moscvi_spherical_weight=args.moscvi_spherical_weight,
        moscvi_penalty_weight=args.moscvi_penalty_weight,
        moscvi_silhouette_sample=args.moscvi_silhouette_sample,
        dbscan_eps=args.dbscan_eps,
        dbscan_min_samples=args.dbscan_min_samples,
        min_cluster_points=args.min_cluster_points,
        ransac_threshold=args.ransac_threshold,
        ransac_iterations=args.ransac_iterations,
        random_state=args.random_state,
    )

    logger = ProgressLogger(level=args.log_level, interval=args.log_interval)
    total_start = perf_counter()
    result = run_workflow(args, config, logger)
    print_result_summary(result)
    save_outputs(args, config, result, logger)

    if not args.no_visualize:
        stage_start = perf_counter()
        logger.info("Opening Open3D visualization windows.")
        show_extraction_result(
            result,
            normal_length=args.normal_vector_length,
            normal_every_k=args.normal_vector_every_k,
            normal_point_size=args.normal_point_size,
        )
        print(f"[time] open3d visualization windows: {_format_seconds(perf_counter() - stage_start)}")

    print(f"[time] total runtime: {_format_seconds(perf_counter() - total_start)}")


def run_workflow(args: argparse.Namespace, config: ExtractionConfig, logger: ProgressLogger) -> ExtractionResult:
    stage_start = perf_counter()
    logger.info(f"Reading point cloud: {args.point_cloud}")
    point_data = read_point_cloud_array(args.point_cloud, delimiter=args.delimiter)
    points = point_data[:, :3]
    input_normals = _read_input_normals(point_data) if not args.normal_estimation else None
    print(f"[time] read point cloud: {_format_seconds(perf_counter() - stage_start)}")
    print(f"[info] input points: {len(points)}")
    if input_normals is not None:
        print("[info] normal estimation disabled; using normalized input normals from columns 4-6.")

    stage_start = perf_counter()
    logger.info("Step 01/05: voxel downsampling started.")
    downsampled = voxel_downsample_pipeline(points, config, normals=input_normals, logger=logger)
    print(f"[time] 01 voxel downsampling: {_format_seconds(perf_counter() - stage_start)}")
    retention = len(downsampled.points) / max(len(points), 1)
    print(
        "[info] voxel size: {voxel_size:g}, downsampled points: {count}/{raw} ({ratio:.2%})".format(
            voxel_size=config.voxel_size,
            count=len(downsampled.points),
            raw=len(points),
            ratio=retention,
        )
    )

    stage_start = perf_counter()
    if args.normal_estimation:
        logger.info(
            "Step 02/05: normal estimation started "
            f"(points={len(downsampled.points)}, patch={config.normal_patch_size}, batch={config.normal_batch_size})."
        )
        normals = estimate_fine_grained_normals(
            downsampled.points,
            patch_size=config.normal_patch_size,
            checkpoint=config.normal_checkpoint,
            batch_size=config.normal_batch_size,
            random_state=config.random_state,
            sample_size=config.normal_sample_size,
            encode_knn=config.normal_encode_knn,
            gpu=config.normal_gpu,
            orient_positive_z=config.normal_orient_positive_z,
            orient_outward=config.normal_orient_outward,
            orient_toward_point=config.normal_orient_toward_point,
            orient_away_from_point=config.normal_orient_away_from_point,
            logger=logger,
        )
        print(f"[time] 02 learning-based normal estimation: {_format_seconds(perf_counter() - stage_start)}")
    else:
        logger.info("Step 02/05: normal estimation skipped; mapping input normals to sampled points.")
        normals = _map_normals_to_sampled_points(points, input_normals, downsampled.points)
        print(f"[time] 02 normal estimation skipped; mapped input normals: {_format_seconds(perf_counter() - stage_start)}")

    stage_start = perf_counter()
    logger.info(
        "Step 03/05: spectral clustering started "
        f"(type={config.spectral_graph_type}, K={config.spectral_k or str(config.spectral_min_k) + '-' + str(config.spectral_max_k)}, "
        f"knn={config.spectral_knn})."
    )
    spectral_clustering = _select_spectral_clustering(config.spectral_graph_type)
    spectral = spectral_clustering(
        downsampled.points,
        normals,
        downsampled.curvature,
        downsampled.normal_gradient,
        config,
        logger=logger,
    )
    print(f"[time] 03 multi-feature fuzzy spectral clustering: {_format_seconds(perf_counter() - stage_start)}")
    print(f"[info] spectral orientation sets: {spectral.cluster_count}")
    if spectral.validity_scores:
        best_score = max(spectral.validity_scores, key=lambda row: row["moscvi"])
        print(f"[info] MOSCVI selected K={best_score['k']} with score={best_score['moscvi']:.4f}")

    stage_start = perf_counter()
    logger.info(
        "Step 04/05: DBSCAN individual-plane segmentation started "
        f"(eps={config.dbscan_eps}, min_samples={config.dbscan_min_samples})."
    )
    cluster_rows = np.column_stack((downsampled.points, normals, spectral.labels.astype(float)))
    all_planes, plane_indices = idbscan(
        cluster_rows,
        eps=config.dbscan_eps,
        min_samples=config.dbscan_min_samples,
        min_cluster=config.min_cluster_points,
        logger=logger,
        return_indices=True,
    )
    print(f"[time] 04 DBSCAN individual-plane segmentation: {_format_seconds(perf_counter() - stage_start)}")

    stage_start = perf_counter()
    logger.info(
        "Step 05/05: RANSAC plane fitting started "
        f"(candidate_clusters={len(plane_indices)}, threshold={config.ransac_threshold}, iterations={config.ransac_iterations})."
    )
    plane_labels = np.full(len(downsampled.points), -1, dtype=int)
    planes = []
    for plane_id, indices in enumerate(plane_indices):
        logger.progress("ransac_planes", plane_id + 1, len(plane_indices), "RANSAC fitting plane clusters")
        patch_points = downsampled.points[indices]
        if len(patch_points) < config.min_cluster_points:
            logger.debug(f"Skipping plane cluster {plane_id}: {len(patch_points)} points < min_cluster_points.")
            continue

        model = ransac_plane(
            patch_points,
            threshold=config.ransac_threshold,
            max_iterations=config.ransac_iterations,
            random_state=config.random_state + plane_id + 1,
        )
        inlier_points = patch_points[model.inlier_mask]
        if len(inlier_points) < config.min_cluster_points:
            logger.debug(
                f"Skipping plane cluster {plane_id}: {len(inlier_points)} RANSAC inliers < min_cluster_points."
            )
            continue

        normal = model.normal
        offset = model.offset
        if normal[2] < 0:
            normal = -normal
            offset = -offset

        inlier_indices = indices[model.inlier_mask]
        plane_labels[inlier_indices] = plane_id
        set_id = _majority_label(spectral.labels[indices])
        dip_direction, dip = normal_to_dip_direction_dip(normal)
        area = approximate_patch_area(inlier_points, normal)

        planes.append(
            {
                "id": plane_id,
                "set_id": set_id,
                "point_count": int(len(inlier_points)),
                "dip_direction": round(dip_direction, 2),
                "dip": round(dip, 2),
                "normal_x": round(float(normal[0]), 6),
                "normal_y": round(float(normal[1]), 6),
                "normal_z": round(float(normal[2]), 6),
                "offset": round(float(offset), 6),
                "area": round(area, 4),
                "rms_error": round(model.rms_error, 5),
                "points": inlier_points,
            }
        )
        logger.debug(
            "Accepted plane {plane_id}: set={set_id}, points={points}, dip={dip:.2f}, dip_direction={dip_dir:.2f}, rms={rms:.5f}".format(
                plane_id=plane_id,
                set_id=set_id,
                points=len(inlier_points),
                dip=dip,
                dip_dir=dip_direction,
                rms=model.rms_error,
            )
        )
    print(f"[time] 05 RANSAC plane fitting and orientation calculation: {_format_seconds(perf_counter() - stage_start)}")

    return ExtractionResult(
        raw_points=points,
        sampled_points=downsampled.points,
        curvature=downsampled.curvature,
        normal_gradient=downsampled.normal_gradient,
        importance=downsampled.importance,
        downsample_report=downsampled.report,
        normals=normals,
        set_labels=spectral.labels,
        spectral_embedding=spectral.embedding,
        spectral_membership=spectral.membership,
        spectral_centers=spectral.centers,
        spectral_eigenvalues=spectral.eigenvalues,
        spectral_objective=spectral.objective,
        validity_scores=spectral.validity_scores,
        plane_labels=plane_labels,
        planes=planes,
        all_planes=all_planes,
    )


def print_result_summary(result: ExtractionResult) -> None:
    print(f"[info] downsampled points: {len(result.sampled_points)}")
    print(f"[info] orientation sets: {sum(1 for label in set(result.set_labels) if label >= 0)}")
    print(f"[info] detected planes: {len(result.planes)}")
    _print_plane_summary_table(result)


def save_outputs(args: argparse.Namespace, config: ExtractionConfig, result: ExtractionResult, logger: ProgressLogger) -> None:
    logger.info("Saving timestamped result files.")
    output_paths = write_guan_outputs(args.output_dir, result, config)
    print(f"Saved timestamped result directory: {output_paths['run_dir']}")
    print("Saved Guan/Daghigh-style txt outputs:")
    for key in ("clustering_analysis", "all_planes", "orientations", "parameters"):
        print(f"  {output_paths[key]}")
    print("Saved intermediate step outputs:")
    for key in (
        "downsampled_point_cloud",
        "downsampled_points",
        "downsample_report",
        "learned_normals",
        "spectral_membership",
        "spectral_centers",
        "spectral_eigenvalues",
        "validity_indices_scores",
        "validity_indices_comparison",
    ):
        if output_paths[key].exists():
            print(f"  {output_paths[key]}")
    print(f"Saved tree file: {output_paths['run_dir'].parent / 'tree.txt'}")

    if args.output:
        write_results_csv(args.output, _summary_rows(result))
        print(f"Saved summary CSV to {args.output}")


def _summary_rows(result: ExtractionResult) -> list[dict]:
    return [{k: v for k, v in row.items() if k != "points"} for row in result.planes]


def _print_plane_summary_table(result: ExtractionResult) -> None:
    print("Plane Summary")
    print("  id  set  points     dip  dip_dir      rms      area")
    for plane in result.planes:
        print(
            "  {id:>2d}  {set_id:>3d}  {points:>6d}  {dip:>6.2f}  {dip_dir:>7.2f}  "
            "{rms:>7.5f}  {area:>7.3f}".format(
                id=int(plane["id"]),
                set_id=int(plane["set_id"]),
                points=int(plane["point_count"]),
                dip=float(plane["dip"]),
                dip_dir=float(plane["dip_direction"]),
                rms=float(plane["rms_error"]),
                area=float(plane.get("area", 0.0)),
            )
        )


def _majority_label(labels: np.ndarray) -> int:
    labels = labels.astype(int)
    valid = labels[labels >= 0]
    if len(valid) == 0:
        return -1
    values, counts = np.unique(valid, return_counts=True)
    return int(values[np.argmax(counts)])


def _read_input_normals(point_data: np.ndarray) -> np.ndarray:
    if point_data.shape[1] < 6:
        raise ValueError(
            "--normal-estimation False requires an input file with at least six columns: x y z nx ny nz."
        )
    normals = normalize_vectors(point_data[:, 3:6])
    if not np.all(np.isfinite(normals)):
        raise ValueError("Input normal columns contain NaN or infinite values.")
    return normals


def _map_normals_to_sampled_points(
    raw_points: np.ndarray,
    raw_normals: np.ndarray,
    sampled_points: np.ndarray,
) -> np.ndarray:
    tree = cKDTree(np.asarray(raw_points, dtype=float))
    _, nearest = tree.query(np.asarray(sampled_points, dtype=float), k=1)
    return normalize_vectors(raw_normals[nearest])


def _optional_point_tuple(values: list[float] | None) -> tuple[float, float, float] | None:
    if values is None:
        return None
    return (float(values[0]), float(values[1]), float(values[2]))


def _parse_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    normalized = value.strip().lower()
    if normalized in {"true", "1", "yes", "y", "on"}:
        return True
    if normalized in {"false", "0", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError("Expected True or False.")


def _select_spectral_clustering(spectral_graph_type: str):
    if spectral_graph_type == "normal-only":
        return normal_spectral_clustering
    if spectral_graph_type == "normal-multifeature":
        return normal_multifeature_spectral_clustering
    raise ValueError(f"Unsupported spectral clustering type: {spectral_graph_type}")


def _format_seconds(seconds: float) -> str:
    return f"{seconds:.3f} s"


if __name__ == "__main__":
    main()
