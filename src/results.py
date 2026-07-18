from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Optional, Union

import numpy as np

from models import ExtractionConfig, ExtractionResult


def write_guan_outputs(
    output_dir: Union[str, Path],
    result: ExtractionResult,
    config: ExtractionConfig,
) -> dict[str, Path]:
    """Write Daghigh-style result files plus Guan step-by-step intermediates."""
    root_dir = Path(output_dir)
    root_dir.mkdir(parents=True, exist_ok=True)
    directory = _make_timestamped_run_dir(root_dir)
    orientation_set_count = _count_orientation_sets(result)

    paths = {
        "run_dir": directory,
        "clustering_analysis": directory / f"{orientation_set_count}_clustering_analysis.txt",
        "all_planes": directory / "all_planes.txt",
        "orientations": directory / "orientations.txt",
        "parameters": directory / "parameters.txt",
        "downsampled_point_cloud": directory / "downsampled_point_cloud.txt",
        "downsampled_points": directory / "01_downsampled_points.txt",
        "downsample_report": directory / "01_voxel_downsample_report.txt",
        "learned_normals": directory / "02_learned_normals.txt",
        "spectral_embedding": directory / "03_spectral_embedding.txt",
        "spectral_membership": directory / "03_spectral_membership.txt",
        "spectral_centers": directory / "03_spectral_centers.txt",
        "spectral_eigenvalues": directory / "03_spectral_eigenvalues.txt",
        "spectral_objective": directory / "03_fuzzy_objective.txt",
        "validity_indices_scores": directory / "03_validity_indices_scores.txt",
        "validity_indices_comparison": directory / "03_validity_indices_comparison.png",
        "run_parameters": directory / "run_parameters.txt",
    }

    _write_clustering_analysis(paths["clustering_analysis"], result)
    all_planes = _write_all_planes(paths["all_planes"], result)
    paths.update(_write_joint_set_files(directory, all_planes))
    _write_orientations(paths["orientations"], result)
    _write_parameters(paths["parameters"], result)
    _write_intermediates(paths, result, config)
    _write_tree_file(root_dir)
    return paths


def _make_timestamped_run_dir(root_dir: Path) -> Path:
    timestamp = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    run_dir = root_dir / timestamp
    suffix = 1
    while run_dir.exists():
        run_dir = root_dir / f"{timestamp}_{suffix:02d}"
        suffix += 1
    run_dir.mkdir(parents=True)
    return run_dir


def _write_tree_file(root_dir: Path) -> None:
    lines = [str(root_dir), "."]
    run_dirs = sorted(path for path in root_dir.iterdir() if path.is_dir())
    for index, run_dir in enumerate(run_dirs):
        branch = "`-- " if index == len(run_dirs) - 1 else "+-- "
        child_prefix = "    " if index == len(run_dirs) - 1 else "|   "
        lines.append(f"{branch}{run_dir.name}")
        files = sorted(path.name for path in run_dir.iterdir() if path.is_file())
        for file_index, file_name in enumerate(files):
            file_branch = "`-- " if file_index == len(files) - 1 else "+-- "
            lines.append(f"{child_prefix}{file_branch}{file_name}")
    (root_dir / "tree.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _count_orientation_sets(result: ExtractionResult) -> int:
    return int(sum(1 for label in np.unique(result.set_labels) if label >= 0))


def _write_clustering_analysis(path: Path, result: ExtractionResult) -> None:
    rows = np.column_stack((result.sampled_points, result.normals, result.set_labels.astype(float)))
    np.savetxt(path, rows, delimiter=",", fmt=["%.3f", "%.3f", "%.3f", "%.15g", "%.15g", "%.15g", "%.0f"])


def _write_all_planes(path: Path, result: ExtractionResult) -> np.ndarray:
    if result.all_planes is not None and len(result.all_planes) > 0:
        np.savetxt(path, result.all_planes, delimiter=",", fmt="%.3f")
        return result.all_planes

    rows = []
    for plane in sorted(result.planes, key=lambda item: int(item["id"])):
        plane_id = int(plane["id"])
        mask = result.plane_labels == plane_id
        points = result.sampled_points[mask]
        if len(points) == 0:
            continue
        normal = np.array([plane["normal_x"], plane["normal_y"], plane["normal_z"]], dtype=float)
        normals = np.repeat(normal[None, :], len(points), axis=0)
        set_ids = np.full((len(points), 1), float(plane["set_id"]))
        plane_ids = np.full((len(points), 1), float(plane_id))
        rows.append(np.column_stack((points, normals, set_ids, plane_ids)))

    data = np.vstack(rows) if rows else np.empty((0, 8), dtype=float)
    np.savetxt(path, data, delimiter=",", fmt="%.3f")
    return data


def _write_joint_set_files(directory: Path, all_planes: np.ndarray) -> dict[str, Path]:
    paths = {}
    if all_planes is None or len(all_planes) == 0:
        return paths

    for set_id in sorted(int(label) for label in np.unique(all_planes[:, 6])):
        set_rows = all_planes[all_planes[:, 6] == set_id]
        output_rows = set_rows[:, [0, 1, 2, 3, 4, 5, 7]]
        path = directory / f"Joint set {set_id}.txt"
        np.savetxt(path, output_rows, delimiter=",", fmt="%.3f")
        paths[f"joint_set_{set_id}"] = path
    return paths


def _write_orientations(path: Path, result: ExtractionResult) -> None:
    rows = [
        [float(plane["dip"]), float(plane["dip_direction"]), float(plane["id"])]
        for plane in sorted(result.planes, key=lambda item: int(item["id"]))
    ]
    data = np.asarray(rows, dtype=float) if rows else np.empty((0, 3), dtype=float)
    np.savetxt(path, data, delimiter=",", fmt="%.3f")


def _write_parameters(path: Path, result: ExtractionResult) -> None:
    rows = [
        [
            float(plane["normal_x"]),
            float(plane["normal_y"]),
            float(plane["normal_z"]),
            float(plane["offset"]),
            float(plane["id"]),
        ]
        for plane in sorted(result.planes, key=lambda item: int(item["id"]))
    ]
    data = np.asarray(rows, dtype=float) if rows else np.empty((0, 5), dtype=float)
    np.savetxt(path, data, delimiter=",", fmt="%.3f")


def _write_intermediates(paths: dict[str, Path], result: ExtractionResult, config: ExtractionConfig) -> None:
    np.savetxt(paths["downsampled_point_cloud"], result.sampled_points, delimiter=",", fmt="%.6f")
    np.savetxt(paths["downsampled_points"], result.sampled_points, delimiter=",", fmt="%.6f")
    normal_rows = np.column_stack((result.sampled_points, result.normals))
    np.savetxt(paths["learned_normals"], normal_rows, delimiter=",", fmt="%.9f")
    np.savetxt(paths["spectral_embedding"], result.spectral_embedding, delimiter=",", fmt="%.9f")
    np.savetxt(paths["spectral_membership"], result.spectral_membership, delimiter=",", fmt="%.9f")
    np.savetxt(paths["spectral_centers"], result.spectral_centers, delimiter=",", fmt="%.9f")
    np.savetxt(paths["spectral_eigenvalues"], result.spectral_eigenvalues, delimiter=",", fmt="%.12f")
    objective = np.asarray(result.spectral_objective, dtype=float)
    if objective.size == 0:
        objective = np.empty((0,), dtype=float)
    np.savetxt(paths["spectral_objective"], objective, delimiter=",", fmt="%.12f")
    _write_validity_indices_scores(paths["validity_indices_scores"], result.validity_scores)
    _write_validity_indices_comparison(paths["validity_indices_comparison"], result.validity_scores)
    _write_downsample_report(paths["downsample_report"], result.downsample_report)
    paths["run_parameters"].write_text(_config_text(config), encoding="utf-8")


def _write_downsample_report(path: Path, report: list[dict]) -> None:
    columns = [
        "method",
        "voxel_size",
        "normal_feature_k",
        "feature_source",
        "input_points",
        "point_count",
        "retention",
        "compression",
    ]
    with path.open("w", encoding="utf-8") as f:
        f.write(",".join(columns) + "\n")
        for row in report:
            f.write(",".join(str(row.get(column, "")) for column in columns) + "\n")


def _write_validity_indices_scores(path: Path, scores: list[dict]) -> None:
    columns = [
        "k",
        "ncut",
        "q_graph",
        "q_eig",
        "q_sph",
        "q_pen",
        "q_graph_norm",
        "q_eig_norm",
        "q_sph_norm",
        "q_pen_norm",
        "si",
        "chi",
        "dbi",
        "xbi",
        "si_norm",
        "chi_norm",
        "dbi_norm",
        "xbi_norm",
        "moscvi",
        "moscvi_norm",
    ]
    with path.open("w", encoding="utf-8") as f:
        f.write(",".join(columns) + "\n")
        for row in scores:
            f.write(",".join(str(row.get(column, "")) for column in columns) + "\n")


def _write_validity_indices_comparison(path: Path, scores: list[dict]) -> None:
    """Draw SI, CHI, DBI, XBI and MOSCVI normalized curves versus K.

    All plotted values are in [0, 1], and larger values indicate better clustering.
    For DBI and XBI, the spectral clustering implementation has already converted them to
    larger-is-better scores before Min-Max normalization.
    """
    if not scores:
        return

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    k_values = np.asarray([int(row["k"]) for row in scores], dtype=int)

    def values_for(primary: str, fallback: Optional[str] = None) -> Optional[np.ndarray]:
        if all(primary in row and row.get(primary, "") != "" for row in scores):
            return np.asarray([float(row[primary]) for row in scores], dtype=float)
        if fallback and all(fallback in row and row.get(fallback, "") != "" for row in scores):
            raw = np.asarray([float(row[fallback]) for row in scores], dtype=float)
            low = float(np.min(raw))
            high = float(np.max(raw))
            return (raw - low) / (high - low + 1e-12)
        return None

    curves = [
        ("SI", values_for("si_norm", "si"), "#1f77b4", "o"),
        ("CHI", values_for("chi_norm", "chi"), "#ff7f0e", "s"),
        ("DBI", values_for("dbi_norm", "dbi"), "#2ca02c", "^"),
        ("XBI", values_for("xbi_norm", "xbi"), "#9467bd", "D"),
        ("MOSCVI", values_for("moscvi_norm", "moscvi"), "#d62728", "*"),
    ]
    curves = [item for item in curves if item[1] is not None]
    if not curves:
        return

    moscvi_values = values_for("moscvi_norm", "moscvi")
    if moscvi_values is None:
        moscvi_values = curves[-1][1]
    best_index = int(np.argmax(moscvi_values))
    best_k = int(k_values[best_index])
    best_value = float(moscvi_values[best_index])

    plt.rcParams["font.family"] = "Times New Roman"
    plt.rcParams["mathtext.fontset"] = "stix"
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(7.6, 4.9), dpi=300)
    for label, values, color, marker in curves:
        ax.plot(
            k_values,
            values,
            color=color,
            marker=marker,
            linewidth=1.8,
            markersize=5.0,
            label=label,
        )

    ax.scatter([best_k], [best_value], color="#d62728", s=64, zorder=4)

    ax.set_title(
        "Normalized Clustering Validity Indices versus Candidate K",
        fontname="Times New Roman",
        fontsize=14,
        fontweight="bold",
    )
    ax.set_xlabel("Candidate number of discontinuity sets K", fontname="Times New Roman", fontsize=12)
    ax.set_ylabel("Normalized validity score", fontname="Times New Roman", fontsize=12)
    ax.set_xticks(k_values)
    ax.set_ylim(-0.05, 1.05)
    ax.legend(prop={"family": "Times New Roman", "size": 10}, frameon=False, ncol=3)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontname("Times New Roman")
        label.set_fontsize(11)
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _config_text(config: ExtractionConfig) -> str:
    lines = ["Guan_Orientation_2026 run parameters"]
    for key, value in sorted(config.__dict__.items()):
        lines.append(f"{key}: {value}")
    return "\n".join(lines) + "\n"
