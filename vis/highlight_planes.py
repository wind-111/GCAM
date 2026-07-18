from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

from geometry import normal_to_dip_direction_dip
from ransac import ransac_plane


DEFAULT_RESULT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "Terrace_normalmaulti"
    / "2026-07-04-20-14-42"
)

PALETTE = np.asarray(
    [
        [0.95, 0.20, 0.20],
        [0.10, 0.45, 0.95],
        [0.10, 0.70, 0.25],
        [0.95, 0.65, 0.10],
        [0.60, 0.25, 0.90],
        [0.05, 0.75, 0.75],
        [0.95, 0.25, 0.70],
        [0.65, 0.45, 0.20],
        [0.20, 0.20, 0.20],
        [0.55, 0.80, 0.10],
    ],
    dtype=float,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Interactively highlight plane ids from all_planes.txt and refit each "
            "selected plane with the project's RANSAC orientation algorithm."
        )
    )
    parser.add_argument(
        "result_dir",
        nargs="?",
        default=str(DEFAULT_RESULT_DIR),
        help="Timestamped result folder containing all_planes.txt.",
    )
    parser.add_argument(
        "--ransac-threshold",
        type=float,
        default=None,
        help="Override RANSAC distance threshold. Defaults to run_parameters.txt.",
    )
    parser.add_argument(
        "--ransac-iterations",
        type=int,
        default=None,
        help="Override RANSAC iteration count. Defaults to run_parameters.txt.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=None,
        help="Override random seed. Defaults to run_parameters.txt or 42.",
    )
    parser.add_argument(
        "--point-size",
        type=float,
        default=2.0,
        help="Open3D point size used for the displayed cloud.",
    )
    parser.add_argument(
        "--background-gray",
        type=float,
        default=0.72,
        help="Gray value for unselected all_planes points, in [0, 1].",
    )
    parser.add_argument(
        "--no-view",
        action="store_true",
        help="Only print available ids and RANSAC orientation results; do not open Open3D windows.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result_dir = Path(args.result_dir)
    all_planes_path = result_dir / "all_planes.txt"
    if not all_planes_path.exists():
        raise FileNotFoundError(f"Cannot find all_planes.txt: {all_planes_path}")

    data = np.loadtxt(all_planes_path, delimiter=",")
    if data.ndim == 1:
        data = data[None, :]
    if data.shape[1] < 8:
        raise ValueError("all_planes.txt must contain at least 8 columns: x,y,z,nx,ny,nz,set_id,plane_id.")

    params = read_run_parameters(result_dir / "run_parameters.txt")
    ransac_threshold = args.ransac_threshold
    if ransac_threshold is None:
        ransac_threshold = float(params.get("ransac_threshold", 0.03))
    ransac_iterations = args.ransac_iterations
    if ransac_iterations is None:
        ransac_iterations = int(float(params.get("ransac_iterations", 300)))
    random_state = args.random_state
    if random_state is None:
        random_state = int(float(params.get("random_state", 42)))

    print(f"Result folder: {result_dir}")
    print(f"Loaded all_planes.txt: {len(data)} points, {data.shape[1]} columns")
    print(
        "RANSAC parameters: threshold={:.6g}, iterations={}, random_state={}".format(
            ransac_threshold,
            ransac_iterations,
            random_state,
        )
    )
    print_available_plane_ids(data)

    while True:
        text = input("\nInput plane id(s), e.g. 3 or 3,5,8; q to quit: ").strip()
        if text.lower() in {"q", "quit", "exit"}:
            print("Quit.")
            return
        try:
            selected_ids = parse_plane_ids(text)
            if not selected_ids:
                print("No plane id entered.")
                continue
            missing = [plane_id for plane_id in selected_ids if not np.any(plane_ids(data) == plane_id)]
            if missing:
                print(f"Unknown plane id(s): {missing}")
                continue
            print_fit_table(data, selected_ids, ransac_threshold, ransac_iterations, random_state)
            if not args.no_view:
                show_highlighted_planes(
                    data,
                    selected_ids,
                    point_size=args.point_size,
                    background_gray=args.background_gray,
                )
        except Exception as exc:
            print(f"Error: {exc}")


def read_run_parameters(path: Path) -> dict[str, str]:
    params: dict[str, str] = {}
    if not path.exists():
        return params
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        params[key.strip()] = value.strip()
    return params


def plane_ids(data: np.ndarray) -> np.ndarray:
    return np.rint(data[:, -1]).astype(int)


def set_ids(data: np.ndarray) -> np.ndarray:
    return np.rint(data[:, -2]).astype(int)


def print_available_plane_ids(data: np.ndarray) -> None:
    ids = plane_ids(data)
    sets = set_ids(data)
    print("\nAvailable plane ids from all_planes.txt:")
    print("  plane_id  set_id(s)  point_count")
    for plane_id in sorted(np.unique(ids)):
        mask = ids == plane_id
        set_values = ",".join(str(item) for item in sorted(np.unique(sets[mask])))
        print(f"  {plane_id:>8d}  {set_values:>9s}  {int(mask.sum()):>11d}")


def parse_plane_ids(text: str) -> list[int]:
    values = [item for item in re.split(r"[\s,;]+", text.strip()) if item]
    return [int(item) for item in values]


def print_fit_table(
    data: np.ndarray,
    selected_ids: list[int],
    ransac_threshold: float,
    ransac_iterations: int,
    random_state: int,
) -> None:
    ids = plane_ids(data)
    sets = set_ids(data)
    print("\nRANSAC refit orientation:")
    print("  plane  set  points  inliers  dip_dir     dip       rms        A        B        C        D")
    for offset, plane_id in enumerate(selected_ids):
        mask = ids == plane_id
        points = data[mask, :3]
        model = ransac_plane(
            points,
            threshold=ransac_threshold,
            max_iterations=ransac_iterations,
            random_state=random_state + int(plane_id) + offset,
        )
        normal = model.normal.copy()
        plane_offset = float(model.offset)
        if normal[2] < 0:
            normal = -normal
            plane_offset = -plane_offset
        dip_direction, dip = normal_to_dip_direction_dip(normal)
        set_value = majority_value(sets[mask])
        print(
            "  {plane:>5d}  {set_id:>3d}  {points:>6d}  {inliers:>7d}  "
            "{dip_dir:>7.2f}  {dip:>6.2f}  {rms:>8.5f}  "
            "{a:>7.3f}  {b:>7.3f}  {c:>7.3f}  {d:>7.3f}".format(
                plane=plane_id,
                set_id=set_value,
                points=len(points),
                inliers=int(model.inlier_mask.sum()),
                dip_dir=dip_direction,
                dip=dip,
                rms=model.rms_error,
                a=float(normal[0]),
                b=float(normal[1]),
                c=float(normal[2]),
                d=plane_offset,
            )
        )


def majority_value(values: np.ndarray) -> int:
    unique, counts = np.unique(values.astype(int), return_counts=True)
    return int(unique[np.argmax(counts)])


def show_highlighted_planes(
    data: np.ndarray,
    selected_ids: list[int],
    point_size: float,
    background_gray: float,
) -> None:
    try:
        import open3d as o3d
    except ImportError as exc:
        raise ImportError("Open3D is required for visualization. Install it or run in the sklearn environment.") from exc

    points = data[:, :3]
    ids = plane_ids(data)
    colors = np.full((len(points), 3), float(np.clip(background_gray, 0.0, 1.0)), dtype=float)
    for index, plane_id in enumerate(selected_ids):
        colors[ids == plane_id] = PALETTE[index % len(PALETTE)]

    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points)
    cloud.colors = o3d.utility.Vector3dVector(colors)

    window_name = "Highlighted plane id(s): " + ", ".join(str(item) for item in selected_ids)
    visualizer = o3d.visualization.Visualizer()
    visualizer.create_window(window_name=window_name, width=1280, height=850)
    visualizer.add_geometry(cloud)
    options = visualizer.get_render_option()
    options.point_size = float(point_size)
    options.background_color = np.asarray([1.0, 1.0, 1.0], dtype=float)
    visualizer.run()
    visualizer.destroy_window()


if __name__ == "__main__":
    main()
