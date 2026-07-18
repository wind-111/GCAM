from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import open3d as o3d


DEFAULT_RESULT_DIR = Path(
    r"D:\Code\Research\my_papers\Orientation_research\Guan_Orientation_2026"
    r"\outputs\Terrace_normalmaulti\2026-07-04-20-14-42"
)

COLOR_TABLE = np.asarray(
    [
        [0.902, 0.098, 0.294],
        [0.235, 0.706, 0.294],
        [0.000, 0.510, 0.784],
        [0.961, 0.510, 0.188],
        [0.569, 0.118, 0.706],
        [0.275, 0.941, 0.941],
        [0.941, 0.196, 0.902],
        [0.824, 0.706, 0.549],
        [0.000, 0.502, 0.502],
        [0.902, 0.745, 1.000],
        [0.502, 0.000, 0.000],
        [0.667, 1.000, 0.765],
        [0.502, 0.502, 0.000],
        [0.000, 0.000, 0.459],
        [1.000, 0.706, 0.706],
    ],
    dtype=float,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Visualize selected plane ids from a Guan/Daghigh-style all_planes.txt file. "
            "The base cloud is gray; selected plane ids are highlighted with different colors."
        )
    )
    parser.add_argument(
        "result_dir",
        nargs="?",
        default=str(DEFAULT_RESULT_DIR),
        help="Timestamp result folder containing all_planes.txt.",
    )
    parser.add_argument(
        "--plane-ids",
        default=None,
        help="Plane ids to show, for example: 0,3,8 or 0 3 8 or 0-4.",
    )
    parser.add_argument("--point-size", type=float, default=3.0, help="Open3D point size.")
    parser.add_argument("--base-gray", type=float, default=0.68, help="Gray value for non-selected points.")
    parser.add_argument("--list-only", action="store_true", help="Only print available plane ids and exit.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result_dir = Path(args.result_dir)
    all_planes_path = result_dir / "all_planes.txt"
    if not all_planes_path.exists():
        raise FileNotFoundError(f"Cannot find all_planes.txt: {all_planes_path}")

    data = load_all_planes(all_planes_path)
    points = data[:, :3]
    plane_ids = data[:, -1].astype(int)
    available = summarize_plane_ids(plane_ids)

    print_available_planes(available)
    if args.list_only:
        return

    selected_ids = parse_plane_ids(args.plane_ids, available.keys()) if args.plane_ids else prompt_plane_ids(available.keys())
    while selected_ids:
        show_planes(
            points=points,
            plane_ids=plane_ids,
            selected_ids=selected_ids,
            title=f"{result_dir.name} | selected planes: {', '.join(map(str, selected_ids))}",
            point_size=args.point_size,
            base_gray=args.base_gray,
        )
        if args.plane_ids:
            break
        selected_ids = prompt_plane_ids(available.keys())


def load_all_planes(path: Path) -> np.ndarray:
    try:
        data = np.loadtxt(path, delimiter=",")
    except ValueError:
        data = np.loadtxt(path)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    if data.shape[1] < 4:
        raise ValueError("all_planes.txt must contain at least x,y,z,plane_id columns.")
    return data


def summarize_plane_ids(plane_ids: np.ndarray) -> dict[int, int]:
    ids, counts = np.unique(plane_ids.astype(int), return_counts=True)
    return {int(pid): int(count) for pid, count in zip(ids, counts)}


def print_available_planes(available: dict[int, int]) -> None:
    print("\nAvailable plane ids from all_planes.txt last column:")
    print("  id : point_count")
    for pid, count in available.items():
        print(f"  {pid:>3d}: {count}")
    print("\nInput examples: 0 | 0,3,8 | 0 3 8 | 0-4 | q")


def prompt_plane_ids(available_ids: set[int] | list[int] | dict[int, int]) -> list[int]:
    while True:
        text = input("\nEnter plane id(s) to highlight, or q to quit: ").strip()
        if text.lower() in {"q", "quit", "exit"}:
            return []
        try:
            return parse_plane_ids(text, available_ids)
        except ValueError as exc:
            print(f"Invalid input: {exc}")


def parse_plane_ids(text: str, available_ids: set[int] | list[int] | dict[int, int]) -> list[int]:
    if isinstance(available_ids, dict):
        valid_ids = set(available_ids.keys())
    else:
        valid_ids = set(int(item) for item in available_ids)

    normalized = text.replace(",", " ")
    selected: list[int] = []
    for token in normalized.split():
        if "-" in token:
            start_text, end_text = token.split("-", 1)
            start = int(start_text)
            end = int(end_text)
            step = 1 if end >= start else -1
            selected.extend(range(start, end + step, step))
        else:
            selected.append(int(token))

    selected = list(dict.fromkeys(selected))
    if not selected:
        raise ValueError("please enter at least one plane id.")

    missing = [pid for pid in selected if pid not in valid_ids]
    if missing:
        raise ValueError(f"plane id(s) not found: {missing}")
    return selected


def show_planes(
    points: np.ndarray,
    plane_ids: np.ndarray,
    selected_ids: list[int],
    title: str,
    point_size: float,
    base_gray: float,
) -> None:
    colors = np.full((len(points), 3), float(np.clip(base_gray, 0.0, 1.0)), dtype=float)
    for color_index, pid in enumerate(selected_ids):
        colors[plane_ids == pid] = COLOR_TABLE[color_index % len(COLOR_TABLE)]

    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points)
    cloud.colors = o3d.utility.Vector3dVector(colors)

    axes = o3d.geometry.TriangleMesh.create_coordinate_frame(
        size=max(float(np.linalg.norm(np.ptp(points, axis=0))) * 0.05, 1.0),
        origin=points.mean(axis=0),
    )

    visualizer = o3d.visualization.Visualizer()
    visualizer.create_window(window_name=title, width=1280, height=800)
    visualizer.add_geometry(cloud)
    visualizer.add_geometry(axes)
    render_option = visualizer.get_render_option()
    render_option.point_size = float(point_size)
    render_option.background_color = np.asarray([1.0, 1.0, 1.0])
    visualizer.run()
    visualizer.destroy_window()


if __name__ == "__main__":
    main()
