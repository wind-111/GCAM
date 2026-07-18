from __future__ import annotations

import numpy as np

from models import ExtractionResult


ORIENTATION_SET_POINT_SIZE = 1.5
DISCONTINUITY_PLANE_POINT_SIZE = 1.5


def show_extraction_result(
    result: ExtractionResult,
    normal_length: float | None = None,
    normal_every_k: int = 1,
    normal_point_size: float = 1.0,
) -> None:
    """Show colored point clouds with Open3D.

    Window 1: raw point cloud.
    Window 2: downsampled point cloud.
    Window 3: downsampled point normals.
    Window 4: downsampled cloud colored by SpectralClustering++ orientation set.
    Window 5: DBSCAN+RANSAC individual discontinuity planes.
    """
    try:
        import open3d as o3d
    except ImportError as exc:
        raise ImportError("Open3D is required for visualization. Install it with: pip install open3d") from exc

    raw_cloud = _make_uniform_cloud(o3d, result.raw_points, color=(0.68, 0.68, 0.68))
    o3d.visualization.draw_geometries(
        [raw_cloud],
        window_name="01 Raw point cloud",
        width=1200,
        height=800,
    )

    sampled_cloud = _make_uniform_cloud(o3d, result.sampled_points, color=(0.68, 0.68, 0.68))
    o3d.visualization.draw_geometries(
        [sampled_cloud],
        window_name="02 Downsampled point cloud",
        width=1200,
        height=800,
    )

    show_point_normals(
        o3d,
        result.sampled_points,
        result.normals,
        normal_length=normal_length,
        every_k=normal_every_k,
        point_size=normal_point_size,
    )

    set_cloud = _make_colored_cloud(o3d, result.sampled_points, result.set_labels)
    _draw_geometries_with_point_size(
        o3d,
        [set_cloud],
        window_name="04 SpectralClustering++ orientation sets",
        point_size=ORIENTATION_SET_POINT_SIZE,
        width=1200,
        height=800,
    )

    if result.all_planes is not None and len(result.all_planes) > 0:
        plane_points = result.all_planes[:, 0:3]
        plane_labels = result.all_planes[:, 7].astype(int)
    else:
        valid = result.plane_labels >= 0
        plane_points = result.sampled_points[valid]
        plane_labels = result.plane_labels[valid]

    plane_cloud = _make_colored_cloud(o3d, plane_points, plane_labels)
    _draw_geometries_with_point_size(
        o3d,
        [plane_cloud],
        window_name="05 DBSCAN + RANSAC individual planes",
        point_size=DISCONTINUITY_PLANE_POINT_SIZE,
        width=1200,
        height=800,
    )


def show_point_normals(
    o3d,
    points: np.ndarray,
    normals: np.ndarray,
    normal_length: float | None = None,
    every_k: int = 1,
    point_size: float = 1.0,
) -> None:
    points = np.asarray(points, dtype=float)
    normals = _normalize_normals(normals)
    if len(points) == 0:
        return

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.normals = o3d.utility.Vector3dVector(normals)
    pcd.paint_uniform_color([0.0, 0.8, 0.0])

    stride = _normal_display_stride(every_k)
    points_ds = points[::stride]
    normals_ds = normals[::stride]
    length = _normal_display_length(points, normal_length)

    line_points = np.vstack((points_ds, points_ds + normals_ds * length))
    count = len(points_ds)
    lines = np.column_stack((np.arange(count), np.arange(count) + count)).astype(np.int32)
    line_set = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector(line_points)
    line_set.lines = o3d.utility.Vector2iVector(lines)
    line_set.paint_uniform_color([0.0, 0.2, 1.0])

    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name="03 Learned normal vectors", width=1280, height=720)
    vis.add_geometry(pcd)
    vis.add_geometry(line_set)
    opt = vis.get_render_option()
    opt.point_size = float(point_size)
    opt.line_width = 1.0
    opt.background_color = np.array([1.0, 1.0, 1.0])
    vis.run()
    vis.destroy_window()


def _draw_geometries_with_point_size(
    o3d,
    geometries: list,
    window_name: str,
    point_size: float,
    width: int,
    height: int,
) -> None:
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name=window_name, width=width, height=height)
    for geometry in geometries:
        vis.add_geometry(geometry)
    opt = vis.get_render_option()
    opt.point_size = float(point_size)
    opt.background_color = np.array([1.0, 1.0, 1.0])
    vis.run()
    vis.destroy_window()


def _make_colored_cloud(o3d, points: np.ndarray, labels: np.ndarray):
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(np.asarray(points, dtype=float))
    cloud.colors = o3d.utility.Vector3dVector(_label_colors(labels))
    return cloud


def _make_uniform_cloud(o3d, points: np.ndarray, color: tuple[float, float, float]):
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(np.asarray(points, dtype=float))
    cloud.paint_uniform_color(list(color))
    return cloud


def _label_colors(labels: np.ndarray) -> np.ndarray:
    labels = np.asarray(labels, dtype=int)
    colors = np.full((len(labels), 3), 0.72, dtype=float)
    valid_labels = sorted(int(label) for label in np.unique(labels) if label >= 0)
    palette = _palette(max(len(valid_labels), 1))
    for i, label in enumerate(valid_labels):
        colors[labels == label] = palette[i]
    return colors


def _palette(count: int) -> np.ndarray:
    golden_ratio = 0.618033988749895
    hues = (np.arange(count) * golden_ratio) % 1.0
    return np.asarray([_hsv_to_rgb(hue, 0.72, 0.95) for hue in hues], dtype=float)


def _normalize_normals(normals: np.ndarray) -> np.ndarray:
    normals = np.asarray(normals, dtype=float)
    norm = np.linalg.norm(normals, axis=1, keepdims=True)
    return normals / np.maximum(norm, 1e-12)


def _normal_display_stride(every_k: int) -> int:
    return int(max(1, every_k))


def _normal_display_length(points: np.ndarray, normal_length: float | None) -> float:
    if normal_length is not None and normal_length > 0:
        return float(normal_length)
    span = np.ptp(points, axis=0)
    diagonal = float(np.linalg.norm(span))
    return max(diagonal * 0.015, 1e-6)


def _hsv_to_rgb(h: float, s: float, v: float) -> tuple[float, float, float]:
    i = int(h * 6.0)
    f = h * 6.0 - i
    p = v * (1.0 - s)
    q = v * (1.0 - f * s)
    t = v * (1.0 - (1.0 - f) * s)
    i %= 6
    if i == 0:
        return v, t, p
    if i == 1:
        return q, v, p
    if i == 2:
        return p, v, t
    if i == 3:
        return p, q, v
    if i == 4:
        return t, p, v
    return v, p, q
