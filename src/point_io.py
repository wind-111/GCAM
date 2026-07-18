from __future__ import annotations

from pathlib import Path
from typing import Union

import numpy as np


def read_point_cloud(path: Union[str, Path], delimiter: Union[str, None] = None) -> np.ndarray:
    """Read a text point cloud whose first three columns are x, y, z."""
    data = read_point_cloud_array(path, delimiter=delimiter)
    return np.asarray(data[:, :3], dtype=float)


def read_point_cloud_array(path: Union[str, Path], delimiter: Union[str, None] = None) -> np.ndarray:
    """Read a text point cloud array with at least x, y, z columns."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(file_path)

    data = np.loadtxt(file_path, delimiter=delimiter, comments=["#", "//"])
    if data.ndim == 1:
        data = data.reshape(1, -1)
    if data.shape[1] < 3:
        raise ValueError("Point cloud file must contain at least three columns: x y z.")
    return np.asarray(data, dtype=float)


def write_results_csv(path: Union[str, Path], rows: list[dict]) -> None:
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "id",
        "set_id",
        "point_count",
        "dip_direction",
        "dip",
        "normal_x",
        "normal_y",
        "normal_z",
        "offset",
        "area",
        "rms_error",
    ]

    with file_path.open("w", encoding="utf-8") as f:
        f.write(",".join(columns) + "\n")
        for row in rows:
            values = [row.get(column, "") for column in columns]
            f.write(",".join(str(value) for value in values) + "\n")
