"""Generate compact PNG previews of the 2D response map and 3D cube."""

from io import BytesIO

import numpy as np


def create_previews(result: dict, data) -> tuple[bytes, bytes]:
    """Return PNG bytes so no temporary project or app-asset files are needed."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    volume = result["response_cube"]
    response = volume.max(axis=1)
    ilines, xlines = np.unique(data.inlines), np.unique(data.crosslines)
    grid = np.zeros((len(ilines), len(xlines)), dtype=np.float32)
    row_idx = np.searchsorted(ilines, data.inlines)
    col_idx = np.searchsorted(xlines, data.crosslines)
    np.maximum.at(grid, (row_idx, col_idx), response)
    grid[grid == 0] = np.nan

    figure, axis = plt.subplots(figsize=(9, 6), constrained_layout=True)
    if np.isfinite(grid).any():
        image = axis.imshow(grid.T, origin="lower", aspect="auto", interpolation="nearest", cmap="turbo")
        figure.colorbar(image, ax=axis, label="Максимальный отклик")
    else:
        axis.text(0.5, 0.5, "Нет ненулевых данных", ha="center", va="center", transform=axis.transAxes)
    axis.set(title="2D карта максимального отклика по времени", xlabel="Inline index", ylabel="Crossline index")
    map_buffer = BytesIO()
    figure.savefig(map_buffer, format="png", dpi=130)
    plt.close(figure)

    points = np.argwhere(volume > 0)
    if len(points) > 3500:
        points = points[np.linspace(0, len(points) - 1, 3500, dtype=int)]
    trace_indices, time_indices = points[:, 0], points[:, 1]
    xs = data.crosslines[trace_indices]
    ys = data.inlines[trace_indices]
    zs = result["start_ms"] + time_indices * result["dt_ms"]
    values = volume[trace_indices, time_indices]
    figure = plt.figure(figsize=(9, 6), constrained_layout=True)
    axis3d = figure.add_subplot(111, projection="3d")
    if len(points):
        cloud = axis3d.scatter(xs, ys, zs, c=values, cmap="turbo", s=5, alpha=0.75)
        figure.colorbar(cloud, ax=axis3d, shrink=0.65, label="Отклик")
    axis3d.set(title="3D предпросмотр отклика (подвыборка)", xlabel="Crossline", ylabel="Inline", zlabel="Время, мс")
    axis3d.invert_zaxis()
    cube_buffer = BytesIO()
    figure.savefig(cube_buffer, format="png", dpi=130)
    plt.close(figure)
    return map_buffer.getvalue(), cube_buffer.getvalue()
