"""Render the diagnostic and spatial plots from the seismic workflow."""

from io import BytesIO

import numpy as np


def _save_png(figure) -> bytes:
    import matplotlib.pyplot as plt

    buffer = BytesIO()
    figure.savefig(buffer, format="png", dpi=130, bbox_inches="tight")
    plt.close(figure)
    return buffer.getvalue()


def _geometry(data):
    ilines, xlines = np.unique(data.inlines), np.unique(data.crosslines)
    shape = (len(xlines), len(ilines))
    trace_xl = np.searchsorted(xlines, data.crosslines)
    trace_il = np.searchsorted(ilines, data.inlines)
    top = np.full(shape, np.nan, dtype=np.float32)
    bottom = np.full(shape, np.nan, dtype=np.float32)
    counts = np.zeros(shape, dtype=np.int32)
    top_sum = np.zeros(shape, dtype=np.float64)
    bottom_sum = np.zeros(shape, dtype=np.float64)
    np.add.at(top_sum, (trace_xl, trace_il), data.top_ms)
    np.add.at(bottom_sum, (trace_xl, trace_il), data.bottom_ms)
    np.add.at(counts, (trace_xl, trace_il), 1)
    present = counts > 0
    top[present] = top_sum[present] / counts[present]
    bottom[present] = bottom_sum[present] / counts[present]
    return ilines, xlines, trace_il, trace_xl, top, bottom


def _map_at_slice(result, data, geometry, mode, value):
    ilines, xlines, trace_il, trace_xl, top, bottom = geometry
    response = result["response_cube"]
    classes = result["display_class_cube"]
    time_axis = result["start_ms"] + np.arange(response.shape[1]) * result["dt_ms"]
    mapped = np.full((len(xlines), len(ilines)), np.nan, dtype=np.float32)
    for trace_i, (xl_i, il_i) in enumerate(zip(trace_xl, trace_il)):
        sample_time = top[xl_i, il_i] + value if mode == "horizon" else value
        if not time_axis[0] <= sample_time <= time_axis[-1]:
            continue
        sample = np.interp(sample_time, time_axis, np.arange(len(time_axis)))
        low = int(np.floor(sample))
        high = min(low + 1, len(time_axis) - 1)
        alpha = sample - low
        class_i = int(np.clip(round(sample), 0, len(time_axis) - 1))
        if classes[trace_i, class_i] >= 0:
            mapped[xl_i, il_i] = (
                (1.0 - alpha) * response[trace_i, low] + alpha * response[trace_i, high]
            )
    title = (
        f"Срез отклика вдоль кровли: смещение {value:+.1f} мс"
        if mode == "horizon" else f"Горизонтальный срез отклика: {value:.1f} мс"
    )
    return mapped, top, bottom, ilines, xlines, title


def _sample_points(volume: np.ndarray, max_points: int = 7000):
    total = int(np.count_nonzero(volume))
    if not total:
        return np.empty((0, 2), dtype=np.int32)
    rng = np.random.default_rng(42)
    points = []
    for trace_i, trace in enumerate(volume):
        samples = np.flatnonzero(trace)
        if len(samples) > max_points:
            samples = rng.choice(samples, max_points, replace=False)
        elif total > max_points and len(samples):
            budget = max(1, int(round(max_points * len(samples) / total)))
            if len(samples) > budget:
                samples = rng.choice(samples, budget, replace=False)
        points.extend((trace_i, int(sample)) for sample in samples)
    if len(points) > max_points:
        selected = rng.choice(len(points), max_points, replace=False)
        points = [points[index] for index in selected]
    return np.asarray(points, dtype=np.int32).reshape(-1, 2)


def create_map_preview(result: dict, data, mode: str = "horizon", value: float = 0.0) -> bytes:
    """Render a structural horizon or constant-time response slice."""
    if mode not in {"horizon", "time"}:
        raise ValueError(f"Неизвестный режим среза: {mode}")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    geometry = _geometry(data)
    mapped, top, bottom, ilines, xlines, title = _map_at_slice(result, data, geometry, mode, value)
    figure, axis = plt.subplots(figsize=(10, 8), constrained_layout=True)
    cmap = plt.get_cmap("turbo").with_extremes(bad="#EAEAEA")
    image = axis.imshow(mapped.T, origin="lower", aspect="auto",
                        extent=[xlines.min(), xlines.max(), ilines.min(), ilines.max()],
                        cmap=cmap, interpolation="nearest")
    if np.isfinite(top).sum() >= 4:
        xx, yy = np.meshgrid(xlines, ilines, indexing="xy")
        if np.nanmin(top) < np.nanmax(top):
            top_lines = axis.contour(xx, yy, top.T, levels=10, colors="black",
                                     linewidths=0.7, alpha=0.6)
            axis.clabel(top_lines, inline=True, fontsize=7, fmt="%.0f мс")
        if np.nanmin(bottom) < np.nanmax(bottom):
            axis.contour(xx, yy, bottom.T, levels=10, colors="gray",
                         linestyles="--", linewidths=0.8, alpha=0.8)
    figure.colorbar(image, ax=axis, label="Корреляция / вероятность")
    axis.legend(handles=[
        Patch(color="#EAEAEA", label="Нет данных / вне интервала"),
        Line2D([0], [0], color="black", label="Изохроны кровли"),
        Line2D([0], [0], color="gray", linestyle="--", label="Изохроны подошвы"),
    ], loc="upper right", fontsize=8)
    axis.set(title=title, xlabel="Кросслайн", ylabel="Инлайн")
    axis.grid(True, color="gray", alpha=0.25, linestyle=":")
    return _save_png(figure)


def create_previews(result: dict, data) -> dict[str, bytes]:
    """Render the notebook's distributions, facies, map and 3D cube previews."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    response = result["response_cube"]
    classes = result["display_class_cube"]
    geometry = _geometry(data)
    ilines, xlines, trace_il, trace_xl, top, bottom = geometry
    previews = {}

    figure, axes = plt.subplots(1, 3, figsize=(14, 5), constrained_layout=True)
    positive = response[response > 0]
    axes[0].hist(positive, bins=80, density=bool(len(positive)), alpha=0.7,
                 color="darkgreen", edgecolor="black")
    axes[0].set(title=f"Распределение отклика ({result['method'].upper()})",
                xlabel="Значение", ylabel="Плотность")
    axes[1].hist(result["corr"], bins=80, density=True, alpha=0.7,
                 color="blue", edgecolor="black")
    axes[1].set(title="Распределение корреляций", xlabel="Корреляция", ylabel="Плотность")
    axes[2].hist(result["env_corr"], bins=80, density=True, alpha=0.7,
                 color="red", edgecolor="black")
    axes[2].set(title="Корреляции огибающих", xlabel="Корреляция", ylabel="Плотность")
    for axis in axes:
        axis.grid(alpha=0.3)
    previews["distribution"] = _save_png(figure)

    figure, axis = plt.subplots(figsize=(7, 8), constrained_layout=True)
    colors = plt.get_cmap("tab10")
    for index, facies in enumerate(result["facies"]):
        label = facies["label"]
        if result.get("target_cluster") is not None and label == result["target_cluster"]:
            color, linestyle, width = "crimson", "-", 2.8
            name = f"Кластер {label} — эталонный ({facies['share_pct']:.1f}%)"
        elif label < 0:
            color, linestyle, width = "gray", ":", 1.5
            name = f"Шум / выбросы ({facies['share_pct']:.1f}%)"
        else:
            color, linestyle, width = colors(index % 10), "--", 1.8
            name = f"Класс {label} ({facies['share_pct']:.1f}%)"
        times = np.arange(len(facies["mean"])) * result["dt_ms"]
        axis.plot(facies["mean"], times, color=color, linestyle=linestyle,
                  linewidth=width, label=name)
        if result.get("target_cluster") is not None and label == result["target_cluster"]:
            axis.fill_betweenx(times, facies["mean"] - facies["std"],
                               facies["mean"] + facies["std"], color=color, alpha=0.15)
    axis.axvline(0, color="black", linewidth=0.8, alpha=0.5)
    axis.invert_yaxis()
    axis.set(title=f"Волновые формы сейсмических фаций ({result['method'].upper()})",
             xlabel="Нормализованная амплитуда", ylabel="Время от кровли окна (мс)")
    axis.grid(alpha=0.3)
    axis.legend(loc="best", fontsize=8)
    previews["facies"] = _save_png(figure)

    previews["map"] = create_map_preview(result, data)

    points = _sample_points(response)
    figure = plt.figure(figsize=(10, 8), constrained_layout=True)
    axis3d = figure.add_subplot(111, projection="3d")
    _, _, _, _, top, bottom = geometry
    x_grid, y_grid = np.meshgrid(xlines, ilines, indexing="ij")
    if np.isfinite(top).any():
        axis3d.plot_surface(x_grid, y_grid, top, color="red", alpha=0.14,
                            linewidth=0, antialiased=False)
        axis3d.plot_surface(x_grid, y_grid, bottom, color="blue", alpha=0.14,
                            linewidth=0, antialiased=False)
    if len(points):
        trace_ids, time_indices = points.T
        scatter = axis3d.scatter(
            data.crosslines[trace_ids], data.inlines[trace_ids],
            result["start_ms"] + time_indices * result["dt_ms"],
            c=response[trace_ids, time_indices], cmap="turbo", s=7, alpha=0.7,
        )
        figure.colorbar(scatter, ax=axis3d, shrink=0.65,
                        label="Корреляция / вероятность")
    axis3d.set(title="3D куб непрерывного отклика",
               xlabel="Кросслайн", ylabel="Инлайн", zlabel="Время, мс")
    axis3d.invert_zaxis()
    previews["cube"] = _save_png(figure)

    cluster_points = _sample_points((classes >= 0).astype(np.uint8))
    figure = plt.figure(figsize=(10, 8), constrained_layout=True)
    axis3d = figure.add_subplot(111, projection="3d")
    if np.isfinite(top).any():
        axis3d.plot_surface(x_grid, y_grid, top, color="gray", alpha=0.1,
                            linewidth=0, antialiased=False)
        axis3d.plot_surface(x_grid, y_grid, bottom, color="gray", alpha=0.1,
                            linewidth=0, antialiased=False)
    if len(cluster_points):
        trace_ids, time_indices = cluster_points.T
        class_values = classes[trace_ids, time_indices]
        class_count = len(result["cluster_order"])
        palette = plt.get_cmap("tab10" if class_count <= 10 else "tab20")
        axis3d.scatter(data.crosslines[trace_ids], data.inlines[trace_ids],
                       result["start_ms"] + time_indices * result["dt_ms"],
                       c=class_values, cmap=palette, vmin=0,
                       vmax=max(1, class_count - 1),
                       s=7, alpha=0.75)
        if class_count <= 20:
            axis3d.legend(handles=[
                Patch(color=palette(index), label=f"Класс {result['cluster_order'][index]}")
                for index in range(class_count)
            ], loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=8)
    axis3d.set(title="3D куб классов", xlabel="Кросслайн",
               ylabel="Инлайн", zlabel="Время, мс")
    axis3d.invert_zaxis()
    previews["classes"] = _save_png(figure)
    return previews
