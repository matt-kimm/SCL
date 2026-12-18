"""Common-window construction and hierarchical similarity ordering for well traces."""

from pathlib import Path
import re

import numpy as np


def _hilbert(values):
    return np.abs(__import__("scipy.signal", fromlist=["hilbert"]).hilbert(values, axis=1))


def _load_trace(path: str):
    values = np.loadtxt(path, comments="#", ndmin=2)
    if values.shape[1] < 2 or len(values) < 2:
        raise ValueError(f"Некорректная синтетическая трасса: {Path(path).name}")
    return values[:, 0], values[:, 1]


def build_etalon_set(trace_paths: list[str], params: dict, thickness_ms: np.ndarray | None = None) -> dict:
    if len(trace_paths) < 2:
        raise ValueError("Для иерархического отбора нужно минимум две синтетические трассы")
    traces = [_load_trace(path) for path in trace_paths]
    start, end = max(t[0] for t, _ in traces), min(t[-1] for t, _ in traces)
    dt = float(params["dt_ms"])
    if params.get("interval_mode") == "manual":
        start = float(params["interval_start"])
        end = float(params["interval_end"])
    if end <= start:
        raise ValueError("У трасс нет общего интервала. Выберите ручные границы времени.")
    max_len = None
    if thickness_ms is not None and len(thickness_ms):
        max_len = int(np.nanpercentile(thickness_ms, 95) / dt)
        if max_len >= 2:
            requested = int(round((end - start) / dt)) + 1
            if requested > max_len:
                center = (start + end) / 2
                start = center - ((max_len - 1) * dt / 2)
                end = start + (max_len - 1) * dt
    grid = np.arange(start, end + dt / 2, dt)
    waves = np.asarray([np.interp(grid, t, amp) for t, amp in traces], dtype=np.float64)
    waves = (waves - waves.mean(axis=1, keepdims=True)) / (waves.std(axis=1, keepdims=True) + 1e-12)
    envelope = _hilbert(waves)
    envelope = (envelope - envelope.mean(axis=1, keepdims=True)) / (envelope.std(axis=1, keepdims=True) + 1e-12)
    corr = np.corrcoef(waves)
    corr = np.nan_to_num(corr, nan=0.0)
    distance = np.clip(1 - corr, 0, 2)
    np.fill_diagonal(distance, 0)
    hierarchy = __import__("scipy.cluster.hierarchy", fromlist=["linkage", "leaves_list"])
    squareform = __import__("scipy.spatial.distance", fromlist=["squareform"]).squareform
    tree = hierarchy.linkage(squareform(distance, checks=False), method="average")
    order = hierarchy.leaves_list(tree).astype(int)
    return {"paths": trace_paths, "time_ms": grid, "waves": waves, "envelopes": envelope,
            "all_waves": waves, "all_envelopes": envelope,
            "order": order, "linkage": tree, "start_ms": float(grid[0]), "end_ms": float(grid[-1]),
            "window_len": int(len(grid))}


def parse_selection(text: str, ordered_count: int) -> list[int]:
    """Parse 1-based ranges against hierarchical leaf order; empty/'all' means all."""
    if not text.strip() or text.strip().casefold() == "all":
        return list(range(ordered_count))
    selected = set()
    for token in re.findall(r"\d+\s*-\s*\d+|\d+", text):
        if "-" in token:
            left, right = (int(part.strip()) for part in token.split("-"))
            if left > right:
                left, right = right, left
            selected.update(range(left, right + 1))
        else:
            selected.add(int(token))
    if not selected or min(selected) < 1 or max(selected) > ordered_count:
        raise ValueError(f"Выберите номера от 1 до {ordered_count}, диапазонами, например 1-5 8")
    return [int(index) for index in sorted(selected)]


def create_etalon_preview(etalon_data: dict) -> bytes:
    """Render the hierarchical dendrogram for the selected interval."""
    from io import BytesIO
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.cluster.hierarchy import dendrogram

    figure, tree_axis = plt.subplots(figsize=(11, 5), constrained_layout=True)
    dendrogram(etalon_data["linkage"], no_labels=True, color_threshold=None, ax=tree_axis)
    tree_axis.set(title="Иерархическая кластеризация эталонных трасс", ylabel="1 − корреляция")
    buffer = BytesIO()
    figure.savefig(buffer, format="png", dpi=130)
    plt.close(figure)
    return buffer.getvalue()


def create_etalon_waveform_preview(etalon_data: dict) -> bytes:
    """Render the notebook's shared-scale waveform grid in dendrogram order."""
    from io import BytesIO
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = etalon_data["order"]
    waves = etalon_data.get("all_waves", etalon_data["waves"])
    time_ms = etalon_data["time_ms"]
    count = len(order)
    columns = 8 if count > 50 else 5
    rows = int(np.ceil(count / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(columns * 2, rows * 2.2), squeeze=False)
    flat_axes = axes.ravel()
    for sorted_index, source_index in enumerate(order):
        axis = flat_axes[sorted_index]
        wave = waves[source_index]
        axis.axvline(0, color="gray", linestyle="--", linewidth=0.6, alpha=0.7)
        axis.plot(wave, time_ms, color="black", linewidth=0.9)
        axis.fill_betweenx(time_ms, 0, wave, where=wave >= 0,
                           color="royalblue", alpha=0.35, interpolate=True)
        axis.fill_betweenx(time_ms, 0, wave, where=wave < 0,
                           color="crimson", alpha=0.25, interpolate=True)
        axis.set_xlim(-3, 3)
        axis.invert_yaxis()
        axis.set_title(f"№{sorted_index + 1} (исх. {source_index + 1})", fontsize=8)
        axis.set_xticks([])
        axis.set_yticks([])
    for axis in flat_axes[count:]:
        axis.axis("off")
    figure.suptitle("Эталонные трассы, отсортированные по сходству", fontsize=13)
    figure.tight_layout()
    buffer = BytesIO()
    figure.savefig(buffer, format="png", dpi=110)
    plt.close(figure)
    return buffer.getvalue()


def create_interval_preview(trace_paths: list[str], start_ms: float, end_ms: float) -> bytes:
    """Plot all generated synthetic traces and highlight the selected window interval."""
    from io import BytesIO
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(10, 7), constrained_layout=True)
    for index, path in enumerate(trace_paths):
        values = np.loadtxt(path, comments="#", ndmin=2)
        axis.plot(values[:, 1], values[:, 0], linewidth=1, alpha=0.65,
                  label=f"Трасса {index + 1}")
    axis.axhspan(start_ms, end_ms, color="gold", alpha=0.16, label="Интервал окна")
    axis.invert_yaxis()
    axis.set(title="Синтетические трассы и выбранный временной интервал",
             xlabel="Амплитуда", ylabel="Время, мс")
    axis.grid(True, alpha=0.3, linestyle="--")
    if len(trace_paths) <= 15:
        axis.legend(loc="best", fontsize=8)
    buffer = BytesIO()
    figure.savefig(buffer, format="png", dpi=120)
    plt.close(figure)
    return buffer.getvalue()


def select_etalons(etalon_data: dict, selection: str) -> dict:
    indices = parse_selection(selection, len(etalon_data["order"]))
    original = etalon_data["order"][np.asarray(indices, dtype=int)]
    if len(original) == 0:
        raise ValueError("Выбран пустой список эталонов")
    all_waves = etalon_data.get("all_waves", etalon_data["waves"])
    all_envelopes = etalon_data.get("all_envelopes", etalon_data["envelopes"])
    return {**etalon_data, "selected_original_indices": original,
            "waves": all_waves[original],
            "envelopes": all_envelopes[original],
            "selected_count": len(original)}
