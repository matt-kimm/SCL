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
    """Render the hierarchical dendrogram and waveform heatmap to PNG bytes."""
    from io import BytesIO
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.cluster.hierarchy import dendrogram

    order = etalon_data["order"]
    waves = etalon_data.get("all_waves", etalon_data["waves"])
    figure, (tree_axis, wave_axis) = plt.subplots(
        2, 1, figsize=(11, 7), gridspec_kw={"height_ratios": [1, 2]}, constrained_layout=True
    )
    dendrogram(etalon_data["linkage"], no_labels=True, color_threshold=None, ax=tree_axis)
    tree_axis.set(title="Иерархическая кластеризация эталонных трасс", ylabel="1 − корреляция")
    wave_axis.imshow(waves[order], aspect="auto", interpolation="nearest", cmap="RdBu_r", vmin=-3, vmax=3)
    wave_axis.set(title="Волновые формы в порядке дендрограммы", xlabel="Отсчёт окна", ylabel="Номер эталона")
    buffer = BytesIO()
    figure.savefig(buffer, format="png", dpi=130)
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
