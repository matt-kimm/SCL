"""Readers for the project formats used by the supplied notebook."""

from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
import re

import numpy as np


@dataclass
class ProjectData:
    cube: np.ndarray
    inlines: np.ndarray
    crosslines: np.ndarray
    x: np.ndarray
    y: np.ndarray
    dt_ms: float
    start_ms: float
    md_owt: np.ndarray
    owt_ms: np.ndarray
    top_ms: np.ndarray
    bottom_ms: np.ndarray
    wells: list[tuple[str, np.ndarray, np.ndarray]]
    incl_md: np.ndarray | None
    incl_tvd: np.ndarray | None
    incl_note: str | None
    wavelet_time_ms: np.ndarray | None
    wavelet_amp: np.ndarray | None


def _require(module, package):
    try:
        return import_module(module)
    except ModuleNotFoundError as exc:
        if exc.name == package:
            raise RuntimeError(
                f"Не установлена desktop-зависимость {package}. Установите её в активном окружении."
            ) from exc
        raise RuntimeError(
            f"Не удалось загрузить модуль {module}: {exc}. "
            f"Проверьте установку desktop-зависимости {package} и её DLL-зависимостей."
        ) from exc
    except ImportError as exc:
        raise RuntimeError(
            f"Не удалось загрузить модуль {module}: {exc}. "
            f"Проверьте установку desktop-зависимости {package} и её DLL-зависимостей."
        ) from exc


def _read_las(path: str, top: float, bottom: float) -> tuple[np.ndarray, np.ndarray]:
    curve_names, rows = [], []
    section, null = "", -999.25
    for line in Path(path).read_text(encoding="utf-8", errors="ignore").splitlines():
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        if "NULL" in text.upper() and section != "data":
            match = re.search(r"NULL\s*\.?\s*(-?\d+(?:\.\d*)?)", text, re.I)
            if match:
                null = float(match.group(1))
        if text.startswith("~"):
            part = text[1:2].casefold()
            section = "curve" if part == "c" else "data" if part == "a" else "other"
            continue
        if section == "curve":
            curve_names.append(text.split(".")[0].split()[0].upper())
        elif section == "data":
            parts = text.split()
            if len(parts) >= len(curve_names):
                try:
                    rows.append([float(value) for value in parts[:len(curve_names)]])
                except ValueError:
                    pass
    if not rows or not curve_names:
        raise ValueError(f"В LAS не найдены кривые или данные: {Path(path).name}")
    values = np.asarray(rows, dtype=float)
    values[values == null] = np.nan
    depth_idx = next((i for i, name in enumerate(curve_names) if name in {"DEPT", "DEPTH", "MD"}), None)
    ai_idx = next((i for i, name in enumerate(curve_names) if name in {"AI_DEM", "AI", "IMP", "P_IMP"}), None)
    if depth_idx is None:
        raise ValueError(f"Кривая глубины не найдена: {Path(path).name}")
    depth = values[:, depth_idx]
    if ai_idx is not None:
        ai = values[:, ai_idx]
    elif "AC" in curve_names and "DEN" in curve_names:
        ai = (1.0 / (values[:, curve_names.index("AC")] * 1e-6)) * values[:, curve_names.index("DEN")] * 1000
    else:
        raise ValueError(f"В LAS нет AI либо пары AC+DEN: {Path(path).name}")
    mask = np.isfinite(depth) & np.isfinite(ai) & (ai > 0) & (depth >= top) & (depth <= bottom)
    depth, ai = depth[mask], ai[mask]
    order = np.argsort(depth)
    if len(order) < 2:
        raise ValueError(f"Недостаточно AI-отсчётов в интервале TOP–BOT: {Path(path).name}")
    return depth[order], ai[order]


def _read_owt(path: str) -> tuple[np.ndarray, np.ndarray]:
    pd = _require("pandas", "pandas")
    frame = pd.read_csv(path, sep=None, engine="python", encoding="utf-8")
    md_col = next((col for col in frame if "MD" in str(col).upper() and "TVD" not in str(col).upper()), frame.columns[0])
    time_col = next((col for col in frame if "OWT" in str(col).upper() or "TIME" in str(col).upper()), frame.columns[min(1, len(frame.columns)-1)])
    md = pd.to_numeric(frame[md_col].astype(str).str.replace(",", "."), errors="coerce").to_numpy()
    twt = pd.to_numeric(frame[time_col].astype(str).str.replace(",", "."), errors="coerce").to_numpy()
    mask = np.isfinite(md) & np.isfinite(twt) & (twt > 0)
    order = np.argsort(md[mask])
    if order.size < 2:
        raise ValueError("В OWT.csv нужно минимум две валидные точки")
    return md[mask][order], twt[mask][order]


def _read_inclinometry(path: str | None):
    if not path:
        return None, None, "Файл инклинометрии не найден сканером проекта"
    md, tvd = [], []
    for line in Path(path).read_text(encoding="utf-8", errors="ignore").splitlines():
        text = line.strip()
        if not text or text.startswith("#") or "=" in text:
            continue
        fields = text.split()
        if len(fields) < 5:
            continue
        try:
            m, z = float(fields[0]), float(fields[4])
        except ValueError:
            continue
        if np.isfinite(m) and np.isfinite(z) and m >= 0 and z >= 0:
            md.append(m)
            tvd.append(z)
    if not md:
        return None, None, f"Файл найден, но не распознаны MD/TVD: {path}"
    order = np.argsort(md)
    return np.asarray(md)[order], np.asarray(tvd)[order], None


def _read_wavelet(path: str | None):
    if not path:
        return None, None
    shift, reading, times, amps = 0.0, False, [], []
    for line in Path(path).read_text(encoding="utf-8", errors="ignore").splitlines():
        text = line.strip()
        if "WAVELET-TFS" in text:
            try:
                shift = float(text.split()[1])
            except (ValueError, IndexError):
                pass
        if "EOH" in text:
            reading = True
            continue
        if "EOD" in text:
            break
        if reading:
            try:
                t, amp = map(float, text.split()[:2])
                times.append(t + shift)
                amps.append(amp)
            except (ValueError, IndexError):
                pass
    if not amps:
        raise ValueError(f"Файл вейвлета не содержит числовых отсчётов: {Path(path).name}")
    return np.asarray(times), np.asarray(amps)


def _read_surface(
    path: str,
    x: np.ndarray,
    y: np.ndarray,
    dt_ms: float,
    start_ms: float,
    n_samples: int,
    z_max: float,
) -> np.ndarray:
    scipy = _require("scipy.interpolate", "scipy")
    raw = np.loadtxt(path, ndmin=2)
    if raw.shape[1] < 3:
        raise ValueError(f"Поверхность должна содержать X Y Z: {Path(path).name}")
    if z_max < 10:
        z_values = raw[:, 2] * 1000.0
    elif z_max < 500 and n_samples > 500:
        z_values = start_ms + raw[:, 2] * dt_ms
    else:
        z_values = raw[:, 2]
    values = scipy.griddata((raw[:, 0], raw[:, 1]), z_values, (x, y), method="linear")
    if np.all(~np.isfinite(values)):
        raise ValueError(f"Не удалось интерполировать поверхность: {Path(path).name}")
    return np.where(np.isfinite(values), values, np.nanmean(values))


def load_project(files, top_depth: float, bottom_depth: float) -> ProjectData:
    """Load SEG-Y geometry, OWT, surfaces and all detected LAS files."""
    if not files or not files.ready:
        raise ValueError("Сначала выберите папку с обязательными данными проекта")
    segyio = _require("segyio", "segyio")
    with segyio.open(files.segy, "r", ignore_geometry=True) as source:
        cube = np.asarray([source.trace[i] for i in range(source.tracecount)], dtype=np.float32)
        ilines = source.attributes(segyio.TraceField.INLINE_3D)[:]
        xlines = source.attributes(segyio.TraceField.CROSSLINE_3D)[:]
        try:
            x = source.attributes(segyio.TraceField.CDP_X)[:].astype(float)
            y = source.attributes(segyio.TraceField.CDP_Y)[:].astype(float)
        except KeyError:
            x = source.attributes(segyio.TraceField.SourceX)[:].astype(float)
            y = source.attributes(segyio.TraceField.SourceY)[:].astype(float)
        dt_ms = source.bin[segyio.BinField.Interval] / 1000.0
        start_ms = source.header[0].get(segyio.TraceField.DelayRecordingTime, 0)
    md, owt = _read_owt(files.owt_csv)
    top_raw = np.loadtxt(files.top_surface, ndmin=2)
    bottom_raw = np.loadtxt(files.bottom_surface, ndmin=2)
    z_max = float(max(np.nanmax(top_raw[:, 2]), np.nanmax(bottom_raw[:, 2])))
    top = _read_surface(files.top_surface, x, y, dt_ms, start_ms, cube.shape[1], z_max)
    bottom = _read_surface(files.bottom_surface, x, y, dt_ms, start_ms, cube.shape[1], z_max)
    reversed_mask = bottom < top
    top[reversed_mask], bottom[reversed_mask] = bottom[reversed_mask].copy(), top[reversed_mask].copy()
    wells = [(Path(path).stem, *_read_las(path, top_depth, bottom_depth)) for path in files.las_files]
    try:
        incl_md, incl_tvd, incl_note = _read_inclinometry(files.inclinometry)
    except (OSError, UnicodeError, ValueError) as exc:
        incl_md, incl_tvd = None, None
        incl_note = f"Не удалось прочитать инклинометрию ({files.inclinometry}): {exc}"
    wave_t, wave_amp = _read_wavelet(files.wavelet)
    return ProjectData(cube, ilines, xlines, x, y, dt_ms, start_ms, md, owt, top, bottom, wells, incl_md, incl_tvd, incl_note, wave_t, wave_amp)
