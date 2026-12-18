"""Observable UI state and orchestration for the staged seismic workflow."""

import asyncio
import logging
from pathlib import Path

import flet as ft
from project_files import ProjectFiles, scan_project

log = logging.getLogger(f"app.{__name__}")
StateContext = ft.create_context(None)

CONFIG_KEYS = {
    "analysis_type", "cluster_method", "feature_space", "target_criterion", "cluster_mode",
    "n_clusters", "max_clusters", "eps", "min_samples", "classification_method", "corr_threshold",
    "use_cv", "run_analytics", "top_depth", "bottom_depth", "dt_ms", "length_ms", "phase_deg",
    "apply_time_shift", "max_lag_ms", "interval_mode", "interval_start", "interval_end",
    "f1", "f2", "f3", "f4", "etalon_selection",
}


@ft.observable
class AppState:
    def __init__(self, file_picker: ft.FilePicker):
        self._file_picker = file_picker
        self._project_data = None
        self._synthetic_result = None
        self._etalon_data = None
        self._analysis_result = None
        self._loaded_depths = None
        self.project_dir = ""
        self.project_files: ProjectFiles | None = None
        self.project_error = ""
        self.theme_mode = "dark"
        self.pipeline_busy = False
        self.pipeline_error = ""
        self.pipeline_message = ""
        self.synthetic_count = 0
        self.synthetic_summary = ""
        self.synthetic_previews: dict[str, bytes] = {}
        self.selected_synthetic_name = ""
        self.interval_preview = b""
        self.etalon_count = 0
        self.etalon_interval = ""
        self.etalon_preview = b""
        self.etalon_waveform_preview = b""
        self.analysis_summary = ""
        self.response_segy = ""
        self.trimmed_response_segy = ""
        self.class_segy = ""
        self.map_preview = b""
        self.cube_preview = b""
        self.distribution_preview = b""
        self.facies_preview = b""
        self.class_preview = b""
        self.map_slice_mode = "horizon"
        self.map_slice_value = 0.0
        self.map_slice_min = -8.0
        self.map_slice_max = 8.0

        self.analysis_type = "clustering"
        self.cluster_method = "kmeans"
        self.feature_space = "corr"
        self.target_criterion = "mean"
        self.cluster_mode = "auto"
        self.n_clusters = "5"
        self.max_clusters = "15"
        self.eps = "0.5"
        self.min_samples = "5"
        self.classification_method = "rf"
        self.corr_threshold = "0.75"
        self.use_cv = True
        self.run_analytics = False
        self.top_depth = "1469"
        self.bottom_depth = "1561"
        self.dt_ms = "4.0"
        self.length_ms = "200"
        self.phase_deg = "0"
        self.f1, self.f2, self.f3, self.f4 = "10", "15", "60", "65"
        self.apply_time_shift = True
        self.max_lag_ms = "100"
        self.interval_mode = "auto"
        self.interval_start = ""
        self.interval_end = ""
        self.etalon_selection = "all"

    def toggle_theme(self):
        self.theme_mode = "light" if self.theme_mode == "dark" else "dark"

    async def pick_project_directory(self) -> None:
        try:
            selected = await self._file_picker.get_directory_path(dialog_title="Выберите папку проекта сейсмического куба")
        except Exception:
            log.exception("project directory selection failed")
            self.project_error = "Выбор папки доступен в установленной desktop-версии; browser preview не имеет прямого доступа к проектной папке."
            return
        if selected:
            self.set_project_directory(selected)

    def set_project_directory(self, path: str) -> None:
        self.project_error = ""
        try:
            result = scan_project(path)
        except (OSError, ValueError) as exc:
            log.exception("project scan failed")
            self.project_error = str(exc)
            self.project_dir, self.project_files = path, None
            return
        self.project_dir, self.project_files = result.root, result
        self._project_data = self._synthetic_result = self._etalon_data = self._analysis_result = None
        self._loaded_depths = None
        self.synthetic_count, self.etalon_count = 0, 0
        self.synthetic_previews = {}
        self.selected_synthetic_name = ""
        self.interval_preview = b""
        self.synthetic_summary = self.etalon_interval = self.analysis_summary = ""
        self.etalon_preview = b""
        self.etalon_waveform_preview = b""
        self.response_segy = self.class_segy = ""
        self.trimmed_response_segy = ""
        self.map_preview = self.cube_preview = b""
        self.distribution_preview = self.facies_preview = self.class_preview = b""
        self.map_slice_mode, self.map_slice_value = "horizon", 0.0
        self.map_slice_min, self.map_slice_max = -8.0, 8.0
        self.pipeline_error = ""
        self.pipeline_message = "Папка проекта просканирована. Запустите загрузку данных."

    def refresh_project(self) -> None:
        if self.project_dir:
            self.set_project_directory(self.project_dir)

    def clear_project(self) -> None:
        self.project_dir, self.project_files, self.project_error = "", None, ""
        self._project_data = self._synthetic_result = self._etalon_data = self._analysis_result = None
        self._loaded_depths = None
        self.pipeline_message = ""
        self.synthetic_count = self.etalon_count = 0
        self.synthetic_previews = {}
        self.selected_synthetic_name = ""
        self.interval_preview = b""
        self.synthetic_summary = self.etalon_interval = self.analysis_summary = ""
        self.etalon_preview = b""
        self.etalon_waveform_preview = b""
        self.response_segy = self.class_segy = ""
        self.trimmed_response_segy = ""
        self.map_preview = self.cube_preview = b""
        self.distribution_preview = self.facies_preview = self.class_preview = b""
        self.map_slice_mode, self.map_slice_value = "horizon", 0.0
        self.map_slice_min, self.map_slice_max = -8.0, 8.0

    def update_settings(self, **changes) -> None:
        for key, value in changes.items():
            if key in CONFIG_KEYS:
                setattr(self, key, value)

    def _float(self, name: str) -> float:
        try:
            return float(str(getattr(self, name)).replace(",", "."))
        except ValueError as exc:
            raise ValueError(f"Параметр «{name}» должен быть числом") from exc

    def _backend_ready(self, web: bool) -> bool:
        self.pipeline_error = ""
        if web:
            self.pipeline_error = "Расчёты требуют desktop-версии: SEG-Y (segyio) и массивы куба не обрабатываются в браузерном preview."
            return False
        if not self.project_files or not self.project_files.ready:
            self.pipeline_error = "Сначала выберите папку с обязательными данными: SEG-Y, OWT, top/bot и LAS."
            return False
        return True

    async def load_backend_data(self, web: bool = False):
        if not self._backend_ready(web):
            return
        self.pipeline_busy, self.pipeline_error = True, ""
        self.pipeline_message = "Загрузка SEG-Y, OWT, поверхностей, LAS и опциональных файлов…"
        try:
            from backend.project_io import load_project

            data = await asyncio.to_thread(load_project, self.project_files, self._float("top_depth"), self._float("bottom_depth"))
            self._project_data = data
            self._loaded_depths = (self._float("top_depth"), self._float("bottom_depth"))
            inclinometry_status = "подключена" if data.incl_md is not None else (data.incl_note or "не найдена")
            self.pipeline_message = (f"Данные загружены: {data.cube.shape[0]} трасс × {data.cube.shape[1]} сэмплов; "
                                     f"{len(data.wells)} скважин; инклинометрия: {inclinometry_status}.")
        except Exception as exc:
            log.exception("project backend loading failed")
            self.pipeline_error = str(exc)
        finally:
            self.pipeline_busy = False

    async def run_synthetics(self, web: bool = False):
        if not self._backend_ready(web):
            return
        current_depths = (self._float("top_depth"), self._float("bottom_depth"))
        if self._project_data is None or self._loaded_depths != current_depths:
            await self.load_backend_data(web)
            if self._project_data is None:
                return
        self.pipeline_busy, self.pipeline_error = True, ""
        self.pipeline_message = "Генерация синтетических трасс по LAS…"
        params = {"dt_ms": self._float("dt_ms"), "length_ms": self._float("length_ms"),
                  "phase_deg": self._float("phase_deg"), "frequencies": tuple(self._float(k) for k in ("f1", "f2", "f3", "f4")),
                  "apply_time_shift": self.apply_time_shift, "max_lag_ms": self._float("max_lag_ms")}
        try:
            from backend.synthetic import generate_synthetics
            from backend.synthetic import create_synthetic_previews

            result = await asyncio.to_thread(generate_synthetics, self._project_data, params, str(Path(self.project_dir) / "results"))
            previews = await asyncio.to_thread(create_synthetic_previews, self._project_data, params, result)
            self._synthetic_result = result
            self.synthetic_previews = previews
            self.selected_synthetic_name = next(iter(previews), "")
            self.synthetic_count = result["count"]
            self.synthetic_summary = (f"{result['count']} трасс сохранено; общий сдвиг {result['shift_ms']:.2f} мс, "
                                      f"полярность {result['polarity']}, масштаб ×{result['scale']:.3g}. "
                                      f"Папка: {result['output_dir']}")
            self.pipeline_message = "Этап генерации синтетики завершён."
        except Exception as exc:
            log.exception("synthetic trace generation failed")
            self.pipeline_error = str(exc)
        finally:
            self.pipeline_busy = False

    async def prepare_etalons(self, web: bool = False):
        if not self._backend_ready(web):
            return
        if self._synthetic_result is None:
            self.pipeline_error = "Сначала сгенерируйте синтетические трассы."
            return
        self.pipeline_busy, self.pipeline_error = True, ""
        self.pipeline_message = "Построение общего временного окна и иерархического порядка эталонов…"
        params = {"dt_ms": self._float("dt_ms"), "interval_mode": self.interval_mode,
                  "interval_start": self._float("interval_start") if self.interval_start.strip() else 0,
                  "interval_end": self._float("interval_end") if self.interval_end.strip() else 0}
        thickness = self._project_data.bottom_ms - self._project_data.top_ms
        try:
            from backend.etalons import (
                build_etalon_set,
                create_etalon_preview,
                create_etalon_waveform_preview,
                create_interval_preview,
            )

            result = await asyncio.to_thread(build_etalon_set, self._synthetic_result["files"], params, thickness)
            self._etalon_data = result
            self.etalon_preview = await asyncio.to_thread(create_etalon_preview, result)
            self.etalon_waveform_preview = await asyncio.to_thread(create_etalon_waveform_preview, result)
            self.interval_preview = await asyncio.to_thread(
                create_interval_preview, result["paths"], result["start_ms"], result["end_ms"]
            )
            self.etalon_count = len(result["order"])
            self.etalon_interval = f"{result['start_ms']:.1f}–{result['end_ms']:.1f} мс · {result['window_len']} отсчётов"
            self.pipeline_message = "Эталоны подготовлены в порядке иерархического сходства. Укажите номера/диапазоны для отбора."
        except Exception as exc:
            log.exception("etalon preparation failed")
            self.pipeline_error = str(exc)
        finally:
            self.pipeline_busy = False

    def select_etalons(self):
        if self._etalon_data is None:
            self.pipeline_error = "Сначала подготовьте иерархический порядок эталонов."
            return
        try:
            from backend.etalons import select_etalons

            self._etalon_data = select_etalons(self._etalon_data, self.etalon_selection)
            self.etalon_count = self._etalon_data["selected_count"]
            self.pipeline_error = ""
            self.pipeline_message = f"Отобрано эталонов: {self.etalon_count}. Можно запускать анализ куба."
        except Exception as exc:
            self.pipeline_error = str(exc)

    def select_synthetic_preview(self, name: str):
        if name not in self.synthetic_previews:
            raise ValueError(f"Неизвестная синтетическая трасса: {name}")
        self.selected_synthetic_name = name

    def _analysis_settings(self):
        return {"analysis_type": self.analysis_type, "cluster_method": self.cluster_method,
                "feature_space": self.feature_space, "target_criterion": self.target_criterion,
                "cluster_mode": self.cluster_mode, "n_clusters": int(self.n_clusters),
                "max_clusters": int(self.max_clusters), "eps": self._float("eps"),
                "min_samples": int(self.min_samples), "classification_method": self.classification_method,
                "corr_threshold": self._float("corr_threshold"), "dt_ms": self._float("dt_ms"),
                "use_cv": self.use_cv, "run_analytics": self.run_analytics,
                "segy_path": self.project_files.segy}

    async def update_map_slice(self, mode: str | None = None, value: float | None = None):
        if self._analysis_result is None or self._project_data is None:
            return
        if mode is not None:
            if mode not in {"horizon", "time"}:
                raise ValueError(f"Неизвестный режим среза: {mode}")
            self.map_slice_mode = mode
        result, data = self._analysis_result, self._project_data
        if self.map_slice_mode == "horizon":
            self.map_slice_min = -8.0
            self.map_slice_max = max(8.0, float((data.bottom_ms - data.top_ms).max()))
            default_value = 0.0
        else:
            self.map_slice_min = result["start_ms"]
            self.map_slice_max = result["start_ms"] + (result["response_cube"].shape[1] - 1) * result["dt_ms"]
            default_value = (self.map_slice_min + self.map_slice_max) / 2.0
        if self.map_slice_max <= self.map_slice_min:
            self.map_slice_max = self.map_slice_min + 0.5
        current = default_value if value is None else float(value)
        self.map_slice_value = min(max(current, self.map_slice_min), self.map_slice_max)
        from backend.visualization import create_map_preview

        self.map_preview = await asyncio.to_thread(
            create_map_preview, result, data, self.map_slice_mode, self.map_slice_value
        )

    async def run_cube_analysis(self, web: bool = False):
        if not self._backend_ready(web):
            return
        if self._project_data is None:
            await self.load_backend_data(web)
        if self._etalon_data is None or "selected_count" not in self._etalon_data:
            self.pipeline_error = "Подготовьте эталоны и подтвердите выбор на предыдущем шаге."
            return
        self.pipeline_busy, self.pipeline_error = True, ""
        self.pipeline_message = "Извлечение окон и запуск анализа всего куба… Это может занять время."
        try:
            from backend.cube_analysis import analyze_cube
            from backend.visualization import create_previews

            result = await asyncio.to_thread(analyze_cube, self._project_data, self._etalon_data,
                                             self._analysis_settings(), str(Path(self.project_dir) / "results"))
            previews = await asyncio.to_thread(create_previews, result, self._project_data)
            self._analysis_result = result
            self.map_preview = previews["map"]
            self.cube_preview = previews["cube"]
            self.distribution_preview = previews["distribution"]
            self.facies_preview = previews["facies"]
            self.class_preview = previews["classes"]
            self.map_slice_mode, self.map_slice_value = "horizon", 0.0
            self.map_slice_min = -8.0
            self.map_slice_max = max(8.0, float((self._project_data.bottom_ms - self._project_data.top_ms).max()))
            self.response_segy = result["response_path"]
            self.trimmed_response_segy = result["trimmed_response_path"]
            self.class_segy = result["class_path"]
            self.analysis_summary = (f"Метод: {result['method']} · окон: {result['window_count']:,} · "
                                     + " · ".join(f"{key}: {value:.4g}" if isinstance(value, float) else f"{key}: {value}"
                                                  for key, value in result["metrics"].items()))
            self.pipeline_message = "Кластеризация/классификация и экспорт завершены."
        except Exception as exc:
            log.exception("cube analysis failed")
            self.pipeline_error = str(exc)
        finally:
            self.pipeline_busy = False
