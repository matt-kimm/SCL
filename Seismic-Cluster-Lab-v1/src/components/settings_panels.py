"""Controls for settings that map directly to the supplied workflow."""

import theme
from state import StateContext

import flet as ft


ANALYSIS_TYPES = [
    ft.DropdownOption(key="clustering", text="Кластеризация без учителя"),
    ft.DropdownOption(key="classification", text="Классификация с учителем"),
]
CLUSTER_METHODS = [
    ft.DropdownOption(key="kmeans", text="K-Means"),
    ft.DropdownOption(key="minibatch", text="MiniBatch K-Means"),
    ft.DropdownOption(key="dbscan", text="DBSCAN"),
    ft.DropdownOption(key="agglomerative", text="Agglomerative"),
    ft.DropdownOption(key="gmm", text="Gaussian Mixture (GMM)"),
    ft.DropdownOption(key="ensemble", text="Ансамбль"),
]
CLASSIFICATION_METHODS = [
    ft.DropdownOption(key="logistic", text="Логистическая регрессия"),
    ft.DropdownOption(key="rf", text="Random Forest"),
    ft.DropdownOption(key="gb", text="Gradient Boosting"),
    ft.DropdownOption(key="svm", text="SVM"),
    ft.DropdownOption(key="ensemble", text="Ансамбль"),
]
FEATURE_SPACES = [
    ft.DropdownOption(key="corr", text="Корреляции с эталонами"),
    ft.DropdownOption(key="raw", text="Амплитуды окон"),
    ft.DropdownOption(key="combined", text="Амплитуды + корреляции"),
]


def section(title: str, controls: list[ft.Control]):
    return ft.Container(
        padding=theme.Space.L,
        border=ft.Border.all(1, ft.Colors.OUTLINE),
        border_radius=theme.Radius.M,
        bgcolor=ft.Colors.SURFACE,
        content=ft.Column(
            spacing=theme.Space.M,
            horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
            controls=[ft.Text(title, theme_style=theme.Text.TITLE), *controls],
        ),
    )


def select_field(label: str, value: str, options: list[ft.DropdownOption], update):
    return ft.Dropdown(
        label=label,
        value=value,
        options=options,
        expand=True,
        on_select=lambda e: update(e.control.value),
    )


def text_setting(label: str, value: str, update, keyboard=ft.KeyboardType.TEXT):
    return ft.TextField(
        label=label,
        value=value,
        keyboard_type=keyboard,
        on_change=lambda e: update(e.control.value),
    )


@ft.component
def AnalysisTypeSettings():
    state = ft.use_context(StateContext)
    return section(
        "Тип анализа",
        [
            select_field(
                "Режим",
                state.analysis_type,
                ANALYSIS_TYPES,
                lambda value: state.update_settings(analysis_type=value),
            ),
            ft.Text(
                "В notebook доступны кластеризация и бинарная классификация по порогу корреляции.",
                theme_style=theme.Text.LABEL,
                color=ft.Colors.ON_SURFACE_VARIANT,
            ),
        ],
    )


@ft.component
def ClusteringSettings():
    state = ft.use_context(StateContext)
    method = state.cluster_method
    controls = [
        select_field(
            "Алгоритм",
            method,
            CLUSTER_METHODS,
            lambda value: state.update_settings(cluster_method=value),
        ),
        select_field(
            "Пространство признаков",
            state.feature_space,
            FEATURE_SPACES,
            lambda value: state.update_settings(feature_space=value),
        ),
        select_field(
            "Выбор эталонного кластера",
            state.target_criterion,
            [ft.DropdownOption(key="mean", text="Устойчивый: среднее + P90"),
             ft.DropdownOption(key="max", text="Максимальная корреляция")],
            lambda value: state.update_settings(target_criterion=value),
        ),
    ]
    if method == "dbscan":
        controls.extend([
            text_setting("eps — радиус окрестности", state.eps,
                         lambda value: state.update_settings(eps=value), ft.KeyboardType.NUMBER),
            text_setting("min_samples — минимум точек", state.min_samples,
                         lambda value: state.update_settings(min_samples=value), ft.KeyboardType.NUMBER),
        ])
    else:
        controls.append(select_field(
            "Число кластеров",
            state.cluster_mode,
            [ft.DropdownOption(key="auto", text="Автоматически подобрать"),
             ft.DropdownOption(key="manual", text="Задать вручную")],
            lambda value: state.update_settings(cluster_mode=value),
        ))
        if state.cluster_mode == "manual":
            controls.append(text_setting(
                "Количество кластеров", state.n_clusters,
                lambda value: state.update_settings(n_clusters=value), ft.KeyboardType.NUMBER,
            ))
        else:
            controls.append(text_setting(
                "Максимум кластеров для перебора", state.max_clusters,
                lambda value: state.update_settings(max_clusters=value), ft.KeyboardType.NUMBER,
            ))
    return section("Кластеризация", controls)


@ft.component
def ClassificationSettings():
    state = ft.use_context(StateContext)
    return section(
        "Классификация",
        [
            select_field(
                "Алгоритм",
                state.classification_method,
                CLASSIFICATION_METHODS,
                lambda value: state.update_settings(classification_method=value),
            ),
            text_setting(
                "Порог корреляции (0.05–0.99)", state.corr_threshold,
                lambda value: state.update_settings(corr_threshold=value), ft.KeyboardType.NUMBER,
            ),
            ft.Checkbox(
                label="Групповая кросс-валидация по трассам",
                value=state.use_cv,
                on_change=lambda e: state.update_settings(use_cv=e.control.value),
            ),
        ],
    )


@ft.component
def SynthesisSettings():
    state = ft.use_context(StateContext)
    return section(
        "Подготовка синтетических трасс",
        [
            text_setting("TOP, м", state.top_depth,
                         lambda value: state.update_settings(top_depth=value), ft.KeyboardType.NUMBER),
            text_setting("BOT, м", state.bottom_depth,
                         lambda value: state.update_settings(bottom_depth=value), ft.KeyboardType.NUMBER),
            text_setting("Шаг дискретизации, мс", state.dt_ms,
                         lambda value: state.update_settings(dt_ms=value), ft.KeyboardType.NUMBER),
            text_setting("Длина Ormsby-вейвлета, мс", state.length_ms,
                         lambda value: state.update_settings(length_ms=value), ft.KeyboardType.NUMBER),
            text_setting("Фаза вейвлета, градусы", state.phase_deg,
                         lambda value: state.update_settings(phase_deg=value), ft.KeyboardType.NUMBER),
            ft.Text("Частоты фильтра Ormsby, Гц (f1 < f2 < f3 < f4)", theme_style=theme.Text.LABEL,
                    color=ft.Colors.ON_SURFACE_VARIANT),
            ft.Row(wrap=True, spacing=theme.Space.S, controls=[
                text_setting(label, getattr(state, key),
                             lambda value, setting=key: state.update_settings(**{setting: value}), ft.KeyboardType.NUMBER)
                for label, key in (("f1", "f1"), ("f2", "f2"), ("f3", "f3"), ("f4", "f4"))
            ]),
            ft.Checkbox(
                label="Калибровать общий временной сдвиг",
                value=state.apply_time_shift,
                on_change=lambda e: state.update_settings(apply_time_shift=e.control.value),
            ),
            text_setting("Максимальный сдвиг, мс", state.max_lag_ms,
                         lambda value: state.update_settings(max_lag_ms=value), ft.KeyboardType.NUMBER),
        ],
    )


@ft.component
def IntervalSettings():
    state = ft.use_context(StateContext)
    controls = [select_field(
        "Временной интервал эталонов",
        state.interval_mode,
        [ft.DropdownOption(key="auto", text="Автоматический общий интервал"),
         ft.DropdownOption(key="manual", text="Задать вручную")],
        lambda value: state.update_settings(interval_mode=value),
    )]
    if state.interval_mode == "manual":
        controls.extend([
            text_setting("Начало интервала, мс", state.interval_start,
                         lambda value: state.update_settings(interval_start=value), ft.KeyboardType.NUMBER),
            text_setting("Конец интервала, мс", state.interval_end,
                         lambda value: state.update_settings(interval_end=value), ft.KeyboardType.NUMBER),
        ])
    return section("Эталонные трассы", controls)


@ft.component
def AnalyticsSettings():
    state = ft.use_context(StateContext)
    return section("Дополнительно", [
        ft.Checkbox(
            label="Запустить расширенную аналитику",
            value=state.run_analytics,
            on_change=lambda e: state.update_settings(run_analytics=e.control.value),
        ),
        ft.Text(
            "Для кластеризации добавляются Silhouette, Calinski–Harabasz и Davies–Bouldin на подвыборке; итог выводится в сводке результатов.",
            theme_style=theme.Text.LABEL,
            color=ft.Colors.ON_SURFACE_VARIANT,
        ),
    ])


@ft.component
def ProjectInputSummary():
    state = ft.use_context(StateContext)
    files = state.project_files
    return ft.Container(
        padding=theme.Space.L,
        border_radius=theme.Radius.M,
        bgcolor=ft.Colors.with_opacity(0.06, ft.Colors.PRIMARY),
        content=ft.Column(
            spacing=theme.Space.XS,
            controls=[
                ft.Text("Входные данные", theme_style=theme.Text.TITLE),
                ft.Text(state.project_dir or "Папка проекта не выбрана",
                        color=ft.Colors.ON_SURFACE_VARIANT),
                ft.Text(
                    f"SEG-Y: {'найден' if files and files.segy else 'нет'} · "
                    f"OWT: {'найден' if files and files.owt_csv else 'нет'} · "
                    f"LAS: {len(files.las_files) if files else 0} файлов",
                    color=ft.Colors.ON_SURFACE_VARIANT,
                ),
            ],
        ),
    )
