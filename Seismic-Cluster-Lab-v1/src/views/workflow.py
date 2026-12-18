"""Stage screens for the seismic processing workflow."""

import theme
from components.screen import Screen
from components.plot_image import plot_image
from components.settings_panels import (
    AnalyticsSettings, ClassificationSettings, ClusteringSettings,
    IntervalSettings, SynthesisSettings,
)
from state import StateContext

import flet as ft


def _status_controls(state):
    controls = []
    if state.pipeline_busy:
        controls.append(ft.ProgressBar())
    if state.pipeline_message:
        controls.append(ft.Text(state.pipeline_message, color=ft.Colors.ON_SURFACE_VARIANT))
    if state.pipeline_error:
        controls.append(ft.Text(state.pipeline_error, color=ft.Colors.ERROR))
    return controls


def _status_panel(state):
    return ft.Container(
        padding=theme.Space.L,
        border_radius=theme.Radius.M,
        bgcolor=ft.Colors.with_opacity(0.06, ft.Colors.PRIMARY),
        content=ft.Column(spacing=theme.Space.S, controls=_status_controls(state)),
        visible=bool(state.pipeline_busy or state.pipeline_message or state.pipeline_error),
    )


def _stage_header(kicker: str, title: str, description: str):
    return ft.Column(spacing=theme.Space.S, controls=[
        ft.Text(kicker.upper(), theme_style=theme.Text.LABEL, color=ft.Colors.PRIMARY),
        ft.Text(title, theme_style=theme.Text.DISPLAY),
        ft.Text(description, color=ft.Colors.ON_SURFACE_VARIANT),
    ])


@ft.component
def SyntheticScreen():
    state = ft.use_context(StateContext)
    page = ft.context.page

    async def on_run_synthetics():
        await state.run_synthetics(web=page.web)

    body = ft.Column(expand=True, scroll=ft.ScrollMode.AUTO, spacing=theme.Space.L,
        controls=[_stage_header("Этап 2 · Синтетика", "Создание синтетических трасс",
            "Импеданс LAS переводится во временную область через OWT, при наличии инклинометрии используется TVD; затем выполняется свёртка с внешним wavelet или Ormsby."),
            SynthesisSettings(), _status_panel(state),
            ft.FilledButton(content=ft.Text("Сгенерировать синтетические трассы"), icon=ft.Icons.PLAY_ARROW,
                disabled=state.pipeline_busy or not state.project_files or not state.project_files.ready,
                on_click=on_run_synthetics),
            ft.Text(state.synthetic_summary, color=ft.Colors.ON_SURFACE_VARIANT, visible=bool(state.synthetic_summary)),
            ft.Dropdown(
                label="Скважина / синтетическая трасса",
                value=state.selected_synthetic_name or None,
                options=[ft.DropdownOption(key=name, text=name) for name in state.synthetic_previews],
                on_select=lambda e: state.select_synthetic_preview(e.control.value),
                visible=bool(state.synthetic_previews),
            ),
            plot_image(
                state.synthetic_previews.get(state.selected_synthetic_name, b""),
                width=1100,
                height=760,
                visible=bool(state.selected_synthetic_name),
                semantics_label="Планшет синтетической трассы: AI, отражения, TWT, синтетика и wavelet",
            ),
        ])
    return Screen("Синтетические трассы", body, tab="/synthetic")


@ft.component
def WindowsScreen():
    state = ft.use_context(StateContext)
    page = ft.context.page

    async def on_prepare_etalons():
        await state.prepare_etalons(web=page.web)

    body = ft.Column(expand=True, scroll=ft.ScrollMode.AUTO, spacing=theme.Space.L,
        controls=[_stage_header("Этап 3 · Окна", "Окна и интервал отбора",
            "Задайте общий безопасный интервал или введите границы вручную. Ширина окна автоматически ограничивается 95-м процентилем мощности пласта."),
            IntervalSettings(),
            ft.Container(padding=theme.Space.L, border=ft.Border.all(1, ft.Colors.OUTLINE),
                border_radius=theme.Radius.M, bgcolor=ft.Colors.SURFACE,
                content=ft.Column(spacing=theme.Space.S,
                    controls=[ft.Text("Исходные трассы", theme_style=theme.Text.TITLE),
                        ft.Text(f"Синтетические файлы готовы: {state.synthetic_count}", color=ft.Colors.ON_SURFACE_VARIANT),
                        ft.Text("Подготовка рассчитывает общий интервал, дискретизирует одинаковые окна, нормирует амплитуду и огибающую.", color=ft.Colors.ON_SURFACE_VARIANT)])),
            plot_image(state.interval_preview, width=900, height=650,
                       visible=bool(state.interval_preview),
                       semantics_label="Синтетические трассы и временной интервал отбора"),
            _status_panel(state),
            ft.FilledButton(content=ft.Text("Подготовить окна и иерархический порядок"), icon=ft.Icons.CROP_SQUARE,
                disabled=state.pipeline_busy or state.synthetic_count < 2,
                on_click=on_prepare_etalons),
            ft.Text(f"Интервал: {state.etalon_interval} · окон: {state.etalon_count}" if state.etalon_count else "",
                color=ft.Colors.ON_SURFACE_VARIANT, visible=bool(state.etalon_count)),
        ])
    return Screen("Окна и интервал", body, tab="/windows")


@ft.component
def EtalonsScreen():
    state = ft.use_context(StateContext)
    page = ft.context.page

    async def on_prepare_etalons():
        await state.prepare_etalons(web=page.web)

    body = ft.Column(expand=True, scroll=ft.ScrollMode.AUTO, spacing=theme.Space.L,
        controls=[_stage_header("Этап 4 · Эталоны", "Иерархическая кластеризация эталонов",
            "Сравнение выполняется по корреляционной дистанции (1 − Pearson). Номера соответствуют порядку листьев дендрограммы в notebook."),
            plot_image(state.etalon_preview, width=900, height=460,
                       visible=bool(state.etalon_preview),
                       semantics_label="Дендрограмма эталонных трасс"),
            plot_image(state.etalon_waveform_preview, width=1100, height=760,
                       visible=bool(state.etalon_waveform_preview),
                       semantics_label="Волновые формы эталонов в порядке дендрограммы"),
            ft.Container(padding=theme.Space.L, border=ft.Border.all(1, ft.Colors.OUTLINE),
                border_radius=theme.Radius.M, bgcolor=ft.Colors.SURFACE,
                content=ft.Column(spacing=theme.Space.S,
                    controls=[ft.Text("Порядок готов" if state.etalon_count else "Порядок пока не рассчитан", theme_style=theme.Text.TITLE),
                        ft.Text(f"Трасс в порядке: {state.etalon_count} · временное окно: {state.etalon_interval}" if state.etalon_count else "Сначала выполните подготовку окон на предыдущем шаге.", color=ft.Colors.ON_SURFACE_VARIANT),
                        ft.TextField(label="Номера эталонов / диапазоны (например: 1-5 8 12-20; all — все)", value=state.etalon_selection,
                            on_change=lambda e: state.update_settings(etalon_selection=e.control.value), disabled=state.etalon_count == 0)])),
            _status_panel(state),
            ft.Row(wrap=True, spacing=theme.Space.M, controls=[
                ft.OutlinedButton(content=ft.Text("Рассчитать иерархический порядок"), icon=ft.Icons.ACCOUNT_TREE,
                    disabled=state.pipeline_busy or state.synthetic_count < 2,
                    on_click=on_prepare_etalons),
                ft.FilledButton(content=ft.Text("Подтвердить отбор эталонов"), icon=ft.Icons.CHECK,
                    disabled=state.pipeline_busy or state.etalon_count == 0,
                    on_click=state.select_etalons),
            ]),
            ft.Text("Отбор подтверждён; выбрано эталонов: " + str(state.etalon_count),
                color=ft.Colors.PRIMARY, visible=bool(state._etalon_data and state._etalon_data.get("selected_count"))),
        ])
    return Screen("Отбор эталонов", body, tab="/etalons")


@ft.component
def AnalysisScreen():
    state = ft.use_context(StateContext)
    page = ft.context.page

    async def on_run_cube_analysis():
        await state.run_cube_analysis(web=page.web)

    model_panel = ClusteringSettings() if state.analysis_type == "clustering" else ClassificationSettings()
    body = ft.Column(expand=True, scroll=ft.ScrollMode.AUTO, spacing=theme.Space.L,
        controls=[_stage_header("Этап 5 · Куб", "Анализ сейсмического куба",
            "Извлечение скользящих окон между кровлей и подошвой, корреляция с выбранными эталонами, кластеризация без учителя или классификация по порогу."),
            ft.Container(padding=theme.Space.L, border=ft.Border.all(1, ft.Colors.OUTLINE),
                border_radius=theme.Radius.M, bgcolor=ft.Colors.SURFACE,
                content=ft.Column(spacing=theme.Space.S, controls=[
                    ft.Text("Готовность этапов", theme_style=theme.Text.TITLE),
                    ft.Text(f"Проект: {'готов' if state.project_files and state.project_files.ready else 'не загружен'} · синтетика: {state.synthetic_count} · эталоны: {state.etalon_count}", color=ft.Colors.ON_SURFACE_VARIANT),
                ])),
            model_panel, AnalyticsSettings(), _status_panel(state),
            ft.FilledButton(content=ft.Text("Запустить обработку куба и экспорт SEG-Y"), icon=ft.Icons.PLAY_ARROW,
                disabled=state.pipeline_busy or state.etalon_count == 0,
                on_click=on_run_cube_analysis),
            ft.Text(state.analysis_summary, color=ft.Colors.ON_SURFACE_VARIANT, visible=bool(state.analysis_summary)),
        ])
    return Screen("Кластеризация куба", body, tab="/analysis")
