import theme
from components.screen import Screen
from components.settings_panels import (
    AnalysisTypeSettings,
    AnalyticsSettings,
    ClassificationSettings,
    ClusteringSettings,
    IntervalSettings,
    ProjectInputSummary,
    SynthesisSettings,
)
from state import StateContext

import flet as ft


@ft.component
def SettingsScreen():
    state = ft.use_context(StateContext)
    page = ft.context.page
    dialog_open, set_dialog_open = ft.use_state(False)

    def explain_backend_status():
        set_dialog_open(True)

    def open_results():
        page.navigate("/results")

    ft.use_dialog(
        ft.AlertDialog(
            title=ft.Text("Запуск расчётов"),
            content=ft.Text(
                "Расчёты доступны в desktop-версии после выбора папки проекта и загрузки входных данных. "
                "Большие SEG-Y кубы обрабатываются локально; в browser preview вычислительный backend отключён. "
                "Если файл инклинометрии не распознан, проверьте его путь в карточке проекта: файл должен "
                "находиться в папке с INCL/ИНКЛ либо иметь 'incl' в имени."
            ),
            actions=[ft.TextButton(
                content=ft.Text("Понятно"),
                on_click=lambda: set_dialog_open(False),
            )],
            on_dismiss=lambda: set_dialog_open(False),
        ) if dialog_open else None
    )

    option_panels = (
        [ClusteringSettings()]
        if state.analysis_type == "clustering"
        else [ClassificationSettings()]
    )
    body = ft.Column(
        expand=True,
        scroll=ft.ScrollMode.AUTO,
        spacing=theme.Space.L,
        horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
        controls=[
            ft.Container(height=theme.Space.S),
            ft.Text("Параметры обработки", theme_style=theme.Text.DISPLAY),
            ft.Text(
                "Настройки используются для генерации синтетики, выбора окон и анализа куба.",
                color=ft.Colors.ON_SURFACE_VARIANT,
            ),
            ProjectInputSummary(),
            AnalysisTypeSettings(),
            *option_panels,
            SynthesisSettings(),
            IntervalSettings(),
            AnalyticsSettings(),
            ft.Container(
                padding=theme.Space.L,
                border_radius=theme.Radius.M,
                bgcolor=ft.Colors.with_opacity(0.06, ft.Colors.PRIMARY),
                content=ft.Row(
                    spacing=theme.Space.M,
                    vertical_alignment=ft.CrossAxisAlignment.START,
                    controls=[
                        ft.Icon(ft.Icons.INFO_OUTLINE, color=ft.Colors.PRIMARY),
                        ft.Text(
                            "Значения передаются в модульный backend на desktop. Большие кубы требуют достаточной оперативной памяти; "
                            "в browser preview локальные SEG-Y расчёты недоступны.",
                            expand=True,
                            color=ft.Colors.ON_SURFACE_VARIANT,
                        ),
                    ],
                ),
            ),
            ft.Row(
                wrap=True,
                spacing=theme.Space.M,
                controls=[
                    ft.OutlinedButton(
                        content=ft.Text("Справка о расчётах"),
                        icon=ft.Icons.INFO_OUTLINE,
                        on_click=explain_backend_status,
                    ),
                    ft.OutlinedButton(
                        content=ft.Text("Перейти к результатам"),
                        icon=ft.Icons.DASHBOARD,
                        on_click=open_results,
                    ),
                ],
            ),
            ft.Container(height=theme.Space.L),
        ],
    )
    return Screen("Параметры кластеризации", body, tab="/settings")
