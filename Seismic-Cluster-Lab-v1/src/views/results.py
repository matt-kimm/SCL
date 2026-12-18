import theme
from components.screen import Screen
from state import StateContext

import flet as ft


@ft.component
def ResultsScreen():
    state = ft.use_context(StateContext)
    page = ft.context.page

    def open_analysis():
        page.navigate("/analysis")

    ready = bool(state._analysis_result)
    controls = [
        ft.Text("Результаты обработки", theme_style=theme.Text.DISPLAY),
        ft.Text(state.analysis_summary if ready else "После запуска анализа здесь появятся экспортированные кубы и визуальные предпросмотры.",
                color=ft.Colors.ON_SURFACE_VARIANT),
        ft.Container(
            padding=theme.Space.L,
            border_radius=theme.Radius.M,
            bgcolor=ft.Colors.with_opacity(0.06, ft.Colors.PRIMARY),
            content=ft.Column(spacing=theme.Space.S, controls=[
                ft.Text("Состояние пайплайна", theme_style=theme.Text.TITLE),
                ft.Text(state.pipeline_message or "Ожидается запуск анализа", color=ft.Colors.ON_SURFACE_VARIANT),
                ft.Text(state.pipeline_error, color=ft.Colors.ERROR, visible=bool(state.pipeline_error)),
            ]),
        ),
    ]
    if ready:
        controls.extend([
            ft.Text("2D карта максимального отклика по времени", theme_style=theme.Text.TITLE),
            ft.Image(src=state.map_preview, width=760, height=460, fit=ft.BoxFit.CONTAIN,
                     semantics_label="2D карта кластеризационного отклика"),
            ft.Text("3D предпросмотр куба отклика", theme_style=theme.Text.TITLE),
            ft.Image(src=state.cube_preview, width=760, height=500, fit=ft.BoxFit.CONTAIN,
                     semantics_label="3D предпросмотр отклика куба"),
            ft.Container(padding=theme.Space.L, border=ft.Border.all(1, ft.Colors.OUTLINE),
                border_radius=theme.Radius.M, bgcolor=ft.Colors.SURFACE,
                content=ft.Column(spacing=theme.Space.S,
                    controls=[ft.Text("Экспорт SEG-Y", theme_style=theme.Text.TITLE),
                        ft.Text(state.response_segy, selectable=True),
                        ft.Text(state.class_segy, selectable=True)])),
        ])
    else:
        controls.append(ft.FilledButton(content=ft.Text("Перейти к настройке анализа"),
                                        icon=ft.Icons.MODEL_TRAINING, on_click=open_analysis))
    body = ft.Column(expand=True, scroll=ft.ScrollMode.AUTO, spacing=theme.Space.L, controls=controls)
    return Screen("2D и 3D", body, tab="/results")
