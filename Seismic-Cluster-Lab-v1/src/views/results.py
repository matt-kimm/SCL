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

    async def on_map_mode_change(event):
        await state.update_map_slice(mode=event.control.value)

    async def on_map_slice_change(event):
        await state.update_map_slice(value=event.control.value)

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
            ft.Text("Распределения отклика и корреляций", theme_style=theme.Text.TITLE),
            ft.Image(src=state.distribution_preview, width=980, height=390, fit=ft.BoxFit.CONTAIN,
                     semantics_label="Гистограммы отклика и корреляций"),
            ft.Text("Волновые формы сейсмических фаций", theme_style=theme.Text.TITLE),
            ft.Image(src=state.facies_preview, width=760, height=620, fit=ft.BoxFit.CONTAIN,
                     semantics_label="Средние волновые формы классов"),
            ft.Text("Интерактивный срез отклика", theme_style=theme.Text.TITLE),
            ft.Row(wrap=True, spacing=theme.Space.M, controls=[
                ft.Dropdown(
                    label="Режим среза",
                    value=state.map_slice_mode,
                    options=[
                        ft.DropdownOption(key="horizon", text="Вдоль кровли"),
                        ft.DropdownOption(key="time", text="По времени"),
                    ],
                    on_select=on_map_mode_change,
                    width=220,
                ),
                ft.Slider(
                    min=state.map_slice_min,
                    max=state.map_slice_max,
                    value=state.map_slice_value,
                    divisions=max(1, int(round((state.map_slice_max - state.map_slice_min) / 0.5))),
                    on_change=on_map_slice_change,
                    expand=True,
                ),
                ft.Text(f"{state.map_slice_value:.1f} мс"),
            ]),
            ft.Image(src=state.map_preview, width=980, height=700, fit=ft.BoxFit.CONTAIN,
                     semantics_label="Карта отклика с изохронами кровли и подошвы"),
            ft.Text("3D куб непрерывного отклика", theme_style=theme.Text.TITLE),
            ft.Image(src=state.cube_preview, width=980, height=700, fit=ft.BoxFit.CONTAIN,
                     semantics_label="3D куб корреляционного отклика"),
            ft.Text("3D куб классов", theme_style=theme.Text.TITLE),
            ft.Image(src=state.class_preview, width=980, height=700, fit=ft.BoxFit.CONTAIN,
                     semantics_label="3D куб кластерных классов"),
            ft.Container(padding=theme.Space.L, border=ft.Border.all(1, ft.Colors.OUTLINE),
                border_radius=theme.Radius.M, bgcolor=ft.Colors.SURFACE,
                content=ft.Column(spacing=theme.Space.S,
                    controls=[ft.Text("Экспорт SEG-Y", theme_style=theme.Text.TITLE),
                        ft.Text("Полный куб отклика"),
                        ft.Text(state.response_segy, selectable=True),
                        ft.Text("Отклик, обрезанный по кровле/подошве (+10 мс)"),
                        ft.Text(state.trimmed_response_segy, selectable=True),
                        ft.Text("Классы, обрезанные по кровле/подошве (+10 мс)"),
                        ft.Text(state.class_segy, selectable=True)])),
        ])
    else:
        controls.append(ft.FilledButton(content=ft.Text("Перейти к настройке анализа"),
                                        icon=ft.Icons.MODEL_TRAINING, on_click=open_analysis))
    body = ft.Column(expand=True, scroll=ft.ScrollMode.AUTO, spacing=theme.Space.L, controls=controls)
    return Screen("2D и 3D", body, tab="/results")
