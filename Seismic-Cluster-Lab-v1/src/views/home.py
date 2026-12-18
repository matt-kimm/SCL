from pathlib import Path

import theme
from components.screen import PrimaryAction, Screen
from project_files import ProjectFiles
from state import StateContext

import flet as ft


@ft.component
def FileStatusRow(label: str, value: str | None, required: bool = True):
    found = bool(value)
    status = "✓" if found else ("!" if not required else "×")
    color = ft.Colors.PRIMARY if found else (ft.Colors.ON_SURFACE_VARIANT if not required else ft.Colors.ERROR)
    return ft.Row(
        spacing=theme.Space.S,
        controls=[
            ft.Text(status, weight=ft.FontWeight.BOLD, color=color, width=18),
            ft.Text(label, expand=True),
            ft.Text(
                Path(value).name if value else ("не найден" if required else "не задан (опционально)"),
                color=ft.Colors.ON_SURFACE_VARIANT,
                max_lines=1,
                overflow=ft.TextOverflow.ELLIPSIS,
                tooltip=value or label,
            ),
        ],
    )


@ft.component
def ProjectPanel():
    state = ft.use_context(StateContext)
    page = ft.context.page

    async def choose_directory():
        await state.pick_project_directory()

    async def load_backend():
        await state.load_backend_data(web=page.web)

    files: ProjectFiles | None = state.project_files
    status_text = (
        "Выберите папку проекта" if not files
        else "Проект готов к настройке" if files.ready
        else "Проверьте обязательные файлы"
    )
    status_color = (
        ft.Colors.ON_SURFACE_VARIANT if not files
        else ft.Colors.PRIMARY if files.ready
        else ft.Colors.ERROR
    )
    path_caption = state.project_dir or "Папка не выбрана"

    return ft.Container(
        padding=theme.Space.L,
        border=ft.Border.all(1, ft.Colors.OUTLINE),
        border_radius=theme.Radius.M,
        bgcolor=ft.Colors.SURFACE,
        content=ft.Column(
            spacing=theme.Space.M,
            controls=[
                ft.Row(
                    spacing=theme.Space.M,
                    controls=[
                        ft.Icon(ft.Icons.FOLDER_OPEN, color=ft.Colors.PRIMARY, size=28),
                        ft.Column(
                            expand=True,
                            spacing=theme.Space.XS,
                            controls=[
                                ft.Text("Папка проекта", theme_style=theme.Text.TITLE),
                                ft.Text(
                                    path_caption,
                                    color=ft.Colors.ON_SURFACE_VARIANT,
                                    max_lines=2,
                                    overflow=ft.TextOverflow.ELLIPSIS,
                                ),
                            ],
                        ),
                    ],
                ),
                ft.Row(
                    wrap=True,
                    spacing=theme.Space.M,
                    controls=[
                        ft.FilledButton(
                            content=ft.Text("Выбрать папку проекта"),
                            icon=ft.Icons.FOLDER_OPEN,
                            on_click=choose_directory,
                        ),
                        ft.OutlinedButton(
                            content=ft.Text("Пересканировать"),
                            on_click=state.refresh_project,
                            disabled=not bool(state.project_dir),
                        ),
                        ft.OutlinedButton(
                            content=ft.Text("Сбросить"),
                            on_click=state.clear_project,
                            disabled=not bool(state.project_dir),
                        ),
                        ft.FilledButton(
                            content=ft.Text("Загрузить данные для расчёта"),
                            icon=ft.Icons.DOWNLOAD,
                            disabled=state.pipeline_busy or not bool(files and files.ready),
                            on_click=load_backend,
                        ),
                    ],
                ),
                ft.Text(
                    state.project_error,
                    color=ft.Colors.ERROR,
                    visible=bool(state.project_error),
                ),
                ft.Divider(color=ft.Colors.OUTLINE),
                ft.Text(status_text, theme_style=theme.Text.TITLE, color=status_color),
                ft.Text(state.pipeline_message, color=ft.Colors.ON_SURFACE_VARIANT,
                        visible=bool(state.pipeline_message)),
                ft.Text(state.pipeline_error, color=ft.Colors.ERROR,
                        visible=bool(state.pipeline_error)),
                *(
                    [
                        FileStatusRow("Сейсмический куб", files.segy),
                        FileStatusRow("OWT.csv", files.owt_csv),
                        FileStatusRow("Кровля пласта", files.top_surface),
                        FileStatusRow("Подошва пласта", files.bottom_surface),
                        FileStatusRow(
                            f"LAS-файлы ({len(files.las_files)})",
                            files.las_files[0] if files.las_files else None,
                        ),
                        FileStatusRow("Вейвлет", files.wavelet, required=False),
                        FileStatusRow("Инклинометрия", files.inclinometry, required=False),
                        ft.Text(
                            files.inclinometry_note,
                            theme_style=theme.Text.LABEL,
                            color=(ft.Colors.PRIMARY if files.inclinometry else ft.Colors.ON_SURFACE_VARIANT),
                        ),
                    ]
                    if files
                    else [
                        ft.Text(
                            "Нужна папка с SEG-Y, OWT.csv, поверхностями top/bot и LAS-файлами. "
                            "Вейвлет и инклинометрия необязательны.",
                            color=ft.Colors.ON_SURFACE_VARIANT,
                        )
                    ]
                ),
            ],
        ),
    )


@ft.component
def IntegrationNotice():
    return ft.Container(
        padding=theme.Space.L,
        border_radius=theme.Radius.M,
        bgcolor=ft.Colors.with_opacity(0.06, ft.Colors.PRIMARY),
        content=ft.Row(
            spacing=theme.Space.M,
            vertical_alignment=ft.CrossAxisAlignment.START,
            controls=[
                ft.Icon(ft.Icons.INFO_OUTLINE, color=ft.Colors.PRIMARY),
                ft.Column(
                    expand=True,
                    spacing=theme.Space.XS,
                    controls=[
                        ft.Text("Последовательность обработки", theme_style=theme.Text.TITLE),
                        ft.Text(
                            "Загрузите проект, затем переходите по этапам: синтетические трассы → окна и интервал → "
                            "иерархический отбор эталонов → анализ куба → карты и 3D-предпросмотр. "
                            "Чтение инклинометрии теперь выполняется тем же поиском по всему дереву проекта; "
                            "если файл найден, его фактический путь показан выше.",
                            color=ft.Colors.ON_SURFACE_VARIANT,
                        ),
                    ],
                ),
            ],
        ),
    )


@ft.component
def HomeScreen():
    page = ft.context.page

    def open_settings():
        page.navigate("/settings")

    body = ft.Column(
        expand=True,
        scroll=ft.ScrollMode.AUTO,
        spacing=theme.Space.L,
        controls=[
            ft.Container(height=theme.Space.S),
            ft.Text("SEISMIC WORKSPACE", theme_style=theme.Text.LABEL, color=ft.Colors.PRIMARY),
            ft.Text("Проект сейсмического куба", theme_style=theme.Text.DISPLAY),
            ft.Text(
                "Выберите проектную папку и загрузите входные данные для расчётных этапов.",
                theme_style=theme.Text.BODY,
                color=ft.Colors.ON_SURFACE_VARIANT,
            ),
            ProjectPanel(),
            IntegrationNotice(),
            ft.Container(height=theme.Space.L),
        ],
    )
    return Screen(
        "Сейсмический проект",
        body,
        tab="/",
        primary=PrimaryAction("Параметры", ft.Icons.TUNE, open_settings),
    )
