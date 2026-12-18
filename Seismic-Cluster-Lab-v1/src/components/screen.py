"""Shared screen shell with desktop rail and compact navigation."""

from collections.abc import Callable
from dataclasses import dataclass

import theme
from state import StateContext

import flet as ft

CompactContext = ft.create_context(True)


@dataclass(frozen=True)
class Tab:
    path: str
    label: str
    icon: ft.IconData
    selected_icon: ft.IconData


TABS = [
    Tab("/", "Данные", ft.Icons.UPLOAD_FILE, ft.Icons.UPLOAD_FILE),
    Tab("/synthetic", "Синтетика", ft.Icons.WAVES, ft.Icons.WAVES),
    Tab("/windows", "Окна", ft.Icons.CROP_SQUARE, ft.Icons.CROP_SQUARE),
    Tab("/etalons", "Эталоны", ft.Icons.ACCOUNT_TREE, ft.Icons.ACCOUNT_TREE),
    Tab("/analysis", "Анализ", ft.Icons.MODEL_TRAINING, ft.Icons.MODEL_TRAINING),
    Tab("/results", "2D / 3D", ft.Icons.VIEW_IN_AR, ft.Icons.VIEW_IN_AR),
]


@dataclass(frozen=True)
class PrimaryAction:
    label: str
    icon: ft.IconData
    on_click: Callable


@ft.component
def Screen(
    title: str,
    body: ft.Control,
    *,
    tab: str | None = None,
    actions: list[ft.Control] | None = None,
    primary: PrimaryAction | None = None,
    modal: bool = False,
):
    compact = ft.use_context(CompactContext)
    state = ft.use_context(StateContext)
    page = ft.context.page
    tab_index = next((i for i, item in enumerate(TABS) if item.path == tab), None)
    show_tabs = tab_index is not None and len(TABS) > 1

    def go_to_tab(e):
        page.navigate(TABS[e.control.selected_index].path)

    async def back_to_first_tab(e):
        await e.control.confirm_pop(False)
        page.navigate(TABS[0].path)

    content = ft.SafeArea(
        expand=True,
        content=ft.Container(
            expand=True,
            alignment=ft.Alignment.TOP_CENTER,
            padding=ft.Padding.symmetric(horizontal=theme.Space.L),
            content=ft.Container(
                content=body,
                max_width=theme.MAX_CONTENT_WIDTH,
                expand=True,
            ),
        ),
    )
    if show_tabs and not compact:
        content = ft.Row(
            expand=True,
            spacing=0,
            controls=[
                ft.NavigationRail(
                    selected_index=tab_index,
                    label_type=ft.NavigationRailLabelType.ALL,
                    destinations=[
                        ft.NavigationRailDestination(
                            icon=item.icon,
                            selected_icon=item.selected_icon,
                            label=item.label,
                        )
                        for item in TABS
                    ],
                    on_change=go_to_tab,
                ),
                ft.VerticalDivider(width=1),
                content,
            ],
        )

    bar_actions = list(actions or [])
    if tab_index is not None:
        bar_actions.append(ft.IconButton(
            icon=ft.Icons.TUNE,
            tooltip="Параметры обработки",
            on_click=lambda: page.navigate("/settings"),
        ))
    bar_actions.append(ft.IconButton(
        icon=ft.Icons.LIGHT_MODE if state.theme_mode == "dark" else ft.Icons.DARK_MODE,
        tooltip="Переключить светлую/тёмную тему",
        on_click=state.toggle_theme,
    ))
    if primary and not compact:
        bar_actions.append(
            ft.FilledButton(
                content=ft.Text(primary.label),
                icon=primary.icon,
                on_click=primary.on_click,
            )
        )
    if bar_actions:
        bar_actions.append(ft.Container(width=theme.Space.S))

    return ft.View(
        route="/" if tab_index is not None else ft.use_view_path(),
        can_pop=not tab_index,
        on_confirm_pop=back_to_first_tab if tab_index else None,
        fullscreen_dialog=modal,
        padding=0,
        spacing=0,
        appbar=ft.AppBar(title=ft.Text(title), actions=bar_actions),
        navigation_bar=(
            ft.NavigationBar(
                selected_index=tab_index,
                destinations=[
                    ft.NavigationBarDestination(
                        icon=item.icon,
                        selected_icon=item.selected_icon,
                        label=item.label,
                    )
                    for item in TABS
                ],
                on_change=go_to_tab,
            )
            if show_tabs and compact
            else None
        ),
        floating_action_button=(
            ft.FloatingActionButton(
                content=ft.Text(primary.label),
                icon=primary.icon,
                tooltip=primary.label,
                on_click=primary.on_click,
            )
            if primary and compact
            else None
        ),
        controls=[content],
    )
