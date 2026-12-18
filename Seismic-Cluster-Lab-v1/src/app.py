"""Application contexts and top-level routes."""

import theme
from components.screen import CompactContext
from state import AppState, StateContext
from views.home import HomeScreen
from views.results import ResultsScreen
from views.settings import SettingsScreen
from views.workflow import AnalysisScreen, EtalonsScreen, SyntheticScreen, WindowsScreen

import flet as ft

ROUTES = [
    ft.Route(component=HomeScreen),
    ft.Route(path="/synthetic", component=SyntheticScreen),
    ft.Route(path="/windows", component=WindowsScreen),
    ft.Route(path="/etalons", component=EtalonsScreen),
    ft.Route(path="/analysis", component=AnalysisScreen),
    ft.Route(path="/results", component=ResultsScreen),
    ft.Route(path="/settings", component=SettingsScreen),
]


def is_compact(width) -> bool:
    return not width or width < theme.COMPACT_BREAKPOINT


@ft.component
def App():
    page = ft.context.page
    compact, set_compact = ft.use_state(lambda: is_compact(page.width))
    state, _ = ft.use_state(lambda: AppState(ft.FilePicker()))

    def apply_theme():
        page.theme_mode = ft.ThemeMode.LIGHT if state.theme_mode == "light" else ft.ThemeMode.DARK

    ft.use_effect(apply_theme, [state.theme_mode])

    def watch_width():
        def on_resize(e):
            set_compact(is_compact(e.width))

        page.on_resize = on_resize
        return lambda: setattr(page, "on_resize", None)

    ft.use_effect(watch_width, [])

    return StateContext(
        state,
        lambda: CompactContext(
            compact, lambda: ft.Router(ROUTES, manage_views=True)
        ),
    )
