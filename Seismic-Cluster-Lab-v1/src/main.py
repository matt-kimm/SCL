import logging

import flet as ft

import theme
from app import App

LOG_LEVEL = logging.INFO
logging.basicConfig(format="%(levelname)s %(name)s: %(message)s")
logging.getLogger("app").setLevel(LOG_LEVEL)


def main(page: ft.Page):
    page.title = "Seismic Cluster Lab"
    page.theme = theme.build_theme()
    page.dark_theme = theme.build_dark_theme()
    page.theme_mode = ft.ThemeMode.SYSTEM
    page.render_views(App)


ft.run(main)
