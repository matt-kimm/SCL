"""Flet image helpers for in-memory Matplotlib PNGs."""

import base64

import flet as ft


def plot_image(image: bytes, **kwargs) -> ft.Image:
    return ft.Image(
        src=f"data:image/png;base64,{base64.b64encode(image).decode('ascii')}",
        fit=ft.BoxFit.CONTAIN,
        **kwargs,
    )
