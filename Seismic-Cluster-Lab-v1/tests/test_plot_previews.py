import base64
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from backend.etalons import (
    build_etalon_set,
    create_etalon_preview,
    create_etalon_waveform_preview,
    create_interval_preview,
)
from backend.synthetic import _make_trace, create_synthetic_previews
from components.plot_image import plot_image


class PlotPreviewTests(unittest.TestCase):
    def test_synthetic_plot_matches_notebook_panel(self):
        depth = np.linspace(1000, 1100, 80)
        impedance = 4000 + 500 * np.sin(np.linspace(0, 8 * np.pi, len(depth)))
        data = SimpleNamespace(
            wells=[("well-a", depth, impedance)],
            incl_md=None,
            incl_tvd=None,
            md_owt=np.array([950, 1150]),
            owt_ms=np.array([500, 575]),
            wavelet_time_ms=None,
            wavelet_amp=None,
        )
        params = {
            "dt_ms": 4.0,
            "frequencies": (10.0, 15.0, 60.0, 65.0),
            "length_ms": 80.0,
            "phase_deg": 0.0,
        }
        time_s, amplitude, _, _ = _make_trace(
            depth, impedance, data.md_owt, data.owt_ms, 4.0,
            None, None, params,
        )
        result = {"traces": {"well-a": (time_s * 1000, amplitude)}}
        previews = create_synthetic_previews(data, params, result)
        self.assertEqual(set(previews), {"well-a"})
        self.assertTrue(previews["well-a"].startswith(b"\x89PNG\r\n\x1a\n"))

    def test_interval_dendrogram_and_waveform_previews_render(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = []
            times = np.arange(0, 100, 4)
            for index in range(4):
                amplitudes = np.sin(times / 10 + index * 0.2) + 0.1 * np.cos(times / 4)
                path = Path(directory) / f"trace-{index}.txt"
                np.savetxt(path, np.column_stack((times, amplitudes)))
                paths.append(str(path))
            etalons = build_etalon_set(paths, {"dt_ms": 4.0})
            images = [
                create_interval_preview(paths, etalons["start_ms"], etalons["end_ms"]),
                create_etalon_preview(etalons),
                create_etalon_waveform_preview(etalons),
            ]
            self.assertTrue(all(image.startswith(b"\x89PNG\r\n\x1a\n") for image in images))

    def test_flet_plot_image_uses_png_data_uri(self):
        png = b"\x89PNG\r\n\x1a\nplot"
        image = plot_image(png, width=320)
        self.assertEqual(image.src, f"data:image/png;base64,{base64.b64encode(png).decode('ascii')}")


if __name__ == "__main__":
    unittest.main()
