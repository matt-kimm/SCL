from io import BytesIO
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from backend.cube_analysis import analyze_cube
from backend.project_io import _read_surface
from backend.visualization import create_map_preview, create_previews


class CubeAnalysisTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.trace_count, self.sample_count, self.window_len = 12, 100, 8
        cube = rng.normal(0, 0.1, size=(self.trace_count, self.sample_count)).astype(np.float32)
        pulse = np.array([0.3, 0.8, 1.0, 0.5, -0.4, -0.8, -0.4, 0.1], dtype=np.float32)
        for index in range(self.trace_count):
            start = 30 + index % 2
            cube[index, start:start + self.window_len] += pulse * (1 if index < 6 else -1)
        self.data = SimpleNamespace(
            cube=cube,
            dt_ms=4.0,
            start_ms=0.0,
            top_ms=np.full(self.trace_count, 40.0),
            bottom_ms=np.full(self.trace_count, 300.0),
            inlines=np.repeat(np.arange(100, 103), 4),
            crosslines=np.tile(np.arange(200, 204), 3),
            x=np.arange(self.trace_count, dtype=float),
            y=np.arange(self.trace_count, dtype=float),
        )
        reference = np.array([1, 2, 2, 1, -1, -2, -1, 0], dtype=np.float32)
        reference = (reference - reference.mean()) / reference.std()
        envelope = np.abs(np.fft.ifft(np.fft.fft(reference) * 2).real).astype(np.float32)
        envelope = (envelope - envelope.mean()) / (envelope.std() + 1e-12)
        self.etalons = {
            "window_len": self.window_len,
            "waves": np.stack([reference, -reference]),
            "envelopes": np.stack([envelope, envelope]),
        }

    def test_analysis_exports_window_cube_and_renders_original_plot_set(self):
        exports = []

        def fake_export(cube, destination, template, data, start_ms, dt_ms):
            exports.append((cube.shape, Path(destination).name, start_ms))

        settings = {
            "dt_ms": 4.0,
            "analysis_type": "clustering",
            "feature_space": "corr",
            "cluster_method": "kmeans",
            "cluster_mode": "manual",
            "n_clusters": 2,
            "target_criterion": "mean",
            "run_analytics": False,
            "segy_path": "template.sgy",
        }
        with tempfile.TemporaryDirectory() as output, patch("backend.segy_export.export_cube", fake_export):
            result = analyze_cube(self.data, self.etalons, settings, output)
            expected_shape = (self.trace_count, self.sample_count - self.window_len + 1)
            self.assertEqual(result["response_cube"].shape, expected_shape)
            self.assertEqual(result["class_cube"].shape, expected_shape)
            self.assertEqual(len(exports), 3)
            self.assertEqual(exports[0][0], expected_shape)
            self.assertEqual(exports[1][1], "kmeans_cube_trimmed.sgy")
            self.assertEqual(exports[2][1], "class_cube_kmeans_trimmed.sgy")

            previews = create_previews(result, self.data)
            self.assertEqual(set(previews), {"distribution", "facies", "map", "cube", "classes"})
            for image in previews.values():
                self.assertTrue(image.startswith(b"\x89PNG\r\n\x1a\n"))
            for key in ("cube", "classes"):
                pixels = np.asarray(Image.open(BytesIO(previews[key])).convert("RGB"))
                chromatic_pixels = np.max(pixels, axis=2) - np.min(pixels, axis=2) > 30
                self.assertGreater(int(chromatic_pixels.sum()), 100, f"{key} preview has no colored data")
            for mode, value in (("horizon", 12.0), ("time", 160.0)):
                image = create_map_preview(result, self.data, mode, value)
                self.assertTrue(image.startswith(b"\x89PNG\r\n\x1a\n"))

    def test_surface_time_units_match_seconds_and_sample_indices(self):
        points = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=float)
        with tempfile.TemporaryDirectory() as directory:
            seconds_path = Path(directory) / "seconds.txt"
            samples_path = Path(directory) / "samples.txt"
            np.savetxt(seconds_path, np.column_stack((points, np.full(4, 0.1))))
            np.savetxt(samples_path, np.column_stack((points, np.full(4, 100.0))))
            seconds = _read_surface(str(seconds_path), np.array([0.5]), np.array([0.5]), 2.0, 10.0, 1000, 0.1)
            samples = _read_surface(str(samples_path), np.array([0.5]), np.array([0.5]), 2.0, 10.0, 1000, 100.0)
            np.testing.assert_allclose(seconds, [100.0])
            np.testing.assert_allclose(samples, [210.0])


if __name__ == "__main__":
    unittest.main()
