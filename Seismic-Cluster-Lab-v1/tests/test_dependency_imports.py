import unittest
from unittest.mock import patch

from backend.project_io import _require


class DependencyImportTests(unittest.TestCase):
    def test_missing_dependency_names_install_requirement(self):
        error = ModuleNotFoundError("No module named 'scipy'", name="scipy")
        with patch("backend.project_io.import_module", side_effect=error):
            with self.assertRaisesRegex(RuntimeError, "Не установлена desktop-зависимость scipy"):
                _require("scipy.interpolate", "scipy")

    def test_import_error_preserves_native_failure_reason(self):
        error = ImportError("DLL load failed while importing _ufuncs")
        with patch("backend.project_io.import_module", side_effect=error):
            with self.assertRaisesRegex(RuntimeError, "scipy.interpolate: DLL load failed"):
                _require("scipy.interpolate", "scipy")


if __name__ == "__main__":
    unittest.main()
