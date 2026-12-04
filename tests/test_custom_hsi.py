import io
import unittest

import numpy as np
from scipy.io import savemat

from src.custom_hsi import (
    list_mat_cube_variables,
    load_custom_cube,
    run_custom_unmixing,
)


class CustomHyperspectralTests(unittest.TestCase):
    def test_mat_cube_variables_and_axis_conversion(self):
        source = io.BytesIO()
        cube = np.arange(4 * 5 * 6, dtype=np.float32).reshape(6, 4, 5)
        savemat(source, {"cube": cube, "labels": np.ones((4, 5), dtype=np.uint8)})
        source.seek(0)

        self.assertEqual(list_mat_cube_variables(source), ["cube"])
        loaded = load_custom_cube(
            source,
            "scene.mat",
            variable_name="cube",
            band_axis=0,
        )

        self.assertEqual(loaded.shape, (4, 5, 6))
        self.assertAlmostEqual(float(loaded.max()), 1.0)

    def test_numpy_cube_rejects_negative_values(self):
        source = io.BytesIO()
        np.save(source, -np.ones((4, 5, 6), dtype=np.float32))
        source.seek(0)

        with self.assertRaisesRegex(ValueError, "negative values"):
            load_custom_cube(source, "scene.npy")

    def test_custom_unmixing_returns_maps_matching_cube_shape(self):
        rows, columns, bands = 5, 6, 5
        first = np.array([0.9, 0.1, 0.3, 0.7, 0.2], dtype=np.float32)
        second = np.array([0.1, 0.9, 0.6, 0.2, 0.8], dtype=np.float32)
        proportions = np.linspace(0.05, 0.95, rows * columns).reshape(rows, columns)
        cube = (
            (1 - proportions[:, :, None]) * first
            + proportions[:, :, None] * second
        ).astype(np.float32)

        result = run_custom_unmixing(
            cube,
            n_endmembers=2,
            max_iter=3,
        )

        self.assertEqual(result["abundance_cube"].shape, (rows, columns, 2))
        self.assertEqual(result["reconstructed_cube"].shape, (rows, columns, bands))
        self.assertEqual(result["error_map"].shape, (rows, columns))
        self.assertTrue(np.isfinite(result["relative_reconstruction_error"]))


if __name__ == "__main__":
    unittest.main()
