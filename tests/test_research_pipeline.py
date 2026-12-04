import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.research_pipeline import block_split, build_model, find_datasets, fcls


class ResearchPipelineTests(unittest.TestCase):
    def test_fcls_returns_nonnegative_simplex_abundances(self):
        endmembers = np.array(
            [
                [1.0, 0.1],
                [0.1, 1.0],
                [0.3, 0.4],
            ]
        )
        abundances = np.array([[0.8, 0.2], [0.2, 0.8]])
        spectra = endmembers @ abundances

        estimate = fcls(spectra, endmembers, iters=100)

        self.assertEqual(estimate.shape, abundances.shape)
        self.assertTrue(np.all(estimate >= 0))
        np.testing.assert_allclose(estimate.sum(axis=0), 1.0, atol=1e-8)

    def test_block_split_is_reproducible_and_assigns_each_pixel(self):
        first = block_split((23, 17), block=5, seed=42)
        second = block_split((23, 17), block=5, seed=42)

        np.testing.assert_array_equal(first, second)
        self.assertEqual(first.shape, (23, 17))
        self.assertEqual(set(np.unique(first)), {0, 1, 2})

    def test_classifier_input_uses_abundance_channels(self):
        model = build_model(patch=9, bands=3, num_classes=3)

        self.assertEqual(model.input_shape, (None, 9, 9, 3, 1))
        self.assertEqual(model.output_shape, (None, 3))

    def test_find_datasets_accepts_the_datasets_directory(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            datasets = Path(temporary_directory) / "Datasets"
            (datasets / "Jasper").mkdir(parents=True)

            resolved = find_datasets(data_root=str(datasets))

            self.assertEqual(Path(resolved).resolve(), datasets.resolve())

    def test_find_datasets_prefers_an_explicit_zip_over_a_directory(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            existing_datasets = root / "existing" / "Datasets"
            (existing_datasets / "Jasper").mkdir(parents=True)

            archive_source = root / "archive-source" / "Datasets" / "Jasper"
            archive_source.mkdir(parents=True)
            marker = archive_source / "from-upload.txt"
            marker.write_text("uploaded dataset", encoding="utf-8")

            zip_path = root / "dataset.zip"
            with zipfile.ZipFile(zip_path, "w") as archive:
                archive.write(
                    marker,
                    "data_unmixing-main/Datasets/Jasper/from-upload.txt",
                )

            extraction_root = root / "extracted"
            resolved = find_datasets(
                zip_path=str(zip_path),
                data_root=str(existing_datasets.parent),
                extract_to=str(extraction_root),
            )

            expected = extraction_root / "data_unmixing-main" / "Datasets"
            self.assertEqual(Path(resolved).resolve(), expected.resolve())

    def test_find_datasets_reports_missing_input(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            with patch("src.research_pipeline.glob.glob", return_value=[]):
                with self.assertRaisesRegex(FileNotFoundError, "Benchmark dataset files were not found"):
                    find_datasets(
                        zip_path=str(Path(temporary_directory) / "missing.zip"),
                        data_root=temporary_directory,
                    )


if __name__ == "__main__":
    unittest.main()
