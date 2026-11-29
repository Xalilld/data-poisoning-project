
import unittest
import tempfile
import random
import hashlib

from pathlib import Path

import numpy as np

from src.utils import (
    set_seed,
    get_project_root,
    ensure_directory,
    file_sha256,
    save_json,
    load_json,
    EXPERIMENT_SEEDS,
)


class TestUtils(unittest.TestCase):

    def test_project_root(self):
        root = get_project_root()

        self.assertTrue(root.is_dir())
        self.assertTrue((root / "src").is_dir())
        self.assertTrue((root / "experiments").is_dir())

    def test_experiment_seeds(self):
        self.assertEqual(
            EXPERIMENT_SEEDS, (42, 7, 2026)
        )

    def test_seed_reproducibility(self):
        set_seed(42)

        first_python = random.random()
        first_numpy = np.random.random()

        set_seed(42)

        self.assertEqual(
            first_python, random.random()
        )

        self.assertEqual(
            first_numpy, np.random.random()
        )

    def test_ensure_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "results" / "csv"

            result = ensure_directory(path)

            self.assertTrue(path.is_dir())
            self.assertEqual(result, path)

    def test_file_sha256(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.txt"

            content = b"Data Poisoning"

            path.write_bytes(content)

            expected = hashlib.sha256(
                content
            ).hexdigest()

            self.assertEqual(
                file_sha256(path), expected
            )

    def test_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "results" / "test.json"

            data = {
                "seed": 42,
                "f1": 0.85,
                "status": "success"
            }

            save_json(data, path)

            self.assertTrue(path.exists())
            self.assertEqual(load_json(path), data)


if __name__ == "__main__":
    unittest.main()
