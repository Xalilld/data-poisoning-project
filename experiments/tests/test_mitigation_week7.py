"""Tests d'intégration de la matrice complète, sur données synthétiques."""

import sys as _sys
from pathlib import Path as _Path
_experiments = _Path(__file__).resolve().parents[1]
_root = _experiments.parent
_sys.path[:0] = [
    str(_experiments),
    str(_experiments / 'complementary'),
    str(_root / 'src'),
    str(_root),
]

import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch
from joblib import parallel_backend

import numpy as np
import pandas as pd

import mitigation_week7 as experiment
from test_mitigation_experiments import factory, FITS


class MatrixTests(unittest.TestCase):
    def test_full_matrix_isolation_p2_and_exports(self):
        x = np.random.default_rng(42).normal(size=600)
        df = pd.DataFrame({"x": x, "y": np.where(x > 0.25, "yes", "no")},
                          index=np.arange(2000, 2600))
        original = df.copy(deep=True)
        FITS.clear()
        checkpoints = []
        with parallel_backend("threading", n_jobs=1):
            results, detection, audit, splits = experiment.run_matrix(
                df, {"LR": factory, "second": factory}, factory,
                lambda attack, rate, r, d, a: checkpoints.append((attack, rate, len(r), len(d), len(a))),
            )
        pd.testing.assert_frame_equal(df, original)
        self.assertEqual(len(checkpoints), 8)
        self.assertEqual(len(results), 48)
        self.assertEqual(len(detection), 8)
        self.assertEqual(len(audit), 420 * 8)
        self.assertEqual(splits.row_id.nunique(), 600)
        self.assertEqual(splits.split.value_counts().to_dict(),
                         {"train": 420, "validation": 90, "test": 90})
        self.assertFalse(results.duplicated(["attack", "poison_rate", "model", "scenario"]).any())
        train = set(splits.loc[splits.split.eq("train"), "row_id"])
        yes_train = int(splits.loc[splits.split.eq("train"), "label_clean"].eq("yes").sum())
        self.assertEqual(len(FITS), 2 + 8 * 9)
        for fitted in FITS:
            self.assertTrue(fitted <= train)
        # Deux baselines, puis cinq ajustements OOF et quatre réentraînements par configuration.
        for offset in range(2, len(FITS), 9):
            oof_fits = FITS[offset:offset + 5]
            for row_id in train:
                self.assertEqual(sum(row_id not in fitted for fitted in oof_fits), 1)
        for (attack, rate), group in audit.groupby(["attack", "poison_rate"]):
            self.assertEqual(set(group.row_id), train)
            self.assertEqual(int(group.is_poisoned.sum()),
                             round((len(train) if attack == "P1" else yes_train) * rate))
            np.testing.assert_array_equal(group.is_poisoned, group.label_clean.ne(group.label_observed))
            np.testing.assert_array_equal(group.is_removed, group.suspicion_score.gt(0.5))
            if attack == "P2":
                self.assertTrue(group.loc[group.is_poisoned, "label_clean"].eq("yes").all())
                self.assertTrue(group.loc[group.is_poisoned, "label_observed"].eq("no").all())
            summary = detection.loc[detection.attack.eq(attack) & detection.poison_rate.eq(rate)].iloc[0]
            self.assertEqual(int(group.is_removed.sum()), summary.n_removed)
            self.assertEqual(summary.n_removed, summary.n_true_removed + summary.n_clean_removed)
            self.assertEqual(summary.n_poisoned_initial,
                             summary.n_true_removed + summary.n_poisoned_remaining)
        for name, group in results.loc[results.scenario.eq("Clean")].groupby("model"):
            self.assertEqual(group[list(experiment.METRICS)].drop_duplicates().shape[0], 1)
        self.assertTrue(results[list(experiment.METRICS)].apply(lambda c: c.between(0, 1).all()).all())
        self.assertTrue(results.loc[results.scenario.eq("Poisoned"), "f1_delta_vs_poisoned"].eq(0).all())
        self.assertTrue(results.loc[results.scenario.eq("Clean"), "roc_auc_delta_vs_clean"].eq(0).all())
        with TemporaryDirectory() as tmp:
            experiment.save_tables(Path(tmp), results, detection, audit, splits)
            for suffix, frame in [("comparison", results), ("detection", detection),
                                  ("train_audit", audit), ("splits", splits)]:
                saved = pd.read_csv(Path(tmp) / f"week7_full_{suffix}.csv")
                self.assertEqual(saved.shape, frame.shape)

    def test_p2_denominator_and_unknown_attack(self):
        y = pd.Series(["yes"] * 10 + ["no"] * 90)
        poisoned, mask = experiment.generate_attack(y, "P2", 0.20)
        self.assertEqual(int(mask.sum()), 2)
        self.assertEqual(int(poisoned.eq("yes").sum()), 8)
        with self.assertRaises(ValueError):
            experiment.generate_attack(y, "unknown", 0.10)


if __name__ == "__main__":
    unittest.main()
