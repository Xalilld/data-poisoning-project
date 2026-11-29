"""Tests du protocole : isolation du test, OOF, seuil et exports."""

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


import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from joblib import parallel_backend

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mitigation_experiments as experiment

FITS = []


class RecordFit(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        FITS.append(set(X.index))
        return self

    def transform(self, X):
        return X


def factory():
    return make_pipeline(RecordFit(), LogisticRegression(random_state=42))


class ExperimentTests(unittest.TestCase):
    def test_protocol_and_metrics(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=400)
        df = pd.DataFrame({"x": x, "y": np.where(x > 0.4, "yes", "no")},
                          index=np.arange(1000, 1400))
        original = df.copy(deep=True)
        FITS.clear()
        with parallel_backend("threading", n_jobs=1):
            results, detection, audit, splits = experiment.run_experiment(
                df, {"LR": factory, "second_model": factory}, factory,
            )
        pd.testing.assert_frame_equal(df, original)
        self.assertEqual(splits.split.value_counts().to_dict(),
                         {"train": 280, "validation": 60, "test": 60})
        self.assertEqual(splits.row_id.nunique(), len(df))
        train = set(splits.loc[splits.split.eq("train"), "row_id"])
        for fitted in FITS:
            self.assertTrue(fitted <= train)
        # Chaque observation est exclue d'exactement un entraînement OOF.
        self.assertEqual(len(FITS), 11)
        for row_id in train:
            self.assertEqual(sum(row_id not in fitted for fitted in FITS[2:7]), 1)
        self.assertEqual(int(audit.is_poisoned.sum()), 28)
        np.testing.assert_array_equal(audit.is_removed, audit.suspicion_score > 0.5)
        np.testing.assert_array_equal(audit.is_poisoned, audit.label_clean != audit.label_observed)
        self.assertEqual(len(results), 6)
        self.assertEqual(set(results.scenario), {"Clean", "Poisoned", "Cleaned"})
        for col in ["accuracy", "balanced_accuracy", "precision", "recall", "f1", "roc_auc"]:
            self.assertTrue(results[col].between(0, 1).all())
            self.assertTrue(results.loc[results.scenario.eq("Poisoned"), f"{col}_delta_vs_poisoned"].eq(0).all())
        self.assertEqual(detection.n_removed.iloc[0], int(audit.is_removed.sum()))
        self.assertEqual(detection.n_true_removed.iloc[0] + detection.n_clean_removed.iloc[0],
                         detection.n_removed.iloc[0])
        # Vérifie les quatre exports du point d'entrée, y compris les identifiants.
        with TemporaryDirectory() as tmp:
            data = Path(tmp) / "input.csv"
            df.to_csv(data, sep=";", index=False)
            with patch.object(sys, "argv", ["experiment", "--data", str(data), "--output-dir", tmp]), \
                 patch.object(experiment, "run_experiment", return_value=(results, detection, audit, splits)):
                experiment.main()
            for suffix, frame in [("comparison", results), ("detection", detection),
                                  ("train_audit", audit), ("splits", splits)]:
                saved = pd.read_csv(Path(tmp) / f"week7_p1_10_{suffix}.csv")
                self.assertEqual(saved.shape, frame.shape)

    def test_exact_threshold_is_kept(self):
        X = pd.DataFrame({"x": [0, 1, 2]})
        y = pd.Series(["no", "yes", "yes"])
        _, _, removed = experiment.clean_suspicious_data(X, y, [0.5, 0.1, 0.50001])
        self.assertEqual(removed.tolist(), [False, False, True])


if __name__ == "__main__":
    unittest.main()
