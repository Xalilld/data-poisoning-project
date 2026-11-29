import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

import final_experiments as final

FITS = []


class RecordFit(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        FITS.append(set(X.index))
        return self

    def transform(self, X):
        return X


def factory(name, seed):
    return make_pipeline(RecordFit(), ColumnTransformer([
        ("num", StandardScaler(), ["age", "balance"]),
    ]), LogisticRegression(random_state=seed))


def dataset():
    rng = np.random.default_rng(123)
    n = 700
    age = rng.integers(18, 70, n)
    return pd.DataFrame({
        "age": age, "balance": rng.integers(0, 10000, n),
        "job": "admin.", "education": "secondary", "housing": "yes", "loan": "no",
        "y": np.where(age > 48, "yes", "no"),
    }, index=np.arange(1000, 1000 + n))


class FinalTests(unittest.TestCase):
    def test_seeds_reach_models_and_split(self):
        for seed in [42, 7, 2026]:
            for name in final.CONFIG["models"]:
                self.assertEqual(final.model_factory(name, seed).get_params()["model__random_state"], seed)
        a, b = final.split_data(dataset(), 42), final.split_data(dataset(), 7)
        self.assertNotEqual(set(a[0].index), set(b[0].index))
        self.assertEqual(final.error_types([True, True, False, False], [True, False, True, False]).tolist(),
                         ["TP", "FN", "FP", "TN"])

    def test_p4_lineage_and_p2_budget(self):
        df = dataset()
        X, _, _, y, _, _ = final.split_data(df, 42)
        Xp, yp, truth, source_ids = final.generate_attack(X, y, "P4", 0.2, 7)
        self.assertEqual(int(truth.sum()), round(len(X) * 0.2))
        pd.testing.assert_frame_equal(Xp.reset_index(drop=True), df.loc[source_ids].drop(columns="y").reset_index(drop=True))
        np.testing.assert_array_equal(yp, df.loc[source_ids, "y"])
        self.assertTrue(yp.loc[truth].eq("yes").all())
        _, poisoned, truth, _ = final.generate_attack(X, y, "P2", 0.2, 7)
        self.assertEqual(int(truth.sum()), round(int(y.eq("yes").sum()) * 0.2))
        self.assertTrue(poisoned.loc[truth].eq("no").all())

    def test_oof_excludes_each_row_once_and_is_seeded(self):
        df = dataset()
        X, _, _, y, _, _ = final.split_data(df, 42)
        FITS.clear()
        first = final.oof_probabilities(X, y, 7, factory)
        self.assertEqual(len(FITS), 5)
        for row in X.index:
            self.assertEqual(sum(row not in fitted for fitted in FITS), 1)
        replay = final.oof_probabilities(X, y, 7, factory)
        np.testing.assert_array_equal(first, replay)

    def test_end_to_end_heldout_isolation_and_audit(self):
        df = dataset()
        snapshot = df.copy(deep=True)
        X_train, _, X_test, _, _, _ = final.split_data(df, 7)
        with tempfile.TemporaryDirectory() as tmp:
            FITS.clear()
            performance, detection = final.run_seed(df, 7, Path(tmp), factory=factory, rates=[0.1])
            self.assertEqual(len(performance), 20)
            self.assertEqual(len(detection), 7)
            pd.testing.assert_frame_equal(df, snapshot)
            # Les deux baselines et les OOF P1/P2 n'ont aucun accès aux ensembles réservés.
            for fitted in FITS[:2 + 5 + 4 + 5 + 4]:
                self.assertTrue(fitted <= set(X_train.index))
            audit = pd.read_csv(Path(tmp) / "detection_audit_seed_7.csv.gz")
            self.assertTrue(set(audit.source_row_id) <= set(X_train.index))
            for _, part in audit.groupby(["attack", "detector"]):
                self.assertTrue(part.sample_id.is_unique)
                np.testing.assert_array_equal(part.error_type, final.error_types(part.is_poisoned, part.is_removed))
            decisions = audit.loc[audit.detector.eq("Inconsistency")]
            np.testing.assert_array_equal(decisions.is_removed, decisions.score.gt(0.5))
            test = pd.read_csv(Path(tmp) / "test_predictions_seed_7.csv.gz")
            self.assertEqual(len(test), len(X_test) * len(performance))
            self.assertEqual(set(test.row_id), set(X_test.index))
            for _, part in test.groupby(["attack", "model", "scenario"]):
                self.assertEqual(len(part), len(X_test))
                np.testing.assert_array_equal(part.error_type,
                    final.error_types(part.label_true.eq("yes"), part.label_predicted.eq("yes")))
            self.assertTrue(performance[final.METRICS].apply(lambda col: col.between(0, 1).all()).all())
            self.assertTrue(detection.loc[detection.score_kind.eq("binary_only"), "average_precision"].isna().all())
            self.assertFalse(performance.loc[performance.attack.isin(["P3", "P4"]), "scenario"].eq("Cleaned").any())


if __name__ == "__main__":
    unittest.main()
