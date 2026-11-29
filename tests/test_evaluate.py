
import unittest

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression

from src.evaluate import (
    evaluate,
    confusion_metrics,
    error_types,
)


class TestEvaluate(unittest.TestCase):

    def test_error_types(self):
        truth = [True, True, False, False]
        predicted = [True, False, True, False]

        result = error_types(truth, predicted)

        np.testing.assert_array_equal(
            result, ["TP", "FN", "FP", "TN"]
        )

    def test_confusion_metrics(self):
        truth = [True, True, False, False]
        predicted = [True, False, True, False]

        metrics = confusion_metrics(truth, predicted)

        for key in ["tp", "tn", "fp", "fn"]:
            self.assertEqual(metrics[key], 1)

        for key in [
            "precision",
            "recall",
            "f1",
            "false_positive_rate",
            "false_negative_rate",
        ]:
            self.assertAlmostEqual(metrics[key], 0.5)

    def test_evaluate_model(self):
        X = pd.DataFrame({
            "feature": [0, 1, 2, 8, 9, 10]
        })

        y = pd.Series([
            "no", "no", "no",
            "yes", "yes", "yes"
        ])

        model = LogisticRegression(random_state=42)
        model.fit(X, y)

        metrics, predictions = evaluate(model, X, y)

        self.assertEqual(metrics["accuracy"], 1.0)
        self.assertEqual(metrics["f1"], 1.0)
        self.assertEqual(metrics["roc_auc"], 1.0)
        self.assertEqual(len(predictions), len(X))
        self.assertEqual(metrics["tp"], 3)
        self.assertEqual(metrics["tn"], 3)


if __name__ == "__main__":
    unittest.main()
