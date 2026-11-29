
"""
Module d'évaluation des modèles et des détecteurs
de Data Poisoning.
"""

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)


def error_types(truth, predicted):
    """Identifier les vrais et faux positifs et négatifs."""

    truth = np.asarray(truth, dtype=bool)
    predicted = np.asarray(predicted, dtype=bool)

    return np.where(
        truth,
        np.where(predicted, "TP", "FN"),
        np.where(predicted, "FP", "TN"),
    )


def confusion_metrics(truth, predicted):
    """Calculer les métriques de détection binaire."""

    tn, fp, fn, tp = confusion_matrix(
        truth,
        predicted,
        labels=[False, True],
    ).ravel()

    return {
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "precision": precision_score(
            truth, predicted, zero_division=0
        ),
        "recall": recall_score(
            truth, predicted, zero_division=0
        ),
        "f1": f1_score(
            truth, predicted, zero_division=0
        ),
        "false_positive_rate": (
            float(fp / (fp + tn))
            if fp + tn else np.nan
        ),
        "false_negative_rate": (
            float(fn / (fn + tp))
            if fn + tp else np.nan
        ),
    }


def evaluate(model, X, y):
    """Évaluer un modèle entraîné sur un ensemble de données."""

    predicted = model.predict(X)

    probability = model.predict_proba(X)[
        :, list(model.classes_).index("yes")
    ]

    truth = y.eq("yes").to_numpy()
    positive = np.asarray(predicted) == "yes"

    metrics = {
        "accuracy": accuracy_score(y, predicted),
        "balanced_accuracy": balanced_accuracy_score(
            y, predicted
        ),
        **confusion_metrics(truth, positive),
        "roc_auc": roc_auc_score(truth, probability),
    }

    predictions = pd.DataFrame({
        "row_id": X.index,
        "label_true": y.to_numpy(),
        "label_predicted": predicted,
        "probability_yes": probability,
        "error_type": error_types(truth, positive),
    })

    return metrics, predictions
