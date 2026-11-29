"""Vérifie les CSV réels de semaine 7 sans réentraîner les modèles."""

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

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score, average_precision_score
from mitigation_week7 import ROOT, ATTACKS, RATES, METRICS, generate_attack, split_data


def check(data_path, csv_dir, reference=None):
    df = pd.read_csv(data_path, sep=";")
    results = pd.read_csv(csv_dir / "week7_full_comparison.csv")
    detection = pd.read_csv(csv_dir / "week7_full_detection.csv")
    audit = pd.read_csv(csv_dir / "week7_full_train_audit.csv")
    splits = pd.read_csv(csv_dir / "week7_full_splits.csv")
    manifest = json.loads((csv_dir / "week7_full_manifest.json").read_text(encoding="utf-8"))
    assert manifest["data_sha256"] == hashlib.sha256(data_path.read_bytes()).hexdigest()
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)
    assert len(results) == 48 and len(detection) == 8
    assert not results.duplicated(["attack", "poison_rate", "model", "scenario"]).any()
    assert not detection.duplicated(["attack", "poison_rate"]).any()
    assert len(splits) == len(df) and splits.row_id.is_unique
    assert len(audit) == len(X_train) * 8
    for name, X, y in [("train", X_train, y_train), ("validation", X_val, y_val), ("test", X_test, y_test)]:
        part = splits.loc[splits.split.eq(name)].set_index("row_id").loc[X.index]
        assert len(part) == len(X)
        np.testing.assert_array_equal(part.label_clean, y)
    assert splits.split.isin(["train", "validation", "test"]).all()
    assert results[list(METRICS)].apply(lambda col: col.between(0, 1).all()).all()
    assert results.evaluation_split.eq("test_clean").all()
    assert results.threshold.eq(0.5).all() and results.seed.eq(42).all()
    for attack in ATTACKS:
        for rate in RATES:
            subset = results.loc[results.attack.eq(attack) & results.poison_rate.eq(rate)]
            assert len(subset) == 6
            observed = audit.loc[audit.attack.eq(attack) & audit.poison_rate.eq(rate)]
            assert len(observed) == len(X_train) and observed.row_id.is_unique
            assert set(observed.row_id) == set(X_train.index)
            observed = observed.set_index("row_id").loc[X_train.index]
            expected_y, expected_mask = generate_attack(y_train, attack, rate)
            np.testing.assert_array_equal(observed.label_clean, y_train)
            np.testing.assert_array_equal(observed.label_observed, expected_y)
            np.testing.assert_array_equal(observed.is_poisoned, expected_mask)
            assert observed.suspicion_score.between(0, 1).all()
            np.testing.assert_array_equal(observed.is_removed, observed.suspicion_score.gt(0.5))
            summary = detection.loc[detection.attack.eq(attack) & detection.poison_rate.eq(rate)].iloc[0]
            truth, removed = observed.is_poisoned, observed.is_removed
            assert summary.n_poisoned_initial == truth.sum()
            assert summary.n_removed == removed.sum()
            assert summary.n_clean_removed == (~truth & removed).sum()
            assert summary.n_true_removed == (truth & removed).sum()
            assert summary.n_poisoned_remaining == (truth & ~removed).sum()
            assert summary.n_kept == (~removed).sum()
            for metric, function in [("precision", precision_score), ("recall", recall_score), ("f1", f1_score)]:
                np.testing.assert_allclose(summary[metric], function(truth, removed, zero_division=0))
            np.testing.assert_allclose(summary.average_precision, average_precision_score(truth, observed.suspicion_score))
            for model, group in subset.groupby("model"):
                assert set(group.scenario) == {"Clean", "Poisoned", "Cleaned"}
                indexed = group.set_index("scenario")
                assert indexed.loc["Cleaned", "n_train_after"] == (~removed).sum()
                assert indexed.loc["Cleaned", "n_train_yes"] == observed.loc[~removed, "label_observed"].eq("yes").sum()
                assert indexed.loc["Cleaned", "n_poisoned_remaining"] == (truth & ~removed).sum()
                for metric in METRICS:
                    for scenario, suffix in [("Clean", "clean"), ("Poisoned", "poisoned")]:
                        np.testing.assert_allclose(group[f"{metric}_delta_vs_{suffix}"],
                                                   group[metric] - indexed.loc[scenario, metric], atol=1e-14)
    for _, group in results.loc[results.scenario.eq("Clean")].groupby("model"):
        assert len(group[list(METRICS)].drop_duplicates()) == 1
    if reference is not None:
        old = pd.read_csv(reference).set_index(["model", "scenario"])
        new = results.loc[results.attack.eq("P1") & results.poison_rate.eq(0.1)].set_index(["model", "scenario"]).loc[old.index]
        np.testing.assert_allclose(new[list(METRICS)], old[list(METRICS)], atol=1e-12, rtol=0)
    print("OK : 48 évaluations, 8 détections, audits, splits, deltas et empreinte du dataset.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/raw/bank-full.csv")
    parser.add_argument("--csv-dir", type=Path, default=ROOT / "results/csv")
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    check(args.data, args.csv_dir, args.reference)


if __name__ == "__main__":
    main()
