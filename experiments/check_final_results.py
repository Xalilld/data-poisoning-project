"""Contrôles croisés des résultats finaux, audits et prédictions sauvegardées."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score, average_precision_score
from final_experiments import ROOT, METRICS, split_data, generate_attack, error_types, confusion_metrics, summary


def assert_close(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0, equal_nan=True)


def check(data_path, result_dir, reference_dir=None):
    config = json.loads((result_dir / "protocol.json").read_text(encoding="utf-8"))
    manifest = json.loads((result_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["data_sha256"] == hashlib.sha256(data_path.read_bytes()).hexdigest()
    df = pd.read_csv(data_path, sep=";")
    performance = pd.read_csv(result_dir / "performance_all_seeds.csv")
    detection = pd.read_csv(result_dir / "detection_all_seeds.csv")
    keys = ["seed", "attack", "poison_rate"]
    assert len(performance) == 80 * len(config["seeds"])
    assert len(detection) == 28 * len(config["seeds"])
    assert not performance.duplicated(keys + ["model", "scenario"]).any()
    assert not detection.duplicated(keys + ["detector"]).any()
    for frame in [performance, detection]:
        assert set(frame.seed) == set(config["seeds"])
        assert set(frame.attack) == set(config["attacks"])
        assert set(frame.poison_rate) == set(config["rates"])
        for seed_column in ["split_seed", "attack_seed", "oof_seed", "model_seed"]:
            np.testing.assert_array_equal(frame[seed_column], frame.seed)
        assert frame.evaluation_split.eq("test_clean").all()
    for seed in config["seeds"]:
        print(f"Vérification seed {seed} : splits, audits, prédictions...", flush=True)
        X, X_val, X_test, y, y_val, y_test = split_data(df, seed)
        parts = pd.read_csv(result_dir / f"splits_seed_{seed}.csv")
        assert len(parts) == len(df) and parts.row_id.is_unique and parts.seed.eq(seed).all()
        for name, part_X, part_y in [("train", X, y), ("validation", X_val, y_val), ("test", X_test, y_test)]:
            stored = parts.loc[parts.split.eq(name)].set_index("row_id")
            assert set(stored.index) == set(part_X.index)
            np.testing.assert_array_equal(stored.loc[part_X.index, "label_clean"], part_y)
        seed_performance = performance.loc[performance.seed.eq(seed)]
        per_seed = pd.read_csv(result_dir / f"performance_seed_{seed}.csv")
        pd.testing.assert_frame_equal(seed_performance.reset_index(drop=True), per_seed)
        per_seed_detection = pd.read_csv(result_dir / f"detection_seed_{seed}.csv")
        pd.testing.assert_frame_equal(detection.loc[detection.seed.eq(seed)].reset_index(drop=True), per_seed_detection)
        audit_values, attack_cache = {}, {}
        for chunk in pd.read_csv(result_dir / f"detection_audit_seed_{seed}.csv.gz", chunksize=150000, float_precision="round_trip"):
            assert chunk.seed.eq(seed).all()
            for (attack, rate, detector), group in chunk.groupby(["attack", "poison_rate", "detector"]):
                attack_key = (attack, rate)
                if attack_key not in attack_cache:
                    Xp, yp, truth, source_ids = generate_attack(X, y, attack, rate, seed)
                    attack_cache[attack_key] = (Xp, yp.to_numpy(), np.asarray(truth), source_ids)
                Xp, yp, truth, source_ids = attack_cache[attack_key]
                ids = group.sample_id.to_numpy(dtype=int)
                assert ids.min() >= 0 and ids.max() < len(Xp)
                np.testing.assert_array_equal(group.source_row_id, source_ids[ids])
                np.testing.assert_array_equal(group.is_poisoned, truth[ids])
                np.testing.assert_array_equal(group.label_observed, yp[ids])
                np.testing.assert_array_equal(group.label_clean, df.loc[source_ids[ids], "y"])
                np.testing.assert_array_equal(group.balance, Xp.iloc[ids].balance)
                np.testing.assert_array_equal(group.error_type, error_types(group.is_poisoned, group.is_removed))
                if detector == "Inconsistency":
                    np.testing.assert_array_equal(group.is_removed, group.score.gt(config["threshold"]))
                key = (attack, rate, detector)
                if key not in audit_values:
                    audit_values[key] = {
                        "seen": np.zeros(len(Xp), dtype=bool), "truth": np.zeros(len(Xp), dtype=bool),
                        "removed": np.zeros(len(Xp), dtype=bool), "scores": np.full(len(Xp), np.nan),
                    }
                arrays = audit_values[key]
                assert not arrays["seen"][ids].any() and len(np.unique(ids)) == len(ids)
                arrays["seen"][ids] = True
                arrays["truth"][ids] = group.is_poisoned
                arrays["removed"][ids] = group.is_removed
                arrays["scores"][ids] = group.score
        expected_detection = detection.loc[detection.seed.eq(seed)].set_index(["attack", "poison_rate", "detector"])
        assert set(audit_values) == set(expected_detection.index)
        for key, arrays in audit_values.items():
            assert arrays["seen"].all()
            row = expected_detection.loc[key]
            recalculated = confusion_metrics(arrays["truth"], arrays["removed"])
            for metric, value in recalculated.items():
                assert_close(row[metric], value)
            assert row.n_removed == arrays["removed"].sum()
            assert row.n_poisoned_initial == arrays["truth"].sum()
            if row.score_kind == "binary_only":
                assert np.isnan(arrays["scores"]).all() and pd.isna(row.average_precision)
            else:
                assert np.isfinite(arrays["scores"]).all()
                assert_close(row.average_precision, average_precision_score(arrays["truth"], arrays["scores"]))
        predictions = pd.read_csv(result_dir / f"test_predictions_seed_{seed}.csv.gz", float_precision="round_trip")
        assert predictions.seed.eq(seed).all() and len(predictions) == len(X_test) * len(seed_performance)
        grouped_predictions = predictions.groupby(["attack", "poison_rate", "model", "scenario"])
        assert grouped_predictions.ngroups == len(seed_performance)
        for key, group in grouped_predictions:
            attack, rate, name, scenario = key
            assert len(group) == len(X_test) and group.row_id.is_unique
            assert set(group.row_id) == set(X_test.index)
            ordered = group.set_index("row_id").loc[X_test.index]
            np.testing.assert_array_equal(ordered.label_true, y_test)
            assert ordered.probability_yes.between(0, 1).all()
            np.testing.assert_array_equal(ordered.label_predicted.eq("yes"), ordered.probability_yes.gt(0.5))
            np.testing.assert_array_equal(ordered.error_type, error_types(ordered.label_true.eq("yes"), ordered.label_predicted.eq("yes")))
            row = seed_performance.loc[seed_performance.attack.eq(attack) & seed_performance.poison_rate.eq(rate)
                                       & seed_performance.model.eq(name) & seed_performance.scenario.eq(scenario)].iloc[0]
            recalculated = {
                **confusion_metrics(ordered.label_true.eq("yes"), ordered.label_predicted.eq("yes")),
                "accuracy": accuracy_score(ordered.label_true, ordered.label_predicted),
                "balanced_accuracy": balanced_accuracy_score(ordered.label_true, ordered.label_predicted),
                "roc_auc": roc_auc_score(ordered.label_true.eq("yes"), ordered.probability_yes),
            }
            for metric, value in recalculated.items():
                assert_close(row[metric], value)
        for (_, _, name), group in seed_performance.groupby(["attack", "poison_rate", "model"]):
            indexed = group.set_index("scenario")
            for metric in METRICS:
                for reference, suffix in [("Clean", "clean"), ("Poisoned", "poisoned")]:
                    assert_close(group[f"{metric}_delta_vs_{suffix}"], group[metric] - indexed.loc[reference, metric])
        for _, group in seed_performance.loc[seed_performance.scenario.eq("Clean")].groupby("model"):
            assert len(group[METRICS].drop_duplicates()) == 1
    # Les agrégats sont recalculés, sans traiter les seeds comme des observations indépendantes du dataset.
    expected = summary(performance, ["attack", "poison_rate", "model", "scenario"],
                       METRICS + ["f1_delta_vs_poisoned", "roc_auc_delta_vs_poisoned"])
    pd.testing.assert_frame_equal(pd.read_csv(result_dir / "performance_summary.csv"), expected, atol=1e-12, rtol=0)
    expected = summary(detection, ["attack", "poison_rate", "detector"],
                       ["precision", "recall", "f1", "average_precision", "false_positive_rate", "false_negative_rate", "fp", "fn"])
    pd.testing.assert_frame_equal(pd.read_csv(result_dir / "detection_summary.csv"), expected, atol=1e-12, rtol=0)
    comparisons = []
    if reference_dir is not None and 42 in config["seeds"]:
        old = pd.read_csv(reference_dir / "week7_full_comparison.csv").set_index(["attack", "poison_rate", "model", "scenario"])
        new = performance.loc[performance.seed.eq(42) & performance.attack.isin(["P1", "P2"])].set_index(old.index.names).loc[old.index]
        for metric in METRICS:
            error = float(np.max(np.abs(old[metric].to_numpy() - new[metric].to_numpy())))
            assert_close(new[metric], old[metric])
            comparisons.append({"reference": "week7", "seed": 42, "metric": metric, "max_abs_difference": error, "status": "PASS"})
        for filename, attack, keys_old in [
            ("week6_model_comparison.csv", None, ["attack", "poison_rate", "method"]),
            ("detection_p3_fixed.csv", "P3", ["attack", "poison_rate"]),
        ]:
            old = pd.read_csv(reference_dir / filename).rename(columns={"method": "detector"})
            index = ["detector" if k == "method" else k for k in keys_old]
            old = old.set_index(index)
            selected = detection.loc[detection.seed.eq(42) & (
                detection.detector.eq("IsolationForest") if attack == "P3" else detection.attack.isin(["P1", "P2"]))]
            new = selected.set_index(index).loc[old.index]
            for metric in ["precision", "recall", "f1", "average_precision"]:
                error = float(np.max(np.abs(old[metric].to_numpy() - new[metric].to_numpy())))
                assert_close(new[metric], old[metric])
                comparisons.append({"reference": filename, "seed": 42, "metric": metric, "max_abs_difference": error, "status": "PASS"})
    pd.DataFrame(comparisons).to_csv(result_dir / "reproducibility_checks.csv", index=False)
    report = {
        "status": "PASS", "performance_rows": len(performance), "detection_rows": len(detection),
        "seeds": config["seeds"], "legacy_comparisons": comparisons,
        "checks": ["source data hash", "split labels and disjoint row IDs", "explicit seeds",
                   "attack replay and P4 lineage", "audit confusion matrices", "fixed threshold",
                   "all metrics recomputed from saved test predictions", "summary tables and paired deltas"],
    }
    (result_dir / "validation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Contrôles complets : PASS", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/raw/bank-full.csv")
    parser.add_argument("--result-dir", type=Path, default=ROOT / "results/final/week8")
    parser.add_argument("--reference-dir", type=Path, default=ROOT / "results/csv")
    args = parser.parse_args()
    check(args.data, args.result_dir, args.reference_dir)


if __name__ == "__main__":
    main()
