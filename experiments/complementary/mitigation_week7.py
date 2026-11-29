"""Semaine 7 complète : P1/P2, quatre taux, Clean/Poisoned/Cleaned."""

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
import platform
from importlib.metadata import version
from pathlib import Path

import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score, average_precision_score

from mitigation_experiments import (
    ROOT, SEED, THRESHOLD, FOLDS, MODELS, split_data, oof_scores,
    evaluate, create_logistic_model, clean_suspicious_data,
)
from poison import random_label_flipping, targeted_label_flipping

RATES = (0.01, 0.05, 0.10, 0.20)
ATTACKS = ("P1", "P2")
METRICS = ("accuracy", "balanced_accuracy", "precision", "recall", "f1", "roc_auc")


def generate_attack(y_train, attack, rate):
    if attack == "P1":
        return random_label_flipping(y_train, poison_rate=rate, random_state=SEED)
    if attack == "P2":
        return targeted_label_flipping(
            y_train, poison_rate=rate, target_class="yes", random_state=SEED,
        )
    raise ValueError(f"Attaque inconnue : {attack}")


def run_matrix(df, model_factories=None, detector_factory=create_logistic_model, on_config=None):
    """Un seul split et deux baselines propres ; aucun réglage sur les données réservées.

    on_config reçoit les tables de chaque configuration après son évaluation.
    La vérité de l'attaque ne participe qu'aux audits et métriques de détection.
    """
    models = MODELS if model_factories is None else model_factories
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)
    splits = pd.concat([
        pd.DataFrame({"row_id": X.index, "split": name, "label_clean": y.to_numpy()})
        for name, X, y in [
            ("train", X_train, y_train), ("validation", X_val, y_val), ("test", X_test, y_test),
        ]
    ], ignore_index=True)
    clean_metrics = {}
    for name, factory in models.items():
        print(f"Baseline propre : {name}", flush=True)
        model = factory()
        model.fit(X_train, y_train)
        clean_metrics[name] = evaluate(model, X_test, y_test)
    all_results, all_detection, all_audits = [], [], []
    for attack in ATTACKS:
        for rate in RATES:
            print(f"\n{attack} / {rate:.0%} : OOF sur train", flush=True)
            y_poisoned, truth = generate_attack(y_train, attack, rate)
            scores = oof_scores(X_train, y_poisoned, detector_factory)
            X_cleaned, y_cleaned, removed = clean_suspicious_data(
                X_train, y_poisoned, scores, threshold=THRESHOLD,
            )
            common = {
                "attack": attack, "poison_rate": rate,
                "rate_denominator": "all_train" if attack == "P1" else "train_clean_yes",
                "target_class": "all" if attack == "P1" else "yes",
                "effective_poison_rate": float(truth.mean()),
                "seed": SEED, "detector": "LogisticRegression_OOF_inconsistency",
                "oof_folds": FOLDS, "threshold": THRESHOLD,
                "n_train": len(X_train), "n_validation": len(X_val), "n_test": len(X_test),
                "evaluation_split": "test_clean", "n_poisoned_initial": int(truth.sum()),
            }
            audit = pd.DataFrame({
                "attack": attack, "poison_rate": rate, "row_id": X_train.index,
                "label_clean": y_train.to_numpy(), "label_observed": y_poisoned.to_numpy(),
                "is_poisoned": truth.to_numpy(), "suspicion_score": scores,
                "is_removed": removed.to_numpy(),
            })
            detection = {
                **common, "n_removed": int(removed.sum()), "n_kept": len(X_cleaned),
                "n_true_removed": int((truth & removed).sum()),
                "n_clean_removed": int((~truth & removed).sum()),
                "n_poisoned_remaining": int((truth & ~removed).sum()),
                "n_clean_kept": int((~truth & ~removed).sum()),
                "n_original_yes_removed": int((y_train.eq("yes") & removed).sum()),
                "n_observed_yes_before": int(y_poisoned.eq("yes").sum()),
                "n_observed_yes_after": int(y_cleaned.eq("yes").sum()),
                "removal_rate": float(removed.mean()),
                "precision": precision_score(truth, removed, zero_division=0),
                "recall": recall_score(truth, removed, zero_division=0),
                "f1": f1_score(truth, removed, zero_division=0),
                "average_precision": average_precision_score(truth, scores),
            }
            rows = []
            for name, factory in models.items():
                for scenario, X_fit, y_fit in [
                    ("Clean", X_train, y_train), ("Poisoned", X_train, y_poisoned),
                    ("Cleaned", X_cleaned, y_cleaned),
                ]:
                    if scenario == "Clean":
                        metrics = clean_metrics[name]
                    else:
                        print(f"  {name} / {scenario}", flush=True)
                        model = factory()
                        model.fit(X_fit, y_fit)
                        metrics = evaluate(model, X_test, y_test)
                    rows.append({
                        **common, "model": name, "scenario": scenario,
                        "n_train_after": len(X_fit), "n_train_yes": int(y_fit.eq("yes").sum()),
                        "n_removed": int(removed.sum()) if scenario == "Cleaned" else 0,
                        "n_poisoned_remaining": 0 if scenario == "Clean" else (
                            int((truth & ~removed).sum()) if scenario == "Cleaned" else int(truth.sum())
                        ),
                        **metrics,
                    })
            results = pd.DataFrame(rows)
            for metric in METRICS:
                for scenario, suffix in [("Clean", "clean"), ("Poisoned", "poisoned")]:
                    reference = results.loc[results.scenario.eq(scenario)].set_index("model")[metric]
                    results[f"{metric}_delta_vs_{suffix}"] = results[metric] - results.model.map(reference)
            if on_config is not None:
                on_config(attack, rate, results, pd.DataFrame([detection]), audit)
            all_results.append(results)
            all_detection.append(detection)
            all_audits.append(audit)
    return (
        pd.concat(all_results, ignore_index=True), pd.DataFrame(all_detection),
        pd.concat(all_audits, ignore_index=True), splits,
    )


def save_tables(output_dir, results, detection, audit, splits):
    output_dir.mkdir(parents=True, exist_ok=True)
    for suffix, frame in [
        ("comparison", results), ("detection", detection), ("train_audit", audit), ("splits", splits),
    ]:
        path = output_dir / f"week7_full_{suffix}.csv"
        frame.to_csv(path, index=False)
        print(f"CSV : {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/raw/bank-full.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/csv")
    args = parser.parse_args()
    tables = run_matrix(pd.read_csv(args.data, sep=";"))
    save_tables(args.output_dir, *tables)
    manifest = {
        "data_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
        "data_filename": args.data.name, "python": platform.python_version(),
        "packages": {name: version(name) for name in ["numpy", "pandas", "scikit-learn", "cleanlab"]},
        "seed": SEED, "threshold": THRESHOLD, "oof_folds": FOLDS,
        "attacks": list(ATTACKS), "rates": list(RATES),
        "p2_rate_denominator": "number of clean yes labels in train",
        "detector": "LogisticRegression OOF inconsistency; score > threshold",
        "validation_use": "reserved, unused; no tuning", "evaluation": "same clean test",
        "clean_baselines": "fit once per model and reused across all configurations",
        "scope": "label-flipping mitigation P1/P2; P3/P4 outside this experiment",
    }
    (args.output_dir / "week7_full_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
    )
    print(tables[0][["attack", "poison_rate", "model", "scenario", "f1", "roc_auc"]].to_string(index=False))


if __name__ == "__main__":
    main()
