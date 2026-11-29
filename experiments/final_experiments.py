"""Semaine 8 : protocole final Bank Marketing, seeds explicites et audits complets."""
import argparse
import gzip
import hashlib
import json
import platform
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, average_precision_score, confusion_matrix,
)
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from cleanlab.filter import find_label_issues

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from models import create_logistic_model, create_random_forest_model
from poison import random_label_flipping, targeted_label_flipping, feature_poisoning, injection_duplication
from detection import compute_inconsistency_scores, validate_inputs
from detection_repeated_values import detect_repeated_balance
from detection_duplicates import detect_duplicates
from mitigation import clean_suspicious_data

CONFIG = {
    "seeds": [42, 7, 2026], "rates": [0.01, 0.05, 0.10, 0.20],
    "attacks": ["P1", "P2", "P3", "P4"],
    "models": ["LogisticRegression", "RandomForest"],
    "split": [0.70, 0.15, 0.15], "oof_folds": 5, "threshold": 0.50,
    "isolation_contamination": 0.05, "repeated_min_frequency": 20,
    "cleanlab_n_jobs": 1,
    "p2_target": "yes", "p4_target": "yes",
    "cleaning": "P1/P2 only, Inconsistency score strictly > 0.50",
    "validation_use": "reserved, unused; no tuning",
}
METRICS = ["accuracy", "balanced_accuracy", "precision", "recall", "f1", "roc_auc"]


def model_factory(name, seed):
    factories = {"LogisticRegression": create_logistic_model, "RandomForest": create_random_forest_model}
    return factories[name]().set_params(model__random_state=seed)


def split_data(df, seed):
    if not df.index.is_unique or set(df.y.unique()) != {"no", "yes"}:
        raise ValueError("Index unique et les deux classes no/yes requis.")
    X, y = df.drop(columns="y"), df.y
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=seed,
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=seed,
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def generate_attack(X, y, attack, rate, seed):
    """source_row_ids conserve l'identité des copies P4, malgré la remise à zéro des index."""
    source_ids = X.index.to_numpy()
    if attack == "P1":
        yp, truth = random_label_flipping(y, poison_rate=rate, random_state=seed)
        return X.copy(), yp, truth, source_ids
    if attack == "P2":
        yp, truth = targeted_label_flipping(y, poison_rate=rate, target_class="yes", random_state=seed)
        return X.copy(), yp, truth, source_ids
    if attack == "P3":
        Xp, truth = feature_poisoning(X, poison_rate=rate, feature="balance", random_state=seed)
        return Xp, y.copy(), truth, source_ids
    if attack == "P4":
        Xp, yp, truth = injection_duplication(X, y, poison_rate=rate, target_class="yes", random_state=seed)
        # Même tirage que la fonction existante, afin de tracer chaque copie.
        positions = np.flatnonzero(y.to_numpy() == "yes")
        selected = np.random.default_rng(seed).choice(positions, size=round(len(X) * rate), replace=True)
        return Xp, yp, truth, np.concatenate([source_ids, source_ids[selected]])
    raise ValueError(f"Attaque inconnue : {attack}")


def oof_probabilities(X, y, seed, factory=model_factory):
    cv = StratifiedKFold(n_splits=CONFIG["oof_folds"], shuffle=True, random_state=seed)
    return cross_val_predict(factory("LogisticRegression", seed), X, y, cv=cv,
                             method="predict_proba", n_jobs=1)


def detection_methods(Xp, yp, X_reference, attack, seed, factory=model_factory):
    if attack in ["P1", "P2"]:
        probabilities = oof_probabilities(Xp, yp, seed, factory)
        scores = compute_inconsistency_scores(yp, probabilities)
        labels, valid_probabilities = validate_inputs(yp, probabilities)
        # Cleanlab est réévalué comme détecteur ; son masque ne guide pas le nettoyage final.
        return [
            ("Inconsistency", scores > CONFIG["threshold"], scores, "continuous"),
            ("Cleanlab", find_label_issues(labels, valid_probabilities, n_jobs=CONFIG["cleanlab_n_jobs"]),
             scores, "self_confidence_continuous"),
        ]
    if attack == "P3":
        detector = IsolationForest(n_estimators=100, contamination=CONFIG["isolation_contamination"],
                                   random_state=seed, n_jobs=-1)
        detector.fit(Xp[["balance"]])
        return [
            ("IsolationForest", detector.predict(Xp[["balance"]]) == -1,
             -detector.score_samples(Xp[["balance"]]), "continuous"),
            ("RepeatedBalance", detect_repeated_balance(
                Xp, X_reference, min_frequency=CONFIG["repeated_min_frequency"]), None, "binary_only"),
        ]
    if attack == "P4":
        return [("Duplicates", detect_duplicates(Xp, yp), None, "binary_only")]
    raise ValueError(attack)


def error_types(truth, predicted):
    truth, predicted = np.asarray(truth, dtype=bool), np.asarray(predicted, dtype=bool)
    return np.where(truth, np.where(predicted, "TP", "FN"), np.where(predicted, "FP", "TN"))


def confusion_metrics(truth, predicted):
    tn, fp, fn, tp = confusion_matrix(truth, predicted, labels=[False, True]).ravel()
    return {
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "precision": precision_score(truth, predicted, zero_division=0),
        "recall": recall_score(truth, predicted, zero_division=0),
        "f1": f1_score(truth, predicted, zero_division=0),
        "false_positive_rate": float(fp / (fp + tn)) if fp + tn else np.nan,
        "false_negative_rate": float(fn / (fn + tp)) if fn + tp else np.nan,
    }


def evaluate(model, X, y):
    predicted = model.predict(X)
    probability = model.predict_proba(X)[:, list(model.classes_).index("yes")]
    truth = y.eq("yes").to_numpy()
    positive = np.asarray(predicted) == "yes"
    metrics = {
        "accuracy": accuracy_score(y, predicted), "balanced_accuracy": balanced_accuracy_score(y, predicted),
        **confusion_metrics(truth, positive), "roc_auc": roc_auc_score(truth, probability),
    }
    predictions = pd.DataFrame({
        "row_id": X.index, "label_true": y.to_numpy(), "label_predicted": predicted,
        "probability_yes": probability, "error_type": error_types(truth, positive),
    })
    return metrics, predictions


def append_gzip(frame, path):
    # Une seule en-tête, même si plusieurs membres gzip sont ajoutés.
    exists = path.exists()
    with gzip.open(path, "at" if exists else "wt", encoding="utf-8", newline="") as handle:
        frame.to_csv(handle, index=False, header=not exists)


def run_seed(df, seed, output, factory=model_factory, attacks=None, rates=None, models=None):
    attacks = CONFIG["attacks"] if attacks is None else attacks
    rates = CONFIG["rates"] if rates is None else rates
    models = CONFIG["models"] if models is None else models
    output.mkdir(parents=True, exist_ok=True)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df, seed)
    parts = pd.concat([
        pd.DataFrame({"seed": seed, "row_id": X.index, "split": name, "label_clean": y.to_numpy()})
        for name, X, y in [("train", X_train, y_train), ("validation", X_val, y_val), ("test", X_test, y_test)]
    ], ignore_index=True)
    parts.to_csv(output / f"splits_seed_{seed}.csv", index=False)
    clean = {}
    for name in models:
        print(f"Seed {seed} : baseline {name}", flush=True)
        estimator = factory(name, seed)
        estimator.fit(X_train, y_train)
        clean[name] = evaluate(estimator, X_test, y_test)
    performance, detection = [], []
    for attack in attacks:
        for rate in rates:
            print(f"Seed {seed} : {attack} / {rate:.0%}", flush=True)
            Xp, yp, truth, source_ids = generate_attack(X_train, y_train, attack, rate, seed)
            common = {
                "seed": seed, "split_seed": seed, "attack_seed": seed, "oof_seed": seed,
                "model_seed": seed, "attack": attack, "poison_rate": rate,
                "rate_denominator": "train_clean_yes" if attack == "P2" else "all_train",
                "n_train_original": len(X_train), "n_train_poisoned": len(Xp),
                "n_validation": len(X_val), "n_test": len(X_test),
                "n_poisoned_initial": int(truth.sum()),
                "effective_poison_rate": float(np.asarray(truth).sum() / len(X_train)),
                "evaluation_split": "test_clean",
            }
            methods = detection_methods(Xp, yp, X_train, attack, seed, factory)
            removed_for_cleaning = None
            for name, removed, scores, score_kind in methods:
                removed = np.asarray(removed, dtype=bool)
                if name == "Inconsistency":
                    removed_for_cleaning = removed
                detection.append({
                    **common, "detector": name, "detector_seed": seed if name == "IsolationForest" else (
                        seed if attack in ["P1", "P2"] else np.nan),
                    "score_kind": score_kind, "n_removed": int(removed.sum()),
                    "n_kept": len(Xp) - int(removed.sum()),
                    "threshold": CONFIG["threshold"] if name == "Inconsistency" else np.nan,
                    "contamination": CONFIG["isolation_contamination"] if name == "IsolationForest" else np.nan,
                    "min_frequency": CONFIG["repeated_min_frequency"] if name == "RepeatedBalance" else np.nan,
                    "reference": "clean_train_assumed_available" if name == "RepeatedBalance" else "none",
                    **confusion_metrics(truth, removed),
                    "average_precision": average_precision_score(truth, scores) if scores is not None else np.nan,
                })
                audit = pd.DataFrame({
                    "seed": seed, "attack": attack, "poison_rate": rate, "detector": name,
                    "sample_id": np.arange(len(Xp)), "source_row_id": source_ids,
                    "is_poisoned": np.asarray(truth), "is_removed": removed,
                    "error_type": error_types(truth, removed),
                    "score": scores if scores is not None else np.nan, "score_kind": score_kind,
                    "label_clean": df.loc[source_ids, "y"].to_numpy(), "label_observed": yp.to_numpy(),
                    "balance_clean": df.loc[source_ids, "balance"].to_numpy(),
                })
                for column in ["age", "balance", "job", "education", "housing", "loan"]:
                    audit[column] = Xp[column].to_numpy()
                append_gzip(audit, output / f"detection_audit_seed_{seed}.csv.gz")
            for name in models:
                scenarios = [("Clean", X_train, y_train), ("Poisoned", Xp, yp)]
                if removed_for_cleaning is not None:
                    # La fonction existante reçoit le même score continu et le même seuil qu'en semaine 7.
                    scores = next(item[2] for item in methods if item[0] == "Inconsistency")
                    Xc, yc, _ = clean_suspicious_data(Xp, yp, scores, threshold=CONFIG["threshold"])
                    scenarios.append(("Cleaned", Xc, yc))
                scenario_rows = []
                for scenario, X_fit, y_fit in scenarios:
                    if scenario == "Clean":
                        metrics, predictions = clean[name]
                    else:
                        estimator = factory(name, seed)
                        estimator.fit(X_fit, y_fit)
                        metrics, predictions = evaluate(estimator, X_test, y_test)
                    scenario_rows.append({
                        **common, "model": name, "scenario": scenario, "n_train_after": len(X_fit),
                        "n_train_yes": int(y_fit.eq("yes").sum()),
                        "n_removed": int(removed_for_cleaning.sum()) if scenario == "Cleaned" else 0,
                        "n_poisoned_remaining": 0 if scenario == "Clean" else (
                            int((np.asarray(truth) & ~removed_for_cleaning).sum()) if scenario == "Cleaned"
                            else int(truth.sum())
                        ),
                        **metrics,
                    })
                    exported = predictions.assign(seed=seed, attack=attack, poison_rate=rate,
                                                  model=name, scenario=scenario)
                    append_gzip(exported, output / f"test_predictions_seed_{seed}.csv.gz")
                scenario_df = pd.DataFrame(scenario_rows)
                for metric in METRICS:
                    for reference, suffix in [("Clean", "clean"), ("Poisoned", "poisoned")]:
                        value = scenario_df.loc[scenario_df.scenario.eq(reference), metric].iloc[0]
                        scenario_df[f"{metric}_delta_vs_{suffix}"] = scenario_df[metric] - value
                performance.append(scenario_df)
    results = pd.concat(performance, ignore_index=True)
    detected = pd.DataFrame(detection)
    results.to_csv(output / f"performance_seed_{seed}.csv", index=False)
    detected.to_csv(output / f"detection_seed_{seed}.csv", index=False)
    return results, detected


def summary(frame, groups, metrics):
    result = frame.groupby(groups, dropna=False)[metrics].agg(["mean", "std", "count"]).reset_index()
    result.columns = ["_".join(filter(None, col)) if isinstance(col, tuple) else col for col in result.columns]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/raw/bank-full.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/final/week8")
    parser.add_argument("--seeds", type=int, nargs="+", default=CONFIG["seeds"])
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Les seeds doivent être uniques.")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("Le dossier de sortie doit être vide : les résultats existants sont préservés.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = {**CONFIG, "seeds": args.seeds}
    (args.output_dir / "protocol.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    df = pd.read_csv(args.data, sep=";")
    performances, detections = [], []
    for seed in args.seeds:
        results, detected = run_seed(df, seed, args.output_dir)
        performances.append(results)
        detections.append(detected)
    performance, detection = pd.concat(performances, ignore_index=True), pd.concat(detections, ignore_index=True)
    performance.to_csv(args.output_dir / "performance_all_seeds.csv", index=False)
    detection.to_csv(args.output_dir / "detection_all_seeds.csv", index=False)
    summary(performance, ["attack", "poison_rate", "model", "scenario"],
            METRICS + ["f1_delta_vs_poisoned", "roc_auc_delta_vs_poisoned"]).to_csv(
                args.output_dir / "performance_summary.csv", index=False)
    summary(detection, ["attack", "poison_rate", "detector"],
            ["precision", "recall", "f1", "average_precision", "false_positive_rate", "false_negative_rate", "fp", "fn"]).to_csv(
                args.output_dir / "detection_summary.csv", index=False)
    source_files = [Path(__file__), *sorted((ROOT / "src").glob("*.py"))]
    manifest = {
        "data_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(), "data_filename": args.data.name,
        "python": platform.python_version(),
        "packages": {name: version(name) for name in ["numpy", "pandas", "scikit-learn", "cleanlab", "matplotlib"]},
        "source_sha256": {str(p.relative_to(ROOT)).replace("\\", "/"): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files},
        "scope": "P1-P4 impact/detection; P1/P2 cleaning with fixed inconsistency > 0.5",
        "status": "computed, awaiting independent checks and error analysis",
    }
    (args.output_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Terminé : {len(performance)} évaluations, {len(detection)} bilans de détection.", flush=True)


if __name__ == "__main__":
    main()
