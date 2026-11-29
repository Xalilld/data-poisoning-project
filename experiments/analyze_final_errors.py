"""Analyse descriptive des FP/FN ; aucune décision d'entraînement n'est modifiée."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from final_experiments import ROOT

KEYS = ["seed", "attack", "poison_rate", "detector"]
FEATURES = ["label_clean", "label_observed", "age_group", "balance_group", "job", "education", "housing", "loan"]


def analyze(result_dir):
    config = json.loads((result_dir / "protocol.json").read_text(encoding="utf-8"))
    counts, histograms, examples = [], [], {}
    for seed in config["seeds"]:
        print(f"Analyse des erreurs : seed {seed}", flush=True)
        for chunk in pd.read_csv(result_dir / f"detection_audit_seed_{seed}.csv.gz", chunksize=100000, float_precision="round_trip"):
            chunk["age_group"] = pd.cut(chunk.age, [-np.inf, 29, 44, 59, np.inf], labels=["<30", "30-44", "45-59", "60+"]).astype(str)
            chunk["balance_group"] = pd.cut(chunk.balance, [-np.inf, 0, 1000, 5000, np.inf], labels=["<=0", "1-1000", "1001-5000", ">5000"]).astype(str)
            for error in ["TP", "TN", "FP", "FN"]:
                chunk[error.lower()] = chunk.error_type.eq(error).astype(int)
            for feature in FEATURES:
                grouped = chunk.groupby(KEYS + [feature], observed=True)[["tp", "tn", "fp", "fn"]].sum().reset_index()
                grouped = grouped.rename(columns={feature: "feature_value"})
                grouped["feature"] = feature
                counts.append(grouped)
            continuous = chunk.loc[chunk.score.notna()].copy()
            if not continuous.empty:
                continuous["score_bin"] = np.minimum((continuous.score * 40).astype(int), 39)
                histograms.append(continuous.groupby(KEYS + ["is_poisoned", "score_bin"]).size().rename("n").reset_index())
            errors = chunk.loc[chunk.error_type.isin(["FP", "FN"])]
            for key, part in errors.groupby(KEYS + ["error_type"]):
                previous = examples.get(key)
                candidates = part if previous is None else pd.concat([previous, part], ignore_index=True)
                # FP les plus confiants ; FN les moins suspects. Pour un détecteur binaire : ordre des lignes.
                examples[key] = candidates.sort_values(
                    ["score", "sample_id"], ascending=[key[-1] == "FN", True], na_position="last",
                    kind="stable",
                ).head(5)
    subgroups = pd.concat(counts, ignore_index=True).groupby(KEYS + ["feature", "feature_value"])[["tp", "tn", "fp", "fn"]].sum().reset_index()
    subgroups["n"] = subgroups[["tp", "tn", "fp", "fn"]].sum(axis=1)
    subgroups["n_clean"] = subgroups.fp + subgroups.tn
    subgroups["n_poisoned"] = subgroups.tp + subgroups.fn
    subgroups["false_positive_rate"] = subgroups.fp / subgroups.n_clean.replace(0, np.nan)
    subgroups["false_negative_rate"] = subgroups.fn / subgroups.n_poisoned.replace(0, np.nan)
    subgroups.to_csv(result_dir / "error_subgroups.csv", index=False)
    pooled = subgroups.groupby(["attack", "poison_rate", "detector", "feature", "feature_value"])[["tp", "tn", "fp", "fn", "n", "n_clean", "n_poisoned"]].sum().reset_index()
    pooled["false_positive_rate"] = pooled.fp / pooled.n_clean.replace(0, np.nan)
    pooled["false_negative_rate"] = pooled.fn / pooled.n_poisoned.replace(0, np.nan)
    pooled.to_csv(result_dir / "error_subgroups_pooled.csv", index=False)
    histogram = pd.concat(histograms, ignore_index=True).groupby(KEYS + ["is_poisoned", "score_bin"])["n"].sum().reset_index()
    histogram.to_csv(result_dir / "score_histograms.csv", index=False)
    selected = pd.concat(examples.values(), ignore_index=True).drop(columns=["tp", "tn", "fp", "fn"])
    selected.to_csv(result_dir / "error_examples.csv", index=False)
    print(f"Analyse terminée : {len(subgroups)} sous-groupes, {len(selected)} exemples déterministes.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, default=ROOT / "results/final/week8")
    args = parser.parse_args()
    analyze(args.result_dir)


if __name__ == "__main__":
    main()
