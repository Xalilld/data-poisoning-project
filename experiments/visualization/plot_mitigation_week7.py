"""Graphiques de la matrice semaine 7, sans réentraînement."""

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
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SCENARIOS = ("Clean", "Poisoned", "Cleaned")
COLORS = ("#277DA1", "#F8961E", "#43AA8B")
MODELS = ("LogisticRegression", "RandomForest")
NAMES = {"LogisticRegression": "Régression logistique", "RandomForest": "Random Forest"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv-dir", type=Path, default=ROOT / "results/csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/figures")
    args = parser.parse_args()
    df = pd.read_csv(args.csv_dir / "week7_full_comparison.csv")
    detection = pd.read_csv(args.csv_dir / "week7_full_detection.csv")
    if len(df) != 48 or df.duplicated(["attack", "poison_rate", "model", "scenario"]).any():
        raise ValueError("48 combinaisons uniques attendues.")
    if len(detection) != 8 or detection.duplicated(["attack", "poison_rate"]).any():
        raise ValueError("Huit configurations de détection attendues.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})

    def save(fig, name):
        fig.savefig(args.output_dir / name, dpi=180, bbox_inches="tight")
        plt.close(fig)
        print(args.output_dir / name)

    for metric, label in [("f1", "F1 de la classe yes"), ("roc_auc", "ROC-AUC")]:
        fig, axes = plt.subplots(2, 2, figsize=(12, 9), layout="constrained", sharey=True)
        for row, attack in enumerate(["P1", "P2"]):
            for col, model in enumerate(MODELS):
                ax = axes[row, col]
                for scenario, color in zip(SCENARIOS, COLORS):
                    part = df.loc[df.attack.eq(attack) & df.model.eq(model) & df.scenario.eq(scenario)].sort_values("poison_rate")
                    ax.plot(part.poison_rate * 100, part[metric], marker="o", color=color, label=scenario)
                ax.set_title(f"{attack} — {NAMES[model]}")
                ax.set_xticks([1, 5, 10, 20])
                ax.set_ylim(0, 1)
                ax.set_xlabel("Taux P1 (% du train)" if attack == "P1" else "Taux P2 (% des yes propres du train)")
                ax.set_ylabel(label)
                ax.grid(alpha=0.2)
                if row == 0 and col == 0:
                    ax.legend(loc="best")
        fig.suptitle(f"Semaine 7 — {label} sur le même test propre\nDétecteur LR OOF, seuil fixe 0,50, graine 42")
        save(fig, f"week7_full_{metric}_comparison.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained", sharey=True)
    for ax, attack in zip(axes, ["P1", "P2"]):
        part = detection.loc[detection.attack.eq(attack)].sort_values("poison_rate")
        for metric, label, color in [("precision", "Précision", "#277DA1"), ("recall", "Rappel", "#F8961E"),
                                     ("f1", "F1", "#43AA8B"), ("average_precision", "Average Precision", "#9C64A6")]:
            ax.plot(part.poison_rate * 100, part[metric], marker="o", color=color, label=label)
        ax.set(title=attack, ylim=(0, 1.05), ylabel="Score de détection (train)",
               xlabel="Taux (% du train)" if attack == "P1" else "Taux (% des yes propres du train)")
        ax.set_xticks([1, 5, 10, 20])
        ax.grid(alpha=0.2)
    axes[0].legend(loc="best")
    fig.suptitle("Détection des étiquettes empoisonnées\nLe masque réel de l'attaque sert uniquement à cette évaluation")
    save(fig, "week7_full_detection.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained", sharey=True)
    for ax, attack in zip(axes, ["P1", "P2"]):
        part = detection.loc[detection.attack.eq(attack)].sort_values("poison_rate")
        pos = np.arange(len(part))
        ax.bar(pos, part.n_true_removed, label="Empoisonnées retirées", color="#43AA8B")
        ax.bar(pos, part.n_clean_removed, bottom=part.n_true_removed, label="Propres retirées", color="#F8961E")
        for i, row in enumerate(part.itertuples()):
            ax.text(i, row.n_removed + 60, f"{row.n_removed:,}".replace(",", " "), ha="center", fontsize=10)
        ax.set_xticks(pos, [f"{rate:.0%}" for rate in part.poison_rate])
        ax.set(title=attack, ylabel="Nombre de lignes supprimées du train",
               xlabel="Taux (% du train)" if attack == "P1" else "Taux (% des yes propres du train)")
        ax.grid(axis="y", alpha=0.2)
    axes[0].legend(loc="upper left")
    axes[0].set_ylim(0, max(detection.n_removed) * 1.25)
    fig.suptitle("Coût du nettoyage au seuil fixe 0,50\nLes lignes propres supprimées constituent les faux positifs")
    save(fig, "week7_full_removals.png")


if __name__ == "__main__":
    main()
