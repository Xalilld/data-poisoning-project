"""Graphiques de la semaine 7, à partir des CSV déjà calculés."""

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
ORDER = ["Clean", "Poisoned", "Cleaned"]
COLORS = ["#277DA1", "#F8961E", "#43AA8B"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv-dir", type=Path, default=ROOT / "results/csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/figures")
    args = parser.parse_args()
    df = pd.read_csv(args.csv_dir / "week7_p1_10_comparison.csv")
    audit = pd.read_csv(args.csv_dir / "week7_p1_10_train_audit.csv")
    if len(df) != 6 or df.duplicated(["model", "scenario"]).any():
        raise ValueError("Six combinaisons uniques modèle/situation attendues.")
    if not set(audit.is_poisoned.unique()) <= {True, False}:
        raise ValueError("Masque is_poisoned booléen requis.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})

    def save(fig, name):
        fig.savefig(args.output_dir / name, dpi=180, bbox_inches="tight")
        plt.close(fig)
        print(args.output_dir / name)

    fig, axes = plt.subplots(1, 3, figsize=(14, 5), layout="constrained")
    for ax, metric, title in zip(axes, ["f1", "recall", "roc_auc"], ["F1 (yes)", "Rappel (yes)", "ROC-AUC"]):
        models = df.model.unique()
        positions = np.arange(len(models))
        for i, (scenario, color) in enumerate(zip(ORDER, COLORS)):
            values = df.loc[df.scenario.eq(scenario)].set_index("model").loc[models, metric]
            bars = ax.bar(positions + (i - 1) * 0.24, values, width=0.23, label=scenario, color=color)
            ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=3)
        ax.set_xticks(positions, ["Régression\nlogistique", "Random Forest"])
        ax.set_ylim(0, 1.05)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Score sur le test propre")
    axes[-1].legend(loc="lower right")
    fig.suptitle("P1 à 10 % — Clean / Poisoned / Cleaned\nDétecteur LR OOF, seuil fixe 0,50, graine 42")
    save(fig, "week7_performance_comparison.png")

    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    truth, removed = audit.is_poisoned, audit.is_removed
    matrix = np.array([[(~truth & ~removed).sum(), (~truth & removed).sum()],
                       [(truth & ~removed).sum(), (truth & removed).sum()]])
    ax.imshow(matrix, cmap="Blues")
    for (row, col), value in np.ndenumerate(matrix):
        ax.text(col, row, f"{value:,}".replace(",", " "), ha="center", va="center",
                color="white" if value > matrix.max() / 2 else "black", fontsize=17)
    ax.set_xticks([0, 1], ["Conservée", "Supprimée"])
    ax.set_yticks([0, 1], ["Propre", "Empoisonnée"])
    ax.set_xlabel("Décision du nettoyage")
    ax.set_ylabel("Vérité de l'attaque simulée")
    ax.set_title("Bilan du nettoyage — train uniquement\n2 812 lignes propres supprimées ; 324 empoisonnées conservées")
    save(fig, "week7_cleaning_confusion.png")

    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    for mask, label, color in [(~truth, "Lignes propres", "#277DA1"), (truth, "Lignes empoisonnées", "#F8961E")]:
        ax.hist(audit.loc[mask, "suspicion_score"], bins=np.linspace(0, 1, 41),
                density=True, alpha=0.55, label=label, color=color)
    ax.axvline(0.5, color="#333333", linestyle="--", label="Seuil fixe 0,50")
    ax.set(xlabel="Score de suspicion OOF", ylabel="Densité (normalisée par groupe)",
           title="Distribution des scores — P1 à 10 %\nSuppression uniquement si score > 0,50", xlim=(0, 1))
    ax.legend()
    save(fig, "week7_score_distribution.png")


if __name__ == "__main__":
    main()
