"""Figures définitives Bank Marketing : PNG et PDF à partir des résultats figés."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = ["Clean", "Poisoned", "Cleaned"]
COLORS = {"Clean": "#277DA1", "Poisoned": "#F8961E", "Cleaned": "#43AA8B"}
MODEL_NAMES = {"LogisticRegression": "Régression logistique", "RandomForest": "Random Forest"}
DETECTOR_COLORS = {"Inconsistency": "#F8961E", "Cleanlab": "#277DA1", "IsolationForest": "#9C64A6", "RepeatedBalance": "#43AA8B", "Duplicates": "#277DA1"}


def rate_label(attack):
    return "Taux (% des yes propres du train)" if attack == "P2" else "Taux (% du train original)"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, default=ROOT / "results/final/week8")
    args = parser.parse_args()
    base = args.result_dir
    performance = pd.read_csv(base / "performance_summary.csv")
    detection = pd.read_csv(base / "detection_summary.csv")
    raw = pd.read_csv(base / "detection_all_seeds.csv")
    subgroups = pd.read_csv(base / "error_subgroups_pooled.csv")
    histograms = pd.read_csv(base / "score_histograms.csv")
    protocol = json.loads((base / "protocol.json").read_text(encoding="utf-8"))
    seeds = protocol["seeds"]
    figure_dir = base / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    caption = f"Moyenne ± écart-type entre {len(seeds)} seeds ({', '.join(map(str, seeds))}) ; aucun réglage sur le test"

    def save(fig, name):
        for ext in ["png", "pdf"]:
            fig.savefig(figure_dir / f"{name}.{ext}", dpi=180, bbox_inches="tight")
        plt.close(fig)
        print(name, flush=True)

    # Comparaison globale, y compris l'impact P3/P4 ; Cleaned s'applique seulement à P1/P2.
    for metric, title in [("f1", "F1 de la classe yes"), ("roc_auc", "ROC-AUC")]:
        fig, axes = plt.subplots(4, 2, figsize=(12, 15), layout="constrained", sharey=True)
        for row, attack in enumerate(protocol["attacks"]):
            for col, model in enumerate(protocol["models"]):
                ax = axes[row, col]
                for scenario in SCENARIOS:
                    part = performance.loc[performance.attack.eq(attack) & performance.model.eq(model) & performance.scenario.eq(scenario)].sort_values("poison_rate")
                    if part.empty:
                        continue
                    ax.errorbar(part.poison_rate * 100, part[f"{metric}_mean"], yerr=part[f"{metric}_std"],
                                marker="o", capsize=3, color=COLORS[scenario], label=scenario)
                ax.set(title=f"{attack} — {MODEL_NAMES[model]}", xlabel=rate_label(attack), ylabel=title, ylim=(0, 1))
                ax.set_xticks([1, 5, 10, 20])
                ax.grid(alpha=0.2)
                if row == 0 and col == 0:
                    ax.legend()
        fig.suptitle(f"Expériences finales — {title} sur le test propre\n{caption}")
        save(fig, f"final_{metric}_performance")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained", sharey=True)
    for ax, attack in zip(axes, ["P1", "P2"]):
        for model, color in zip(protocol["models"], ["#277DA1", "#9C64A6"]):
            part = performance.loc[performance.attack.eq(attack) & performance.model.eq(model) & performance.scenario.eq("Cleaned")].sort_values("poison_rate")
            ax.errorbar(part.poison_rate * 100, part.f1_delta_vs_poisoned_mean,
                        yerr=part.f1_delta_vs_poisoned_std, marker="o", capsize=3, color=color, label=MODEL_NAMES[model])
        ax.axhline(0, color="#333333", linewidth=1)
        ax.set(title=attack, xlabel=rate_label(attack), ylabel="F1 Cleaned − F1 Poisoned")
        ax.set_xticks([1, 5, 10, 20])
        ax.grid(alpha=0.2)
    axes[0].legend()
    fig.suptitle(f"Récupération après nettoyage — différences appariées par seed\n{caption}")
    save(fig, "final_cleaning_gain")

    fig, axes = plt.subplots(2, 2, figsize=(12, 9), layout="constrained", sharey=True)
    for ax, attack in zip(axes.flat, protocol["attacks"]):
        for method in raw.loc[raw.attack.eq(attack), "detector"].unique():
            part = detection.loc[detection.attack.eq(attack) & detection.detector.eq(method)].sort_values("poison_rate")
            ax.errorbar(part.poison_rate * 100, part.f1_mean, yerr=part.f1_std,
                        marker="o", capsize=3, label=method, color=DETECTOR_COLORS[method])
        ax.set(title=attack, xlabel=rate_label(attack), ylabel="F1 de détection sur train", ylim=(0, 1.05))
        ax.set_xticks([1, 5, 10, 20])
        ax.grid(alpha=0.2)
        ax.legend(loc="best")
    fig.suptitle(f"Détecteurs des attaques P1 à P4\n{caption}")
    save(fig, "final_detection_f1")

    fig, axes = plt.subplots(2, 2, figsize=(12, 9), layout="constrained", sharey=True)
    for row, attack in enumerate(["P1", "P2"]):
        for col, metric in enumerate(["precision", "recall"]):
            ax = axes[row, col]
            for method in ["Inconsistency", "Cleanlab"]:
                part = detection.loc[detection.attack.eq(attack) & detection.detector.eq(method)].sort_values("poison_rate")
                ax.errorbar(part.poison_rate * 100, part[f"{metric}_mean"], yerr=part[f"{metric}_std"],
                            marker="o", capsize=3, label=method, color=DETECTOR_COLORS[method])
            ax.set(title=f"{attack} — {'Précision' if metric == 'precision' else 'Rappel'}",
                   xlabel=rate_label(attack), ylabel="Score de détection", ylim=(0, 1.05))
            ax.set_xticks([1, 5, 10, 20])
            ax.grid(alpha=0.2)
            ax.legend()
    fig.suptitle(f"Précision et rappel des détecteurs d'étiquettes\n{caption}")
    save(fig, "final_label_precision_recall")

    # Les matrices portent uniquement sur les décisions de détection, jamais sur le test.
    panels = [("P1", "Inconsistency"), ("P1", "Cleanlab"), ("P2", "Inconsistency"),
              ("P2", "Cleanlab"), ("P3", "IsolationForest"), ("P3", "RepeatedBalance"), ("P4", "Duplicates")]
    fig, axes = plt.subplots(2, 4, figsize=(16, 8), layout="constrained")
    for ax, (attack, method) in zip(axes.flat, panels):
        part = raw.loc[raw.attack.eq(attack) & raw.detector.eq(method) & raw.poison_rate.eq(0.1)]
        tn, fp, fn, tp = part[["tn", "fp", "fn", "tp"]].sum()
        matrix = np.array([[tn, fp], [fn, tp]])
        normalized = matrix / matrix.sum(axis=1, keepdims=True)
        ax.imshow(normalized, vmin=0, vmax=1, cmap="Blues")
        for (r, c), value in np.ndenumerate(matrix):
            ax.text(c, r, f"{value:,}\n({normalized[r, c]:.1%})".replace(",", " "),
                    ha="center", va="center", color="white" if normalized[r, c] > 0.5 else "black")
        ax.set_xticks([0, 1], ["Conservée", "Signalée"], rotation=15)
        ax.set_yticks([0, 1], ["Propre", "Empoisonnée"])
        ax.set_title(f"{attack} — {method}")
    axes.flat[-1].axis("off")
    fig.suptitle("Détection à 10 % nominal — effectifs cumulés des trois seeds\nCouleur normalisée par ligne ; répétitions d'observations entre seeds possibles")
    save(fig, "final_detection_confusions_10pct")

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), layout="constrained")
    for ax, (attack, method) in zip(axes, [("P1", "Inconsistency"), ("P2", "Inconsistency"), ("P3", "IsolationForest")]):
        part = histograms.loc[histograms.attack.eq(attack) & histograms.detector.eq(method) & histograms.poison_rate.eq(0.1)]
        for poisoned, color, label in [(False, "#277DA1", "Propres"), (True, "#F8961E", "Empoisonnées")]:
            bins = part.loc[part.is_poisoned.eq(poisoned)].groupby("score_bin").n.sum().reindex(range(40), fill_value=0)
            density = bins / bins.sum() / 0.025
            ax.step((np.arange(40) + 0.5) / 40, density, where="mid", color=color, label=label)
        if attack in ["P1", "P2"]:
            ax.axvline(0.5, color="#333333", linestyle="--", label="Seuil 0,50")
        ax.set(title=f"{attack} — {method}", xlabel="Score de suspicion", ylabel="Densité par groupe", xlim=(0, 1))
        ax.legend()
    fig.suptitle("Distributions des scores à 10 % nominal — trois seeds cumulées\nPour Isolation Forest, le seuil est appris séparément par seed avec contamination fixe 5 %")
    save(fig, "final_score_distributions_10pct")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained", sharey=True)
    for ax, attack in zip(axes, ["P1", "P2"]):
        part = subgroups.loc[subgroups.attack.eq(attack) & subgroups.detector.eq("Inconsistency")
                             & subgroups.poison_rate.eq(0.1) & subgroups.feature.eq("label_clean")].set_index("feature_value")
        pos = np.arange(2)
        for offset, metric, label, color in [(-0.18, "false_positive_rate", "FPR : propres signalées", "#F8961E"),
                                            (0.18, "false_negative_rate", "FNR : empoisonnées manquées", "#277DA1")]:
            values = part.reindex(["no", "yes"])[metric]
            ax.bar(pos + offset, values, width=0.35, label=label, color=color)
            for i, value in enumerate(values):
                if pd.isna(value):
                    ax.text(i + offset, 0.02, "N/A", ha="center", fontsize=9)
        ax.set_xticks(pos, ["no", "yes"])
        ax.set(title=attack, xlabel="Étiquette propre d'origine", ylabel="Taux conditionnel", ylim=(0, 1.05))
        ax.grid(axis="y", alpha=0.2)
    axes[0].legend(loc="upper left", fontsize=9)
    fig.suptitle("Erreurs du détecteur d'incohérence à 10 % nominal\nTrois seeds cumulées ; N/A si aucun exemple dans le dénominateur")
    save(fig, "final_label_error_profiles_10pct")

    all_performance = pd.read_csv(base / "performance_all_seeds.csv")
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), layout="constrained", sharey=True)
    for ax, attack in zip(axes.flat, protocol["attacks"]):
        part = all_performance.loc[all_performance.attack.eq(attack) & all_performance.poison_rate.eq(0.1)]
        labels, values_fp, values_fn = [], [], []
        for model in protocol["models"]:
            for scenario in SCENARIOS:
                group = part.loc[part.model.eq(model) & part.scenario.eq(scenario)]
                if group.empty:
                    continue
                labels.append(f"{'LR' if model == 'LogisticRegression' else 'RF'}\n{scenario}")
                values_fp.append(group.fp.mean())
                values_fn.append(group.fn.mean())
        pos = np.arange(len(labels))
        ax.bar(pos - 0.18, values_fp, width=0.35, color="#F8961E", label="FP : no prédit yes")
        ax.bar(pos + 0.18, values_fn, width=0.35, color="#277DA1", label="FN : yes prédit no")
        ax.set_xticks(pos, labels, fontsize=8)
        ax.set(title=attack, ylabel="Nombre moyen d'erreurs sur le test propre")
        ax.grid(axis="y", alpha=0.2)
        if attack == "P1":
            ax.legend(fontsize=9)
    fig.suptitle("Erreurs de classification à 10 % nominal\nMoyennes entre trois seeds ; FP/FN du test distincts des FP/FN de détection sur train")
    save(fig, "final_test_errors_10pct")


if __name__ == "__main__":
    main()
