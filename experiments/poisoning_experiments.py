
"""Generation des attaques et evaluation de leur impact.

Semaines 3 et 4 du projet Data Poisoning.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from models import (
    create_logistic_model,
    create_random_forest_model,
)

from poison import (
    random_label_flipping,
    targeted_label_flipping,
    feature_poisoning,
    injection_duplication,
)


# ==========================================
# 1. PARAMETRES
# ==========================================

RANDOM_STATE = 42

POISON_RATES = [0.01, 0.05, 0.10, 0.20]

ATTACKS = ["P1", "P2", "P3", "P4"]

ATTACK_NAMES = {
    "P1": "P1_random_label_flipping",
    "P2": "P2_targeted_label_flipping",
    "P3": "P3_feature_poisoning",
    "P4": "P4_injection_duplication",
}

MODELS = {
    "Logistic Regression": create_logistic_model,
    "Random Forest": create_random_forest_model,
}


# ==========================================
# 2. CHARGEMENT ET SPLIT
# ==========================================

def split_data():
    data_path = PROJECT_ROOT / "data/raw/bank-full.csv"

    df = pd.read_csv(data_path, sep=";")

    X = df.drop(columns=["y"])
    y = df["y"]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=y_temp,
    )

    print("=== DATASET BANK MARKETING ===")
    print("Train :", len(X_train))
    print("Validation :", len(X_val))
    print("Test :", len(X_test))
    print("YES dans Train :", (y_train == "yes").sum())

    return X_train, X_val, X_test, y_train, y_val, y_test


# ==========================================
# 3. GENERATION DES ATTAQUES
# ==========================================

def generate_attack(attack, X_train, y_train, rate):

    if attack == "P1":
        y_poisoned, mask = random_label_flipping(
            y_train,
            poison_rate=rate,
            random_state=RANDOM_STATE,
        )

        return X_train.copy(), y_poisoned, mask

    if attack == "P2":
        y_poisoned, mask = targeted_label_flipping(
            y_train,
            poison_rate=rate,
            target_class="yes",
            random_state=RANDOM_STATE,
        )

        return X_train.copy(), y_poisoned, mask

    if attack == "P3":
        X_poisoned, mask = feature_poisoning(
            X_train,
            poison_rate=rate,
            feature="balance",
            random_state=RANDOM_STATE,
        )

        return X_poisoned, y_train.copy(), mask

    if attack == "P4":
        return injection_duplication(
            X_train,
            y_train,
            poison_rate=rate,
            target_class="yes",
            random_state=RANDOM_STATE,
        )

    raise ValueError(f"Attaque inconnue : {attack}")


# ==========================================
# 4. VERIFICATION DES ATTAQUES
# ==========================================

def validate_attack(
    attack,
    X_train,
    y_train,
    X_poisoned,
    y_poisoned,
    mask,
    rate,
):
    n_poisoned = int(mask.sum())

    n_target = int((y_train == "yes").sum())

    if attack == "P1":
        assert n_poisoned == round(len(y_train) * rate)
        assert int((y_train != y_poisoned).sum()) == n_poisoned
        assert X_poisoned.equals(X_train)

    elif attack == "P2":
        assert n_poisoned == round(n_target * rate)
        assert int((y_train != y_poisoned).sum()) == n_poisoned
        assert (y_train[mask] == "yes").all()
        assert (y_poisoned[mask] == "no").all()
        assert X_poisoned.equals(X_train)

    elif attack == "P3":
        changed_rows = X_train.ne(X_poisoned).any(axis=1)

        assert int(changed_rows.sum()) == n_poisoned
        assert n_poisoned == round(len(X_train) * rate)

        other_columns = X_train.columns.drop("balance")

        assert X_poisoned[other_columns].equals(
            X_train[other_columns]
        )

        assert y_poisoned.equals(y_train)

    elif attack == "P4":
        n_expected = round(len(X_train) * rate)

        assert n_poisoned == n_expected

        assert len(X_poisoned) == len(X_train) + n_expected

        assert len(y_poisoned) == len(X_poisoned)

        assert (y_poisoned[mask] == "yes").all()

        assert X_poisoned.iloc[:len(X_train)].reset_index(
            drop=True
        ).equals(X_train.reset_index(drop=True))

        assert y_poisoned.iloc[:len(y_train)].reset_index(
            drop=True
        ).equals(y_train.reset_index(drop=True))

    return n_poisoned


# ==========================================
# 5. EVALUATION DES MODELES
# ==========================================

def evaluate_model(model, X_val, y_val):

    predictions = model.predict(X_val)

    positive_index = list(model.classes_).index("yes")

    probabilities = model.predict_proba(X_val)[:, positive_index]

    return {
        "accuracy": accuracy_score(y_val, predictions),

        "balanced_accuracy": balanced_accuracy_score(
            y_val, predictions
        ),

        "precision": precision_score(
            y_val,
            predictions,
            pos_label="yes",
            zero_division=0,
        ),

        "recall": recall_score(
            y_val,
            predictions,
            pos_label="yes",
            zero_division=0,
        ),

        "f1": f1_score(
            y_val,
            predictions,
            pos_label="yes",
            zero_division=0,
        ),

        "roc_auc": roc_auc_score(
            (y_val == "yes").astype(int),
            probabilities,
        ),
    }


# ==========================================
# 6. SEMAINE 3 : GENERATION
# ==========================================

def run_generation(data, output_dir):

    print("\n=== SEMAINE 3 : GENERATION DES ATTAQUES ===")

    X_train, X_val, X_test, y_train, y_val, y_test = data

    originals = [item.copy(deep=True) for item in data]

    n_target = int((y_train == "yes").sum())

    results = []

    for attack in ATTACKS:

        print(f"\n=== {ATTACK_NAMES[attack]} ===")

        for rate in POISON_RATES:

            X_poisoned, y_poisoned, mask = generate_attack(
                attack,
                X_train,
                y_train,
                rate,
            )

            n_poisoned = validate_attack(
                attack,
                X_train,
                y_train,
                X_poisoned,
                y_poisoned,
                mask,
                rate,
            )

            denominator = (
                "target_yes" if attack == "P2"
                else "all_train"
            )

            n_eligible = (
                n_target if attack in ["P2", "P4"]
                else len(X_train)
            )

            results.append({
                "attack": ATTACK_NAMES[attack],
                "poison_rate": rate,
                "rate_denominator": denominator,
                "n_train": len(X_train),
                "n_eligible": n_eligible,
                "n_poisoned": n_poisoned,
                "n_train_after": len(X_poisoned),
                "random_state": RANDOM_STATE,
            })

            print(
                f"Taux : {rate * 100:.0f}% | "
                f"Observations empoisonnees : {n_poisoned}"
            )

    # Verification de l'integrite des donnees originales

    for current, original in zip(data, originals):
        assert current.equals(original)

    print("\nDonnees originales preservees.")
    print("Validation et Test restent propres.")

    results_df = pd.DataFrame(results)

    assert len(results_df) == 16

    output_path = output_dir / "poisoning_generation.csv"

    results_df.to_csv(output_path, index=False)

    print(results_df.to_string(index=False))
    print("\nCSV enregistre :", output_path)
    print("16 EXPERIENCES TERMINEES !")

    return results_df


# ==========================================
# 7. SEMAINE 4 : IMPACT
# ==========================================

def run_impact(data, output_dir):

    print("\n=== SEMAINE 4 : IMPACT DU DATA POISONING ===")

    X_train, X_val, X_test, y_train, y_val, y_test = data

    originals = [item.copy(deep=True) for item in data]

    results = []

    for model_name, model_factory in MODELS.items():

        print(f"\n=== {model_name} ===")

        # Baseline propre

        clean_model = model_factory()
        clean_model.fit(X_train, y_train)

        clean_metrics = evaluate_model(
            clean_model,
            X_val,
            y_val,
        )

        results.append({
            "model": model_name,
            "attack": "clean",
            "poison_rate": 0.0,
            "n_poisoned": 0,
            "n_train_after": len(X_train),
            **clean_metrics,
        })

        print("Baseline propre terminee.")

        # Evaluation des quatre attaques

        for attack in ATTACKS:

            for rate in POISON_RATES:

                print(
                    f"En cours : {attack} | "
                    f"{rate * 100:.0f}%"
                )

                X_poisoned, y_poisoned, mask = generate_attack(
                    attack,
                    X_train,
                    y_train,
                    rate,
                )

                n_poisoned = validate_attack(
                    attack,
                    X_train,
                    y_train,
                    X_poisoned,
                    y_poisoned,
                    mask,
                    rate,
                )

                model = model_factory()

                model.fit(X_poisoned, y_poisoned)

                metrics = evaluate_model(
                    model,
                    X_val,
                    y_val,
                )

                results.append({
                    "model": model_name,
                    "attack": attack,
                    "poison_rate": rate,
                    "n_poisoned": n_poisoned,
                    "n_train_after": len(X_poisoned),
                    **metrics,
                })

    for current, original in zip(data, originals):
        assert current.equals(original)

    results_df = pd.DataFrame(results)

    assert len(results_df) == 34

    output_path = output_dir / "poisoning_impact.csv"

    results_df.to_csv(output_path, index=False)

    print("\n=== RESULTATS ===")
    print(results_df.to_string(index=False))

    print("\nCSV enregistre :", output_path)
    print("Nombre de lignes :", len(results_df))
    print("34 EVALUATIONS TERMINEES !")

    return results_df


# ==========================================
# 8. PROGRAMME PRINCIPAL
# ==========================================

def main():

    parser = argparse.ArgumentParser(
        description="Generation et impact du Data Poisoning."
    )

    parser.add_argument(
        "--mode",
        choices=["generation", "impact", "all"],
        default="generation",
        help="Choisir les experiences a executer.",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "results/replays/poisoning",
        help="Dossier de destination des resultats.",
    )

    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    data = split_data()

    if args.mode in ["generation", "all"]:
        run_generation(data, args.output_dir)

    if args.mode in ["impact", "all"]:
        run_impact(data, args.output_dir)


if __name__ == "__main__":
    main()
