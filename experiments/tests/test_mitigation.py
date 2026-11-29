
"""
Semaine 7 — Test de la fonction de nettoyage.
"""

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


import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from mitigation import clean_suspicious_data


def main():

    X = pd.DataFrame({
        "age": [25, 32, 40, 51, 29],
        "balance": [100, 500, 900, 150, 700]
    })

    # Après nettoyage, les deux classes doivent rester.
    y = pd.Series([
        "no", "yes", "no", "yes", "no"
    ])

    # Une observation yes est maintenant conservée.
    scores = np.array([
        0.10, 0.20, 0.90, 0.80, 0.30
    ])

    X_cleaned, y_cleaned, removed = (
        clean_suspicious_data(
            X,
            y,
            scores,
            threshold=0.50
        )
    )

    print("\n=== TEST MITIGATION ===")

    print("Observations initiales :", len(X))
    print("Observations supprimées :", int(removed.sum()))
    print("Observations conservées :", len(X_cleaned))

    print("\nDonnées nettoyées :")
    print(X_cleaned)

    print("\nÉtiquettes conservées :")
    print(y_cleaned)

    assert len(X_cleaned) == 3
    assert len(y_cleaned) == 3
    assert int(removed.sum()) == 2

    assert X_cleaned.index.equals(y_cleaned.index)
    assert set(y_cleaned.unique()) == {"yes", "no"}

    print("\nTEST MITIGATION : RÉUSSI")


if __name__ == "__main__":
    main()
