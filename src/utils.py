
"""
Fonctions utilitaires du projet Data Poisoning.
"""

import hashlib
import json
import random
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_SEED = 42

EXPERIMENT_SEEDS = (42, 7, 2026)


def set_seed(seed=DEFAULT_SEED):
    """Initialiser les générateurs aléatoires."""

    random.seed(seed)
    np.random.seed(seed)


def get_project_root():
    """Retourner le chemin racine du projet."""

    return PROJECT_ROOT


def ensure_directory(path):
    """Créer un dossier si celui-ci n'existe pas."""

    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)

    return path


def file_sha256(path):
    """Calculer l'empreinte SHA-256 d'un fichier."""

    path = Path(path)
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for block in iter(lambda: file.read(65536), b""):
            digest.update(block)

    return digest.hexdigest()


def save_json(data, path):
    """Enregistrer des données au format JSON."""

    path = Path(path)

    ensure_directory(path.parent)

    with path.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False
        )

        file.write("\n")

    return path


def load_json(path):
    """Charger un fichier JSON."""

    with Path(path).open("r", encoding="utf-8") as file:
        return json.load(file)
