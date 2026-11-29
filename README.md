# Détection du Data Poisoning en apprentissage automatique

## Présentation du projet

Ce projet de baccalauréat porte sur la détection du **Data Poisoning** en apprentissage automatique.

Le Data Poisoning consiste à modifier ou à ajouter des données dans les données d'entraînement afin d'influencer ou de dégrader l'apprentissage d'un modèle de Machine Learning.

L'objectif de ce projet est de simuler plusieurs formes de Data Poisoning sur le dataset **Bank Marketing**, de mesurer leur impact sur des modèles de classification, puis d'essayer de détecter et de nettoyer les données contaminées.

Deux modèles seront principalement étudiés :

- Régression logistique
- Random Forest

---

## Comprendre le Data Poisoning

Un modèle de Machine Learning apprend à partir des données qu'on lui fournit.

Si les données d'entraînement sont volontairement modifiées, le modèle peut apprendre de mauvaises relations et produire des prédictions incorrectes.

Le principe général étudié dans ce projet est donc :

```text
Données propres
      ↓
Poisoning
      ↓
Données contaminées
      ↓
Entraînement du modèle
      ↓
Mesure de l'impact
      ↓
Détection des données suspectes
      ↓
Nettoyage
      ↓
Réentraînement
```

Une règle importante du projet est que le poisoning sera appliqué uniquement aux données d'entraînement. Les données de validation et de test resteront propres.

---

## Taxonomie du Data Poisoning

Une **taxonomie** est une classification organisée des différents types d'attaques.

Parmi les catégories de poisoning, on peut notamment distinguer :

### Poisoning non ciblé / Availability Poisoning

L'objectif est de dégrader plus globalement les performances du modèle.

```text
Données propres
      ↓
Contamination
      ↓
Modèle globalement moins fiable
```

### Targeted Poisoning

L'objectif est de provoquer un comportement incorrect sur une cible ou un sous-groupe particulier.

```text
Fonctionnement normal
      ↓
Cas particulier ciblé
      ↓
Erreur recherchée
```

### Backdoor Poisoning

Le modèle apprend un comportement caché qui peut être activé lorsqu'un motif particulier apparaît.

Dans ce projet, le backdoor poisoning constitue une extension facultative qui pourra être étudiée avec Fashion-MNIST si les objectifs principaux sont terminés.

Référence :
NIST — Adversarial Machine Learning: A Taxonomy and Terminology of Attacks and Mitigations.

---

## Scénarios étudiés dans le projet

Les principaux scénarios de Data Poisoning qui seront expérimentés sont :

- Random Label Flipping
- Targeted Label Flipping
- Feature Poisoning
- Injection / duplication de données

Plusieurs taux de contamination seront utilisés afin d'étudier l'évolution des performances des modèles.

---

# Mise en place du projet

## 1. Création du projet

J'ai commencé par créer le dossier principal du projet :

```powershell
mkdir data-poisoning-project
cd data-poisoning-project
```

---

## 2. Création de l'environnement virtuel

J'ai créé un environnement virtuel Python :

```powershell
python -m venv .venv
```

L'environnement virtuel permet d'isoler les bibliothèques utilisées par ce projet de celles de mes autres projets Python.

Activation sous PowerShell :

```powershell
.\.venv\Scripts\Activate.ps1
```

---

## 3. Installation des bibliothèques

Les principales bibliothèques nécessaires au projet sont :

- pandas
- scikit-learn
- Matplotlib
- Cleanlab

Installation :

```powershell
python -m pip install --upgrade pip
pip install pandas scikit-learn matplotlib cleanlab
```

---

## 4. Environnement reproductible

Afin de conserver les versions des dépendances utilisées, j'ai généré le fichier `requirements.txt` :

```powershell
pip freeze > requirements.txt
```

Une autre personne peut ensuite recréer l'environnement avec :

```powershell
pip install -r requirements.txt
```

---

## 5. Dataset Bank Marketing

Le projet utilise le dataset **Bank Marketing** provenant du UCI Machine Learning Repository.

J'ai téléchargé `bank.zip`, puis extrait le fichier :

```text
bank-full.csv
```

Le fichier original est conservé dans :

```text
data/
└── raw/
    └── bank-full.csv
```

Le dataset contient :

- 45 211 observations
- 17 colonnes
- une variable cible `y`
- `yes` : souscription au dépôt à terme
- `no` : absence de souscription

Lors de ma première vérification :

```text
no     39922
yes     5289
```

---

## 6. Vérification du dataset

J'ai créé le script :

```text
verify_setup.py
```

Il permet de vérifier :

- les versions des principales bibliothèques ;
- le chargement de Bank Marketing ;
- le nombre de lignes et de colonnes ;
- les premières observations ;
- la distribution de la variable cible `y`.

Exécution :

```powershell
python verify_setup.py
```

Résultat principal :

```text
Dataset chargé avec succès !
Nombre de lignes : 45211
Nombre de colonnes : 17
```

---

## 7. Organisation du projet

Structure principale du projet :

```text
data-poisoning-project/
├── data/
│   ├── raw/
│   ├── processed/
│   └── poisoned/
├── notebooks/
│   └── exploration.ipynb
├── src/
│   ├── data.py
│   ├── preprocessing.py
│   ├── models.py
│   ├── poison.py
│   ├── detect.py
│   ├── detection.py
│   ├── detection_features.py
│   ├── detection_repeated_values.py
│   ├── detection_duplicates.py
│   ├── explore_data.py
│   ├── mitigation.py
│   ├── evaluate.py
│   └── utils.py
├── experiments/
│   ├── baseline.py
│   ├── poisoning_experiments.py
│   ├── detection_experiments.py
│   ├── mitigation_experiments.py
│   ├── mitigation_week7.py
│   ├── final_experiments.py
│   ├── analyze_final_errors.py
│   ├── plot_final_results.py
│   ├── check_final_results.py
│   └── freeze_final_results.py
├── results/
│   ├── csv/
│   ├── figures/
│   └── final/
│       └── week8/
├── tests/
│   ├── test_poison.py
│   ├── test_preprocessing.py
│   ├── test_feature_poisoning.py
│   ├── test_injection_duplication.py
│   ├── test_evaluate.py
│   └── test_utils.py
├── .gitignore
├── README.md
├── requirements.txt
├── requirements-notebook.txt
└── verify_setup.py
```

Cette structure présente les fichiers principaux.
Des scripts complémentaires sont également disponibles
dans le dossier `experiments/`.

Les données originales et les données générées ne sont
pas versionnées. Les dossiers sont conservés dans Git
grâce aux fichiers `.gitkeep`.

### Modules réutilisables

| Module | Responsabilité |
|---|---|
| `data.py` | Chargement et préparation des données |
| `preprocessing.py` | Prétraitement des variables |
| `models.py` | Construction des modèles |
| `poison.py` | Génération des attaques P1 à P4 |
| `detect.py` | Détection statistique |
| `detection.py` | Détection basée sur les modèles |
| `mitigation.py` | Nettoyage des données suspectes |
| `evaluate.py` | Métriques et analyse des erreurs |
| `utils.py` | Seeds, chemins, SHA-256 et JSON |

Les modules `evaluate.py` et `utils.py` sont disponibles
pour les futures expériences. Les scripts expérimentaux
déjà validés conservent leurs implémentations originales
afin de préserver la reproductibilité des résultats figés.

### Notebook d'exploration

Le notebook `notebooks/exploration.ipynb` présente :

- La structure du dataset Bank Marketing.
- Les valeurs manquantes et les doublons.
- Les statistiques descriptives.
- La distribution de la variable cible.
- Les distributions numériques et catégorielles.
- Les corrélations et les valeurs extrêmes.

Installation des dépendances supplémentaires :

```powershell
python -m pip install -r requirements-notebook.txt
```

Exécution interactive :

```powershell
python -m notebook
```

Exécution automatique :

```powershell
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/exploration.ipynb
```

### Tests des nouveaux modules

```powershell
python -m unittest discover -s tests -p "test_evaluate.py" -v
python -m unittest discover -s tests -p "test_utils.py" -v
```

Ces deux modules disposent de neuf tests unitaires
supplémentaires.

---

## 8. Git et GitHub

Le projet est versionné avec Git.

Initialisation :

```powershell
git init
git add .
git commit -m "Initialisation du projet Data Poisoning"
git branch -M main
```

Le dépôt local est ensuite relié à GitHub afin de conserver l'historique du projet et de faciliter sa reproductibilité.

---

## État actuel

### Semaine 1 — Comprendre et installer

- [x] Comprendre le principe du Data Poisoning
- [x] Étudier les principales catégories de poisoning
- [x] Installer l'environnement Python
- [x] Installer pandas, scikit-learn, Matplotlib et Cleanlab
- [x] Télécharger Bank Marketing
- [x] Charger et vérifier le dataset
- [x] Créer `requirements.txt`
- [x] Créer la structure du projet
- [x] Initialiser Git
- [x] Créer le dépôt GitHub

### Transition vers la semaine 2 — Baseline propre

La prochaine étape consistera à explorer les données, effectuer un découpage stratifié entraînement/validation/test, préparer le preprocessing puis entraîner une régression logistique et un Random Forest afin d'obtenir les performances de référence.


## Semaine 2 — Baseline propre

L'objectif de la semaine 2 est de construire une baseline propre avant l'introduction du data poisoning.

### Étapes réalisées

- Exploration du dataset Bank Marketing
- Séparation de la variable cible `y`
- Split stratifié des données :
  - 70 % entraînement
  - 15 % validation
  - 15 % test
- Prétraitement des variables numériques avec `StandardScaler`
- Encodage des variables catégorielles avec `OneHotEncoder`
- Entraînement d'une régression logistique
- Entraînement d'un Random Forest
- Évaluation avec :
  - Accuracy
  - Balanced Accuracy
  - Precision
  - Recall
  - F1-score
  - ROC-AUC
  - Matrice de confusion

### Exécution du livrable

Depuis la racine du projet :

```bash
python experiments/baseline.py
```

Le script entraîne les deux modèles sur l'ensemble d'entraînement et les évalue sur l'ensemble de validation.

L'ensemble de test reste intact pour les évaluations finales.

## Semaine 3 — Génération des attaques de Data Poisoning

L'objectif de la semaine 3 est d'implémenter différentes techniques de data poisoning afin de préparer l'étude de leur impact sur les modèles d'apprentissage automatique.

### Étapes réalisées

- Implémentation de quatre attaques :
  - P1 : Random Label Flipping (inversion aléatoire des labels)
  - P2 : Targeted Label Flipping (inversion ciblée des labels `yes` vers `no`)
  - P3 : Feature Poisoning (modification de la variable `balance`)
  - P4 : Injection / Duplication (ajout de copies d'observations de la classe `yes`)
- Application des attaques uniquement sur l'ensemble d'entraînement
- Expérimentation avec quatre taux : 1 %, 5 %, 10 % et 20 %
- Réalisation de 16 expériences au total
- Vérification du nombre d'observations modifiées ou ajoutées
- Vérification de la préservation des données originales
- Conservation des ensembles de validation et de test propres
- Création de tests unitaires pour les quatre attaques
- Enregistrement des résultats dans `results/csv/poisoning_generation.csv`

### Exécution du livrable

Depuis la racine du projet :

```bash
python experiments/poisoning_experiments.py
```

Le script génère les quatre attaques avec différents taux d'empoisonnement et enregistre les résultats dans un fichier CSV.

Les ensembles de validation et de test restent intacts pour les évaluations ultérieures.

## Semaine 4 — Évaluation de l'impact du Data Poisoning

L'objectif de la semaine 4 est de mesurer l'impact des attaques sur les performances des modèles d'apprentissage automatique.

### Étapes réalisées

- Entraînement des modèles Logistic Regression et Random Forest
- Évaluation des quatre attaques P1, P2, P3 et P4
- Expérimentation avec quatre taux : 1 %, 5 %, 10 % et 20 %
- Réalisation de 34 entraînements, dont 2 baselines propres
- Comparaison des performances avec Accuracy, Balanced Accuracy, Precision, Recall, F1-score et ROC-AUC
- Analyse des effets des attaques sur les deux modèles
- Génération de six graphiques comparatifs
- Enregistrement des résultats dans `results/csv/poisoning_impact.csv`

### Exécution du livrable

Depuis la racine du projet :

```bash
python experiments/poisoning_experiments.py --mode impact
python experiments/visualization/plot_impact.py
```

Le premier script entraîne et évalue les modèles propres et empoisonnés sur l'ensemble de validation.

Le second script génère les graphiques dans `results/figures/`.

L'ensemble de test reste intact pour les évaluations finales.



## Semaine 5 — Détection statistique du Data Poisoning

### Objectif

Développer une première version d'un système de détection statistique des observations suspectes dans un jeu de données d'apprentissage automatique.

### Méthodes implémentées

- **Isolation Forest** : détection des anomalies à partir de la variable `balance`.
- **Contrôle des valeurs répétées** : recherche de valeurs élevées anormalement fréquentes.
- **Détection des doublons** : identification des observations dupliquées.

Le fichier `src/detect.py` centralise ces trois méthodes.

### Résultats expérimentaux

Les expériences utilisent le jeu de données Bank Marketing et les attaques P3 (modification de caractéristiques) et P4 (injection de doublons).

| Attaque | Méthode | Precision | Recall | F1-score |
|---|---|---:|---:|---:|
| P3 à 10 % | Isolation Forest, contamination 5 % | 0,0000 | 0,0000 | 0,0000 |
| P3 à 10 % | Valeurs élevées répétées | 0,9994 | 1,0000 | 0,9997 |
| P4 à 10 % | Détection des doublons | 1,0000 | 1,0000 | 1,0000 |

### Analyse des scores

L'analyse des distributions de scores montre que les observations empoisonnées par P3 ne franchissent pas le seuil de décision d'Isolation Forest à 10 % d'empoisonnement et 5 % de contamination.

Les performances dépendent donc du type d'attaque et du seuil utilisé.

### Limites

- Les expériences utilisent principalement la graine aléatoire 42.
- Isolation Forest est appliqué uniquement à la variable `balance`.
- La détection des valeurs répétées utilise une référence propre et une connaissance de la caractéristique attaquée.
- La détection des doublons est évaluée sur une attaque simulée qui ajoute des copies exactes.
- Les résultats ne garantissent pas une performance équivalente sur des attaques inconnues.

### Fichiers principaux

- `src/detect.py` : interface de détection statistique.
- `src/detection_features.py` : Isolation Forest.
- `src/detection_repeated_values.py` : contrôle des valeurs élevées répétées.
- `src/detection_duplicates.py` : détection des doublons.
- `experiments/visualization/plot_detection_week5.py` : génération des graphiques.

### Reproduire les tests

```powershell
python experiments/tests/test_detect_v1.py
python experiments/tests/test_detect_p4.py
python experiments/complementary/detection_p3_fixed.py
python experiments/visualization/plot_detection_week5.py
```

### Graphiques

Les figures sont enregistrées dans `results/figures/` :

- `week5_isolation_fixed.png`
- `week5_comparison_p3.png`
- `week5_score_distribution.png`

**Livrable :** `detect.py` version 1, métriques de détection et analyse des distributions de scores.

LOF n'a pas été ajouté, car il est facultatif dans le plan initial.



## Semaine 6 — Détection basée sur les modèles

### Objectif

Détecter les observations potentiellement empoisonnées en analysant les probabilités prédites par un modèle de machine learning.

### Méthodes implémentées

- **Probabilités out-of-fold** : validation croisée stratifiée à cinq plis avec régression logistique.
- **Score de cohérence label/prédiction** : score de suspicion calculé à partir de la probabilité attribuée à l'étiquette observée.
- **Cleanlab** : identification des observations présentant des erreurs potentielles d'étiquetage.

### Expériences

Les deux détecteurs ont été comparés sur les attaques P1 (random label flipping) et P2 (targeted label flipping), aux taux de 1 %, 5 %, 10 % et 20 %.

### Résultats — F1-score

| Attaque | Taux | Cleanlab | Cohérence |
|---|---:|---:|---:|
| P1 | 1 % | 0,2681 | 0,1546 |
| P1 | 5 % | 0,6150 | 0,4755 |
| P1 | 10 % | 0,7396 | 0,6444 |
| P1 | 20 % | 0,7902 | 0,7829 |
| P2 | 1 % | 0,0185 | 0,0082 |
| P2 | 5 % | 0,0717 | 0,0337 |
| P2 | 10 % | 0,1368 | 0,0671 |
| P2 | 20 % | 0,1652 | 0,0907 |

Le tableau complet contenant Precision, Recall, F1 et Average Precision est disponible dans `results/csv/week6_model_comparison.csv`.

### Observations

Cleanlab obtient un meilleur F1-score dans les huit configurations étudiées. L'attaque ciblée P2 est plus difficile à détecter que P1.

Les deux méthodes obtiennent la même Average Precision, car les scores continus utilisés produisent le même classement des observations.

### Limites

Les expériences utilisent principalement une seule graine aléatoire (42), une régression logistique et un seuil de cohérence fixé à 0,50. Les résultats concernent des attaques simulées.

### Fichiers principaux

- `src/detection.py`
- `experiments/complementary/compare_model_detectors.py`
- `experiments/tests/test_inconsistency.py`
- `experiments/visualization/plot_week6.py`
- `results/csv/week6_model_comparison.csv`

### Graphiques

- `results/figures/week6_f1_comparison.png`
- `results/figures/week6_ap_comparison.png`
- `results/figures/week6_precision_recall.png`

### Reproduction

```powershell
python experiments/tests/test_inconsistency.py
python experiments/complementary/compare_model_detectors.py
python experiments/visualization/plot_week6.py
```

**Livrable :** tableau comparatif des détecteurs avec Precision, Recall, F1 et Average Precision (AP, résumé de la courbe précision-rappel).

## Semaine 7 — Nettoyage et mitigation (P1/P2)

### Protocole

Comparaison **Clean / Poisoned / Cleaned** pour LogisticRegression et RandomForest, sur les attaques P1 et P2 aux taux de 1 %, 5 %, 10 % et 20 %. Split stratifié 70/15/15, graine 42 : train 31 647, validation 6 782 et test 6 782. Le même test propre est utilisé pour les 48 lignes de résultats.

Le détecteur commun est une régression logistique OOF à cinq plis, prétraitement ajusté dans chaque pli. Score : `1 - P(étiquette observée)` ; suppression si score **strictement supérieur à 0,50**. Le seuil reste fixe, sans optimisation sur la vérité de l'attaque, la validation ou le test. La validation est réservée et inutilisée. Les étiquettes conservées ne sont pas corrigées.

**Attention aux taux :** P1 porte sur tout le train ; P2 porte uniquement sur les 3 702 étiquettes propres `yes` du train. Ainsi, P2 à 20 % modifie 740 étiquettes, soit environ 2,338 % de tout le train. Le CSV fournit aussi le taux effectif.

### Résultats

| Attaque | Taux nominal | Modèle | Clean | Poisoned | Cleaned | Gain Cleaned − Poisoned |
|---|---|---|---|---|---|---|
| P1 | 1% | LogisticRegression | 0,4534 | 0,4443 | 0,4467 | 0,0024 |
| P1 | 1% | RandomForest | 0,4750 | 0,4841 | 0,4264 | -0,0577 |
| P1 | 5% | LogisticRegression | 0,4534 | 0,4349 | 0,4325 | -0,0024 |
| P1 | 5% | RandomForest | 0,4750 | 0,4711 | 0,4095 | -0,0616 |
| P1 | 10% | LogisticRegression | 0,4534 | 0,4255 | 0,4094 | -0,0161 |
| P1 | 10% | RandomForest | 0,4750 | 0,4852 | 0,3878 | -0,0974 |
| P1 | 20% | LogisticRegression | 0,4534 | 0,3822 | 0,3774 | -0,0049 |
| P1 | 20% | RandomForest | 0,4750 | 0,4710 | 0,3653 | -0,1057 |
| P2 | 1% | LogisticRegression | 0,4534 | 0,4439 | 0,4365 | -0,0074 |
| P2 | 1% | RandomForest | 0,4750 | 0,4709 | 0,4278 | -0,0430 |
| P2 | 5% | LogisticRegression | 0,4534 | 0,4292 | 0,4289 | -0,0002 |
| P2 | 5% | RandomForest | 0,4750 | 0,4609 | 0,4158 | -0,0451 |
| P2 | 10% | LogisticRegression | 0,4534 | 0,4143 | 0,4035 | -0,0108 |
| P2 | 10% | RandomForest | 0,4750 | 0,4035 | 0,3732 | -0,0303 |
| P2 | 20% | LogisticRegression | 0,4534 | 0,3402 | 0,3317 | -0,0085 |
| P2 | 20% | RandomForest | 0,4750 | 0,3491 | 0,2930 | -0,0560 |

**Le nettoyage diminue le F1 dans 15 comparaisons sur 16.** Le seul gain est faible : LogisticRegression, P1 à 1 % (0,4443 → 0,4466), sans démonstration de significativité. Pour RandomForest, la ROC-AUC diminue dans les huit configurations. Le bilan est donc généralement défavorable au nettoyage par suppression au seuil 0,50.

Les faux positifs sont nombreux : pour P1 à 10 %, 2 841 lignes empoisonnées sont retirées, mais aussi 2 812 lignes propres. Pour P2 à 20 %, seules 161 des 740 lignes empoisonnées sont retirées, contre 2 648 lignes propres. Un bon rappel de détection ne garantit pas une récupération des performances.

### Livrables

- `experiments/complementary/mitigation_week7.py`, `test_mitigation_week7.py`, `check_week7_results.py`, `plot_mitigation_week7.py`.
- `results/csv/week7_full_comparison.csv` : 48 évaluations, Accuracy, Balanced Accuracy, Precision, Recall, F1, ROC-AUC et différences par rapport à Clean et Poisoned.
- `results/csv/week7_full_detection.csv` : huit bilans de détection.
- `results/csv/week7_full_train_audit.csv` et `week7_full_splits.csv` : décisions par observation/configuration et ensembles réservés.
- `results/csv/week7_full_manifest.json` : versions, paramètres et empreinte du dataset.
- `results/figures/week7_full_f1_comparison.png`, `week7_full_roc_auc_comparison.png`, `week7_full_detection.png`, `week7_full_removals.png`.

Les fichiers de la première expérience P1 à 10 % sont conservés : `experiments/mitigation_experiments.py`, `test_mitigation_experiments.py`, `plot_week7.py`, `results/csv/week7_p1_10_*.csv`, et les trois graphiques initiaux.

### Reproduction

Depuis la racine du projet, environnement virtuel activé :

```powershell
python -B experiments/tests/test_mitigation.py
python -B -m unittest discover -s experiments -p 'test_mitigation*.py'
python -B experiments/complementary/mitigation_week7.py
python -B experiments/validation/check_week7_results.py --reference results/csv/week7_p1_10_comparison.csv
python -B experiments/visualization/plot_mitigation_week7.py
```

Les quatre tests unittest, le test de mitigation existant et les tests existants des attaques ont réussi. Les exports réels ont été vérifiés ; P1 à 10 % reproduit les métriques de la première expérience. Les nouveaux graphiques ont été inspectés visuellement.

### Limites

Une seule graine, un seul split, un seuil fixe et un détecteur LR commun. Pas d'estimation de variabilité ni de conclusion de significativité. P3/P4 et le masque Cleanlab ne sont pas évalués dans cette matrice P1/P2. Ces extensions et une comparaison de seuils sur validation seraient des expériences distinctes ; le test actuel ne doit pas servir à les optimiser. Les variables existantes, dont `duration`, et le split aléatoire sont conservés pour la continuité expérimentale ; ces résultats ne valident pas un système bancaire en production.

## Semaine 8 — Expériences finales

Le protocole Bank Marketing a été relancé sur les seeds **42, 7 et 2026**, avec P1 à P4 aux taux de 1 %, 5 %, 10 % et 20 %. Le split, les attaques, l'OOF, les modèles et Isolation Forest reçoivent explicitement la seed courante. Les paramètres et seuils sont fixés avant calcul.

- **240 évaluations** : Clean/Poisoned pour P1–P4, et Cleaned pour P1/P2 selon le protocole de semaine 7.
- **84 bilans de détection** : Inconsistency/Cleanlab pour P1/P2, IsolationForest/RepeatedBalance pour P3, Duplicates pour P4.
- Même test propre entre scénarios à l'intérieur de chaque seed ; validation réservée et inutilisée. Les splits changent entre seeds.
- Moyennes et écarts-types entre trois seeds, sans interprétation comme intervalles de confiance. Différences Cleaned − Poisoned calculées par seed.
- Neuf figures définitives en PNG et PDF, audits complets et analyse descriptive des faux positifs/faux négatifs.

**Conclusion principale :** le nettoyage au seuil fixe 0,50 diminue le F1 dans 46 des 48 comparaisons appariées. Le gain moyen est négatif dans les 16 configurations modèle/attaque/taux. À 10 % nominal, Inconsistency signale environ 69 % des lignes propres `yes` sur P1 et 72 % sur P2, tout en manquant beaucoup d'inversions issues de `yes`. Une détection partielle des attaques ne suffit donc pas à garantir une récupération après suppression.

Pour P3 à 10 %, Isolation Forest manque toutes les lignes empoisonnées sur les trois seeds ; RepeatedBalance obtient un rappel de 1 avec quelques faux positifs. Duplicates détecte parfaitement les copies exactes P4 dans cette simulation. Cleanlab réduit les faux positifs sur P1/P2, mais son masque n'est pas évalué comme stratégie de réentraînement.

### Résultats et intégrité

- `results/final/week8/performance_all_seeds.csv` et `performance_summary.csv`.
- `results/final/week8/detection_all_seeds.csv` et `detection_summary.csv`.
- `results/final/week8/detection_audit_seed_*.csv.gz`, `test_predictions_seed_*.csv.gz`, `splits_seed_*.csv`.
- `results/final/week8/error_subgroups.csv`, `error_subgroups_pooled.csv`, `error_examples.csv`, `score_histograms.csv`.
- `results/final/week8/figures/` : neuf figures en PNG et PDF.
- `protocol.json`, `run_manifest.json`, `validation.json`, `reproducibility_checks.csv`, `test_validation.log`, `figure_review.json`, `FROZEN.json` dans le même dossier final.

Les huit tests et les vérifications complètes réussissent. La seed 42 reproduit les métriques antérieures des semaines 5–7. Le gel par SHA-256 détecte les modifications ; il ne remplace pas une sauvegarde ni des permissions Windows en lecture seule.

```powershell
python -B experiments/freeze_final_results.py --verify
python -B -m unittest discover -s experiments -p 'test_final*.py'
```

Pour recalculer dans un nouveau dossier vide, sans remplacer l'instantané final :

```powershell
python -B experiments/final_experiments.py --output-dir results/replays/week8
python -B experiments/check_final_results.py --result-dir results/replays/week8
python -B experiments/analyze_final_errors.py --result-dir results/replays/week8
python -B experiments/plot_final_results.py --result-dir results/replays/week8
```

Fashion-MNIST reste une extension facultative séparée, non incluse dans ce gel. Le cœur Bank Marketing est terminé. Les seeds proviennent du même dataset ; les résultats restent descriptifs. La référence propre utilisée par RepeatedBalance et les copies exactes P4 sont des hypothèses favorables qui limitent la généralisation.



## Organisation des experiences

Les scripts principaux restent dans `experiments/`.

- `complementary/` : experiences complementaires.
- `visualization/` : production des graphiques.
- `validation/` : verification des resultats.
- `tests/` : tests experimentaux.

Les scripts finaux proteges par SHA-256 restent
a leur emplacement initial afin de conserver
la reproductibilite de la semaine 8.

Les resultats temporaires dans `results/replays/`
ne sont pas suivis par Git.

Tests de mitigation :

```bash
python -B -m unittest discover -s experiments/tests -p "test_mitigation*.py" -v
```

Verification de la semaine 7 :

```bash
python -B experiments/validation/check_week7_results.py
```

Verification de la semaine 8 :

```bash
python -B experiments/check_final_results.py
python -B experiments/freeze_final_results.py --verify
```
