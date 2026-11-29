# Semaine 8 — Expériences finales Bank Marketing

## État du livrable

Le cœur Bank Marketing est calculé et vérifié : **240 évaluations de modèles**, **84 bilans de détection**, trois seeds (**42, 7, 2026**), quatre attaques (**P1 à P4**) et quatre taux nominaux (**1 %, 5 %, 10 %, 20 %**). Neuf figures définitives sont fournies en PNG et PDF, avec une analyse des faux positifs et faux négatifs.

`results/final/week8/FROZEN.json` contient les empreintes SHA-256 des résultats, du protocole, des figures, de la documentation et du code utilisé. Le statut final est confirmé uniquement par la présence de ce fichier et une vérification réussie. Le gel est un contrôle d'intégrité ; il ne rend pas les fichiers physiquement non modifiables sous Windows.

## Protocole fixé avant les calculs

Chaque seed s'applique explicitement au split stratifié 70/15/15, aux attaques, à la validation croisée et aux modèles. Les paramètres des modèles existants sont conservés, avec remplacement explicite de `random_state` par la seed courante. Isolation Forest utilise aussi la seed courante ; Cleanlab est exécuté sur un seul processus pour limiter les variations d'exécution, sans changer sa règle de décision.

Pour chaque seed : 31 647 lignes de train, 6 782 de validation et 6 782 de test. Les scénarios et attaques partagent exactement le même test propre **à l'intérieur d'une seed**. Les splits changent entre seeds : la variabilité mesurée combine donc le split, l'attaque, les plis OOF et le modèle, sans isoler leur effet individuel. Les seeds ne constituent pas trois datasets indépendants.

Les paramètres sont enregistrés dans `protocol.json` avant le premier ajustement :

- **P1** : inversion aléatoire d'un pourcentage des étiquettes de tout le train.
- **P2** : inversion `yes → no` d'un pourcentage des seuls `yes` propres du train. P2 à 20 % inverse 740 étiquettes, environ 2,338 % du train ; les budgets P1 et P2 ne sont pas directement équivalents.
- **P3** : modification de `balance` vers une valeur élevée fondée sur le quantile 0,99 du train propre ; détecteurs Isolation Forest sur `balance` et valeurs élevées répétées.
- **P4** : injection de copies exactes d'observations `yes`, en proportion du nombre de lignes du train original. Les identifiants des sources sont conservés dans l'audit. Le taux effectif du CSV est rapporté au train original ; la fraction injectée dans le train augmenté est `n_injected / n_train_augmented`.
- **P1/P2, détecteurs** : régression logistique avec probabilités OOF à cinq plis stratifiés, prétraitement ajusté dans chaque pli ; incohérence `1 − P(étiquette observée)` au seuil **strict > 0,50**, et masque Cleanlab avec ses paramètres par défaut.
- **P3, détecteurs** : contamination Isolation Forest fixée à **5 %**, jamais ajustée au taux simulé ; fréquence minimale des valeurs répétées fixée à **20**.
- **P4, détecteur** : doublons exacts des caractéristiques et de l'étiquette, première occurrence conservée.

Le nettoyage downstream reprend exactement la semaine 7 : **P1/P2 uniquement**, suppression par incohérence OOF au seuil fixe 0,50, sans correction des étiquettes restantes. Les détecteurs Cleanlab, P3 et P4 sont réévalués pour leur précision de détection ; leurs masques ne servent pas ici à de nouveaux scénarios de nettoyage. Cela évite de changer le protocole en fonction des résultats observés.

Les deux modèles propres sont ajustés une fois par seed, puis leurs métriques sont réutilisées entre configurations. Les lignes Clean répétées ne sont pas des réplications indépendantes. L'ensemble du calcul contient 150 ajustements de modèles évalués sur test, 120 ajustements OOF du détecteur LR et 12 ajustements Isolation Forest.

La validation reste réservée et inutilisée. Aucun seuil ou hyperparamètre n'a été sélectionné à partir du test ou du masque réel d'attaque. Le train propre n'est fourni au détecteur RepeatedBalance que comme référence explicitement supposée disponible, comme en semaine 5 : il s'agit d'une hypothèse forte, pas d'une propriété générale d'un déploiement réel.

## Métriques et lecture des incertitudes

Accuracy, Balanced Accuracy, Precision, Recall, F1 et ROC-AUC sont calculés sur le test propre, classe positive `yes`. Les tableaux présentent la moyenne et l'écart-type d'échantillon entre trois seeds. Ce ne sont pas des intervalles de confiance. Les écarts Cleaned − Poisoned sont calculés **à l'intérieur de chaque seed**, puis agrégés.

Pour la détection sur train, la classe positive signifie « ligne réellement empoisonnée/injectée ». AP est fournie uniquement lorsqu'un score continu existe. RepeatedBalance et Duplicates produisent uniquement une décision binaire ; leur AP est laissée vide. Cleanlab et Inconsistency partagent ici le classement continu de la self-confidence, donc la même AP malgré des masques différents.

## Nettoyage P1/P2 — F1 sur le test propre

| Attaque | Taux | Modèle | F1 Clean | F1 Poisoned | F1 Cleaned | Δ F1 apparié |
|---|---|---|---|---|---|---|
| P1 | 1% | LogisticRegression | 0,4428 ± 0,0145 | 0,4385 ± 0,0121 | 0,4306 ± 0,0163 | -0,0079 ± 0,0093 |
| P1 | 1% | RandomForest | 0,4842 ± 0,0154 | 0,4921 ± 0,0248 | 0,4228 ± 0,0033 | -0,0693 ± 0,0268 |
| P1 | 5% | LogisticRegression | 0,4428 ± 0,0145 | 0,4282 ± 0,0126 | 0,4204 ± 0,0156 | -0,0078 ± 0,0047 |
| P1 | 5% | RandomForest | 0,4842 ± 0,0154 | 0,4791 ± 0,0267 | 0,4049 ± 0,0156 | -0,0742 ± 0,0153 |
| P1 | 10% | LogisticRegression | 0,4428 ± 0,0145 | 0,4185 ± 0,0182 | 0,4099 ± 0,0146 | -0,0087 ± 0,0069 |
| P1 | 10% | RandomForest | 0,4842 ± 0,0154 | 0,5010 ± 0,0299 | 0,3971 ± 0,0163 | -0,1039 ± 0,0137 |
| P1 | 20% | LogisticRegression | 0,4428 ± 0,0145 | 0,4019 ± 0,0242 | 0,3984 ± 0,0257 | -0,0034 ± 0,0015 |
| P1 | 20% | RandomForest | 0,4842 ± 0,0154 | 0,4773 ± 0,0248 | 0,3792 ± 0,0158 | -0,0981 ± 0,0154 |
| P2 | 1% | LogisticRegression | 0,4428 ± 0,0145 | 0,4368 ± 0,0099 | 0,4324 ± 0,0037 | -0,0044 ± 0,0070 |
| P2 | 1% | RandomForest | 0,4842 ± 0,0154 | 0,4779 ± 0,0204 | 0,4249 ± 0,0028 | -0,0530 ± 0,0201 |
| P2 | 5% | LogisticRegression | 0,4428 ± 0,0145 | 0,4204 ± 0,0085 | 0,4137 ± 0,0133 | -0,0066 ± 0,0058 |
| P2 | 5% | RandomForest | 0,4842 ± 0,0154 | 0,4606 ± 0,0298 | 0,4018 ± 0,0125 | -0,0588 ± 0,0292 |
| P2 | 10% | LogisticRegression | 0,4428 ± 0,0145 | 0,3951 ± 0,0181 | 0,3850 ± 0,0161 | -0,0101 ± 0,0056 |
| P2 | 10% | RandomForest | 0,4842 ± 0,0154 | 0,4058 ± 0,0303 | 0,3623 ± 0,0169 | -0,0436 ± 0,0199 |
| P2 | 20% | LogisticRegression | 0,4428 ± 0,0145 | 0,3246 ± 0,0137 | 0,3137 ± 0,0163 | -0,0109 ± 0,0032 |
| P2 | 20% | RandomForest | 0,4842 ± 0,0154 | 0,3280 ± 0,0186 | 0,2817 ± 0,0098 | -0,0464 ± 0,0093 |

Le F1 augmente après nettoyage dans seulement **2 des 48 comparaisons appariées** (16 configurations modèle/attaque/taux × 3 seeds), et diminue dans les 46 autres. Ces gains ponctuels ne prouvent pas une amélioration significative. En moyenne sur les seeds, le gain F1 Cleaned − Poisoned est négatif dans les 16 configurations. La dégradation est particulièrement marquée pour RandomForest.

L'observation principale de la semaine 7 reste donc valable après répétition : **supprimer les lignes suspectes avec ce seuil ne récupère généralement pas les performances**. La ROC-AUC de LogisticRegression présente parfois de petits gains, alors que celle de RandomForest se dégrade ; l'interprétation doit préciser la métrique.

## Impact P3/P4 sur le test propre

| Attaque | Taux | Modèle | F1 Poisoned | ROC-AUC Poisoned | Δ F1 vs Clean |
|---|---|---|---|---|---|
| P3 | 1% | LogisticRegression | 0,4419 ± 0,0136 | 0,9077 ± 0,0056 | -0,0008 ± 0,0015 |
| P3 | 1% | RandomForest | 0,4879 ± 0,0280 | 0,9278 ± 0,0060 | 0,0037 ± 0,0135 |
| P3 | 5% | LogisticRegression | 0,4407 ± 0,0125 | 0,9076 ± 0,0056 | -0,0021 ± 0,0026 |
| P3 | 5% | RandomForest | 0,4911 ± 0,0170 | 0,9271 ± 0,0047 | 0,0069 ± 0,0017 |
| P3 | 10% | LogisticRegression | 0,4412 ± 0,0126 | 0,9076 ± 0,0056 | -0,0016 ± 0,0030 |
| P3 | 10% | RandomForest | 0,4922 ± 0,0294 | 0,9261 ± 0,0059 | 0,0080 ± 0,0152 |
| P3 | 20% | LogisticRegression | 0,4418 ± 0,0123 | 0,9076 ± 0,0056 | -0,0010 ± 0,0030 |
| P3 | 20% | RandomForest | 0,4908 ± 0,0229 | 0,9271 ± 0,0058 | 0,0065 ± 0,0130 |
| P4 | 1% | LogisticRegression | 0,4613 ± 0,0087 | 0,9079 ± 0,0057 | 0,0186 ± 0,0058 |
| P4 | 1% | RandomForest | 0,4953 ± 0,0178 | 0,9264 ± 0,0038 | 0,0110 ± 0,0105 |
| P4 | 5% | LogisticRegression | 0,5151 ± 0,0093 | 0,9087 ± 0,0057 | 0,0723 ± 0,0153 |
| P4 | 5% | RandomForest | 0,5164 ± 0,0219 | 0,9276 ± 0,0061 | 0,0322 ± 0,0066 |
| P4 | 10% | LogisticRegression | 0,5518 ± 0,0131 | 0,9089 ± 0,0058 | 0,1090 ± 0,0201 |
| P4 | 10% | RandomForest | 0,5349 ± 0,0214 | 0,9281 ± 0,0061 | 0,0507 ± 0,0084 |
| P4 | 20% | LogisticRegression | 0,5790 ± 0,0195 | 0,9095 ± 0,0058 | 0,1362 ± 0,0273 |
| P4 | 20% | RandomForest | 0,5468 ± 0,0183 | 0,9289 ± 0,0056 | 0,0625 ± 0,0042 |

P3 affecte peu le F1 dans ces conditions et P4 peut augmenter le F1 tout en modifiant le compromis Precision/Recall. Une attaque simulée ne garantit pas une baisse de toutes les métriques. Le code conserve les résultats obtenus, sans sélectionner a posteriori une configuration plus favorable à une conclusion.

## Détection à 10 % nominal

| Attaque à 10 % nominal | Détecteur | Précision | Rappel | F1 | FP moyens | FN moyens |
|---|---|---|---|---|---|---|
| P1 | Inconsistency | 0,5024 ± 0,0016 | 0,8967 ± 0,0019 | 0,6440 ± 0,0018 | 2811,3 | 327,0 |
| P1 | Cleanlab | 0,6926 ± 0,0100 | 0,7737 ± 0,0080 | 0,7309 ± 0,0076 | 1087,0 | 716,3 |
| P2 | Inconsistency | 0,0365 ± 0,0011 | 0,2982 ± 0,0095 | 0,0650 ± 0,0020 | 2914,3 | 259,7 |
| P2 | Cleanlab | 0,0840 ± 0,0039 | 0,2982 ± 0,0095 | 0,1311 ± 0,0056 | 1203,7 | 259,7 |
| P3 | IsolationForest | 0,0000 ± 0,0000 | 0,0000 ± 0,0000 | 0,0000 ± 0,0000 | 1570,0 | 3165,0 |
| P3 | RepeatedBalance | 0,9995 ± 0,0005 | 1,0000 ± 0,0000 | 0,9997 ± 0,0002 | 1,7 | 0,0 |
| P4 | Duplicates | 1,0000 ± 0,0000 | 1,0000 ± 0,0000 | 1,0000 ± 0,0000 | 0,0 | 0,0 |

Cleanlab produit moins de faux positifs qu'Inconsistency sur P1/P2 et un meilleur F1 de détection. Cela ne démontre pas qu'un nettoyage par Cleanlab améliorerait les modèles : cette comparaison de réentraînement n'est pas réalisée ici.

Isolation Forest manque toutes les lignes P3 modifiées à 10 % dans les trois seeds. Les valeurs d'attaque, devenues répétées, ne sont pas classées comme suffisamment isolées au seuil induit par 5 % de contamination. Le détecteur de valeurs répétées atteint au contraire un rappel de 1, avec quelques faux positifs. Il bénéficie de la connaissance de la variable attaquée et de la référence propre.

La détection des doublons P4 est parfaite dans ces expériences parce que les copies injectées sont exactes et placées après leurs sources. Ce résultat ne permet pas de conclure sur des injections modifiées ou des attaques inconnues.

## Analyse des faux positifs et faux négatifs

### Deux tâches distinctes

- **Détection sur train** : FP = ligne propre signalée ; FN = ligne empoisonnée non signalée.
- **Classification sur test** : FP = vrai `no` prédit `yes` ; FN = vrai `yes` prédit `no`.

Les CSV et figures séparent ces deux tâches. Les erreurs de classification sont recalculées à partir des probabilités et prédictions sauvegardées.

### Profils selon l'étiquette propre d'origine

Pour le détecteur Inconsistency à 10 % nominal, les effectifs sont cumulés sur les trois seeds ; des observations du même dataset peuvent apparaître dans plusieurs splits. FPR = FP/(FP+TN), FNR = FN/(FN+TP), dans chaque sous-groupe. N/A signifie que le dénominateur est nul.

| Attaque | Étiquette propre | Lignes propres cumulées | Lignes empoisonnées cumulées | FPR | FNR |
|---|---|---|---|---|---|
| P1 | no | 75483 | 8352 | 2,05 % | 2,37 % |
| P1 | yes | 9963 | 1143 | 69,16 % | 68,50 % |
| P2 | no | 83835 | 0 | 1,87 % | N/A |
| P2 | yes | 9996 | 1110 | 71,80 % | 70,18 % |

Pour P1, environ **69,16 % des lignes propres yes** sont signalées, contre environ **2,05 % des lignes propres no**. Environ **68,50 % des inversions issues de yes** sont manquées, contre environ **2,37 % de celles issues de no**.

Pour P2, environ **71,80 % des lignes propres yes restantes** sont signalées, tandis qu'environ **70,18 % des lignes inversées yes → no** sont manquées. Il n'existe aucun empoisonnement d'origine `no` pour P2, donc son FNR dans ce groupe est indéfini.

Ces asymétries sont compatibles avec une préférence du détecteur pour la classe majoritaire `no` : il peut juger suspects des `yes` légitimes et accepter des `no` issus d'une inversion. Il s'agit d'une explication descriptive, pas d'une preuve causale isolée. La suppression réduit et sélectionne le train ; elle n'est pas équivalente à rétablir les bonnes étiquettes.

Les CSV `error_subgroups.csv` et `error_subgroups_pooled.csv` détaillent aussi l'âge, des tranches de balance, le métier, l'éducation, le crédit immobilier et le prêt personnel. Les taux doivent être lus avec leurs dénominateurs ; les petits groupes peuvent présenter des valeurs instables. Aucune sélection de seuil n'est effectuée à partir de ces sous-groupes.

### Exemples traçables, seed 42, taux 10 %

| Attaque | Détecteur | Erreur | ID source | Label propre | Label observé | Âge | Balance | Score |
|---|---|---|---|---|---|---|---|---|
| P1 | Inconsistency | FP | 29182 | no | no | 40 | 543 | 0,9981 |
| P1 | Inconsistency | FN | 24148 | no | yes | 59 | 6573 | 0,0002 |
| P2 | Cleanlab | FN | 43749 | yes | no | 29 | 1070 | 0,0114 |
| P3 | IsolationForest | FN | 10119 | no | no | 51 | 13156 | 0,5082 |
| P3 | RepeatedBalance | FP | 33061 | no | no | 38 | 13156 | — |

`error_examples.csv` contient **605 exemples**, au maximum cinq FP et cinq FN par seed/configuration/détecteur. Pour les scores continus, les FP les plus suspects et les FN les moins suspects sont conservés ; les égalités et détecteurs binaires sont ordonnés par identifiant de ligne. Cette sélection est déterministe et illustrative, pas représentative de la fréquence des erreurs. Les audits complets restent disponibles.

## Vérifications effectuées

- Huit tests unitaires/intégration réussis : propagation des seeds, distinction des splits, exclusion OOF, répétition OOF déterministe sur données synthétiques, traçabilité P4, budget P2, isolation des ensembles réservés, exports et types d'erreurs.
- Vérification des **2 692 524 décisions auditées** et **1 627 680 prédictions de test enregistrées**, réparties par seed/configuration. Les fichiers compressés gzip sont des CSV, pas des modèles sérialisés.
- Réexécution des attaques pour contrôler les étiquettes, caractéristiques P3, identifiants sources des copies et masques réels ; vérification des splits et des étiquettes propres.
- Recalcul de toutes les métriques sur les prédictions du test, des matrices de détection, de l'AP, des résumés et des différences appariées.
- La seed 42 reproduit les métriques de semaine 7, les détecteurs de semaine 6 et Isolation Forest à contamination fixe de semaine 5, à une tolérance absolue de 1e-12. Les détails sont dans `reproducibility_checks.csv`.
- Vérification des totaux et dénominateurs des sous-groupes, exemples FP/FN et histogrammes avant gel.
- Neuf figures inspectées visuellement, chacune livrée en PNG et PDF.
- Empreinte du dataset, versions des bibliothèques et empreintes du code conservées. Aucun fichier source existant n'est modifié.

## Figures définitives

Chaque nom ci-dessous existe en `.png` et `.pdf` dans `results/final/week8/figures/` :

1. `final_f1_performance` : comparaison P1–P4, modèles et scénarios.
2. `final_roc_auc_performance` : même comparaison pour la ROC-AUC.
3. `final_cleaning_gain` : différences F1 appariées Cleaned − Poisoned.
4. `final_detection_f1` : F1 des détecteurs pour les quatre attaques.
5. `final_label_precision_recall` : compromis Precision/Recall sur P1/P2.
6. `final_detection_confusions_10pct` : erreurs de détection, effectifs cumulés à 10 % nominal.
7. `final_score_distributions_10pct` : distributions des scores, normalisées par groupe.
8. `final_label_error_profiles_10pct` : FPR/FNR selon l'étiquette propre.
9. `final_test_errors_10pct` : FP/FN de classification sur test, distincts des erreurs de détection.

## Limites et statut Fashion-MNIST

Trois seeds apportent un contrôle de sensibilité limité, pas une validation statistique exhaustive. Tous les splits proviennent du même dataset. Les résultats du test ont été consultés durant le projet ; ils ne constituent pas une évaluation confirmatoire sur un nouveau dataset jamais observé. Aucun choix du protocole final n'a été optimisé sur ces résultats.

Le split aléatoire et les variables existantes, dont `duration`, sont conservés pour la continuité du projet. Cela ne valide pas un outil bancaire en production, ni un usage avant l'appel, ni une généralisation temporelle. Les attaques sont simulées et les détecteurs spécialisés P3/P4 bénéficient d'hypothèses favorables.

**Fashion-MNIST n'est pas inclus dans ces résultats finaux.** L'extension reste facultative et séparée : le dataset n'est pas présent localement et aucun téléchargement n'a été lancé. Le cœur Bank Marketing est prioritaire et entièrement documenté ; une extension future nécessitera son propre protocole, sans modifier cet instantané.

## Reproduction sans écraser les résultats figés

Avec l'environnement virtuel activé, depuis la racine du projet :

```powershell
python -B experiments/freeze_final_results.py --verify
python -B -m unittest discover -s experiments -p 'test_final*.py'
python -B experiments/final_experiments.py --output-dir results/replays/week8
python -B experiments/check_final_results.py --result-dir results/replays/week8
python -B experiments/analyze_final_errors.py --result-dir results/replays/week8
python -B experiments/plot_final_results.py --result-dir results/replays/week8
```

Le dossier de recalcul doit être vide ; le script refuse de remplacer des résultats existants. La vérification du gel ne relance pas les modèles. Les checks complets et l'analyse sont exécutés sur un dossier de travail ou de rejeu avant gel ; ne pas les utiliser pour réécrire l'instantané final.

Les nouveaux scripts sont dans `experiments/`, les résultats dans `results/final/week8/`, ces notes dans `notes/semaine8.md`. Les semaines précédentes et leurs résultats sont conservés. Aucun commit ni push effectué.
