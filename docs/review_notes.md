# Notes de relecture croisée

| Lot | Document relu | Constat | Statut |
|-----|---------------|---------|--------|
| 1 | README.md | Gabarit sans instructions d'installation : environnement, téléchargement des 3 fichiers Kaggle, lancement de `pytest`. | à compléter par Ikram |
| 1 | docs/ | La charte Git (branches, commits, Pull Request) n'existe pas dans le dépôt. | à ajouter par Ikram |
| 1 | src/config.py, src/data/loader.py | Le code cite la décision D-07, absente du dépôt. Les décisions d'Ikram sont maintenant dans docs/decision_log.md. | à valider par Ikram |
| 1 | requirements.txt | Installation depuis zéro (Python 3.12) et 51 tests au vert. | OK |
| 2 | notebooks/01_data_understanding.ipynb | Intégrité vérifiée : 1460 lignes, 81 colonnes, aucun doublon, cible sans manquant. | OK |
| 2 | notebooks/01_data_understanding.ipynb | Le CSV est lu avec la lecture par défaut de pandas. MasVnrType est annoncé à 872 manquants au lieu de 8 : les 864 autres sont la modalité « None ». | à corriger par Ikram |
| 2 | notebooks/01_data_understanding.ipynb | L'interprétation de MasVnrArea (« pas de placage ») est à nuancer : les 8 lignes sont de vrais manquants. | à corriger par Ikram |
| 2 | notebooks/01_data_understanding.ipynb | Chemins recalculés dans le notebook au lieu de src/config.py ; une sortie affiche un chemin personnel. | à corriger par Ikram |
| 2 | notebooks/01_data_understanding.ipynb | Les variables sont classées selon leur type pandas (38 colonnes numériques dont Id, SalePrice et MSSubClass). Le classement par signification est dans docs/data_dictionary.csv. | à discuter |
| 2 | notebooks/01_data_understanding.ipynb | Les contrôles temporels n'ont pas repéré la ligne où YearRemodAdd est postérieure à YrSold (Id 524). | à ajouter |
| 3 | notebooks/02_eda_distributions.ipynb | Pas de diagramme Q-Q de la cible : le seul Q-Q est dans le notebook 05, pour les résidus. | à ajouter par Ikram |
| 3 | notebooks/02 et 03 | Le CSV est lu par défaut, avec un chemin écrit en dur. | à corriger par Ikram |
| 3 | notebooks/03_eda_relations.ipynb | Les aberrations Id 524 et 1299 sont conservées « faute d'explication ». Ce sont deux ventes New / Partial, ce qui est consigné dans D-07. | à ajouter au notebook |
| 4 | notebooks/04_preprocessing_feature_engineering.ipynb | HasPool repose sur 7 maisons (0,5 %) : l'effet sur le prix n'est pas démontrable. | à discuter |
| 4 | notebooks/04_preprocessing_feature_engineering.ipynb | IsRemodeled (corrélation de −0,02) : les maisons rénovées sont plus anciennes (âge médian de 52,5 ans contre 29), l'indicateur seul est confondu avec l'âge. | à discuter |
| 4 | notebooks/04_preprocessing_feature_engineering.ipynb | La section 3.1 (stratégie catégorielle) est cohérente avec 03b et 04b ; le notebook s'exécute de bout en bout. | OK |
| 4 | notebooks/05_modeling_baselines.ipynb | La validation de 20 % sert à choisir et à juger les modèles. Il faut choisir avec la validation croisée sur le train et ne consulter la validation qu'à la fin. | à discuter |
| 4 | docs/ | Le protocole d'évaluation (docs/evaluation_protocol.md) n'existe pas encore. | à rédiger par Ikram |
| 4 | docs/src_structure.md | Écrit en anglais alors que les autres documents sont en français. | à harmoniser |
| 5 | src/ et tests/ | Relecture selon la grille (lisibilité, tests, duplication, documentation) : code lisible et testé, couverture de src/ de 96 % (numerical.py : 85 %). | OK |
| 5 | src/preprocessing/numerical.py, tests/test_loader.py | ruff signale un import mal trié dans ces deux fichiers. | à corriger par Ikram (`ruff check --fix`) |
| 5 | src/, tests/ | 11 fichiers ne sont pas au format ruff (une seule ligne vide entre les fonctions de test, commentaires collés au code). | à formater en une fois avec Ikram |
| 5 | tests/test_loader.py | test_remove_outliers_on_real_data_removes_exactly_two échoue quand data/raw/train.csv est absent (clone propre, CI). | à corriger par Ikram (ignorer le test si le fichier manque) |
| 5 | src/preprocessing/numerical.py | Le commentaire « provisional decision » sur MasVnrArea n'a plus lieu d'être : les 8 manquants sont sur les mêmes lignes que MasVnrType (audit 01b). | à corriger par Ikram |
| 6 | tests/test_metrics.py | 9 tests avec valeurs calculées à la main (MAE, RMSE, R², RMSE-log, prédiction parfaite, erreurs d'entrée) : le module est couvert à 100 %. | OK |
| 6 | notebooks/05_modeling_baselines.ipynb | cv_scores recopie la validation croisée de src/evaluation/cv.py, et numeric_only est marqué provisoire alors que categorical.py existe. | à mettre à jour par Ikram |
| 6 | notebooks/05 et 05b | Conditions identiques : mêmes 1458 maisons, même découpage, mêmes 5 plis, même graine, cible log1p, métriques en prix réels. | OK |
