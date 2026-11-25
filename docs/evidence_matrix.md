# Matrice de preuves

Pour chaque exigence du projet : où se trouve la preuve (fichier, commande ou capture).

| Exigence | Où est la preuve | Lot | 
|---|---|---|
| Dépôt Git reproductible (README, installation, commande unique) | README.md, requirements.txt, pytest.ini, 81 tests au vert avec `pytest` (couverture de src/ : 96 %), ruff.toml | 1, 9, 12 | 
| Chaîne de données et d'expérimentation (sources, paramètres, métriques, empreintes) | docs/data_dictionary.csv, docs/data_quality_sheet.md (SHA-256 de train.csv), docs/final_features.md, docs/model_comparison.md, runs MLflow | 2, 4, 8 | 
| Contrôles qualité et quality gate (cas accepté et cas rejeté) | src/data/loader.py, src/preprocessing/categorical.py, tests/test_loader.py, tests/test_categorical.py, docs/data_quality_rules.md | 2, 5, 9, 10 | 
| Service de prédiction (API, tests, registre, Docker, CI) | API dans src/, tests/, Dockerfile, GitHub Actions, MLflow Model Registry | 10 à 13 | 
| Observabilité (métriques, scénarios stable et dégradé, alertes) | endpoint /metrics, rapport de monitoring | 11, 14 | 
| Cycle de vie (feedback, promotion, retour arrière) | journal des prédictions, procédures de promotion et de retour arrière, captures | 10, 11, 14 | 
| Rapport final et dossier de preuves | docs/, rapport final | 14 | 
| Fonctionnalités simulées ou limitées | docs/limits.md | tous | 
