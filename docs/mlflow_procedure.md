# Procédure MLflow : lancer, retrouver, comparer une expérience

## Conventions
- **Expérience :** une seule pour le projet, « House Prices Regression » (`config.MLFLOW_EXPERIMENT`).
- **Nom d'un run :** `<modèle>__<étape>`, par exemple `ridge__baseline-replay`.
- **Étiquettes obligatoires :** `author` (prénom en minuscules), `data_version` (12 premiers caractères du SHA-256 de `train.csv`), `stage` (étape du projet).
- **Base locale :** `mlflow.db` à la racine du dépôt (non versionnée), artefacts dans `mlruns/` (non versionné). Lancer les commandes depuis la racine.

## Schéma des artefacts de chaque run
| Artefact | Contenu |
|---|---|
| `model/` | modèle complet (prétraitement + Ridge/forêt), avec signature d'entrée et de sortie et exemple d'entrée |
| `config/run_config.json` | graine, découpage, validation croisée, règle des aberrations, hyperparamètres |
| `data/feature_columns.json` | colonnes d'entrée (79) et colonnes vues par le modèle après prétraitement |
| `data/dataset_fingerprint.json` | SHA-256 de `train.csv`, nombre de lignes, tailles d'entraînement et de validation |
| `plots/residuals.png` | résidus logarithmiques selon la prédiction et diagramme Q-Q |
| `plots/permutation_importance.png` | 15 variables les plus importantes par permutation |

Métriques : `fold_rmse_log` (une valeur par pli, étape = numéro du pli), `cv_mae`, `cv_rmse`, `cv_r2`, `cv_rmse_log`, `cv_rmse_log_std`, `validation_mae`, `validation_rmse`, `validation_r2`, `validation_rmse_log`, `fit_seconds`.

## 1. Lancer
```bash
python -m src.tracking.run_experiments --models linear ridge random_forest --author wissal --stage baseline-replay
```
Compter environ une minute pour les trois modèles. Un modèle seul : `--models ridge`.

## 2. Retrouver
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```
Ouvrir http://127.0.0.1:5000, expérience « House Prices Regression ». Filtre de recherche utile : `tags.author = "wissal" and tags.stage = "baseline-replay"`. Dans un run : onglet *Overview* (paramètres, étiquettes), *Model metrics*, *Artifacts*.

## 3. Comparer
- Dans l'interface : cocher plusieurs runs, bouton *Compare*.
- En ligne de commande (règle de classement unique) :
```bash
python -m src.tracking.compare --stage baseline-replay
```
Règle : plus petit `cv_rmse_log` ; en cas d'égalité, plus petit `cv_rmse_log_std`, puis plus petit `fit_seconds`. La validation est affichée mais ne sert jamais à classer (voir `review_notes.md`, Lot 4). Pour un même modèle, seul le run le plus récent est retenu. Sorties : `reports/lot8/runs_comparison.csv` et `.png`.

## 4. Reproduire un run
1. Ouvrir `data/dataset_fingerprint.json` du run et comparer le SHA-256 avec celui de votre `train.csv` (`Get-FileHash data\raw\train.csv -Algorithm SHA256` sous PowerShell, `sha256sum data/raw/train.csv` sous Linux/macOS). Si les valeurs diffèrent, les données ne sont pas les mêmes (fins de ligne comprises).
2. Relire `config/run_config.json` et les paramètres du run.
3. Relancer la commande de la section 1 avec le même modèle. Les métriques doivent être identiques ; seul `fit_seconds` change.
4. Charger le modèle d'un run : `mlflow.sklearn.load_model("runs:/<run_id>/model")`.

## Ce qui n'est jamais enregistré
Aucun chemin absolu, nom d'utilisateur ou secret : les fichiers sont désignés par leur chemin relatif (`data/raw/train.csv`). Un test automatique le vérifie (`tests/test_tracking.py`).
