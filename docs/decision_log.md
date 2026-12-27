# Journal de décisions

Chaque décision importante est notée avec sa raison et l'endroit où on peut la vérifier.

| N° | Date | Décision | Raison | Preuve | Qui |
|----|------|----------|--------|--------|-----|
| D-01 | 2026-11-17 | Python 3.12 en local chez Wissal et 3.13 chez Ikram ; une version unique sera choisie pour l'image Docker (Lot 12). | Les versions figées dans requirements.txt passent sur les deux : 51 tests au vert. | requirements.txt, sortie de pytest | Wissal |
| D-02 | 2026-11-13 | Graine aléatoire fixée à 42, définie uniquement dans src/config.py. | Obtenir les mêmes résultats à chaque exécution. | src/config.py | Ikram |
| D-03 | 2026-11-13 | Le CSV est lu en gardant seulement « NA » comme valeur manquante. | « None » est une vraie catégorie : pandas lit à tort comme manquantes les 864 maisons sans placage de maçonnerie (MasVnrType). | src/config.py | Ikram |
| D-04 | 2026-11-13 | Découpage entraînement / validation à 80/20 et validation croisée à 5 plis. | Choix classique pour un jeu de 1460 lignes. | src/config.py, src/data/split.py | Ikram |
| D-05 | 2026-11-17 | Les versions des bibliothèques sont figées dans requirements.txt. | Même environnement pour tout le monde et pour la CI. | requirements.txt | Wissal |
| D-06 | 2026-11-13 | La cible est transformée avec log1p. | L'asymétrie de SalePrice passe de 1,88 à 0,12 (notebook 02). En validation croisée, le RMSE-log de la régression linéaire passe de 0,187 à 0,124 (notebook 05). | notebooks 02 et 05 | Ikram + Wissal |
| D-07 | 2026-11-13 | Les 2 maisons aberrantes (Id 524 et 1299) sont retirées de l'entraînement : GrLivArea supérieur à 4000 et prix inférieur à 300 000 $. | Surfaces de 4 676 et 5 642 pi² vendues 184 750 $ et 160 000 $. Les deux sont des ventes New / Partial (maison non terminée à la dernière évaluation). | src/config.py, src/data/loader.py, tests/test_loader.py, notebooks 03 et 03b | Ikram + Wissal |
| D-08 | 2026-11-17 | Les valeurs autorisées de la quality gate suivent l'orthographe des données (NAmes, C (all), Twnhs…) et non celle de la description. | La description écrit Names, C, TwnhsI : la suivre ferait rejeter des données valides. | docs/data_quality_sheet.md | Wissal |
| D-09 | 2026-11-18 | Les notebooks de Wissal sont séparés de ceux d'Ikram (01b, 03b, 04b). | Éviter les conflits Git sur les gros notebooks. | notebooks/ | Wissal |
| D-10 | 2026-11-19 | « None » (et non « Aucun ») désigne un équipement absent. | C'est déjà la vraie modalité de MasVnrType : une seule valeur partout, y compris dans le code. | notebook 04, docs/preprocessing_strategy_categorical.md | Ikram + Wissal |
| D-11 | 2026-11-19 | 7 variables sont supprimées : Street, Utilities, PoolQC, MiscFeature, Heating, RoofMatl, Condition2. | Une modalité représente entre 96,3 % et 99,9 % des maisons. | docs/data_quality_sheet.md, docs/preprocessing_traceability.md | Ikram + Wissal |
| D-12 | 2026-11-19 | Neighborhood est encodé en one-hot sur ses 25 niveaux, sans regroupement ni encodage par la cible. | Association forte avec le prix (η² = 0,59). L'encodage par la moyenne de la cible provoquerait une fuite. | notebooks/04b_categorical_preprocessing.ipynb | Wissal |
| D-13 | 2026-11-22 | Le formatage et l'analyse statique utilisent ruff (ruff.toml : lignes de 88 caractères, règles E, F, I et B). Les fichiers neufs sont formatés ; les 11 fichiers existants non formatés le seront en une seule fois. | Un seul outil et un seul format pour tout le code. Formater tout le dépôt pendant que chacun travaille créerait des conflits Git. | ruff.toml | Wissal |
| D-14 | 2026-11-22 | Le prétraitement catégoriel est un composant scikit-learn unique (CategoricalPreprocessor), dont toutes les tables viennent de src/config.py. | Apprentissage sur le train seulement, mêmes colonnes à l'entraînement et à la prédiction, une seule définition des échelles. Il reproduit exactement le notebook 04b d'origine (mêmes 207 colonnes, mêmes valeurs). | src/preprocessing/categorical.py, tests/test_categorical.py (23 tests) | Wissal |
| D-15 | 2026-11-22 | Tous les modèles sont comparés avec les mêmes plis, la même graine et les mêmes métriques, grâce à src/evaluation/cv.py. | Comparaison équitable, et une seule implémentation au lieu d'une copie par notebook. | src/evaluation/cv.py, tests/test_cv.py | Wissal |
| D-16 | 2026-11-22 | Pour Ridge, les variables sont standardisées dans le pipeline (apprentissage sur chaque pli d'entraînement). Alpha est choisi par validation croisée seulement : 13 valeurs de 0,001 à 1000, puis 9 valeurs resserrées, soit alpha = 173,2. La validation n'est consultée qu'ensuite. | La régularisation dépend de l'échelle des variables. Choisir alpha sur la validation rendrait son score trop optimiste. | notebooks/05b_ridge_regularization.ipynb, docs/model_comparison.md | Wissal |
## D-17 – Derived features

**Decision:** Introduce the following engineered features:

- `TotalSF`: Total living area, combining basement, first-floor and second-floor areas.
- `HouseAge`: Difference between the sale year and construction year.
- `RemodAge`: Difference between the sale year and remodeling year.
- `TotalBath`: Total bathrooms, counting half bathrooms as 0.5.
- `TotalPorchSF`: Sum of porch areas.
- `HasFireplace`: Indicates fireplace presence.
- `HasBasement`: Indicates basement presence.
- `IsRemodeled`: Indicates whether remodeling occurred.
- `IsNew`: Indicates a new property according to the project definition.

**Additional decisions:**
- Negative ages are clipped to zero.
- `HasBasement` and `IsRemodeled` remain provisional features.
- Their usefulness will be reassessed during model evaluation.

**Evidence:** Derived-feature preprocessing module, preprocessing notebook and feature evaluation results.

**Responsible:** Ikram and Wissal.

## D-18 – Candidate models in one place

**Decision:** The three candidate models (linear regression, Ridge with alpha = 173.2, Random Forest) are built only by `src/models/candidates.py`. Their hyperparameters (`RIDGE_ALPHA`, `RF_PARAMS`) and the seeds used for stability (`STABILITY_SEEDS`) are defined in `src/config.py`.

**Reason:** One definition instead of one copy per notebook; the seed stays in a single place (D-02). The pipelines reproduce the figures of `model_comparison.md` exactly (validation RMSE-log 0.1282, 0.1184 and 0.1401).

**Evidence:** `src/models/candidates.py`, `tests/test_analysis.py`.

**Responsible:** Wissal.

## D-19 – Importance and error analysis protocol

**Decision:** Permutation importance is computed on the validation set, on the 79 raw columns, with the whole pipeline and the increase of the RMSE-log as score. Impurity importance is only given for the Random Forest, on the encoded columns. Errors are analysed by price quartile, quality group and neighborhood (at least 8 houses).

**Reason:** A raw column is one line, even for a categorical variable; the score is the project metric. Impurity importance cannot be compared across models.

**Evidence:** `src/analysis/`, `docs/error_analysis.md`, `reports/model_analysis/`.

**Responsible:** Wissal.

## D-20 – Candidate model and targeted adjustments

**Decision :** Ridge is the candidate model. The blend Ridge + Random Forest and the removal of the two provisional features (D-17) are not adopted.

**Reason:** Over 10 seeds Ridge has the best mean RMSE-log (0.1116) and the smallest spread; it beats linear regression on 9 seeds and the forest on 10. Removing the provisional features changes nothing (+0.0001). The blend gains 0.0018, chosen on the same seeds, for the cost of two models.

**Evidence:** `docs/error_analysis.md` sections 4 to 6, `reports/model_analysis/seed_stability_summary.csv`, `reports/model_analysis/adjustments_summary.csv`.

**Responsible:** Wissal (proposal), Ikram (validation).

## D-21 – MLflow conventions

**Decision:** One experiment ("House Prices Regression"). Run name `<model>__<stage>`. Mandatory tags `author`, `data_version` (12 first characters of the SHA-256 of `train.csv`) and `stage`. Every run logs the artifacts of the schema in `docs/mlflow_procedure.md`. Runs are ranked by mean cross-validated RMSE-log, never by the validation score. No absolute path is logged.

**Reason:** Comparable and reproducible runs; the data fingerprint shows when two people do not use the same file.

**Evidence:** `src/tracking/`, `docs/mlflow_procedure.md`, `tests/test_tracking.py`.

**Responsible:** Wissal (artifacts, comparison), Ikram (naming convention to confirm).

## D-22 – Pipeline configuration file

**Decision:** Paths, model choice, acceptance thresholds and MLflow options are in `configs/pipeline.toml`, read and checked by `src/pipeline/settings.py`. The seed and the hyperparameters stay in `src/config.py`.

**Reason:** One place for each value (D-02, D-18). A wrong configuration fails at load time with an explicit message. Thresholds come from `docs/problem_definition.md` (RMSE-log at most 0.16, MAE at most 16 300 $).

**Evidence:** `configs/pipeline.toml`, `src/pipeline/`, `tests/test_pipeline.py`.

**Responsible:** Wissal.

## D-23 – Data versioning postponed

**Decision:** No data versioning tool (DVC) for now.

**Reason:** The data are one 460 KB CSV that never changes. The SHA-256 fingerprint logged in every run (tag `data_version`) shows when two people do not use the same file. To reassess if the data change or grow.

**Evidence:** `src/tracking/conventions.py`, `docs/reproducibility.md`.

**Responsible:** Wissal (proposal), Ikram (to confirm).

## D-24 – Validation gate and model states

**Decision (proposed, to confirm with Ikram):** A version becomes the champion only if four checks pass: validation thresholds (RMSE-log at most 0.16, MAE at most 16 300 $), no degradation against the current champion, passing tests, and a model card that mentions its version. States are the tag `status` (candidate, validated, rejected, production, archived); the alias `champion` is the production version and `previous_champion` allows a roll back.

**Reason:** The thresholds come from `docs/problem_definition.md` ("a new model replaces the old one only if it is not worse"). The alias `champion` is the one the API already loads.

**Evidence:** `src/registry/`, `docs/model_lifecycle.md`, `tests/test_registry.py`, simulation `python -m src.registry.simulate`.

**Responsible:** Wissal (gate, procedures, simulation), Ikram (states and aliases to confirm).

## D-25 – Coverage threshold

**Decision (proposed):** The CI keeps a minimum coverage of 75 %.

**Reason:** The measured coverage is 88 %, so the threshold leaves a margin without blocking small changes. To raise later (80 %) once Docker and API tests are added.

**Evidence:** `.github/workflows/ci.yml`.

**Responsible:** Wissal and Ikram.

## D-26 – API errors, structured logs and prediction journal

**Decision:** The API answers with distinct codes (422 invalid or unprocessable input, 404 unknown prediction, 503 model unavailable with its reason, 500 unexpected without detail) and an `X-Request-ID` header. Logs are JSON lines with a whitelist of fields: no request content, no headers, no client address. Every prediction is appended to `logs/predictions.jsonl`; the real price is added later in `logs/actuals.jsonl` through `POST /predictions/{id}/actual`. The model, its alias and the registry address are set by environment variables.

**Reason:** A client must understand what failed without receiving internal details. The journal is the data of the monitoring (error and drift). Environment variables allow one image for every environment.

**Evidence:** `src/api/`, `docs/api.md`, `tests/test_api_ops.py`.

**Responsible:** Wissal (Ikram: input contract and `/predict`).

## D-27 – API latency objective

**Decision:** Objective: 95th percentile at most 200 ms with 4 simultaneous clients, measured with `python -m src.api.benchmark`.

**Reason:** About 90 % of the time of a prediction is in `model.predict`, mostly in the categorical preprocessing (pandas on one row), which is CPU-bound. The answer to a higher load is several processes (`WEB_CONCURRENCY`) on a multi-core machine, not a change of the API code.

**Evidence:** `src/api/benchmark.py`, `docs/api.md`.

**Responsible:** Wissal.

## D-28 – Docker deployment with a registry service

**Decision:** `docker-compose.yml` runs two services from one image: `mlflow` (registry, data in a named volume) and `api` (reads the alias `champion` through `MLFLOW_TRACKING_URI`). The model is not inside the image. The journal of predictions has its own volume. Settings (model, alias, log level, processes) are environment variables with defaults, in `.env.example`. Ports are bound to 127.0.0.1. There is no secret in the project.

**Reason:** A model can be promoted or rolled back without rebuilding the image. Volumes keep the registry and the journal when containers are replaced. MLflow has no authentication, so it must not be reachable from the network. MLflow refuses unknown `Host` headers: `--allowed-hosts` lists the service name used by the API (tested: HTTP 403 without it).

**Evidence:** `docker-compose.yml`, `Dockerfile`, `docs/deployment.md`, `src/deploy/smoke_test.py`, `tests/test_deploy.py`.

**Responsible:** Wissal (composition, variables, smoke test); Ikram (Dockerfile, to confirm the changes).

## D-29 – First champion and API restart

**Decision:** `python -m src.registry bootstrap` makes a version the champion without the gate, only when no champion exists. Every later version goes through `validate` and `promote`. After a promotion or a roll back the API container must be restarted (`docker compose restart api`).

**Reason:** In a new registry the gate has no champion to compare with and the model card cannot name a version yet. The API loads the model once at startup, for speed.

**Evidence:** `src/registry/lifecycle.py` (`bootstrap_champion`), `tests/test_deploy.py`, `docs/deployment.md`.

**Responsible:** Wissal.

## D-30 – Changes to the Dockerfile (to validate with Ikram)

**Decision (proposed):** The Dockerfile no longer copies `mlflow.db` or `notebooks/mlruns` and no longer contains a personal path. The health check calls `/health`. The folders `/app/logs` and `/mlflow-data` are created and owned by the non-root user. The `.dockerignore` excludes data, models, notebooks, tests and documentation.

**Reason:** The previous Dockerfile could only be built by the person who owned `mlflow.db` (ignored by Git) and froze the model in the image, which prevents promotion and roll back without rebuilding.

**Evidence:** `Dockerfile`, `.dockerignore`.

**Responsible:** Wissal (proposal), Ikram (validation).

## D-31 – Build and publication workflow

**Decision:** `.github/workflows/build-image.yml` builds the Docker image, starts the compose services, registers a first model and runs the smoke test. On a pull request nothing is published. On a merge into `main`, or a `v*` tag, the same tested image is tagged `sha-<commit>` (and `latest`, or the version) and pushed to GitHub Container Registry. The code-quality workflow `ci.yml` is not changed, except that it also runs on `main` so that the badge shows a status.

**Reason:** What is published is exactly what passed the smoke test. A pull request that breaks the image is detected before the merge. GHCR needs no extra account or password.

**Evidence:** `.github/workflows/build-image.yml`, `docs/ci_cd.md`.

**Responsible:** Wissal (Ikram: `ci.yml`, to confirm the push trigger).

## D-32 – Scope of continuous deployment

**Decision:** The delivery of the image is automatic. The deployment is manual (`docker compose`, optionally with `APP_IMAGE` set to the published image). An automatic deployment is out of scope. A model is promoted only through the validation gate, never by a code merge.

**Reason:** The project has no destination server: it runs locally. A new model must pass the gate of `docs/model_lifecycle.md`, which is independent of the code.

**Evidence:** `docs/ci_cd.md`, `docs/model_lifecycle.md`.

**Responsible:** Wissal (proposal), Ikram (to confirm).

## D-33 – Secrets in the CI

**Decision:** The workflows use no secret created by the team. The publication uses the temporary `GITHUB_TOKEN`, with read-only default permissions and `packages: write` only for the publishing job. A future secret is stored in the repository secrets (Settings, Secrets and variables, Actions), used only as an action input or in a step `env`.

**Reason:** No long-lived credential exists, so none can leak. GitHub masks secret values in the logs.

**Evidence:** `.github/workflows/build-image.yml`, `docs/ci_cd.md`.

**Responsible:** Wissal.
## D-34 – Data drift monitoring: variables, measures and thresholds

**Decision:** The drift of the four fields every client must send is monitored (GrLivArea and YearBuilt as numeric variables: PSI and Kolmogorov-Smirnov; OverallQual and Neighborhood as categorical variables: chi-square). PSI warns at 0.10 and alerts at 0.25; p-values warn below 0.01 and alert below 0.001. Below 100 recent predictions there is no verdict; 200 are recommended. The thresholds are in `src/config.py`.

**Reason:** The other API fields are filled with default values and would look like a drift. A simulation of 200 windows per scenario (`src/monitoring/drift_simulate.py`) gives 0.5 % (100 predictions) and 2.5 % (200) of false alerts on unchanged data, and 93.5 % to 100 % of alerts on every simulated drift (more than 99 % with 200 predictions).

**Evidence:** `src/monitoring/drift.py`, `docs/monitoring.md`, `tests/test_drift.py`.

**Responsible:** Wissal.

## D-35 – The drift reference is stored with the model

**Decision:** The pipeline logs the monitored columns of the training inputs as the artifact `reference/reference.csv` of the MLflow run that produces the model. The report reads the reference of the current champion through its run. A reference file can be given instead (`--reference-file`).

**Reason:** Each version keeps its own reference; promotion and roll back select the right one without extra step. A version registered before this decision has no reference and must be registered again.

**Evidence:** `src/monitoring/drift_reference.py`, `src/pipeline/steps.py`, `tests/test_drift.py`.

**Responsible:** Wissal.

## D-36 – Reaction to a drift alert

**Decision:** An alert never triggers a retraining by itself. A person checks the cause (data incident or real change) and the error of the model; a retraining goes through the validation gate, then the promotion and the restart of the API (`docs/monitoring.md`).

**Reason:** A drift is not a loss of accuracy: it can be a client mistake. Retraining on bad data would make the model worse. The gate keeps the control on the production model.

**Evidence:** `docs/monitoring.md`, `docs/model_lifecycle.md`.

**Responsible:** Wissal and Ikram.