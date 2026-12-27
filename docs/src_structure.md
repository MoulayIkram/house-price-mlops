# Structure of `src/`

Each module has one responsibility. Shared constants live only in `config.py`.

| Path | Responsibility | Owner | Status |
|---|---|---|---|
| `src/config.py` | Seed, split parameters, paths, CSV reading rules, validation schema | Ikram (ordinal tables and column lists: Wissal) | done / in progress |
| `src/data/loader.py` | Read raw CSV with project rules, validate schema, types, ranges, duplicates | Ikram | done |
| `src/data/split.py` | Train/validation split and cross-validation folds with the central seed | Ikram | done |
| `src/preprocessing/numerical.py` | Numerical imputation, derived features, skew transforms (sklearn transformer) | Ikram | done |
| `src/preprocessing/categorical.py` | Categorical fill, rare-level grouping, ordinal and one-hot encoding | Wissal | done |
|`src/preprocessing/derived.py` | Derived variables (stateless transformer)	| Ikram	| done |
| `src/models/` | Model training code (Linear Regression, Ridge, Random Forest) | shared | Lot 6-7 |
| `src/evaluation/metrics.py` |	MAE, RMSE, R2, log-RMSE in one standard format	| Ikram	| done |
| `src/evaluation/cv.py` | Cross-validation with the central folds and the standard metrics, shared by all models | Wissal | done |
| `src/models/candidates.py` | The three candidate models (linear, Ridge, Random Forest), hyperparameters from `config.py` | Wissal | done |
| `src/analysis/` | Error analysis, feature importance, seed stability, targeted adjustments (`run_analysis.py` writes `reports/model_analysis/`) | Wissal | done |
| `src/tracking/` | MLflow conventions, artifacts, tracked runs and run comparison | Wissal | done |
| `configs/pipeline.toml` | Paths, model choice, acceptance thresholds, MLflow options of the pipeline | Wissal | done |
| `src/pipeline/` | Pipeline steps (prepare, train, evaluate, run all) and command line | Wissal | done |
| `src/registry/` | Validation gate, promotion, roll back, life-cycle commands and simulation | Wissal | done |
| `src/api/` | FastAPI application: input contract and prediction (Ikram); health, model info, error handling, JSON logs, prediction journal, settings and latency benchmark (Wissal) | Ikram + Wissal | done |
| `src/deploy/` | Smoke test of a running API (local or Docker) | Wissal | done |
| `Dockerfile`, `docker-compose.yml`, `.env.example` | Image (Ikram), two-service deployment with registry, volumes and settings (Wissal) | Ikram + Wissal | done |
| `.github/workflows/` | `ci.yml`: code quality and tests on pull requests (Ikram). `build-image.yml`: image build, smoke test and publication to GHCR (Wissal) | Ikram + Wissal | done |
| `src/monitoring/` | Data drift: measures, simulation, reference stored with the model, report and demonstration traffic (`drift*.py`, Wissal). Prediction error monitoring (Ikram) | Ikram + Wissal | done |
| `tests/` | One test file per module (`test_<module>.py`) | module owner | ongoing |

## Rules

- The seed (`RANDOM_STATE`) is defined only in `config.py`. No other file hardcodes it.
- Every transformation learned from data (medians, modes, rare levels) is fitted on the training set only.
- Transformers follow the sklearn interface: `fit`, `transform`, `get_feature_names_out`.
- A module raises an explicit error (`ValueError`, `TypeError`, `FileNotFoundError`) instead of failing silently.
- Notebooks call `src/`. They do not duplicate its logic.
- Code is checked and formatted with ruff (`ruff.toml`).
