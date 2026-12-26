# Reproductibilité depuis un clone vierge

## Procédure (PowerShell)
Avant la première publication, on clone le dépôt local avec sa branche. Après la publication, on clone depuis GitHub.

```powershell
cd C:\Users\<toi>\Desktop
git clone --branch feature/modeling-tracking-wissal "<chemin du projet>" repro-test
cd repro-test
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item "<chemin du projet>\data\raw\train.csv" data\raw\train.csv
python -m ruff check src tests
python -m pytest -q
python -m src.pipeline all --author <prenom> --no-track
```

## Résultats attendus
- `ruff` : « All checks passed ».
- `pytest` : tous les tests passent (173 au moment de l'écriture).
- Pipeline : `"passed": true` et `rmse_log` = 0.1184 (Ridge, validation).

## Journal des essais
| Date | Personne | Machine | Résultat |
|---|---|---|---|
| | | | |

## Versionnement des données (décision D-23)
Reporté. Les données sont un seul CSV de 460 Ko qui ne change pas. Chaque run MLflow enregistre l'empreinte SHA-256 du fichier (étiquette `data_version`) : si deux personnes n'ont pas le même fichier, les étiquettes diffèrent. À revoir si les données changent ou grossissent.