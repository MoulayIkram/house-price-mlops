# Déploiement avec Docker : procédure

## Architecture
Deux services construits à partir de la même image (`Dockerfile`), décrits dans `docker-compose.yml` :
- `mlflow` : registre des modèles (base SQLite et artefacts dans le volume `mlflow-data`), http://127.0.0.1:5000 ;
- `api` : l'API, http://127.0.0.1:8000. Elle lit le modèle de l'alias `champion` dans le registre ; son journal des prédictions est dans le volume `api-logs`.

Les deux services partagent le réseau `backend` ; l'API joint le registre à l'adresse `http://mlflow:5000`. Aucun secret : il n'y en a pas dans ce projet.

## Configuration (variables d'environnement)
| Variable | Défaut | Rôle |
|---|---|---|
| `MODEL_NAME` | `HousePricesRegression` | Nom du modèle enregistré |
| `MODEL_ALIAS` | `champion` | Alias servi par l'API |
| `LOG_LEVEL` | `INFO` | DEBUG, INFO, WARNING, ERROR |
| `WEB_CONCURRENCY` | `1` | Nombre de processus de l'API (chacun garde le modèle en mémoire) |

Pour changer une valeur : copier `.env.example` en `.env` et la modifier (`.env` n'est jamais versionné).

## Premier démarrage
Prérequis : Docker Desktop lancé.
```powershell
docker compose build
docker compose up -d
```
Le registre est vide : l'API est « unhealthy » et répond 503 tant qu'aucun modèle n'est enregistré. Enregistrer et activer le premier modèle :
```powershell
$env:MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
python -m src.pipeline all --author <prenom> --register
python -m src.registry bootstrap --version 1
Remove-Item Env:MLFLOW_TRACKING_URI
python -m src.deploy.smoke_test --url http://127.0.0.1:8000
```
`bootstrap` n'est autorisé que pour la première version. Les suivantes passent par `validate` et `promote` (`docs/model_lifecycle.md`).

## Mettre à jour le modèle
1. Promouvoir (ou revenir en arrière) avec `python -m src.registry ...` en pointant le registre du conteneur : `$env:MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"`.
2. **Redémarrer l'API** : `docker compose restart api`. Elle recharge le modèle de l'alias `champion`.
3. Contrôler : `Invoke-RestMethod http://127.0.0.1:8000/model-info`, puis le test de fumée.

## Arrêter, redémarrer
| Action | Commande |
|---|---|
| Arrêter (données conservées) | `docker compose down` |
| Redémarrer | `docker compose up -d` |
| Redémarrer l'API seule | `docker compose restart api` |
| Tout effacer (registre et journal) | `docker compose down -v` |
| Journaux de l'API | `docker compose logs api --tail 50` |
| Journal des prédictions | `docker compose exec api cat /app/logs/predictions.jsonl` |

Arrêt brutal : `docker compose kill api` puis `docker compose up -d api`. Le modèle est rechargé depuis le registre ; le journal des prédictions est conservé (volume).

## Utiliser l'image publiée (sans construire)
La CI publie l'image sur GitHub Container Registry. Pour la lancer à la place de l'image locale :
```powershell
$env:APP_IMAGE = "ghcr.io/<propriétaire>/<dépôt>:latest"
docker compose pull
docker compose up -d --no-build
```
Le premier modèle s'enregistre ensuite comme dans « Premier démarrage ». Voir `docs/ci_cd.md` pour les étiquettes et l'accès au paquet.

## Problèmes fréquents
- `docker compose` : « cannot connect to the Docker daemon » : Docker Desktop n'est pas lancé.
- API « unhealthy » : voir `Invoke-RestMethod http://127.0.0.1:8000/health` ; le message dit si le modèle manque, si le registre est injoignable ou si la version ne se charge pas.
- Message « cannot be loaded » : le modèle a été enregistré avec une autre version de Python ou de scikit-learn que celle de l'image (Python 3.13, scikit-learn 1.8.0). Vérifier `docker compose logs api` et aligner les versions (décision D-01).
- Port 5000 ou 8000 déjà utilisé : arrêter l'autre programme (ancien serveur `mlflow ui` ou `uvicorn`).

## Journal des essais de déploiement
| Personne | Résultat |
|---|---|
| Wissal | Docker Desktop 29.4.0 : build, démarrage, premier modèle (bootstrap), test de fumée 5/5, redémarrage de l'API, arrêt brutal, `down` puis `up -d` sans nouvel enregistrement : tout conforme |