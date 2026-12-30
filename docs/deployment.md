# Déploiement avec Docker : procédure

## Architecture

Deux services sont construits à partir de la même image (`Dockerfile`) et décrits dans `docker-compose.yml` :

- `mlflow` : registre des modèles (base SQLite et artefacts dans le volume `mlflow-data`), accessible sur http://127.0.0.1:5000 ;
- `api` : l'API FastAPI, accessible sur http://127.0.0.1:8000. Elle charge le modèle associé à l'alias `champion` dans le registre MLflow. Son journal des prédictions est stocké dans le volume `api-logs`.

Les deux services partagent le réseau `backend`. L'API communique avec MLflow via `http://mlflow:5000`.

Aucun secret n'est nécessaire dans la configuration actuelle du projet.

## Configuration (variables d'environnement)

| Variable | Défaut | Rôle |
|---|---|---|
| `MODEL_NAME` | `HousePricesRegression` | Nom du modèle enregistré |
| `MODEL_ALIAS` | `champion` | Alias du modèle utilisé par l'API |
| `LOG_LEVEL` | `INFO` | Niveau de journalisation |
| `WEB_CONCURRENCY` | `1` | Nombre de processus API (chaque processus conserve le modèle en mémoire) |

Pour modifier une valeur, copier `.env.example` vers `.env` et modifier les paramètres souhaités. Le fichier `.env` ne doit jamais être versionné.

## Premier démarrage

**Prérequis :**
- Docker Desktop lancé ;
- dépendances Python installées localement ;
- dataset Kaggle placé dans `data/raw/`.

Construire et démarrer les services :

```powershell
docker compose build
docker compose up -d
```

Vérifier leur état :

```powershell
docker compose ps
```

Le registre MLflow est initialement vide. L'API ne peut donc pas charger de modèle et peut répondre avec un statut `503` tant que le modèle champion n'est pas enregistré.

### Enregistrer le premier modèle

Pour entraîner, enregistrer et activer le premier modèle dans le registre Docker :

```powershell
$env:MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"

python -m src.pipeline all --author <prenom> --register
python -m src.registry bootstrap --version 1

Remove-Item Env:MLFLOW_TRACKING_URI
```

La commande `bootstrap` est réservée à l'initialisation du premier modèle et de son alias `champion`.

Après l'enregistrement, redémarrer l'API pour qu'elle charge le modèle :

```powershell
docker compose restart api
```

Vérifier le fonctionnement :

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
python -m src.deploy.smoke_test --url http://127.0.0.1:8000
```

Les versions suivantes doivent passer par les procédures de validation et de promotion décrites dans `docs/model_lifecycle.md`.

## Migrer un modèle champion déjà enregistré

Cette procédure permet de transférer un modèle existant depuis le registre MLflow local (`mlflow.db`) vers le registre MLflow du conteneur Docker, sans réentraîner le modèle.

Elle est utile lorsque le projet possède déjà un modèle champion validé.

**1. Démarrer le registre MLflow Docker :**

```powershell
docker compose up -d mlflow
```

Vérifier qu'il est disponible :

```powershell
Invoke-RestMethod http://127.0.0.1:5000/health
```

**2. Transférer le modèle existant :**

Créer un script Python temporaire ou exécuter le code suivant depuis la racine du projet :

```python
import mlflow
import mlflow.sklearn
from mlflow import MlflowClient

MODEL_NAME = "HousePricesRegression"

# Load the existing champion from the local MLflow registry
mlflow.set_tracking_uri("sqlite:///mlflow.db")
model = mlflow.sklearn.load_model(
    f"models:/{MODEL_NAME}@champion"
)

print("Original champion loaded.")

# Connect to the Docker MLflow registry
docker_uri = "http://127.0.0.1:5000"
mlflow.set_tracking_uri(docker_uri)
mlflow.set_registry_uri(docker_uri)
mlflow.set_experiment("House Prices Production")

# Transfer the model using cloudpickle serialization
with mlflow.start_run(run_name="champion-migration"):
    mlflow.sklearn.log_model(
        sk_model=model,
        name="house-prices-champion",
        registered_model_name=MODEL_NAME,
        serialization_format="cloudpickle",
    )

# Assign the champion alias to the newly registered version
client = MlflowClient()
versions = client.search_model_versions(
    f"name='{MODEL_NAME}'"
)

version = max(versions, key=lambda item: int(item.version))

client.set_registered_model_alias(
    MODEL_NAME,
    "champion",
    version.version,
)

print("Migration successful.")
print("Champion version:", version.version)
```

Cette opération nécessite que le modèle champion existe déjà dans le registre local et que le registre Docker soit accessible.

`cloudpickle` doit être utilisé uniquement pour transférer des artefacts de confiance.

**3. Redémarrer l'API :**

```powershell
docker compose restart api
```

**4. Vérifier le chargement du modèle :**

```powershell
docker compose ps
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/model-info
```

Puis lancer le test de fumée :

```powershell
python -m src.deploy.smoke_test --url http://127.0.0.1:8000
```

## Mettre à jour le modèle

Pour remplacer le modèle servi par l'API :

1. Exécuter les procédures de validation et de promotion avec `python -m src.registry ...`, en utilisant le registre Docker :

   ```powershell
   $env:MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
   ```

2. Redémarrer l'API afin qu'elle recharge le modèle associé à l'alias `champion` :

   ```powershell
   docker compose restart api
   ```

3. Contrôler le modèle chargé et exécuter le test de fumée :

   ```powershell
   Invoke-RestMethod http://127.0.0.1:8000/model-info
   python -m src.deploy.smoke_test --url http://127.0.0.1:8000
   ```

Voir `docs/model_lifecycle.md` pour les règles de validation, promotion et retour arrière.

## Arrêter et redémarrer les services

| Action | Commande |
|---|---|
| Arrêter les services en conservant les données | `docker compose down` |
| Redémarrer les services | `docker compose up -d` |
| Redémarrer uniquement l'API | `docker compose restart api` |
| Supprimer les services et leurs volumes | `docker compose down -v` |
| Consulter les journaux de l'API | `docker compose logs api --tail 50` |
| Consulter le journal des prédictions | `docker compose exec api cat /app/logs/predictions.jsonl` |

**Attention :** `docker compose down -v` supprime les volumes persistants, notamment le registre MLflow et le journal des prédictions. Ne pas utiliser cette commande si ces données doivent être conservées.

En cas d'arrêt brutal :

```powershell
docker compose kill api
docker compose up -d api
```

L'API recharge le modèle depuis le registre MLflow. Le journal des prédictions est conservé dans son volume Docker.

## Utiliser l'image publiée sans la construire localement

La CI publie l'image sur GitHub Container Registry (GHCR).

Pour utiliser l'image publiée à la place de l'image locale :

```powershell
$env:APP_IMAGE = "ghcr.io/<proprietaire>/<depot>:latest"

docker compose pull
docker compose up -d --no-build
```

Le registre MLflow reste indépendant de l'image Docker. Sur une nouvelle installation, il faut initialiser son modèle champion avec l'une des procédures décrites dans « Premier démarrage » ou « Migrer un modèle champion déjà enregistré ».

Voir `docs/ci_cd.md` pour les étiquettes d'image et les modalités d'accès au paquet.

## Problèmes fréquents

- **`cannot connect to the Docker daemon`** : vérifier que Docker Desktop est lancé.
- **API `unhealthy`** : consulter `Invoke-RestMethod http://127.0.0.1:8000/health`. Le message permet d'identifier si le modèle est absent, si le registre est inaccessible ou si le chargement a échoué.
- **Modèle introuvable ou alias absent** : vérifier que `HousePricesRegression` existe dans le registre Docker et que l'alias `champion` est défini.
- **Avertissement ou erreur de compatibilité du modèle** : un modèle sérialisé avec une version différente de Python ou de scikit-learn peut générer des avertissements ou des problèmes de chargement. L'environnement Docker utilise Python 3.13 et scikit-learn 1.8.0. Il est recommandé d'aligner les versions utilisées pour l'entraînement et le déploiement. Voir la décision D-01.
- **Port 5000 ou 8000 déjà utilisé** : arrêter l'autre programme qui utilise le port, par exemple un ancien serveur `mlflow ui` ou `uvicorn`.

## Journal des essais de déploiement

| Personne | Résultat |
|---|---|
| Wissal | Docker Desktop 29.4.0 : build, démarrage, premier modèle (bootstrap), test de fumée 5/5, redémarrage de l'API, arrêt brutal, `down` puis `up -d` sans nouvel enregistrement : tout conforme. |
| Ikram | Migration du modèle champion existant vers le registre MLflow Docker avec `cloudpickle`, création de la version 1 et attribution de l'alias `champion`. API opérationnelle, endpoint `/health` HTTP 200 et prédiction réelle via `/predict` HTTP 200. |
