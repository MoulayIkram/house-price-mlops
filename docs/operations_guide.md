# Guide d'exploitation

Toutes les commandes se lancent depuis la racine du projet, avec Docker Desktop démarré. Détails : `docs/deployment.md`, `docs/model_lifecycle.md`, `docs/monitoring.md`.

| Je veux... | Commande | Résultat attendu |
|---|---|---|
| **Démarrer** | `docker compose up -d` | `mlflow` healthy, puis `api` démarrée |
| **Vérifier la santé** | `Invoke-RestMethod http://127.0.0.1:8000/health` | `status : ok` et la version du modèle |
| **Faire le test de fumée** | `python -m src.deploy.smoke_test` | 5 `PASS` et `SMOKE TEST PASSED` |
| **Arrêter** (données conservées) | `docker compose down` | conteneurs et réseau supprimés, volumes gardés |
| **Tout remettre à zéro** | `docker compose down -v` | registre et journal effacés |
| **Redémarrer l'API** | `docker compose restart api` | `/health` redevient ok après 10 à 20 s |
| **Lire les journaux** | `docker compose logs api --tail 50` | lignes JSON, sans valeur de maison |
| **Premier modèle** (registre vide) | voir `docs/deployment.md`, « Premier démarrage » | version 1 champion |
| **Surveiller la dérive** | `docker compose exec api python -m src.monitoring.drift_report --last 200` | `OK`, `WARNING` ou `ALERT` par variable |
| **Surveiller l'erreur du modèle** | commande d'Ikram (voir sa documentation) | erreur glissante et seuil d'alerte |

## Promouvoir une nouvelle version
```powershell
$env:MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
python -m src.pipeline all --author <prenom> --register
```
Noter la version N affichée (`registered_version`). Écrire N dans `docs/model_card.md` (ligne « Version du registre »), puis :
```powershell
python -m src.registry validate --version N
python -m src.registry promote --version N
Remove-Item Env:MLFLOW_TRACKING_URI
docker compose restart api
python -m src.deploy.smoke_test
```
`validate` lance toute la suite de tests (plusieurs minutes) et vérifie les seuils, la non-dégradation et la model card. Une version rejetée ne peut pas être promue.

## Revenir en arrière
```powershell
$env:MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
python -m src.registry rollback
Remove-Item Env:MLFLOW_TRACKING_URI
docker compose restart api
```
L'ancien champion est restauré ; la version retirée devient `previous_champion`.

## Réagir à une alerte
1. Alerte de dérive : suivre `docs/monitoring.md`, section « Procédure de réaction ».
2. Alerte d'erreur : suivre la procédure d'Ikram ; si elle conclut à un ré-entraînement, reprendre « Promouvoir une nouvelle version ».
3. API en panne : `/health` donne la raison (modèle absent, registre injoignable, version illisible) ; `docker compose logs api --tail 50` ; `docker compose restart api`.

## Utiliser l'image publiée
```powershell
$env:APP_IMAGE = "ghcr.io/<propriétaire>/<dépôt>:latest"
docker compose pull
docker compose up -d --no-build
```
Voir `docs/ci_cd.md` pour les étiquettes disponibles.