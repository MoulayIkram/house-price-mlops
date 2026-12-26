# API de prédiction : guide d'utilisation

## Démarrer en local
```powershell
uvicorn src.api.main:app --port 8000
```
Documentation interactive : http://127.0.0.1:8000/docs

## Points d'accès
| Méthode et chemin | Rôle | Réponses |
|---|---|---|
| `GET /health` | L'API peut-elle servir des prédictions ? | 200 `{"status":"ok","model_version":"1"}` ; 503 avec la raison |
| `GET /model-info` | Modèle servi : nom, alias, version, run MLflow, statut, métriques de validation, nombre de variables | 200 ; 503 |
| `POST /predict` | Estimer le prix d'une maison | 200 ; 422 ; 503 ; 500 |
| `POST /predictions/{prediction_id}/actual` | Rattacher le prix réel à une prédiction passée | 201 ; 404 ; 422 |

## Exemple
```powershell
$body = '{"OverallQual":7,"GrLivArea":1710,"YearBuilt":2003,"Neighborhood":"CollgCr"}'
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict -ContentType "application/json" -Body $body
```
Réponse : `prediction_id`, `estimated_price` (en dollars), `currency`, `model_version`, `timestamp`. Quatre champs sont obligatoires (`OverallQual`, `GrLivArea`, `YearBuilt`, `Neighborhood`) ; les autres ont des valeurs par défaut (`src/api/schemas.py`).

## Codes d'erreur
| Code | Cause | Message |
|---|---|---|
| 422 | Valeur invalide (hors plage, mauvais type, champ inconnu) ou valeur que le modèle ne sait pas traiter | Détail de la validation, ou « The model cannot process these values. » |
| 404 | `prediction_id` inconnu | « Unknown prediction_id. » |
| 503 | Modèle indisponible | « No model ... with alias ... », « The model registry is not reachable. » ou « Version N of ... cannot be loaded. » |
| 500 | Erreur inattendue | « Prediction failed. » (aucun détail interne) |

Chaque réponse porte l'en-tête `X-Request-ID` ; un client peut aussi fournir le sien. L'identifiant sert à retrouver la requête dans les journaux.

## Journaux structurés
Une ligne JSON par requête sur la sortie standard : `time`, `level`, `message`, `request_id`, `method`, `path`, `status`, `duration_ms`. Jamais le contenu des requêtes, les en-têtes ni l'adresse du client.

## Journal des prédictions
Dossier `logs/` (ignoré par Git ; volume persistant avec Docker) :
- `predictions.jsonl` : `prediction_id`, `timestamp`, `model_version`, `inputs` (les caractéristiques de la maison), `estimated_price`.
- `actuals.jsonl` : `prediction_id`, `actual_price`, `received_at`.

Le prix réel arrive après la vente : on appelle `POST /predictions/{id}/actual` avec `{"actual_price": 215000}`. Les deux fichiers se rejoignent par `prediction_id` ; ils alimenteront le monitoring (RMSE glissant, dérive des données).

## Variables d'environnement
| Variable | Défaut | Rôle |
|---|---|---|
| `MLFLOW_TRACKING_URI` | `sqlite:///<projet>/mlflow.db` | Adresse du registre MLflow |
| `MODEL_NAME` | `HousePricesRegression` | Nom du modèle enregistré |
| `MODEL_ALIAS` | `champion` | Alias servi |
| `LOG_LEVEL` | `INFO` | DEBUG, INFO, WARNING ou ERROR |
| `LOG_DIR` | `<projet>/logs` | Dossier du journal des prédictions |

## Performances
Objectif : p95 ≤ 200 ms avec 4 clients simultanés (200 requêtes).
```powershell
python -m src.api.benchmark --url http://127.0.0.1:8000 --requests 200 --workers 4
```

Mesures sur mon portable de développement (Windows, Python 3.12) :

| Conditions | Erreurs | Moyenne | p50 | p95 | p99 | Débit | Objectif |
|---|---|---|---|---|---|---|---|
| 1 processus, journaux console complets, modèle chargé à la première requête | 0 | 202,38 ms | 192,68 ms | 276,3 ms | 428,9 ms | 19,7 req/s | non atteint |

Autres mesures : une requête isolée prend environ 37 ms ; le chargement du modèle prend environ 1,7 s (premier `/health` avant le chargement au démarrage).

Lecture : 19,7 requêtes par seconde correspond à environ 51 ms de calcul par prédiction. Avec 4 clients sur un seul processus, les requêtes font la queue, d'où une moyenne d'environ 4 × 51 ≈ 202 ms.

Goulot identifié : environ 90 % du temps d'une prédiction est dans `model.predict`, surtout dans le prétraitement catégoriel (pandas sur une seule ligne), qui occupe le processeur. Sur une machine à plusieurs cœurs, lancer plusieurs processus avec la variable `WEB_CONCURRENCY` (par exemple `WEB_CONCURRENCY=2`).

## Limites connues
- Le modèle est chargé au démarrage de l'API (et rechargé à la requête suivante si le registre n'était pas prêt). Après une promotion ou un retour arrière dans le registre, **redémarrer l'API**.
- Le journal est un fichier : adapté à un projet de cette taille, pas à un trafic élevé.