# Architecture

Le même schéma en texte (il s'affiche directement sur GitHub) :

```mermaid
flowchart LR
    subgraph TRAIN["Entraînement et registre"]
        P["Pipeline<br/>entraîner, évaluer"] --> V["Validation<br/>porte, promotion"]
        V --> R["Registre MLflow<br/>alias champion"]
    end
    subgraph SERVE["Service"]
        C["Client"] -->|"POST /predict"| A["API FastAPI"]
        R -->|"charge le champion"| A
    end
    subgraph WATCH["Suivi"]
        J["Journal<br/>predictions.jsonl, actuals.jsonl"]
        M["Surveillance<br/>dérive et erreur"]
        J --> M
    end
    A --> J
    R -->|"référence de dérive"| M
    M -->|"alerte : ré-entraîner"| P
```

Intégration continue :

```mermaid
flowchart LR
    PR["Pull Request"] --> CI["ci.yml<br/>ruff, tests, couverture"]
    PR --> B["build-image.yml<br/>image, test de fumée"]
    CI --> M["Fusion dans main"]
    B --> M
    M --> PUB["build-image.yml<br/>publication"]
    PUB --> IMG[("ghcr.io : sha, latest, version")]
```

## Les composants
| Composant | Rôle | Où |
|---|---|---|
| Pipeline | prépare les données, entraîne, évalue, vérifie les seuils, trace dans MLflow | `src/pipeline/`, `configs/pipeline.toml` |
| Registre MLflow | versions du modèle, alias `champion`, jeu de référence de dérive | service `mlflow` (`docker-compose.yml`) |
| Porte de validation | décide si une version peut devenir champion ; promotion et retour arrière | `src/registry/` |
| API | prédit avec le champion, journalise, expose `/health` et `/model-info` | `src/api/`, service `api` |
| Journal des prédictions | entrées, prédictions, prix réels | volume `api-logs` |
| Surveillance | dérive des données (`src/monitoring/drift*.py`) et erreur du modèle (Ikram) | `src/monitoring/` |
| Intégration continue | qualité du code, construction, test de fumée, publication de l'image | `.github/workflows/` |

## Les données qui circulent
1. Les données Kaggle passent par le pipeline, qui produit un modèle et son jeu de référence, rangés ensemble dans un run MLflow.
2. La porte de validation promeut (ou rejette) la version dans le registre.
3. L'API charge le modèle `champion` au démarrage.
4. Chaque prédiction est écrite dans le journal. Le prix réel est ajouté plus tard.
5. La surveillance lit le journal et le compare à la référence du champion. Une alerte renvoie vers le pipeline (ré-entraînement), puis la porte de validation.