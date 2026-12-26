# Cycle de vie du modèle : validation, promotion, retour arrière

## États et alias
| Élément | Rôle |
|---|---|
| Étiquette `status` = `candidate` | Version enregistrée, pas encore contrôlée (valeur par défaut) |
| `validated` | A passé la porte de validation, peut être promue |
| `rejected` | A échoué à la porte ; ne peut pas être promue |
| `production` | Version en service |
| `archived` | Ancienne version de production |
| Alias `champion` | Pointe la version en production ; **l'API charge cet alias** |
| Alias `previous_champion` | Version qui était en production avant ; sert au retour arrière |

## La porte de validation (4 contrôles, tous obligatoires)
1. **Erreur absolue :** RMSE-log ≤ 0,16 et MAE ≤ 16 300 $ (`configs/pipeline.toml`, section `thresholds`).
2. **Non-dégradation :** RMSE-log du candidat ≤ celui du champion, avec la tolérance `max_degradation` (0 par défaut).
3. **Tests :** la suite `pytest` passe (lancée par la commande `validate`).
4. **Model card :** `docs/model_card.md` contient `Version du registre : <numéro>` pour cette version.

## Procédure de promotion
1. Enregistrer la version : `python -m src.pipeline all --author <prenom> --register`. Noter le numéro de version.
2. Mettre à jour `docs/model_card.md` : numéro de version, date, run MLflow, métriques officielles.
3. Valider : `python -m src.registry validate --version <N>` (compter plusieurs minutes : les tests tournent).
4. Si `VALIDATED` : `python -m src.registry promote --version <N>`.
5. **Redémarrer l'API** (elle garde le modèle en mémoire) et, pour Docker, reconstruire l'image.
6. Contrôler : `python -m src.registry status`.

## Procédure de retour arrière
1. `python -m src.registry rollback` : le `champion` redevient l'ancienne version ; la version retirée devient `previous_champion` (on peut donc revenir en avant).
2. Redémarrer l'API, puis contrôler avec `python -m src.registry status`.
3. Noter l'incident et la raison dans `docs/decision_log.md`.

## Simulation
`python -m src.registry.simulate` joue le scénario dans un registre temporaire : régression linéaire promue, modèle nul rejeté, Ridge promu, retour arrière. Le vrai registre n'est pas modifié.

## Limites connues
- Le contrôle « tests » peut être ignoré avec `--skip-tests` (réservé aux démonstrations) ; la vraie barrière reste la CI.
- La commande se lance sur la base indiquée par `--tracking-uri` (par défaut `mlflow.db` à la racine). Le registre réel est celui d'Ikram.