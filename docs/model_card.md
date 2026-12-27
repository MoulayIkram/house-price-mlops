# Model card : prédiction du prix des maisons

*Version initiale. La version du registre, la date et le run d'origine sont dans la section « Modèle ».*

## Modèle
- **Modèle candidat proposé :** Ridge (alpha = 173,2), dans un pipeline unique : imputation numérique, variables dérivées, encodage catégoriel, standardisation, Ridge. La cible est transformée par log1p et les prédictions sont ramenées en dollars.
- **Décision formelle :** en attente de la validation d'Ikram (voir `docs/error_analysis.md`, section 6).
- **Version du registre :** 1. **Date :** 2026-12-24. **Run MLflow d'origine :** 17ad36c7f0cd4af0b0ae82cea9f8c1aa.
- **Code :** `src/models/candidates.py` (`build_candidate("ridge")`).

## Usage prévu
Estimer le prix de vente d'une maison résidentielle à partir de ses caractéristiques (surface, qualité, quartier, année de construction…), pour un projet académique de MLOps. Le modèle est exposé par l'API FastAPI (`/predict`).

**Hors usage :** évaluation immobilière officielle, décision de crédit ou de vente, maisons hors du périmètre des données (voir Limites).

## Données
- Kaggle *House Prices: Advanced Regression Techniques* (`train.csv`) : ventes de maisons à Ames (Iowa, États-Unis), de 2006 à juillet 2010.
- 1460 maisons, 79 variables explicatives. Deux ventes aberrantes (Id 524 et 1299) sont retirées (D-07) : 1458 maisons, dont 1166 pour l'entraînement et 292 pour la validation.
- Prétraitement et variables retenues : `docs/preprocessing_strategy_categorical.md`, `docs/final_features.md`, `docs/derived_features.md`.

## Performances (prix en dollars)

| Mesure | Validation croisée (5 plis) | Validation (292 maisons) | 10 graines (moyenne ± écart-type) |
|---|---|---|---|
| RMSE-log | 0,1129 (± 0,0152) | 0,1184 | 0,1116 ± 0,0088 |
| MAE | 13 683 $ | 14 378 $ | 14 068 $ |
| RMSE | 21 339 $ | 20 166 $ | 20 918 $ |
| R² | 0,928 | 0,926 | 0,929 |

La MAE de validation représente environ 8,6 % du prix médian de validation (167 050 $). Objectifs de `problem_definition.md` atteints : RMSE-log < 0,16.

## Limites
- **Périmètre :** une seule ville (Ames) et une seule période (2006-2010). Pas d'ajustement à l'inflation ni aux évolutions du marché depuis 2010. Les prédictions pour une autre ville ou une autre année ne sont pas fiables.
- **Erreurs inégales :** les maisons bon marché ou de qualité ≤ 4 sont surestimées (RMSE-log de 0,23 pour Ridge) et les plus chères sous-estimées (biais de −0,04 en moyenne) ; en dollars, l'erreur est plus grande pour les maisons chères (MAE de 23 600 $ pour le quart le plus cher). Quartiers les plus difficiles : OldTown, BrkSide, Crawfor.
- **Ventes atypiques :** aucune variable ne signale une vente à prix très bas (succession, vente familiale). Ces cas produisent les plus grosses erreurs (jusqu'à +0,68 en log).
- **Données d'entrée :** une modalité inconnue d'une variable nominale est ignorée (colonnes à zéro). Une modalité inconnue d'une variable ordinale (échelles de qualité) provoque une erreur explicite.
- **Petits groupes :** quelques modalités ont très peu de maisons (Blueste : 2) ; les estimations pour ces cas sont peu fiables.

## Risques
- Utilisation comme expertise immobilière alors que l'erreur typique est d'environ 14 000 $ et peut dépasser 40 000 $.
- Dérive des données : si les maisons soumises s'éloignent de celles d'Ames 2006-2010, la précision se dégradera. Cette dérive est détectée par `python -m src.monitoring.drift_report` ; seuils et procédure dans `docs/monitoring.md`.
- Biais vers la moyenne : les extrêmes du marché sont mal estimés.

## Mise à jour
Ré-entraînement et promotion selon la procédure du Lot 10 ; cette fiche est à mettre à jour à chaque nouvelle version du modèle.

## Historique des versions
| Version | Date | Modèle | RMSE-log validation | MAE validation | Statut |
|---|---|---|---|---|---|
| 1 | 2026-12-24 | Ridge (alpha = 173,2) | 0,1184 | 14 378 $ | production (premier champion du registre de déploiement, activé par `bootstrap`, décision D-29) |

Procédure et règles : `docs/model_lifecycle.md`.
