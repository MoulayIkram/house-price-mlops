# Règles de qualité des données

La quality gate vérifie les données avant l'entraînement ou la prédiction. Elle rend l'une des trois décisions : ACCEPTÉ, ACCEPTÉ AVEC ALERTES, REJETÉ. Chaque décision est expliquée dans un rapport.

| N° | Règle | Contrôle | Si échec | 
|----|-------|----------|----------|
| R1 | Fichier présent et lisible | Le fichier existe, se lit en CSV | Rejet | 
| R2 | Colonnes obligatoires | Id, Neighborhood, OverallQual, LotArea, GrLivArea, YearBuilt, YrSold et SalePrice à l'entraînement | Rejet | 
| R3 | Types attendus | Les colonnes à plage sont numériques | Rejet | 
| R4 | Plages numériques | OverallQual de 1 à 10, LotArea de 1 à 1 000 000, GrLivArea de 1 à 20 000, YearBuilt de 1800 à 2026, YrSold de 2000 à 2026, SalePrice dans la plage de la config | Rejet | 
| R5 | Modalités autorisées | Valeurs observées dans train.csv, avec leur orthographe réelle (NAmes, C (all), Twnhs…) | Alerte | 
| R6 | Taux de manquants | Alerte si l'écart dépasse 10 points par rapport à la fiche qualité (par exemple LotFrontage à 17,7 %) | Alerte, rejet au-delà d'un seuil à fixer | 
| R7 | Doublons | Aucun doublon sur Id | Rejet | 
| R8 | Cible | SalePrice présent, numérique et dans la plage autorisée | Rejet | 
| R9 | Cohérence des dates | YearBuilt ≤ YrSold et YearRemodAdd ≤ YrSold | Alerte (1 cas connu dans train.csv : Id 524) | |

## Cas de démonstration prévus
- Cas nominal : train.csv est accepté.
- Cas d'échec : un fichier avec une colonne supprimée, une surface négative ou une modalité ordinale inconnue (par exemple KitchenQual = ZZ, rejetée par CategoricalPreprocessor) est rejeté, avec le motif dans le rapport.
