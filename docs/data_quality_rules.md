# Règles de qualité des données

La quality gate vérifie les données avant l'entraînement ou la prédiction. Elle rend l'une des trois décisions : ACCEPTÉ, ACCEPTÉ AVEC ALERTES, REJETÉ. Chaque décision est expliquée dans un rapport.

| N° | Règle | Contrôle | Si échec |
|----|-------|----------|----------|
| R1 | Fichier présent et lisible | Le fichier existe, se lit en CSV | Rejet |
| R2 | Colonnes obligatoires | Les 79 variables sont présentes (plus SalePrice à l'entraînement) | Rejet |
| R3 | Types attendus | Numérique ou texte selon docs/data_dictionary.csv | Rejet |
| R4 | Plages numériques | Surfaces ≥ 0, années plausibles (par ex. de 1800 à 2030) | Rejet |
| R5 | Modalités autorisées | Valeurs observées dans train.csv, avec leur orthographe réelle (pas celle de la description : NAmes, C (all), Twnhs…) | Alerte |
| R6 | Taux de manquants | Comparé à la fiche qualité (par ex. LotFrontage 17,7 %) : alerte si l'écart dépasse 10 points | Alerte, rejet au-delà d'un seuil à fixer |
| R7 | Doublons | Aucun doublon sur Id | Rejet |
| R8 | Cible (entraînement) | SalePrice présent et strictement positif | Rejet |
| R9 | Cohérence des dates | YearBuilt ≤ YrSold et YearRemodAdd ≤ YrSold | Alerte (1 cas connu dans train.csv : Id 524) |

## Cas de démonstration prévus
- Cas nominal : train.csv est accepté.
- Cas d'échec : un fichier avec une colonne supprimée ou une surface négative est rejeté, avec le motif dans le rapport.