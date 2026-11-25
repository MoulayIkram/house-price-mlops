
# Comparaison des modèles

Conditions identiques pour tous les modèles (src/evaluation/cv.py) : 1458 maisons après le retrait des 2 aberrations (D-07), découpage 80/20 (1166 maisons d'entraînement, 292 de validation), validation croisée à 5 plis sur l'entraînement, graine 42, cible transformée par log1p et métriques calculées en prix réels. Un prix prédit négatif est ramené à 1 $.

## Résultats
| Modèle | RMSE-log (CV) | Écart-type (CV) | MAE (CV) | RMSE (CV) | R² (CV) | RMSE-log (validation) | MAE (validation) | RMSE (validation) | R² (validation) |
|---|---|---|---|---|---|---|---|---|---|
| Linéaire, variables numériques (notebook 05) | 0,1245 | 0,0107 | 15 153 $ | 22 806 $ | 0,918 | 0,1323 | 15 888 $ | 22 081 $ | 0,912 |
| Linéaire, toutes les variables | 0,1160 | 0,0141 | 13 964 $ | 21 041 $ | 0,930 | 0,1282 | 14 572 $ | 20 934 $ | 0,921 |
| Ridge (alpha = 173,2) | 0,1129 | 0,0152 | 13 683 $ | 21 339 $ | 0,928 | 0,1184 | 14 378 $ | 20 166 $ | 0,926 |

Les variables catégorielles améliorent le RMSE-log de 7 % pour la régression linéaire (0,1245 → 0,1160). Avec Ridge, l'amélioration atteint 9 % en validation croisée (0,1129) et 10 % sur la validation (0,1323 → 0,1184). Les objectifs de la définition du problème sont atteints : RMSE-log inférieur à 0,16 et MAE de 14 378 $ sur la validation, soit 8,8 % du prix médian.

## Réglage de alpha (Ridge)
Les variables sont standardisées dans le pipeline, et alpha est choisi par validation croisée seulement.
- Grille large (13 valeurs de 0,001 à 1000) : l'erreur de validation croisée reste proche de 0,116 jusqu'à alpha = 1, atteint son minimum à 0,1130 pour alpha = 100, puis remonte à 0,1204 pour alpha = 1000.
- Surapprentissage pour un alpha faible : l'erreur d'entraînement est de 0,091 contre 0,116 en validation croisée.
- Sous-apprentissage pour un alpha très élevé : à alpha = 1000, l'erreur d'entraînement monte à 0,107 et celle de validation croisée à 0,120.
- Grille resserrée (9 valeurs de 33,3 à 300) : minimum à alpha = 173,2, avec une erreur de 0,1129.

## Ridge contre régression linéaire
- Stabilité : Ridge est meilleur sur les 5 plis, avec des écarts de −0,0008 à −0,0059 (−0,0031 en moyenne). L'écart-type entre plis est un peu plus élevé (0,0152 contre 0,0141), mais les mêmes plis sont les plus faciles et les plus difficiles pour les deux modèles.
- Coefficients de la régression linéaire : les plus forts s'opposent deux à deux sur des variables liées : SaleType_New (+0,100) et SaleCondition_Partial (−0,098), PoolArea (+0,073) et HasPool (−0,073). Ridge les ramène presque à zéro (de 0,001 à 0,009 en valeur absolue).
- Coefficients de Ridge : les plus forts sont OverallQual (0,043), GrLivArea (0,040), TotalSF (0,036), OverallCond (0,030) et 1stFlrSF (0,029), ce qui correspond à l'analyse exploratoire. La norme des coefficients passe de 0,254 à 0,128.

Ridge est le meilleur modèle linéaire à ce stade. Le choix du modèle candidat se fera au Lot 7, avec la Random Forest.
