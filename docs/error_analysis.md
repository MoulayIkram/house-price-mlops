# Lot 7 : importance des variables, analyse des erreurs et stabilité

Résultats de `python -m src.analysis.run_lot7` (tableaux et figures dans `reports/lot7/`).
Conditions identiques à `model_comparison.md` : 1458 maisons, découpage 80/20 (graine 42), 292 maisons de validation, cible log1p, erreurs en prix réels. Les trois modèles sont : régression linéaire (toutes les variables), Ridge (alpha = 173,2) et Random Forest (300 arbres, `max_features` = 0,7, `min_samples_leaf` = 2).

L'erreur logarithmique d'une maison est `log(prix prédit) − log(prix réel)` : positive = maison surestimée, négative = sous-estimée.

## 1. Importance des variables

**Par impureté (Random Forest, 200 colonnes encodées).** Deux variables portent 68 % de l'importance : TotalSF (0,370) et OverallQual (0,314). Viennent ensuite GarageArea (0,023), GrLivArea (0,023), ExterQual (0,021), HouseAge (0,020) et GarageCars (0,016). La variable dérivée TotalSF, créée au Lot 4, est donc la plus utilisée par la forêt.

**Par permutation (validation, 79 colonnes d'origine, hausse du RMSE-log).**

| Rang | Random Forest | Ridge |
|---|---|---|
| 1 | OverallQual (0,071) | OverallQual (0,022) |
| 2 | 2ndFlrSF (0,054) | 1stFlrSF (0,021) |
| 3 | TotalBsmtSF (0,052) | MSZoning (0,019) |
| 4 | 1stFlrSF (0,048) | TotalBsmtSF (0,014) |
| 5 | YearBuilt (0,010) | YearBuilt (0,014) |

**Comparaison avec l'EDA (corrélation de Spearman avec le prix).** L'EDA classe OverallQual (0,81), GrLivArea (0,73), GarageCars (0,69), YearBuilt (0,65) et GarageArea (0,65) en tête.
- Accord : OverallQual est première partout ; YearBuilt est dans le haut du classement des deux côtés.
- 1stFlrSF, 2ndFlrSF et TotalBsmtSF sont très haut en permutation mais pas dans le haut de la corrélation (2ndFlrSF : rang 20 en EDA, rang 2 pour la forêt). Raison : TotalSF = sous-sol + 1er + 2e étage. Mélanger une de ces trois colonnes brutes casse aussi TotalSF, donc la permutation mesure l'effet de la colonne et celui de la variable dérivée. GrLivArea (rang 2 en EDA) n'est que 8e pour la forêt, car TotalSF contient la même information.
- OverallCond est 8e pour Ridge alors que sa corrélation avec le prix est faible (rang 26 en EDA). À qualité égale, l'état général fait varier le prix : un effet conditionnel que la corrélation seule ne montre pas.
- Garage (GarageCars, GarageArea) est haut en EDA mais bas en permutation : ces variables sont redondantes avec la surface et la qualité (multicolinéarité vue au Lot 3).
- Limite : en cas de variables corrélées, la permutation répartit l'importance entre elles ; les valeurs ne s'additionnent pas.
- MSZoning est 3e pour Ridge (non confirmé par l'EDA, η² faible). À vérifier : probablement les modalités rares (C (all), FV) qui reçoivent un grand coefficient.

## 2. Erreurs par groupe (validation)

**Par tranche de prix (quartiles, 73 maisons chacune).**

| Tranche | RMSE-log linéaire / Ridge / RF | MAE Ridge | Biais Ridge / RF |
|---|---|---|---|
| Q1 (moins chers) | 0,184 / 0,167 / 0,214 | 11 020 $ | +0,055 / +0,094 |
| Q2 | 0,081 / 0,082 / 0,105 | 8 851 $ | −0,010 / −0,012 |
| Q3 | 0,103 / 0,097 / 0,087 | 14 049 $ | +0,016 / −0,004 |
| Q4 (plus chers) | 0,121 / 0,109 / 0,119 | 23 591 $ | −0,043 / −0,040 |

- En dollars, l'erreur est la plus grande sur les maisons chères (MAE de 23 à 25 k$ en Q4) ; en erreur relative, c'est sur les moins chères (RMSE-log jusqu'à 0,21 en Q1). C'est l'effet attendu du log : l'objectif RMSE-log pénalise les erreurs relatives.
- Les trois modèles surestiment les maisons les moins chères (biais positif en Q1) et sous-estiment les plus chères (biais négatif en Q4) : leurs prédictions sont « ramenées vers la moyenne ». La forêt est la plus touchée en Q1 (+0,094).

**Par qualité globale.** RMSE-log linéaire / Ridge / RF : notes 1-4 (29 maisons) 0,232 / 0,234 / 0,289 ; notes 5-6 (141) 0,109 / 0,090 / 0,114 ; notes 7-8 (111) 0,114 / 0,106 / 0,112 ; notes 9-10 (11) 0,101 / 0,090 / 0,089. Les maisons de qualité 4 ou moins sont les plus mal prédites, par tous les modèles : peu d'exemples, et prix très variables pour une même note.

**Par quartier (au moins 8 maisons en validation, donc 14 quartiers sur 25 ; les petits échantillons sont à lire avec prudence).**
- Les plus difficiles : OldTown (RMSE-log 0,225 linéaire, 0,168 Ridge, 0,170 RF), BrkSide (0,15 à 0,17), Crawfor (0,15 à 0,19 ; la forêt sous-estime de 0,138 en moyenne).
- Les plus faciles : Timber (0,048 à 0,063), CollgCr (0,063 à 0,067), Sawyer (0,062 à 0,073).
- Ridge corrige nettement la régression linéaire à OldTown (0,225 → 0,168) et Somerst (0,140 → 0,068).

## 3. Les 20 plus grosses erreurs

Classées par erreur logarithmique absolue (fichiers `top20_errors_<modèle>.csv`). Huit maisons figurent dans le top 20 des trois modèles : Id 31, 219, 278, 480, 534, 590, 917 et 1433.
- Six sont surestimées par les trois modèles (Id 31, 480, 534, 590, 917, 1433) : maisons bon marché (35 311 $ à 89 471 $) de qualité 1 à 5, situées à IDOTRR, OldTown ou BrkSide. Exemple : Id 31 (IDOTRR, qualité 4) est vendue 40 000 $ et prédite à 79 273 $ par Ridge (+0,68).
- Deux sont sous-estimées par les trois : Id 219 (Crawfor, qualité 7, vendue 311 500 $, prédite de 202 737 $ à 245 056 $) et Id 278 (Gilbert, qualité 4, vendue 141 000 $, prédite de 103 122 $ à 110 859 $).
- Composition du top 20 : 7 à 8 maisons de qualité ≤ 4 ; 10 à 13 maisons à moins de 130 000 $ ; OldTown, IDOTRR et BrkSide reviennent dans chaque liste.
- Piste : ces maisons ressemblent à des ventes particulières (prix très bas pour la qualité et le quartier). Les modèles n'ont aucune variable qui l'indique. Aucune n'est supprimée : le Lot 3 a limité la suppression aux deux aberrations de surface (D-07).

## 4. Stabilité selon la graine (10 graines : 42, 0 à 8)

Le découpage et la forêt changent avec la graine ; la validation croisée n'est pas utilisée ici.

| Modèle | RMSE-log (moyenne ± écart-type) | MAE moyenne | R² moyen |
|---|---|---|---|
| Régression linéaire | 0,1149 ± 0,0110 | 14 197 $ | 0,928 |
| Ridge | **0,1116 ± 0,0088** | 14 068 $ | 0,929 |
| Random Forest | 0,1317 ± 0,0100 | 16 538 $ | 0,891 |

- Ridge a le meilleur RMSE-log moyen et le plus petit écart-type. Il bat la régression linéaire sur 9 graines sur 10 et la forêt sur 10 sur 10.
- La graine 42 est un découpage plutôt difficile (Ridge : 0,1184 contre 0,1116 en moyenne). Le chiffre de validation du Lot 6 est donc un peu pessimiste.
- L'écart entre graines (≈ 0,009) est du même ordre que l'écart entre Ridge et la régression linéaire (≈ 0,003) : on compare les modèles graine par graine, pas sur les moyennes seules.

## 5. Ajustements ciblés testés (10 graines, comparés à Ridge)

| Variante | RMSE-log moyen | Écart moyen vs Ridge | Graines meilleures |
|---|---|---|---|
| Ridge sans HasBasement ni IsRemodeled | 0,1117 | +0,0001 | 5 / 10 |
| Mélange 70 % Ridge + 30 % forêt (moyenne géométrique) | 0,1098 | −0,0018 | 8 / 10 |
| Mélange 85 % Ridge + 15 % forêt | 0,1098 | −0,0018 | 10 / 10 |

- Retirer les deux variables provisoires (D-17) ne change rien (écart nul, validation croisée 0,1130 contre 0,1129) : on les garde, sans preuve qu'elles servent ni qu'elles gênent.
- Le mélange gagne environ 1,6 % de RMSE-log. Cause plausible : la forêt se trompe autrement que Ridge. Mais le gain est faible, les poids ont été choisis sur ces mêmes graines (donc optimiste) et le mélange demande deux modèles à enregistrer, servir et surveiller. **Non adopté** à ce stade ; à confirmer par validation croisée avant toute adoption.

## 6. Conclusion pour la décision du modèle candidat

Ridge est le meilleur sur toutes les mesures globales : validation croisée (0,1129), validation (0,1184), 10 graines (0,1116), plus petit écart entre plis et entre graines. La Random Forest (réglée avec les paramètres du notebook 06) ne dépasse pas les modèles linéaires. Les plus grosses erreurs se concentrent sur les maisons bon marché et de faible qualité, surestimées par tous les modèles.

Proposition à valider avec Ikram : **modèle candidat = Ridge**. Attention : le modèle actuellement enregistré comme `champion` dans le registre (`src/models/register_model.py`) est la régression linéaire, avec ses métriques de validation écrites à la main. À corriger au Lot 10 si Ridge est confirmé.
