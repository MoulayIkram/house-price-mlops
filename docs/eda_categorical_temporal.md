# Analyse exploratoire : variables catégorielles et temporelles

Résultats du notebook 03b, calculés sur les 1460 maisons de train.csv.

## Distributions
Sept variables ont une modalité principale supérieure à 95 % : Utilities (99,9 %), Street (99,6 %), PoolQC (99,5 % de « None »), Condition2 (99,0 %), RoofMatl (98,2 %), Heating (97,8 %) et MiscFeature (96,3 %). Neighborhood a 25 modalités, dont 3 très rares : Blueste (2 maisons), NPkVill (9) et Veenker (11).

## Prix selon les catégories
- Neighborhood : le prix médian va de 88 000 $ (MeadowV) à 315 000 $ (NridgHt).
- OverallQual : le prix médian augmente avec la note, de 50 150 $ (note 1, 2 maisons) à 432 390 $ (note 10, 18 maisons).
- BldgType : 1Fam à 167 900 $ (1220 maisons) contre 127 500 $ pour 2fmCon (31 maisons).
- MSZoning : C (all) est le moins cher (74 700 $, 10 maisons) et FV le plus cher (205 950 $, 65 maisons) ; RL est à 174 000 $ (1151 maisons).
- SaleCondition : les ventes Partial ont un prix médian de 244 600 $ (125 maisons), les ventes Normal 160 000 $ (1198) et Abnorml 130 000 $ (101).

## Variables temporelles
- Aucune maison n'est vendue avant sa construction. Une ligne (Id 524) a une rénovation postérieure à la vente.
- Les ventes sont plus nombreuses de mai à juillet (204, 253 et 234 ventes), mais le prix médian par mois ne montre pas de tendance nette : de 147 000 $ en avril à 185 900 $ en septembre (63 ventes seulement).
- Le prix médian par année reste proche de 164 000 $ de 2006 à 2009 (de 162 000 à 167 000 $). 2010 n'a que 175 ventes car les données s'arrêtent en juillet, avec un prix médian de 155 000 $.

## Association avec le prix (Kruskal-Wallis, η²)
OverallQual (0,66), Neighborhood (0,59), ExterQual (0,47), BsmtQual (0,46), KitchenQual (0,45), GarageFinish (0,42), GarageType (0,36), MSSubClass (0,36), Foundation (0,33) et FireplaceQu (0,31) dominent. OverallCond (0,16), SaleCondition (0,11) et SaleType (0,10) sont plus faibles. MoSold (0,002, p = 0,22) et YrSold (−0,002, p = 0,80) n'ont aucune association avec le prix : la saisonnalité est faible.

## Aberrations
Les maisons Id 524 et 1299 ont des surfaces de 4 676 et 5 642 pi² pour des prix de 184 750 $ et 160 000 $. Toutes deux sont des ventes New / Partial, construites en 2007 et 2008 et vendues la même année. Ces deux maisons sont retirées de l'entraînement (D-07).

## Variables dérivées
Voir derived_features.md.
