# Stratégie de prétraitement des variables catégorielles

Cette stratégie reprend le tableau de la section 3.1 du notebook 04 (Ikram), vérifié et complété avec les audits 01b et 03b (Wissal). Elle est implémentée dans src/preprocessing/categorical.py (tables dans src/config.py, tests dans tests/test_categorical.py) et appliquée dans le notebook 04b.

Règle anti-fuite : tout ce qui est appris (modes, niveaux fréquents, encodeur) l'est sur le jeu d'entraînement seulement.

## Traitement des 43 colonnes texte
| Groupe | Variables | Traitement |
|---|---|---|
| Supprimées (7) | Street, Utilities, PoolQC, MiscFeature, Heating, RoofMatl, Condition2 | Modalité principale supérieure à 95 % |
| Ordinales (17) | ExterQual, ExterCond, HeatingQC, KitchenQual, BsmtQual, BsmtCond, FireplaceQu, GarageQual, GarageCond, BsmtExposure, BsmtFinType1, BsmtFinType2, GarageFinish, LotShape, LandSlope, PavedDrive, Functional | Encodage ordinal, une table de correspondance par échelle |
| Binaire (1) | CentralAir | N = 0, Y = 1 |
| Nominales (18, plus MSSubClass et MoSold) | Alley, Fence, MasVnrType, GarageType, Electrical, LandContour, BldgType, MSZoning, LotConfig, RoofStyle, Foundation, HouseStyle, SaleCondition, SaleType, Condition1, Exterior1st, Exterior2nd, Neighborhood, MSSubClass, MoSold | One-hot, valeurs inconnues ignorées |

## Valeurs manquantes
- Équipement absent (NA documenté) : « None ».
- BsmtExposure et BsmtFinType2 : « None » si BsmtQual est manquant ; sinon modalité la plus fréquente du train (1 ligne chacune).
- Electrical (1 ligne) : modalité la plus fréquente du train.
- MasVnrType (8 lignes) : « None », cohérent avec MasVnrArea = 0.

## Modalités rares
Les niveaux représentant moins de 1 % du train sont regroupés en « Other » pour Electrical, RoofStyle, Foundation, HouseStyle, SaleCondition, SaleType, Condition1, Exterior1st, Exterior2nd et MSSubClass. Neighborhood n'est pas regroupé.

## Valeurs inconnues
Une modalité inconnue d'une variable ordinale est rejetée avec une erreur explicite (règle R5 de la quality gate). Une modalité inconnue d'une variable nominale donne une ligne de zéros dans les colonnes one-hot.

## Résultat
1166 lignes d'entraînement et 292 de validation, 207 colonnes, aucune valeur manquante (voir final_features.md).

## Points à suivre
- MoSold n'a aucune association avec le prix (η² = 0,002) : sa suppression est possible.
- 5 échelles ont un ordre qui ne suit pas le prix : ExterCond, FireplaceQu, BsmtFinType1, BsmtFinType2 et Functional. LotShape est décroissante : l'ordre de la description va dans le sens inverse du prix. L'encodage ordinal sera comparé au one-hot en validation croisée au Lot 6.
- Redondances fortes entre Exterior1st et Exterior2nd (même valeur dans 85 % des lignes), MSSubClass et BldgType (V de Cramér 0,90), MSSubClass et HouseStyle (0,84). Les variables sont conservées, elles seront réexaminées avec l'importance des variables (Lot 7).
