# Liste finale des variables

Jeu obtenu par la chaîne `NumericalPreprocessor` → `DerivedFeatures` → prétraitement catégoriel (notebook 04b), sur les mêmes lignes que le notebook 05 (1458 maisons après retrait des 2 aberrations).

## Dimensions
| Jeu | Lignes | Colonnes | Valeurs manquantes |
|---|---|---|---|
| Entraînement | 1166 | 207 | 0 |
| Validation | 292 | 207 | 0 |

Les colonnes de l'entraînement et de la validation sont identiques et dans le même ordre. Empreinte du jeu d'entraînement (hash pandas des valeurs arrondies à 6 décimales) : 17643492363468057495.

## Composition des 207 colonnes
| Groupe | Colonnes |
|---|---|
| Ordinales et binaire | 18 |
| One-hot (20 variables nominales) | 142 |
| Numériques (dont les variables dérivées) | 47 |

### Ordinales et binaire (CentralAir)
ExterQual, ExterCond, HeatingQC, KitchenQual, BsmtQual, BsmtCond, FireplaceQu, GarageQual, GarageCond, BsmtExposure, BsmtFinType1, BsmtFinType2, GarageFinish, LotShape, LandSlope, PavedDrive, Functional, CentralAir

### One-hot (nombre de colonnes par variable)
Alley (3), Fence (5), MasVnrType (4), GarageType (7), Electrical (4), LandContour (4), BldgType (5), MSZoning (5), LotConfig (5), RoofStyle (3), Foundation (5), HouseStyle (6), SaleCondition (5), SaleType (4), Condition1 (6), Exterior1st (11), Exterior2nd (11), Neighborhood (25), MSSubClass (12), MoSold (12)

### Numériques
LotFrontage, LotArea, OverallQual, OverallCond, YearBuilt, YearRemodAdd, MasVnrArea, BsmtFinSF1, BsmtFinSF2, BsmtUnfSF, TotalBsmtSF, 1stFlrSF, 2ndFlrSF, LowQualFinSF, GrLivArea, BsmtFullBath, BsmtHalfBath, FullBath, HalfBath, BedroomAbvGr, KitchenAbvGr, TotRmsAbvGrd, Fireplaces, GarageYrBlt, GarageCars, GarageArea, WoodDeckSF, OpenPorchSF, EnclosedPorch, 3SsnPorch, ScreenPorch, PoolArea, MiscVal, YrSold, HasGarage, HasPool, LotArea_log, OpenPorchSF_log, TotalSF, HouseAge, RemodAge, TotalBath, TotalPorchSF, HasFireplace, HasBasement, IsRemodeled, IsNew

## Variables supprimées (7)
Street, Utilities, PoolQC, MiscFeature, Heating, RoofMatl, Condition2.

Le jeu prétraité est écrit dans `data/processed/` (ignoré par Git) et se régénère en relançant le notebook 04b.
