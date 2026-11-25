# Fiche qualité des données

## Fichier source
- Fichier : data/raw/train.csv (Kaggle, House Prices)
- Taille : 1460 lignes, 81 colonnes (Id, 79 variables, SalePrice)
- Empreinte SHA-256 : 1e18addf81e5e4d347cc17ee6075bbe4a42b7fa26b9e5b063e8f692a5f929d41
- Doublons sur Id : 0
- Après le retrait de 2 aberrations (D-07) : 1458 lignes pour l'entraînement.

## Valeurs manquantes
19 colonnes contiennent des NA.

### Manquants structurels (équipement absent, NA documenté)
| Variable | Nb de NA | Sens du NA | Vérifié avec |
|---|---|---|---|
| PoolQC | 1453 | Pas de piscine | PoolArea = 0 (100 %) |
| MiscFeature | 1406 | Aucun équipement divers | MiscVal = 0 (100 %) |
| Alley | 1369 | Pas d'allée | documentation seule |
| Fence | 1179 | Pas de clôture | documentation seule |
| FireplaceQu | 690 | Pas de cheminée | Fireplaces = 0 (100 %) |
| GarageType, GarageFinish, GarageQual, GarageCond | 81 | Pas de garage | GarageArea = 0 (100 %) |
| BsmtQual, BsmtCond, BsmtFinType1 | 37 | Pas de sous-sol | TotalBsmtSF = 0 (100 %) |
| BsmtExposure, BsmtFinType2 | 38 | 37 sans sous-sol + 1 vrai manquant | TotalBsmtSF = 0 (97 %) |

### Vrais manquants (traités au prétraitement)
| Variable | Nb | Remarque |
|---|---|---|
| LotFrontage | 259 (17,7 %) | Longueur de façade non relevée |
| GarageYrBlt | 81 | Pas de garage : l'année n'a pas de sens |
| MasVnrType | 8 | Les mêmes lignes que MasVnrArea |
| MasVnrArea | 8 | Les mêmes lignes que MasVnrType |
| Electrical | 1 | Une seule ligne |
| BsmtExposure, BsmtFinType2 | 1 chacune | Une ligne avec sous-sol mais valeur manquante |

## Cas MasVnrType
Avec la lecture par défaut de pandas, la modalité « None » est prise pour un manquant (872 valeurs). Avec la lecture du projet (src/config.py), il n'y a que 8 vrais manquants.

## Écarts entre la documentation et les données
| Variable | Valeur dans les données | Dans la description |
|---|---|---|
| MSZoning | C (all) | C |
| Neighborhood | NAmes | Names |
| BldgType | 2fmCon, Duplex, Twnhs | 2FmCon, Duplx, TwnhsI |
| Exterior2nd | Brk Cmn, CmentBd, Wd Shng | BrkComm, CemntBd, WdShing |

Noms de variables : la description écrit Bedroom et Kitchen, le CSV BedroomAbvGr et KitchenAbvGr.

## Variables quasi constantes (modalité principale supérieure à 95 %)
Utilities (99,9 %), Street (99,6 %), PoolQC (99,5 % de « None »), Condition2 (99,0 %), RoofMatl (98,2 %), Heating (97,8 %), MiscFeature (96,3 % de « None »). LandSlope (94,7 %) et Alley (93,8 %) restent sous le seuil et sont conservées.

## Incohérence temporelle
Une ligne (Id 524) a une rénovation en 2008 (YearRemodAdd) postérieure à sa vente en 2007 (YrSold). Aucune maison n'est vendue avant sa construction.

## Valeurs aberrantes
4 maisons ont une surface habitable supérieure à 4000 pi². Deux d'entre elles sont vendues à bas prix : Id 524 (4 676 pi², 184 750 $) et Id 1299 (5 642 pi², 160 000 $). Ce sont deux ventes New / Partial, retirées de l'entraînement (D-07). Les deux autres ont un prix supérieur à 300 000 $ et sont conservées.
