# Fiche qualité des données

## Fichier source
- Fichier : data/raw/train.csv (Kaggle, House Prices)
- Taille : 1460 lignes, 81 colonnes (Id, 79 variables, SalePrice)
- Empreinte SHA-256 : 1e18addf81e5e4d347cc17ee6075bbe4a42b7fa26b9e5b063e8f692a5f929d41
- Doublons sur Id : 0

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

### Vrais manquants (à traiter au Lot 4)
| Variable | Nb | Remarque |
|---|---|---|
| LotFrontage | 259 (17,7 %) | Longueur de façade non relevée |
| GarageYrBlt | 81 | Pas de garage : l'année n'a pas de sens |
| MasVnrType | 8 | Les mêmes lignes que MasVnrArea |
| MasVnrArea | 8 | Les mêmes lignes que MasVnrType |
| Electrical | 1 | Une seule ligne |
| BsmtExposure, BsmtFinType2 | 1 chacune | Une ligne avec sous-sol mais valeur manquante |

## Écarts entre la documentation et les données
| Variable | Valeur dans les données | Dans la description |
|---|---|---|
| MSZoning | C (all) | C |
| Neighborhood | NAmes | Names |
| BldgType | 2fmCon, Duplex, Twnhs | 2FmCon, Duplx, TwnhsI |
| Exterior2nd | Brk Cmn, CmentBd, Wd Shng | BrkComm, CemntBd, WdShing |

Noms de variables : la description écrit Bedroom et Kitchen, le CSV BedroomAbvGr et KitchenAbvGr.

## Variables quasi constantes (modalité principale > 97 %)
Utilities (99,9 %), Street (99,6 %), Condition2 (99,0 %), RoofMatl (98,2 %), Heating (97,8 %).

## Valeurs aberrantes candidates
Voir les notebooks d'Ikram (grandes surfaces GrLivArea). Rien n'est supprimé à ce stade.

## Cas MasVnrType
Avec la lecture par défaut de pandas, la modalité « None » est prise pour un manquant (872 valeurs). Avec la lecture du projet (src/config.py), il n'y a que 8 vrais manquants.