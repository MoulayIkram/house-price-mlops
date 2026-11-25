# Traçabilité : décision de prétraitement → justification

| Décision | Justification | Source |
|---|---|---|
| Suppression de 7 variables | Modalité principale entre 96,3 % et 99,9 % : Utilities 99,9, Street 99,6, PoolQC 99,5, Condition2 99,0, RoofMatl 98,2, Heating 97,8, MiscFeature 96,3 | 03b, data_quality_sheet.md |
| Équipement absent → « None » | NA documentés et vérifiés : PoolArea, GarageArea et TotalBsmtSF valent 0 pour 100 % des NA | 01b |
| BsmtExposure et BsmtFinType2 : un vrai manquant chacune | 38 NA pour 37 maisons sans sous-sol | 01b |
| MasVnrType → « None » | Les 8 manquants sont sur les mêmes lignes que MasVnrArea | 01b |
| Electrical → modalité la plus fréquente | 1 seule ligne manquante ; SBrkr représente 91,4 % des maisons | 01b |
| Encodage ordinal des échelles de qualité | Médianes croissantes : ExterQual de 83 500 à 364 606 $, KitchenQual de 111 750 à 325 000 $ ; η² de 0,47 et 0,45 | 03b, 04b |
| Échelles à comparer au one-hot | Non monotones : ExterCond, FireplaceQu, BsmtFinType1, BsmtFinType2, Functional ; LotShape décroissante | 04b |
| Neighborhood en one-hot, sans regroupement | η² = 0,59 ; médianes de 88 000 à 315 000 $ ; l'encodage par la cible provoquerait une fuite | 03b |
| MSSubClass traitée comme une catégorie | Code de type de logement, η² = 0,36 | 03b |
| MoSold traité comme une catégorie, suppression possible | η² = 0,002, p = 0,22 | 03b |
| Modalités rares (moins de 1 %) → « Other » | Plusieurs niveaux de moins de 12 maisons (SaleCondition : AdjLand 4, Alloca 12) | 04b |
| SaleCondition et SaleType conservées | η² de 0,11 et 0,10 ; les ventes Partial ont un prix médian de 244 600 $ (125 maisons) | 03b |
| Modalité ordinale inconnue → erreur | Règle R5 de la quality gate ; démonstration avec KitchenQual = ZZ | 04b, data_quality_rules.md |
