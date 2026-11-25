# Variables dérivées

Corrélations de Spearman avec SalePrice, calculées dans notebooks/03b_eda_categorical_temporal.ipynb sur les 1460 maisons.

| Variable | Formule | Preuve (EDA) | Priorité | Dans le code |
|---|---|---|---|---|
| TotalSF | TotalBsmtSF + 1stFlrSF + 2ndFlrSF | Spearman 0,82, plus élevé que GrLivArea (0,73) | haute | derived.py |
| TotalBath | FullBath + 0,5 × HalfBath + BsmtFullBath + 0,5 × BsmtHalfBath | Spearman 0,70 | haute | derived.py |
| HouseAge | YrSold − YearBuilt | Spearman −0,65 ; aucune valeur négative | haute | derived.py |
| RemodAge | YrSold − YearRemodAdd | Spearman −0,58 ; 1 cas où YearRemodAdd est postérieure à YrSold (Id 524) | moyenne | derived.py |
| HasFireplace | Fireplaces > 0 | Prix médian 191 000 $ avec, 135 000 $ sans (770 maisons avec) | moyenne | derived.py |
| IsNew | YrSold = YearBuilt | 243 289 $ contre 159 500 $, mais 64 maisons seulement | moyenne | derived.py |
| TotalPorchSF | OpenPorchSF + EnclosedPorch + 3SsnPorch + ScreenPorch | Spearman 0,27, faible | faible | derived.py |
| HasBasement | TotalBsmtSF > 0 | 165 000 $ contre 101 800 $, mais 37 maisons seulement sans sous-sol | faible | derived.py |
| IsRemodeled | YearRemodAdd ≠ YearBuilt | 155 000 $ contre 170 000 $ : les maisons rénovées sont plus anciennes (âge médian de 52,5 ans contre 29) | faible | derived.py |
| HasPool | PoolArea > 0 | 235 000 $ contre 162 900 $, mais 7 maisons seulement | faible | numerical.py |
