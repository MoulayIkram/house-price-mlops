# Variables dérivées : hypothèses

Corrélations de Spearman avec SalePrice, calculées dans notebooks/03b_eda_categorical_temporal.ipynb.

| Variable | Formule | Preuve (EDA) | Priorité | Dans derived.py ? |
|---|---|---|---|---|
| TotalSF | TotalBsmtSF + 1stFlrSF + 2ndFlrSF | Spearman 0,82, plus élevé que GrLivArea (0,73) | haute | oui |
| TotalBath | FullBath + 0,5 × HalfBath + BsmtFullBath + 0,5 × BsmtHalfBath | Spearman 0,70 | haute | oui |
| HouseAge | YrSold − YearBuilt | Spearman −0,65 ; aucune valeur négative | haute | oui |
| RemodAge | YrSold − YearRemodAdd | Spearman −0,58 ; 1 cas YearRemodAdd > YrSold (Id 524) | moyenne | oui |
| HasFireplace | Fireplaces > 0 | Prix médian 191 000 $ avec, 135 000 $ sans (770 maisons avec) | moyenne | oui |
| IsNew | YrSold = YearBuilt | 243 289 $ contre 159 500 $, mais 64 maisons seulement | moyenne | oui |
| PorchSF | OpenPorchSF + EnclosedPorch + 3SsnPorch + ScreenPorch | Spearman 0,27, faible | faible | oui (TotalPorchSF) |
| HasBasement | TotalBsmtSF > 0 | 165 000 $ contre 101 800 $, mais 37 maisons seulement sans sous-sol | faible | oui |
| IsRemodeled | YearRemodAdd ≠ YearBuilt | 155 000 $ contre 170 000 $ : les maisons rénovées sont plus anciennes (âge médian 52,5 ans contre 29) | faible | oui |