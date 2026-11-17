# Définition du problème

## Cas d'usage
Une agence immobilière d'Ames (Iowa) veut fixer le prix d'annonce d'une maison à partir de ses caractéristiques. L'agent reçoit une estimation de départ et garde le dernier mot.

## Ce qu'on prédit
SalePrice, le prix de vente en dollars. C'est un problème de régression.

## Données
Jeu Kaggle House Prices : 1460 maisons, 79 variables, ventes de 2006 à 2010.

## Comment on mesure
- RMSE sur le logarithme du prix (mesure principale)
- MAE en dollars
- R²

## Objectifs
À confirmer avec les résultats du Lot 6 :
- RMSE-log inférieur ou égal à 0,16
- MAE inférieure à 10 % du prix médian
- Réponse de l'API en moins de 200 ms
- Un nouveau modèle ne remplace l'ancien que s'il n'est pas moins bon

## Contraintes
Entraînement en local en quelques minutes, pas de deep learning, Docker, pas de cloud payant, pas de fuite de données entre entraînement et test.

## Risques
- Les données sont anciennes : les prix actuels peuvent être différents.
- Les maisons très grandes ou atypiques sont difficiles à prédire.
- L'erreur peut être plus forte dans certains quartiers.
- Une fuite de données donnerait des résultats trop beaux.

## Hors périmètre
Les autres villes et l'estimation du marché en temps réel.