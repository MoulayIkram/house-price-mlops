# Définition du problème

## Cas d'usage
Une agence immobilière d'Ames (Iowa) veut fixer le prix d'annonce d'une maison à partir de ses caractéristiques. L'agent reçoit une estimation de départ et garde le dernier mot.

## Ce qu'on prédit
SalePrice, le prix de vente en dollars. C'est un problème de régression.

## Données
Jeu Kaggle House Prices : 1460 maisons et 79 variables explicatives, ventes de 2006 à 2010. Après le retrait de 2 aberrations (D-07), 1458 maisons servent à l'entraînement. Chaque variable est décrite dans docs/data_dictionary.csv.

## Mesures
- RMSE sur le logarithme du prix (mesure principale, car le prix est très asymétrique)
- MAE en dollars
- R²

## Objectifs
- RMSE-log inférieur ou égal à 0,16 sur la validation
- MAE inférieure à 10 % du prix médian (163 000 $, soit 16 300 $)
- Réponse de l'API en moins de 200 ms
- Un nouveau modèle ne remplace l'ancien que s'il n'est pas moins bon

## Point de départ
La régression linéaire sur la cible transformée (notebook 05, variables numériques seulement) obtient en validation croisée un RMSE-log de 0,124, une MAE de 15 153 $ et un R² de 0,918. Sur le jeu de validation : 0,132, 15 888 $ et 0,912. Les objectifs sont donc atteignables, et 0,16 sert de limite pour accepter un modèle.

## Contraintes
Entraînement en local en quelques minutes, pas de deep learning, Docker, pas de cloud payant, pas de fuite de données entre entraînement et test.

## Risques
- Les données sont anciennes : les prix actuels peuvent être différents.
- Les maisons très grandes ou atypiques sont difficiles à prédire.
- L'erreur peut être plus forte dans certains quartiers.
- Une fuite de données donnerait des résultats trop beaux.

## Hors périmètre
Les autres villes et l'estimation du marché en temps réel.
