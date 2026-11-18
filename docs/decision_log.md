# Journal de décisions

Ici on note les décisions importantes du projet, avec la raison et où on peut le vérifier.

| N° | Date | Décision | Pourquoi | Preuve | Qui |
|----|------|----------|----------|--------|-----|
| 1 | 2026-11-17 | On travaille en local avec Python 3.12 (Wissal) et 3.13 (Ikram). Une seule version sera choisie pour Docker. | Les versions fixées dans requirements.txt marchent sur les deux. | pytest passe chez les deux | Wissal |
| 2 | 2026-11-14 | Graine aléatoire fixée à 42, définie à un seul endroit. | Avoir les mêmes résultats à chaque exécution. | src/config.py | Ikram |
| 3 | 2026-11-14 | On lit le CSV en gardant seulement « NA » comme valeur manquante. | « None » est une vraie catégorie (ex. MasVnrType), pandas la prend pour un manquant par erreur. | src/config.py | Ikram |
| 4 | 2026-11-14 | Découpage 80/20 et validation croisée à 5 plis. | Choix classique pour un jeu de 1460 lignes. | src/config.py | Ikram |
| 5 | 2026-11-17 | Les versions des bibliothèques sont fixées dans requirements.txt. | Même environnement pour tout le monde et pour la CI. | requirements.txt | Wissal |
| 6 | 2026-11-17 | L'audit des catégorielles est dans un notebook séparé (01b). Il est fusionné avec celui d'Ikram dans le dictionnaire et la fiche qualité. | Éviter les conflits Git sur les gros notebooks | notebooks/01b_audit_categorical.ipynb, docs/data_dictionary.csv | Wissal |
| 7 | 2026-11-17 | Les listes de valeurs autorisées utiliseront l'orthographe des données (NAmes, C (all)…) et pas celle de la description. | Sinon la quality gate rejetterait des données valides | docs/data_quality_sheet.md | Wissal |

## À décider ensemble
- L'idée "en plus" du projet (intervalle de prédiction, promotion du modèle selon un coût, ou ré-entraînement déclenché par une alerte de dérive).
- Un jeu de test final mis de côté avant la modélisation (test.csv de Kaggle n'a pas de prix, il ne peut pas servir à évaluer).
- Le traitement des 2 grandes maisons aberrantes (GrLivArea) : à confirmer avec Ikram, qui semble déjà les retirer.