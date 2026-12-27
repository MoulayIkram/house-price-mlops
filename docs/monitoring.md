# Surveillance de la dérive des données

## À quoi ça sert
Un modèle déployé peut devenir moins bon sans qu'aucune erreur n'apparaisse : les maisons qu'on lui soumet changent (plus grandes, plus récentes, d'autres quartiers) ou un client se trompe d'unité. On compare donc les **entrées récentes** de l'API au **jeu de référence** (les maisons d'entraînement). La surveillance de l'**erreur** du modèle (prix réels contre prédictions) est un autre outil, documenté par Ikram ; les deux se complètent (tableau plus bas).

## Ce qui est surveillé
| Variable | Traitée comme | Mesures |
|---|---|---|
| `GrLivArea` (surface habitable) | numérique | PSI et test de Kolmogorov-Smirnov |
| `YearBuilt` (année de construction) | numérique | PSI et test de Kolmogorov-Smirnov |
| `OverallQual` (qualité, 1 à 10) | catégorielle (10 niveaux) | test du khi-deux |
| `Neighborhood` (quartier) | catégorielle | test du khi-deux |

Seuls les quatre champs que tout client doit envoyer sont suivis. Les autres champs de l'API reçoivent des valeurs par défaut : les suivre ferait apparaître une fausse dérive.

## Les mesures
- **PSI** (indice de stabilité de population) : on découpe la variable en 5 tranches égales de la référence et on compare les parts de la fenêtre récente. `PSI = somme((courant - référence) x ln(courant / référence))`. 0 veut dire « identique ».
- **Kolmogorov-Smirnov** : test qui dit si deux échantillons suivent la même loi (valeur p).
- **Khi-deux** : test qui compare les effectifs observés aux effectifs attendus d'après la référence. Les niveaux trop rares et les niveaux jamais vus sont regroupés dans « autre » ; un nouveau quartier apparaît donc comme une dérive.

## Seuils (dans `src/config.py`, `DRIFT_*`)
| Mesure | Avertissement | Alerte |
|---|---|---|
| PSI | 0,10 | 0,25 |
| Valeur p (KS, khi-deux) | moins de 0,01 | moins de 0,001 |
| Fenêtre minimale | moins de 100 prédictions : pas de verdict (`insufficient_data`) | |

Le verdict d'une variable est le plus sévère de ses mesures, le verdict global est le plus sévère des variables. Fenêtre recommandée : **200 prédictions**.

## Pourquoi ces seuils : la simulation
`python -m src.monitoring.drift_simulate` compare 200 fois une fenêtre de données à une référence tirée du même jeu (graine 42) :

| Scénario | Fenêtre | Alerte | Avertissement ou pire |
|---|---|---|---|
| inchangé | 100 | 0,5 % | 13,5 % |
| inchangé | 200 | 2,5 % | 8,5 % |
| surfaces +20 % | 100 / 200 | 93,5 % / 99,5 % | 99,0 % / 100 % |
| maisons plus récentes (+10 ans) | 100 / 200 | 96,5 % / 100 % | 100 % |
| qualité +1 | 100 / 200 | 99,5 % / 100 % | 100 % |
| 40 % des maisons dans un même quartier | 100 / 200 | 94,5 % / 100 % | 98,5 % / 100 % |
| erreur d'unité (m² au lieu de pieds carrés) | 100 / 200 | 100 % / 100 % | 100 % |

Lecture : sur des données inchangées, l'alerte se déclenche rarement (0,5 à 2,5 %). Toutes les dérives simulées sont détectées dans au moins 93,5 % des cas, et dans plus de 99 % avec 200 prédictions. Un **avertissement** est plus fréquent sur des données normales (8 à 14 %) : c'est un signal à surveiller, pas un incident.

## Lancer le rapport
Avec Docker (le journal est dans le conteneur) :
```powershell
docker compose exec api python -m src.monitoring.drift_report --last 200
```
En local (API lancée avec `uvicorn`, journal dans `logs/`) :
```powershell
python -m src.monitoring.drift_report --log-dir logs --reference-file data\processed\train_prepared.csv
```
Options : `--last N` (dernières prédictions), `--since 2026-12-25`, `--save fichier.json`.

Code de sortie : **0** (ok, avertissement ou pas assez de données), **1** (alerte), **2** (aucune référence).

La référence est rangée avec chaque version du modèle (artefact `reference/reference.csv` du run MLflow). Après une promotion ou un retour arrière, le rapport utilise donc la référence du champion en cours. Une version enregistrée avant le lot 14 n'en a pas : il faut la ré-enregistrer.

## Procédure de réaction
**Alerte**
1. **Confirmer.** Relancer le rapport avec `--last 400 --save reports/monitoring/derive.json`. Le verdict désigne la ou les variables en cause.
2. **Regarder les valeurs.** `docker compose exec api tail -n 5 /app/logs/predictions.jsonl`.
3. **Chercher la cause.**
   - *Incident de données* (unité, champ décalé, trafic de test) : corriger à la source auprès du client. Aucune action sur le modèle. Refaire un rapport après 200 nouvelles prédictions.
   - *Changement réel* : passer à l'étape 4.
4. **Regarder l'erreur du modèle** (suivi d'Ikram, avec les prix réels reçus par `POST /predictions/{id}/actual`). Si l'erreur n'augmente pas, on surveille. Si elle augmente, on ré-entraîne.
5. **Ré-entraîner** avec les données récentes (les nouvelles ventes ajoutées à `data/raw/train.csv`) : `python -m src.pipeline all --author <prenom> --register`. La nouvelle version N reçoit sa propre référence.
6. **Valider.** Écrire N dans `docs/model_card.md`, puis `python -m src.registry validate --version N`. La porte exige des seuils d'erreur respectés, pas de dégradation par rapport au champion, des tests verts et une fiche à jour.
7. **Promouvoir.** `python -m src.registry promote --version N`, puis `docker compose restart api` et le test de fumée.
8. **Contrôler.** Nouveau rapport de dérive après 200 prédictions. En cas de problème : `python -m src.registry rollback` et `docker compose restart api`.
9. **Consigner** l'incident et la décision dans `docs/decision_log.md`.

**Avertissement :** refaire le rapport à la fenêtre suivante. Deux avertissements consécutifs sur la même variable : traiter comme une alerte à partir de l'étape 2.

**Pas assez de données :** attendre au moins 100 prédictions (200 de préférence).

## Dérive et erreur ensemble
| Dérive des données | Erreur du modèle | Interprétation | Action |
|---|---|---|---|
| alerte | en hausse | le modèle ne connaît plus ces maisons | ré-entraîner (étapes 5 à 8) |
| alerte | stable | entrées inhabituelles mais bien gérées, ou incident de données | enquêter (étape 3), surveiller |
| aucune | en hausse | le marché ou la relation prix-caractéristiques a changé | ré-entraîner |
| aucune | stable | tout va bien | rien |

## Limites connues
- Quatre variables seulement sont suivies, et la référence est le jeu d'entraînement, pas des données de production.
- Aucun ré-entraînement automatique : un humain décide (D-36).
- Le journal est un fichier dans un volume : adapté à un projet de cette taille.
- Les valeurs de la simulation viennent des mêmes données que la référence : sur de vraies données, la fréquence des avertissements peut différer.