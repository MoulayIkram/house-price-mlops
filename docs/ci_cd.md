# Intégration et livraison continues

## Les deux workflows
| Fichier | Quand | Rôle | Responsable |
|---|---|---|---|
| `.github/workflows/ci.yml` | Pull Request vers `main` et fusion dans `main` | Qualité du code : `ruff` (analyse et format), tests, couverture minimale de 75 % | Ikram |
| `.github/workflows/build-image.yml` | Pull Request qui touche l'image ; fusion dans `main` ; étiquette `v*` | Construire l'image, lancer le test de fumée, publier dans GHCR (hors Pull Request) | Wissal |

## Ce que fait `build-image.yml`
1. Installe Python 3.13 et les dépendances (avec cache).
2. Construit l'image Docker (cache GitHub Actions).
3. Démarre `mlflow` et `api` avec `docker compose`, enregistre un premier modèle et l'active (`bootstrap`).
4. Lance `python -m src.deploy.smoke_test` : 5 contrôles.
5. Arrête les services (toujours) ; en cas d'échec, affiche les journaux des conteneurs.
6. Hors Pull Request : étiquette et publie **la même image** que celle qui a passé le test.

## Étiquettes de l'image publiée
Image : `ghcr.io/<propriétaire>/<dépôt>` (en minuscules).
| Événement | Étiquettes |
|---|---|
| Fusion dans `main` | `sha-<7 caractères du commit>` et `latest` |
| Étiquette git `v1.0.0` | `sha-<7 caractères du commit>` et `1.0.0` |
| Pull Request | rien n'est publié |

Les images publiées sont visibles sur GitHub, dans la colonne de droite du dépôt, section « Packages ».

## Secrets
Le workflow n'utilise **aucun secret créé par nous**. La publication se fait avec le jeton `GITHUB_TOKEN`, créé automatiquement par GitHub pour chaque exécution et qui expire à la fin. Ses droits sont limités : lecture du dépôt pour tout le workflow, et écriture des « packages » pour le seul job qui publie.

Ajouter un secret (si on publie un jour ailleurs, par exemple sur Docker Hub) :
1. Sur GitHub : Settings, Secrets and variables, Actions, New repository secret ; donner le nom (par exemple `DOCKERHUB_TOKEN`) et la valeur.
2. L'utiliser avec `${{ secrets.DOCKERHUB_TOKEN }}`, uniquement comme entrée d'une action ou dans le bloc `env` d'une étape, jamais dans une commande `echo`.

Vérifier qu'un secret n'apparaît pas dans les journaux :
1. GitHub, onglet Actions, ouvrir une exécution, ouvrir l'étape « Log in to GitHub Container Registry ».
2. Le mot de passe n'est pas affiché : GitHub remplace toute valeur de secret par `***`.
3. Dans l'exécution, chercher (loupe du journal) `ghp_` et `github_token` : aucun résultat ne doit montrer une valeur.

## Utiliser l'image publiée depuis un environnement propre
Sur une machine qui n'a jamais construit l'image (avec Docker, sans le code de `src/`) :
```powershell
docker login ghcr.io -u <votre-nom-github>
$env:APP_IMAGE = "ghcr.io/<propriétaire>/<dépôt>:latest"
docker compose pull
docker compose up -d --no-build
```
- `docker login` demande un jeton personnel avec le droit `read:packages`. Il n'est pas nécessaire si le paquet est public (GitHub, page du paquet, Package settings, Change visibility).
- Il faut disposer de `docker-compose.yml`, du dossier `src/` et de `configs/` : le premier modèle s'enregistre avec les commandes de `docs/deployment.md` (section « Premier démarrage »), puis `python -m src.deploy.smoke_test`.

## Portée du déploiement continu (décision D-32)
- **Automatique :** la livraison de l'image (construction, test, publication à chaque fusion dans `main`).
- **Manuel :** le déploiement lui-même (`docker compose up`). Le projet n'a pas de serveur de destination : il tourne en local.
- **Hors périmètre :** un déploiement automatique sur un serveur.
- Le changement de modèle est un processus distinct, régi par la porte de validation (`docs/model_lifecycle.md`) : une fusion de code ne promeut jamais un modèle.

## Vérifier que la CI bloque les erreurs (tâche commune)
La règle de protection de `main` (contrôles verts avant fusion) se configure sur GitHub par un administrateur du dépôt : Settings, Branches, règle sur `main`, « Require status checks to pass before merging », puis choisir `Code quality and tests`.

Essai avec un test cassé :
```powershell
git checkout -b test/ci-test-casse-<prenom>
Set-Content tests\test_ci_check.py "def test_ci_doit_echouer():`n    assert False"
git add tests\test_ci_check.py
git commit -m "test: broken test to check that the CI blocks"
git push -u origin test/ci-test-casse-<prenom>
```
Ouvrir une Pull Request vers `main` : `Code quality and tests` doit passer au rouge et la fusion doit être bloquée. Fermer la Pull Request sans fusionner, puis supprimer la branche.

Essai avec un format incorrect : même démarche avec un fichier `src\ci_check.py` contenant `x   =   1` ; `ruff format --check` doit échouer.

| Date | Personne | Essai | Résultat |
|---|---|---|---|
| | | | |

## Limites connues
- Les actions GitHub sont épinglées par version majeure (`@v4`), pas par empreinte : à durcir pour un projet en production.
- L'image fait environ 1,7 Go : voir les pistes d'allègement de `docs/deployment.md`.
- Le workflow de publication n'est pas exécuté pour les Pull Requests qui ne changent que la documentation ou les tests.