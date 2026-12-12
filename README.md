<p align="center">
  <img src="docs/images/logo_enset.png" alt="ENSET Mohammedia" height="130">
  &nbsp;&nbsp;&nbsp;&nbsp;
  <img src="docs/images/logo_uh2c.png" alt="Université Hassan II de Casablanca" height="130">
</p>

# Intégration MLOps complète : DVC, GitHub Actions, CML, Docker et Backblaze B2

**Filière SDIA – Module MLOps – Exercice 4**  
**Réalisé par :** Hicham OUAOUCHE  
**Encadré par :** Pr. Soufiane HAMIDA  
**Année universitaire :** 2026 – 2027

## Sommaire

- [1. Introduction](#1-introduction)
- [2. Environnement et architecture](#2-environnement-et-architecture)
- [3. Initialisation et configuration du stockage distant](#3-initialisation-et-configuration-du-stockage-distant)
- [4. Données et pipeline DVC](#4-données-et-pipeline-dvc)
- [5. Déploiement automatique du meilleur modèle](#5-déploiement-automatique-du-meilleur-modèle)
- [6. Synchronisation avec Backblaze B2](#6-synchronisation-avec-backblaze-b2)
- [7. Conteneurisation avec Docker](#7-conteneurisation-avec-docker)
- [8. Intégration continue avec GitHub Actions et CML](#8-intégration-continue-avec-github-actions-et-cml)
- [9. Test de bout en bout par Pull Request](#9-test-de-bout-en-bout-par-pull-request)
- [10. Résultats](#10-résultats)
- [11. Difficultés rencontrées](#11-difficultés-rencontrées)
- [12. Questions de réflexion](#12-questions-de-réflexion)
- [13. Conclusion](#13-conclusion)

## 1. Introduction

Ce rapport présente la réalisation de l'exercice 4 du chapitre 4 (DVC, données et modèles) : une chaîne MLOps complète appliquée au jeu de données Iris. Le projet part d'un pipeline DVC (préparation, entraînement, évaluation) et y ajoute un stockage distant, une intégration continue, la conteneurisation et le déploiement automatique du meilleur modèle.

Dépôt du projet : https://github.com/hichamouaouche/ml-dvc-iris

### Objectifs

- Configurer un workflow GitHub Actions avec DVC et CML.
- Conteneuriser le pipeline avec Docker.
- Configurer un stockage distant Backblaze B2.
- Tester le workflow de bout en bout avec une Pull Request.
- Déployer automatiquement le meilleur modèle.

## 2. Environnement et architecture

| Outil | Rôle |
|---|---|
| Git et GitHub | Versionnement du code et des métadonnées |
| DVC 3.63.0 (extra S3) | Versionnement des données, des modèles et pipeline |
| Backblaze B2 | Stockage distant compatible S3 |
| GitHub Actions et CML | Intégration continue et rapport dans la Pull Request |
| Docker | Exécution reproductible du pipeline |
| Python 3.11, scikit-learn | Modèle RandomForest |

Le travail a été réalisé sous Ubuntu. Le Python du système étant en version 3.14, un environnement virtuel en Python 3.11, version recommandée par l'énoncé, a été créé avec l'outil uv.

![Architecture de la chaîne MLOps](docs/images/schema.png)

*Figure 1 – Architecture de la chaîne MLOps*

![Versions de Python et de DVC, dépendances du projet](docs/images/00_preparation.png)

*Figure 2 – Versions de Python et de DVC, dépendances du projet*

### Structure du projet

```
ml-dvc-iris/
  .dvc/config                 remote b2remote (aucun secret)
  .github/workflows/          pipeline GitHub Actions
  data/iris.csv.dvc           données suivies par DVC
  scripts/                    téléchargement, prétraitement, rapport, déploiement
  src/                        entraînement et évaluation
  metrics/                    métriques versionnées dans Git
  dvc.yaml  dvc.lock  params.yaml  requirements.txt  Dockerfile
```

## 3. Initialisation et configuration du stockage distant

### 3.1 Dépôt Git

![Initialisation du dépôt et premier commit](docs/images/01_git_init.png)

*Figure 3 – Initialisation du dépôt et premier commit*

### 3.2 Bucket et clé Backblaze B2

Un bucket privé nommé mlops-dvc-hicham-2026 a été créé dans la région eu-central-003, avec la règle de cycle de vie « conserver uniquement la dernière version » : le versionnement est assuré par DVC. L'accès passe par une clé d'application restreinte, dvc-ci-key, limitée à ce bucket, en lecture et écriture, sous le préfixe dvc-storage/. La clé maître n'est pas utilisée.

### 3.3 Déclaration du remote

![Configuration du remote b2remote](docs/images/02_remote_b2.png)

*Figure 4 – Configuration du remote b2remote*

Les identifiants sont enregistrés dans .dvc/config.local, fichier ignoré par Git. L'endpoint et la région ne sont pas des secrets et figurent dans .dvc/config.

## 4. Données et pipeline DVC

![Téléchargement du dataset Iris et suivi par DVC](docs/images/03_dataset.png)

*Figure 5 – Téléchargement du dataset Iris et suivi par DVC*

Le fichier dvc.yaml décrit quatre étapes : prepare, train, evaluate et deploy.

![Exécution des étapes prepare et train](docs/images/04_repro_prepare_train.png)

*Figure 6 – Exécution des étapes prepare et train*

![Évaluation et premier déploiement du modèle](docs/images/05_repro_evaluate_deploy.png)

*Figure 7 – Évaluation et premier déploiement du modèle*

![Commit de dvc.lock et des métriques](docs/images/06_commit_metrics.png)

*Figure 8 – Commit de dvc.lock et des métriques*

![Rapport de métriques généré localement](docs/images/07_rapport_cml.png)

*Figure 9 – Rapport de métriques généré localement*

## 5. Déploiement automatique du meilleur modèle

Le script deploy.py compare l'accuracy du modèle courant à la meilleure valeur connue. Si elle est supérieure, le modèle est copié vers models/production_model.pkl. Les deux sorties sont déclarées avec persist: true pour que DVC ne les supprime pas avant d'exécuter l'étape.

```
  deploy:
    cmd: python scripts/deploy.py
    deps:
      - scripts/deploy.py
      - models/random_forest.pkl
      - metrics/eval_metrics.json
    outs:
      # persist: true -> DVC ne supprime pas ces sorties avant d'exécuter le
      # stage : deploy.py peut lire le meilleur modèle précédent.
      - models/production_model.pkl:
          persist: true
      - metrics/best_metrics.json:
          cache: false
          persist: true
```

Pour vérifier la règle, un modèle volontairement moins bon (max_depth = 2) a été entraîné : son accuracy de 0,9600 est inférieure à 0,9867 et il n'est pas déployé.

![Modèle moins performant : aucun déploiement](docs/images/08_modele_moins_bon.png)

*Figure 10 – Modèle moins performant : aucun déploiement*

![Retour à max_depth = 5](docs/images/09_retour_max_depth_5.png)

*Figure 11 – Retour à max_depth = 5*

## 6. Synchronisation avec Backblaze B2

![Envoi de trois fichiers vers B2](docs/images/11_push_b2.png)

*Figure 12 – Envoi de trois fichiers vers B2*

La restauration a été testée après suppression des fichiers et du cache local.

![Récupération des données et des modèles avec dvc pull](docs/images/12_pull_b2.png)

*Figure 13 – Récupération des données et des modèles avec dvc pull*

## 7. Conteneurisation avec Docker

L'image contient Python, DVC et le code. Elle exécute dvc pull puis dvc repro. Les clés sont transmises à l'exécution et ne sont jamais enregistrées dans l'image.

```
FROM python:3.11-slim

# git : utile si l'on construit l'image avec le dépôt ;
# ici .git est exclu et DVC tourne en mode no_scm
RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Réglages S3 non secrets pour Backblaze B2 (les clés sont passées à l'exécution)
ENV AWS_EC2_METADATA_DISABLED=true \
    AWS_REQUEST_CHECKSUM_CALCULATION=when_required \
    AWS_RESPONSE_CHECKSUM_VALIDATION=when_required

# Dépendances Python (dont dvc[s3])
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Code du projet (filtré par .dockerignore : ni clés, ni cache, ni données)
COPY . .

# Le dépôt Git n'est pas copié (.git exclu) : DVC fonctionne alors sans SCM
RUN dvc config --local core.no_scm true

# Par défaut : récupérer les données depuis B2 puis reproduire le pipeline
CMD ["sh", "-c", "dvc pull && dvc repro"]
```

![Exécution du conteneur avec les données récupérées depuis B2](docs/images/13_docker_run.png)

*Figure 14 – Exécution du conteneur avec les données récupérées depuis B2*

## 8. Intégration continue avec GitHub Actions et CML

Trois secrets sont définis dans le dépôt : AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY et AWS_DEFAULT_REGION. Le workflow s'exécute à chaque Pull Request et à chaque push sur main.

- Sur une Pull Request : dvc pull, dvc repro et commentaire CML avec les métriques.
- Sur main : commit de dvc.lock et des métriques par le robot, dvc push avant git push.
- Job build-and-push-image : publication de l'image de production sur ghcr.io.

```
      - name: DVC pull (données et modèles depuis B2)
        run: dvc pull -v

      - name: Reproduce DVC pipeline
        run: dvc repro

      - name: Generate CML report
        run: |
          python scripts/generate_cml_report.py
          cat reports/cml_report.md >> "$GITHUB_STEP_SUMMARY"

      - name: Post CML report as PR comment
        if: github.event_name == 'pull_request'
        run: cml comment create --target=pr reports/cml_report.md

      - name: Commit dvc.lock et metrics (bot)
        if: github.event_name == 'push'
        run: |
          git config user.name "github-actions[bot]"
          git config user.email "github-actions[bot]@users.noreply.github.com"
          git add dvc.lock metrics/
          git commit -m "Update DVC pipeline outputs [skip ci]" || echo "No change"

      - name: DVC push (nouveaux artefacts vers B2)
        if: github.event_name == 'push'
        run: dvc push -v

      - name: Git push (publier dvc.lock après dvc push)
        if: github.event_name == 'push'
        run: git push origin HEAD:${{ github.ref_name }}
```

## 9. Test de bout en bout par Pull Request

Sur la branche feature/test-mlops, le paramètre max_depth a été passé de 5 à 4, puis la branche a été envoyée sur GitHub.

![Création et envoi de la branche de test](docs/images/14_branche_test.png)

*Figure 15 – Création et envoi de la branche de test*

![Commentaire CML publié dans la Pull Request](docs/images/15_rapport_cml_PR.png)

*Figure 16 – Commentaire CML publié dans la Pull Request*

![Pull Request fusionnée](docs/images/15b_PR_fusionnee.png)

*Figure 17 – Pull Request fusionnée*

![Workflow réussi sur la branche main](docs/images/16_workflow_main_reussi.png)

*Figure 18 – Workflow réussi sur la branche main*

Après la fusion, le modèle à 0,9933 d'accuracy a remplacé celui à 0,9867. Le résultat a été récupéré en local.

![git pull, dvc pull et meilleures métriques](docs/images/17_recuperation_locale.png)

*Figure 19 – git pull, dvc pull et meilleures métriques*

![Dépôt GitHub et image iris-production publiée](docs/images/18_depot_github_package.jpg)

*Figure 20 – Dépôt GitHub et image iris-production publiée*

![Historique Git et métriques finales](docs/images/19_historique_final.png)

*Figure 21 – Historique Git et métriques finales*

## 10. Résultats

| Modèle | Accuracy test | Accuracy complète | Décision |
|---|---|---|---|
| max_depth = 5 | 0,9333 | 0,9867 | Déployé |
| max_depth = 2 | 0,9000 | 0,9600 | Refusé |
| max_depth = 4 | 0,9667 | 0,9933 | Déployé |

## 11. Difficultés rencontrées

- Version de Python : le système utilise Python 3.14 ; un environnement 3.11 a été créé avec uv.
- Dépendance pathspec : la version est limitée (`pathspec<1`), comme l'exige DVC 3.63.0.
- Publication de l'image : le premier job build-and-push-image a échoué ; il a réussi après une relance, sans modification du code. La cause exacte n'a pas été identifiée.

## 12. Questions de réflexion

### Q1. Que ferait un attaquant avec chaque clé ?

Avec dvc-ci-key, il pourrait lire, modifier ou supprimer les fichiers situés sous dvc-storage/ dans ce seul bucket. Avec la Master Application Key, il contrôlerait tout le compte : buckets, clés et l'ensemble des fichiers.

### Q2. Pourquoi 3 fichiers envoyés pour 4 fichiers suivis, et pourquoi des noms hexadécimaux ?

Lors du premier envoi, production_model.pkl est une copie exacte de random_forest.pkl : les deux ont la même empreinte md5 et le contenu n'est stocké qu'une fois. Les noms hexadécimaux sont ces empreintes ; elles identifient le contenu, distinguent les versions et évitent les doublons.

### Q3. Pourquoi exécuter dvc push avant git push ?

dvc.lock ne contient que des empreintes. S'il arrivait sur GitHub alors que dvc push a échoué, un collègue ferait git pull puis dvc pull, qui échouerait car les fichiers seraient absents de B2.

### Q4. Que se passe-t-il sans persist: true ?

DVC supprime best_metrics.json avant d'exécuter deploy : la meilleure accuracy précédente vaut toujours -1,0. Le défaut reste invisible tant que chaque nouveau modèle est meilleur que le précédent ; il apparaît quand un modèle moins bon est déployé à tort.

## 13. Conclusion

La chaîne demandée fonctionne du poste local jusqu'à l'image de production : les données et les modèles sont stockés sur Backblaze B2, le code et les métadonnées sur GitHub, chaque Pull Request reçoit un rapport de métriques et seul un meilleur modèle est promu. L'image publiée sur ghcr.io étant privée, elle n'a pas été relancée sur le poste local ; l'image construite localement a, elle, été exécutée avec succès.

## Reproduire le projet

```bash
git clone https://github.com/hichamouaouche/ml-dvc-iris.git && cd ml-dvc-iris
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export AWS_ACCESS_KEY_ID=... AWS_SECRET_ACCESS_KEY=... AWS_DEFAULT_REGION=eu-central-003
export AWS_REQUEST_CHECKSUM_CALCULATION=when_required AWS_RESPONSE_CHECKSUM_VALIDATION=when_required
dvc pull && dvc repro
```
