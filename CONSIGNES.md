# Consignes du projet Spark / Big Data Cybersecurity

Source : énoncé TP (modifié le vendredi 9 octobre 2026, 09:08).

## Nature du travail

- Gros TP en charge de travail
- Travail **individuel**
- Objectif : illustrer le **cycle complet d’un projet ML** en utilisant **au maximum les outils Spark**

## Livrables attendus

1. **Choix de jeux de données** (libre)
2. **Nettoyage, préparation, intégration** via un **pipeline Spark**
3. **Exploitation ML** avec les algos **Spark MLlib**
4. **Visualisations** le cas échéant
5. **MLflow** pour tracer les expérimentations (Colab ou installation locale)
6. **Notebook et/ou fichiers utiles** à rendre
7. **Démonstration** à l’issue du projet

## Choix techniques autorisés

- **PySpark** ou **Scala** pour Spark
- Dataset libre (ici : **CICIDS2017**, détection d’intrusions réseau)
- MLflow : local ou Colab
- **Bonus** : test sur **Colab / RAPIDS**

## Checklist de conformité (à maintenir à jour)

| Exigence | Statut | Notes |
|----------|--------|-------|
| Jeux de données choisis | OK | CICIDS2017 (échantillon ~61k flux) |
| Nettoyage Spark | OK | `spark_ml/cleaning.py` (nulls, Inf, doublons, types) |
| Préparation / features Spark | OK | VectorAssembler, StandardScaler, StringIndexer |
| Intégration pipeline Spark | OK | `Pipeline` MLlib bout-en-bout (`spark_ml/pipeline_ml.py`) |
| Algos MLlib | OK | RandomForest, LogisticRegression, GBT |
| Visualisations | OK | Distributions labels, métriques, confusion (notebook) |
| MLflow | OK | Tracking params / metrics / artefacts (`spark_ml/tracking.py`) |
| Notebook rendu | OK | `notebooks/01_spark_ml_cicids2017.ipynb` |
| Démonstration | À faire (oral) | Voir `DEMO.md` — notebook + UI MLflow |
| Bonus Colab/RAPIDS | Documenté | Section optionnelle dans le notebook |

## Résultats de référence (validation locale)

Expériences exécutées via `scripts/run_spark_experiments.py` :

- RF multiclasse ≈ **97.6 %** accuracy test
- LR multiclasse ≈ **89.7 %** accuracy test
- RF binaire ≈ **99.2 %** accuracy / AUROC ≈ **0.999**
- GBT binaire ≈ **99.4 %** accuracy / AUROC ≈ **0.996**

## Règles projet (agent)

- Ne **jamais** ajouter Cursor (ni co-auteur Cursor) aux commits Git
- Répondre en français
- Ne committer que sur demande explicite de l’utilisateur
