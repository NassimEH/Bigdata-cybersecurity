# Détection d’intrusions avec Spark (CICIDS2017)

TP Spark : pipeline PySpark / MLlib + MLflow, sur un échantillon de **CICIDS2017**.

## Archive du projet

| Livrable | Emplacement |
|----------|-------------|
| Notebook | [`notebooks/01_spark_ml_cicids2017.ipynb`](notebooks/01_spark_ml_cicids2017.ipynb) |
| Données (lien) | [CICIDS2017 — UNB CIC](https://www.unb.ca/cic/datasets/ids-2017.html) |
| Données (fichiers) | `dataset/CICIDS2017.csv` et `dataset/csv/` (train / val / test) |
| Slides | [`Présentation.pdf`](Présentation.pdf) |

## Contenu du dépôt

```
dataset/CICIDS2017.csv
dataset/csv/                 # train / val / test + manifest.json
spark_ml/                    # nettoyage, pipelines MLlib, tracking MLflow
notebooks/01_spark_ml_cicids2017.ipynb
scripts/split_to_csv.py
scripts/run_spark_experiments.py
Présentation.pdf
requirements.txt
```

Fichiers générés en local (non versionnés) : `artifacts/`, `mlruns/`, `mlflow.db`.

## Prérequis

- JDK 11 ou 17 (`JAVA_HOME`)
- Python 3.10+

```powershell
pip install -r requirements.txt
```

## Lancer le projet

Notebook de démo :

```powershell
python -m notebook notebooks\01_spark_ml_cicids2017.ipynb
```

Entraînement des 4 modèles + interface MLflow :

```powershell
python scripts\run_spark_experiments.py
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Ouvrir http://127.0.0.1:5000 → **Model training** → expérience `cicids2017-spark-mllib` → **Runs**.

Recréer les splits à partir du CSV source :

```powershell
python scripts\split_to_csv.py
```

## Données

- Source : [CICIDS2017 (Canadian Institute for Cybersecurity)](https://www.unb.ca/cic/datasets/ids-2017.html)
- Copie utilisée ici : `dataset/CICIDS2017.csv` (~61k lignes brutes, ~54 500 après nettoyage, 77 features, 15 classes)
- Split stratifié 70 / 15 / 15 sur `Label` (seed 42)
- `Label` n’est jamais utilisé comme feature
- Colonne `is_attack` : 0 = BENIGN, 1 = attaque

## Pipeline Spark

1. Union train / val / test (colonne `split`)
2. Nettoyage Spark (Inf, types, doublons, label binaire)
3. `StringIndexer` (multiclasse) + `VectorAssembler` + `StandardScaler`
4. Modèles MLlib : Random Forest, régression logistique, GBT
5. MLflow : paramètres et métriques validation / test
6. Graphiques : distributions, comparaison des modèles, matrices de confusion
