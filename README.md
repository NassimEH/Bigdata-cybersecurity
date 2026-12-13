# Détection d’intrusions avec Spark (CICIDS2017)

TP Spark : nettoyage et préparation des données avec PySpark, classification avec MLlib, suivi des expériences avec MLflow.

## Fichiers

```
dataset/CICIDS2017.csv
dataset/csv/                 # train / val / test
spark_ml/                    # nettoyage, pipelines MLlib, MLflow
notebooks/01_spark_ml_cicids2017.ipynb
scripts/split_to_csv.py
scripts/run_spark_experiments.py
Présentation.pdf
```

Les dossiers générés (`artifacts/`, `mlruns/`, `mlflow.db`) ne sont pas versionnés.

## Prérequis

- JDK 11 ou 17 (`JAVA_HOME`)
- Python 3.10+

```powershell
pip install -r requirements.txt
```

## Lancer le projet

Notebook :

```powershell
python -m notebook notebooks\01_spark_ml_cicids2017.ipynb
```

Entraînement des 4 modèles + MLflow :

```powershell
python scripts\run_spark_experiments.py
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Ouvrir http://127.0.0.1:5000 puis **Model training** → expérience `cicids2017-spark-mllib` → **Runs**.

Recréer les splits :

```powershell
python scripts\split_to_csv.py
```

## Données

- Dataset original : [CICIDS2017 (UNB CIC)](https://www.unb.ca/cic/datasets/ids-2017.html)
- Dans ce dépôt : échantillon `dataset/CICIDS2017.csv` et splits `dataset/csv/` (train / val / test)
- Volume après nettoyage : ~54 500 lignes, 77 features, 15 classes
- Split stratifié 70 / 15 / 15 sur `Label` (seed 42)
- `Label` n’est jamais utilisé comme feature
- Colonne `is_attack` pour la classification binaire (0 = BENIGN, 1 = attaque)

## Pipeline Spark

1. Union train / val / test (colonne `split`)
2. Nettoyage Spark (Inf, types, doublons, label binaire)
3. `StringIndexer` (multiclasse) + `VectorAssembler` + `StandardScaler`
4. Modèles MLlib : Random Forest, régression logistique, GBT
5. MLflow : paramètres et métriques validation / test
6. Graphiques : distributions, comparaison des modèles, matrices de confusion
