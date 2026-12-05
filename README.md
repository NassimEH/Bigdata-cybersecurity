# BigData Cybersecurity — Projet Spark ML

TP individuel : cycle complet d’un projet ML avec **Apache Spark (PySpark / MLlib)** + **MLflow**, sur le dataset **CICIDS2017** (détection d’intrusions réseau).

Les consignes détaillées et la checklist sont dans [`CONSIGNES.md`](CONSIGNES.md).

## Structure

```
├── CONSIGNES.md              # Énoncé + checklist conformité
├── AGENTS.md                 # Mémoire agent / règles projet
├── dataset/
│   ├── CICIDS2017.csv        # Source
│   └── csv/                  # train / val / test + manifest
├── spark_ml/                 # Modules PySpark réutilisables
├── notebooks/
│   └── 01_spark_ml_cicids2017.ipynb   # Notebook de démo (rendu)
├── scripts/
│   ├── split_to_csv.py
│   └── run_spark_experiments.py
├── artifacts/                # Figures & résumés (générés)
└── mlruns/                   # Tracking MLflow (généré)
```

## Prérequis

- **JDK 11 ou 17** (`JAVA_HOME` défini)
- Python 3.10+

```powershell
pip install -r requirements.txt
```

## Exécution

### Notebook (recommandé pour la démo)

```powershell
python -m notebook notebooks\01_spark_ml_cicids2017.ipynb
```

Puis exécuter toutes les cellules.  
(Alternative : ouvrir le `.ipynb` directement dans Cursor.)

### Script batch + UI MLflow

```powershell
python scripts\run_spark_experiments.py
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Puis ouvrir http://127.0.0.1:5000

### Regénérer les splits CSV

```powershell
python scripts\split_to_csv.py
```

## Dataset & anti-leakage

| Fichier | Contenu |
|---------|---------|
| `dataset/CICIDS2017.csv` | source brute |
| `dataset/csv/train.csv` | 70 % (stratifié) |
| `dataset/csv/val.csv` | 15 % |
| `dataset/csv/test.csv` | 15 % |

- Nulls + doublons exacts retirés **avant** le split
- Split stratifié sur `Label` (seed `42`)
- `Label` = cible uniquement (jamais en feature)
- Colonne dérivée `is_attack` pour les tâches binaires

## Pipeline ML (Spark)

1. **Intégration** train/val/test → DataFrame unique (`split`)
2. **Nettoyage** Spark (Inf→null, types, doublons, label binaire)
3. **Features** : `StringIndexer` + `VectorAssembler` + `StandardScaler`
4. **Modèles MLlib** : RandomForest, LogisticRegression (multi), RF + GBT (binaire)
5. **MLflow** : params, métriques val/test, artefacts
6. **Visualisations** : distributions, comparaison modèles, matrices de confusion

## Bonus Colab / RAPIDS

Section dédiée dans le notebook (optionnelle). Sur Colab : installer `pyspark` + `mlflow`, monter le drive, définir `PROJECT_ROOT`.
