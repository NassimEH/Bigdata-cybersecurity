# Guide de démonstration orale

## Plan suggéré (8–12 min)

1. **Contexte** — détection d’intrusions, dataset CICIDS2017, splits anti-leakage
2. **Pipeline Spark** — intégration train/val/test, nettoyage, features MLlib
3. **Expériences** — RF / LR multiclasse + RF / GBT binaire, tracées dans MLflow
4. **Résultats** — montrer le notebook + `mlflow ui` + figures `artifacts/`
5. **Bonus** — mention Colab / RAPIDS (optionnel)

## Commandes utiles avant la démo

```powershell
$env:JAVA_HOME = "C:\Program Files\Microsoft\jdk-17.0.21.103-hotspot"
pip install -r requirements.txt
python scripts\run_spark_experiments.py
mlflow ui --backend-store-uri sqlite:///mlflow.db
python -m notebook notebooks\01_spark_ml_cicids2017.ipynb
```

## Résultats de référence (run local validé)

| Modèle | test accuracy | test F1 | test AUROC |
|--------|---------------|---------|------------|
| RF multiclasse | ~0.976 | ~0.972 | — |
| LR multiclasse | ~0.897 | ~0.891 | — |
| RF binaire | ~0.992 | ~0.991 | ~0.999 |
| GBT binaire | ~0.994 | ~0.994 | ~0.996 |

Message clé : le cycle ML complet est implémenté **avec Spark** (pas sklearn pour l’entraînement), et MLflow garde la trace des runs.
