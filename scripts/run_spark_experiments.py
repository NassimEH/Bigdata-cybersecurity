"""
Entraîne plusieurs modèles Spark MLlib sur CICIDS2017 et logue sous MLflow.

Usage (depuis la racine du projet) :
  python scripts/run_spark_experiments.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spark_ml.cleaning import clean_dataframe, feature_columns, integrate_splits
from spark_ml.config import (
    BINARY_COL,
    SEED,
    TEST_PATH,
    TRAIN_PATH,
    VAL_PATH,
)
from spark_ml.evaluate import binary_metrics, multiclass_metrics
from spark_ml.pipeline_ml import build_gbt_pipeline, build_lr_pipeline, build_rf_pipeline
from spark_ml.session import build_spark
from spark_ml.tracking import log_run, setup_mlflow


def main() -> None:
    spark = build_spark()
    setup_mlflow()

    raw = integrate_splits(spark, TRAIN_PATH, VAL_PATH, TEST_PATH)
    clean = clean_dataframe(raw).cache()
    print(f"rows_clean={clean.count()} splits={clean.groupBy('split').count().collect()}")

    train = clean.filter("split = 'train'")
    val = clean.filter("split = 'val'")
    test = clean.filter("split = 'test'")
    feats = feature_columns(clean)
    print(f"n_features={len(feats)}")

    experiments = [
        (
            "rf_multiclass",
            build_rf_pipeline(feats, label_mode="multiclass", num_trees=40, max_depth=8),
            "multiclass",
            {"model": "RandomForest", "num_trees": 40, "max_depth": 8, "task": "multiclass"},
        ),
        (
            "lr_multiclass",
            build_lr_pipeline(feats, label_mode="multiclass", max_iter=40, reg_param=0.01),
            "multiclass",
            {"model": "LogisticRegression", "max_iter": 40, "reg_param": 0.01, "task": "multiclass"},
        ),
        (
            "rf_binary",
            build_rf_pipeline(feats, label_mode="binary", num_trees=40, max_depth=8),
            "binary",
            {"model": "RandomForest", "num_trees": 40, "max_depth": 8, "task": "binary"},
        ),
        (
            "gbt_binary",
            build_gbt_pipeline(feats, max_iter=25, max_depth=5),
            "binary",
            {"model": "GBT", "max_iter": 25, "max_depth": 5, "task": "binary"},
        ),
    ]

    summary: list[dict] = []
    for name, pipeline, task, params in experiments:
        print(f"\n=== Training {name} ===")
        model = pipeline.fit(train)
        pred_val = model.transform(val)
        pred_test = model.transform(test)

        if task == "multiclass":
            m_val = multiclass_metrics(pred_val)
            m_test = multiclass_metrics(pred_test)
            label_col = "label"
        else:
            m_val = binary_metrics(pred_val, label_col=BINARY_COL)
            m_test = binary_metrics(pred_test, label_col=BINARY_COL)
            label_col = BINARY_COL

        metrics = {f"val_{k}": v for k, v in m_val.items()}
        metrics.update({f"test_{k}": v for k, v in m_test.items()})
        params = {**params, "n_features": len(feats), "seed": SEED, "label_col": label_col}

        run_id = log_run(
            run_name=name,
            params=params,
            metrics=metrics,
            tags={"dataset": "CICIDS2017", "framework": "spark-mllib"},
        )
        row = {"run": name, "run_id": run_id, **metrics}
        summary.append(row)
        print(json.dumps(row, indent=2))

    out = ROOT / "artifacts"
    out.mkdir(exist_ok=True)
    (out / "experiment_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"\nWrote {out / 'experiment_summary.json'}")
    spark.stop()


if __name__ == "__main__":
    main()
