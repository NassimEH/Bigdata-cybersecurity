"""Évaluation MLlib + helpers visualisation."""

from __future__ import annotations

from typing import Any

from pyspark.ml.evaluation import (
    BinaryClassificationEvaluator,
    MulticlassClassificationEvaluator,
)
from pyspark.sql import DataFrame
from pyspark.sql import functions as F


def multiclass_metrics(
    predictions: DataFrame,
    label_col: str = "label",
    prediction_col: str = "prediction",
) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for name, metric in (
        ("accuracy", "accuracy"),
        ("f1", "f1"),
        ("weightedPrecision", "weightedPrecision"),
        ("weightedRecall", "weightedRecall"),
    ):
        evaluator = MulticlassClassificationEvaluator(
            labelCol=label_col,
            predictionCol=prediction_col,
            metricName=metric,
        )
        metrics[name] = float(evaluator.evaluate(predictions))
    return metrics


def binary_metrics(
    predictions: DataFrame,
    label_col: str,
    prediction_col: str = "prediction",
    raw_prediction_col: str = "rawPrediction",
) -> dict[str, float]:
    metrics = multiclass_metrics(
        predictions, label_col=label_col, prediction_col=prediction_col
    )
    if raw_prediction_col in predictions.columns:
        auc = BinaryClassificationEvaluator(
            labelCol=label_col,
            rawPredictionCol=raw_prediction_col,
            metricName="areaUnderROC",
        ).evaluate(predictions)
        metrics["auroc"] = float(auc)
    return metrics


def confusion_pairs(
    predictions: DataFrame,
    label_col: str = "label",
    prediction_col: str = "prediction",
) -> list[tuple[Any, Any, int]]:
    """Retourne [(label, prediction, count), ...] pour matrice de confusion."""
    rows = (
        predictions.groupBy(label_col, prediction_col)
        .count()
        .orderBy(label_col, prediction_col)
        .collect()
    )
    return [(r[label_col], r[prediction_col], int(r["count"])) for r in rows]


def label_distribution(df: DataFrame, col: str = "Label") -> DataFrame:
    return df.groupBy(col).count().orderBy(F.desc("count"))
