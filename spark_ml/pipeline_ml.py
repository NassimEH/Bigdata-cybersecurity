"""Construction des pipelines MLlib (préparation + modèles)."""

from __future__ import annotations

from pyspark.ml import Pipeline
from pyspark.ml.classification import (
    GBTClassifier,
    LogisticRegression,
    RandomForestClassifier,
)
from pyspark.ml.feature import StandardScaler, StringIndexer, VectorAssembler

from spark_ml.config import BINARY_COL, SEED, TARGET_COL


def _label_col(label_mode: str) -> str:
    if label_mode == "multiclass":
        return "label"
    if label_mode == "binary":
        return BINARY_COL
    raise ValueError(f"label_mode inconnu: {label_mode}")


def build_feature_stages(feature_cols: list[str], label_mode: str = "multiclass") -> list:
    """
    Stages communs : indexation label (multi) + VectorAssembler + StandardScaler.

    label_mode:
      - multiclass : StringIndexer sur Label → colonne `label`
      - binary     : utilise `is_attack` déjà numérique
    """
    stages: list = []
    if label_mode == "multiclass":
        stages.append(
            StringIndexer(
                inputCol=TARGET_COL,
                outputCol="label",
                handleInvalid="keep",
            )
        )
    elif label_mode != "binary":
        raise ValueError(f"label_mode inconnu: {label_mode}")

    stages.append(
        VectorAssembler(
            inputCols=feature_cols,
            outputCol="assembledFeatures",
            handleInvalid="skip",
        )
    )
    stages.append(
        StandardScaler(
            inputCol="assembledFeatures",
            outputCol="features",
            withStd=True,
            withMean=False,
        )
    )
    return stages


def build_rf_pipeline(
    feature_cols: list[str],
    label_mode: str = "multiclass",
    num_trees: int = 50,
    max_depth: int = 10,
) -> Pipeline:
    stages = build_feature_stages(feature_cols, label_mode=label_mode)
    clf = RandomForestClassifier(
        featuresCol="features",
        labelCol=_label_col(label_mode),
        predictionCol="prediction",
        numTrees=num_trees,
        maxDepth=max_depth,
        seed=SEED,
    )
    return Pipeline(stages=[*stages, clf])


def build_lr_pipeline(
    feature_cols: list[str],
    label_mode: str = "multiclass",
    max_iter: int = 50,
    reg_param: float = 0.01,
) -> Pipeline:
    stages = build_feature_stages(feature_cols, label_mode=label_mode)
    family = "multinomial" if label_mode == "multiclass" else "binomial"
    clf = LogisticRegression(
        featuresCol="features",
        labelCol=_label_col(label_mode),
        predictionCol="prediction",
        maxIter=max_iter,
        regParam=reg_param,
        family=family,
        elasticNetParam=0.0,
    )
    return Pipeline(stages=[*stages, clf])


def build_gbt_pipeline(
    feature_cols: list[str],
    max_iter: int = 30,
    max_depth: int = 5,
) -> Pipeline:
    """GBT MLlib : binaire uniquement (`is_attack`)."""
    stages = build_feature_stages(feature_cols, label_mode="binary")
    clf = GBTClassifier(
        featuresCol="features",
        labelCol=BINARY_COL,
        predictionCol="prediction",
        maxIter=max_iter,
        maxDepth=max_depth,
        seed=SEED,
    )
    return Pipeline(stages=[*stages, clf])
