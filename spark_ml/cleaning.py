"""Nettoyage et intégration des splits CICIDS2017 avec Spark."""

from __future__ import annotations

from pathlib import Path

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, NumericType

from spark_ml.config import BINARY_COL, DROP_COLS, TARGET_COL


def load_csv(spark: SparkSession, path: Path | str, split_name: str) -> DataFrame:
    """Charge un CSV CICIDS et ajoute la colonne de provenance du split."""
    return (
        spark.read.option("header", True)
        .option("inferSchema", True)
        .csv(str(path))
        .withColumn("split", F.lit(split_name))
    )


def integrate_splits(
    spark: SparkSession,
    train_path: Path | str,
    val_path: Path | str,
    test_path: Path | str,
) -> DataFrame:
    """Intègre train/val/test en un seul DataFrame Spark (union)."""
    train = load_csv(spark, train_path, "train")
    val = load_csv(spark, val_path, "val")
    test = load_csv(spark, test_path, "test")
    return train.unionByName(val).unionByName(test)


def sanitize_column_names(df: DataFrame) -> DataFrame:
    """Normalise les noms de colonnes (espaces → underscores)."""
    for col in df.columns:
        safe = col.strip().replace(" ", "_").replace("/", "_").replace(".", "_")
        if safe != col:
            df = df.withColumnRenamed(col, safe)
    return df


def drop_unused_columns(df: DataFrame, extra: tuple[str, ...] = ()) -> DataFrame:
    """Supprime colonnes redondantes si présentes."""
    to_drop = [c for c in (*DROP_COLS, *extra) if c in df.columns]
    # Aussi les versions sanitizees
    sanitized = [
        c.strip().replace(" ", "_").replace("/", "_").replace(".", "_") for c in DROP_COLS
    ]
    to_drop = list({*to_drop, *[c for c in sanitized if c in df.columns]})
    return df.drop(*to_drop) if to_drop else df


def replace_inf_with_null(df: DataFrame) -> DataFrame:
    """Remplace +/- Inf par null sur les colonnes numériques."""
    for field in df.schema.fields:
        if isinstance(field.dataType, NumericType):
            c = field.name
            df = df.withColumn(
                c,
                F.when(F.col(c).isin(float("inf"), float("-inf")), F.lit(None)).otherwise(
                    F.col(c)
                ),
            )
    return df


def cast_features_to_double(df: DataFrame, feature_cols: list[str]) -> DataFrame:
    """Cast explicite des features en DoubleType (requis MLlib)."""
    for c in feature_cols:
        if c in df.columns:
            df = df.withColumn(c, F.col(c).cast(DoubleType()))
    return df


def add_binary_label(df: DataFrame, target_col: str = TARGET_COL) -> DataFrame:
    """Ajoute is_attack : 0 = BENIGN, 1 = attaque."""
    return df.withColumn(
        BINARY_COL,
        F.when(F.col(target_col) == "BENIGN", F.lit(0.0))
        .otherwise(F.lit(1.0))
        .cast(DoubleType()),
    )


def clean_dataframe(df: DataFrame) -> DataFrame:
    """
    Pipeline de nettoyage Spark :
    - noms de colonnes normalisés
    - colonnes inutiles
    - Inf → null
    - dropna + dropDuplicates
    - label binaire
    """
    df = sanitize_column_names(df)
    df = drop_unused_columns(df)
    target = TARGET_COL if TARGET_COL in df.columns else "Label"
    # après sanitize, Label reste Label
    if target not in df.columns and "Label" in df.columns:
        target = "Label"

    feature_cols = [c for c in df.columns if c not in {target, "split", BINARY_COL}]
    df = cast_features_to_double(df, feature_cols)
    df = replace_inf_with_null(df)
    df = df.dropna(subset=feature_cols + [target])
    df = df.dropDuplicates()
    df = add_binary_label(df, target_col=target)
    return df


def feature_columns(df: DataFrame) -> list[str]:
    """Liste des colonnes numériques utilisables comme features."""
    exclude = {TARGET_COL, "Label", "split", BINARY_COL, "label_idx", "features", "scaledFeatures"}
    cols: list[str] = []
    for field in df.schema.fields:
        if field.name in exclude:
            continue
        if isinstance(field.dataType, NumericType):
            cols.append(field.name)
    return cols
