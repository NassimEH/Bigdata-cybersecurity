"""Configuration centrale du projet Spark / CICIDS2017."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "dataset"
CSV_DIR = DATASET_DIR / "csv"
TRAIN_PATH = CSV_DIR / "train.csv"
VAL_PATH = CSV_DIR / "val.csv"
TEST_PATH = CSV_DIR / "test.csv"
MANIFEST_PATH = CSV_DIR / "manifest.json"

TARGET_COL = "Label"
BINARY_COL = "is_attack"
SEED = 42

# Colonnes souvent redondantes / quasi-dupliquées dans CICIDS2017
DROP_COLS = ("Fwd Header Length.1",)

MLFLOW_EXPERIMENT = "cicids2017-spark-mllib"
MLFLOW_TRACKING_URI = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"

SPARK_APP_NAME = "CICIDS2017-Spark-ML"
SPARK_MASTER = "local[*]"
