"""Création / configuration de la SparkSession."""

from __future__ import annotations

import os
from pathlib import Path

from pyspark.sql import SparkSession

from spark_ml.config import SPARK_APP_NAME, SPARK_MASTER

try:
    import pyarrow  # noqa: F401

    _ARROW_ENABLED = "true"
except ImportError:
    _ARROW_ENABLED = "false"


def build_spark(app_name: str = SPARK_APP_NAME, master: str = SPARK_MASTER) -> SparkSession:
    """Construit une SparkSession locale adaptée au notebook / script."""
    # Atténue les warnings Hadoop sur Windows (mode local uniquement).
    if os.name == "nt" and not os.environ.get("HADOOP_HOME"):
        tmp = Path(__file__).resolve().parents[1] / ".hadoop"
        (tmp / "bin").mkdir(parents=True, exist_ok=True)
        os.environ["HADOOP_HOME"] = str(tmp)

    return (
        SparkSession.builder.appName(app_name)
        .master(master)
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.driver.memory", "4g")
        .config("spark.ui.showConsoleProgress", "true")
        .config("spark.sql.execution.arrow.pyspark.enabled", _ARROW_ENABLED)
        .getOrCreate()
    )
