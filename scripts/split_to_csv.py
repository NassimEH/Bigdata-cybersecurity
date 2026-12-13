"""Découpe CICIDS2017.csv en train / val / test (split stratifié)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "dataset" / "CICIDS2017.csv"
OUT_DIR = ROOT / "dataset" / "csv"
SEED = 42
TEST_SIZE = 0.15
VAL_SIZE = 0.15
TARGET_COL = "Label"


def main() -> None:
    if not SOURCE.exists():
        raise FileNotFoundError(SOURCE)

    df = pd.read_csv(SOURCE)
    before = len(df)
    df = df.dropna().drop_duplicates().reset_index(drop=True)
    removed_null_dup = before - len(df)

    # Classes trop rares (< 3 lignes) : toutes dans le train (sinon stratify échoue)
    counts = df[TARGET_COL].value_counts()
    rare = set(counts[counts < 3].index.tolist())
    rare_df = df[df[TARGET_COL].isin(rare)]
    strat_df = df[~df[TARGET_COL].isin(rare)]

    trainval, test = train_test_split(
        strat_df,
        test_size=TEST_SIZE,
        stratify=strat_df[TARGET_COL],
        random_state=SEED,
    )
    val_fraction = VAL_SIZE / (1.0 - TEST_SIZE)
    train, val = train_test_split(
        trainval,
        test_size=val_fraction,
        stratify=trainval[TARGET_COL],
        random_state=SEED,
    )
    if len(rare_df):
        train = pd.concat([train, rare_df], ignore_index=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for old in OUT_DIR.glob("*.csv"):
        old.unlink()
    for sub in ("train", "val", "test"):
        d = OUT_DIR / sub
        if d.exists():
            for f in d.glob("*"):
                f.unlink()
            d.rmdir()

    paths = {
        "train": OUT_DIR / "train.csv",
        "val": OUT_DIR / "val.csv",
        "test": OUT_DIR / "test.csv",
    }
    train.to_csv(paths["train"], index=False)
    val.to_csv(paths["val"], index=False)
    test.to_csv(paths["test"], index=False)

    feature_cols = [c for c in df.columns if c != TARGET_COL]
    manifest = {
        "source": "dataset/CICIDS2017.csv",
        "seed": SEED,
        "ratios": {
            "train": 1.0 - VAL_SIZE - TEST_SIZE,
            "val": VAL_SIZE,
            "test": TEST_SIZE,
        },
        "stratify_on": TARGET_COL,
        "rows_before_clean": before,
        "rows_removed_null_or_duplicate": removed_null_dup,
        "rows_kept": len(df),
        "feature_columns": feature_cols,
        "target_columns": [TARGET_COL],
        "notes": [
            "Lignes nulles et doublons exacts retirés avant le split.",
            "Split stratifié sur Label, seed fixe.",
            "Label n'est pas une feature du modèle.",
        ],
        "splits": {
            name: {
                "file": f"csv/{name}.csv",
                "rows": int(len(part)),
                "bytes": paths[name].stat().st_size,
                "label_distribution": {
                    str(k): int(v)
                    for k, v in part[TARGET_COL].value_counts().items()
                },
            }
            for name, part in (("train", train), ("val", val), ("test", test))
        },
    }
    (OUT_DIR / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps({k: v["rows"] for k, v in manifest["splits"].items()}, indent=2))
    print(f"removed_null_or_duplicate={removed_null_dup}")
    print(f"wrote -> {OUT_DIR}")


if __name__ == "__main__":
    main()
