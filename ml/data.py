"""Validate the UCI snapshot and build deterministic local dataset releases."""

import argparse
import csv
import hashlib
import json
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

TARGET = "Revenue"
ROW_ID = "row_id"
SEED = 468
FEATURES = (
    "Month", "OperatingSystems", "Browser", "Region", "TrafficType",
    "VisitorType", "Weekend",
)
COUNTS = ("Administrative", "Informational", "ProductRelated")
DURATIONS = tuple(f"{name}_Duration" for name in COUNTS)
CODES = FEATURES[1:5]
RATES = ("BounceRates", "ExitRates", "SpecialDay")
NUMERIC = (*COUNTS, *DURATIONS, *CODES, *RATES, "PageValues")
RAW_COLUMNS = (*FEATURES, *(name for name in NUMERIC if name not in CODES), TARGET)
SPLIT_COLUMNS = (ROW_ID, *FEATURES, TARGET)
SPLIT_FILES = {
    "v1": "v1/train.csv",
    "v2": "v2/train.csv",
    "validation": "evaluation/validation.csv",
    "test": "evaluation/test.csv",
}
UCI_SHA256 = "b3055ee355f59134d851d32641183cb4a8b45def7124d2f50442a042f358e0d9"
MONTHS = frozenset(["Jan", "Feb", "Mar", "Apr", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
VISITORS = frozenset(("New_Visitor", "Returning_Visitor", "Other"))


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def fingerprints(frame):
    """Hash canonical CSV rows in column order, excluding the line terminator."""
    lines = frame.to_csv(index=False, header=False, lineterminator="\n").splitlines()
    return pd.Series([sha256(line.encode("utf-8")) for line in lines], index=frame.index)


def read_validated(path, columns):
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = csv.reader(source, strict=True)
        header = next(rows, [])
        if len(header) != len(set(header)):
            raise ValueError("Duplicate column names.")
        for row in rows:
            if len(row) != len(header):
                raise ValueError(f"Unexpected field count at CSV line {rows.line_num}.")
    frame = pd.read_csv(path, dtype=str)
    if set(frame.columns) != set(columns):
        missing = sorted(set(columns) - set(frame.columns))
        unexpected = sorted(set(frame.columns) - set(columns))
        raise ValueError(f"Invalid columns. Missing: {missing}. Unexpected: {unexpected}.")
    frame = frame.loc[:, list(columns)]
    if frame.empty or frame.isna().any().any():
        raise ValueError("Dataset is empty or contains missing values.")

    for name in ("Weekend", TARGET):
        labels = frame[name].str.lower().map({"true": True, "false": False})
        if labels.isna().any():
            raise ValueError(f"{name} must contain only True or False.")
        frame[name] = labels.astype(bool)
    if frame[TARGET].nunique() != 2:
        raise ValueError("Revenue must contain both target classes.")

    for name in (column for column in NUMERIC if column in frame):
        values = pd.to_numeric(frame[name], errors="coerce")
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"{name} must be finite and nonnegative.")
        if name in (*COUNTS, *CODES):
            if ((values % 1 != 0) | (values >= 2**53)).any():
                raise ValueError(f"{name} must contain valid integer values.")
            values = values.astype("int64")
        if name in RATES and (values > 1).any():
            raise ValueError(f"{name} must be between zero and one.")
        frame[name] = values

    for name, allowed in (("Month", MONTHS), ("VisitorType", VISITORS)):
        if not frame[name].isin(allowed).all():
            raise ValueError(f"{name} contains an invalid category.")
    return frame


def build_splits(frame, seed=SEED):
    """Group identical prediction inputs across train, validation and test."""
    frame = frame.copy()
    frame[ROW_ID] = fingerprints(frame.loc[:, list(RAW_COLUMNS)])
    frame = frame.drop_duplicates(ROW_ID).sort_values(ROW_ID).reset_index(drop=True)
    groups = fingerprints(frame.loc[:, list(FEATURES)])
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    folds = [indices for _, indices in splitter.split(frame, frame[TARGET], groups)]
    pool = frame.iloc[np.concatenate(folds[2:])]
    v1, _ = train_test_split(pool, train_size=2 / 3, stratify=pool[TARGET], random_state=seed)
    partitions = {"v1": v1, "v2": pool, "validation": frame.iloc[folds[0]], "test": frame.iloc[folds[1]]}
    splits = {
        name: part.loc[:, list(SPLIT_COLUMNS)].sort_values(ROW_ID).reset_index(drop=True)
        for name, part in partitions.items()
    }
    validate_splits(splits)
    return splits


def validate_splits(splits):
    for name, frame in splits.items():
        valid_ids = frame[ROW_ID].str.fullmatch(r"[0-9a-f]{64}").all()
        if frame[TARGET].nunique() != 2 or not valid_ids or not frame[ROW_ID].is_unique:
            raise ValueError(f"{name} requires both classes and unique valid row IDs.")

    v1 = splits["v1"].set_index(ROW_ID)
    v2 = splits["v2"].set_index(ROW_ID)
    if not set(v1.index) < set(v2.index) or not v2.loc[v1.index].equals(v1):
        raise ValueError("V1 must be an unchanged strict subset of V2.")

    for left, right in combinations(("v2", "validation", "test"), 2):
        a, b = splits[left], splits[right]
        if set(a[ROW_ID]) & set(b[ROW_ID]):
            raise ValueError(f"Row ID overlap between {left} and {right}.")
        features = list(FEATURES)
        if set(fingerprints(a[features])) & set(fingerprints(b[features])):
            raise ValueError(f"Prediction context overlap between {left} and {right}.")


def prepare(source, output):
    source_hash = sha256(source.read_bytes())
    if source_hash != UCI_SHA256:
        raise ValueError(f"Unexpected SHA-256 for the official UCI 468 CSV: {source_hash}")
    raw = read_validated(source, RAW_COLUMNS)
    splits = build_splits(raw)
    manifest = {
        "dataset_id": 468,
        "source_sha256": source_hash,
        "seed": SEED,
        "source_rows": len(raw),
        "duplicate_rows_removed": len(raw) - sum(len(splits[name]) for name in ("v2", "validation", "test")),
        "splits": {},
    }
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / "snapshot"
        for name, relative in SPLIT_FILES.items():
            target = staged / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            frame = splits[name]
            frame.to_csv(target, index=False, lineterminator="\n")
            manifest["splits"][name] = {
                "file": relative,
                "sha256": sha256(target.read_bytes()),
                "rows": len(frame),
                "positive": int(frame[TARGET].sum()),
            }
        (staged / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        staged.rename(output)
    return manifest


def load_splits(root):
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if (manifest["dataset_id"], manifest["source_sha256"], manifest["seed"]) != (468, UCI_SHA256, SEED):
        raise ValueError("Unexpected dataset provenance.")
    splits = {}
    for name, relative in SPLIT_FILES.items():
        path = root / relative
        expected = manifest["splits"][name]
        if expected["file"] != relative or sha256(path.read_bytes()) != expected["sha256"]:
            raise ValueError(f"Checksum or path mismatch for {name}.")
        frame = read_validated(path, SPLIT_COLUMNS)
        if (len(frame), int(frame[TARGET].sum())) != (expected["rows"], expected["positive"]):
            raise ValueError(f"Manifest counts do not match {name}.")
        splits[name] = frame
    validate_splits(splits)
    return splits, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/raw/online_shoppers_intention.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/prepared"))
    args = parser.parse_args()
    print(json.dumps(prepare(args.source, args.output), indent=2))


if __name__ == "__main__":
    main()
