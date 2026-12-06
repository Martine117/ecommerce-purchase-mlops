import pandas as pd
import pytest

from ml import data
from ml.data import (
    FEATURES,
    RAW_COLUMNS,
    ROW_ID,
    TARGET,
    build_splits,
    read_validated,
    validate_splits,
)


@pytest.fixture
def raw_frame():
    rows = []
    for i in range(120):
        row = dict.fromkeys(RAW_COLUMNS, 0)
        row.update(
            Month="Mar", VisitorType="New_Visitor", Weekend=False,
            Browser=i // 2, Administrative=i, Revenue=i % 2 == 0,
        )
        rows.append(row)
    return pd.DataFrame(rows)


def write_fixture(frame, tmp_path):
    path = tmp_path / "source.csv"
    frame.to_csv(path, index=False)
    return path


@pytest.mark.parametrize(
    ("column", "bad", "message"),
    [
        ("Revenue", "yes", "only True or False"),
        ("Weekend", "1", "only True or False"),
        ("Browser", "1.5", "integer"),
        ("ProductRelated", "-1", "nonnegative"),
        ("Administrative_Duration", "inf", "finite"),
        ("ExitRates", "1.1", "between zero and one"),
        ("PageValues", "invalid", "finite"),
        ("Month", "Nope", "invalid category"),
        ("VisitorType", "invalid", "invalid category"),
        ("Region", None, "missing values"),
    ],
)
def test_invalid_values_rejected(raw_frame, tmp_path, column, bad, message):
    raw_frame[column] = raw_frame[column].astype(object)
    raw_frame.loc[0, column] = bad
    with pytest.raises(ValueError, match=message):
        read_validated(write_fixture(raw_frame, tmp_path), RAW_COLUMNS)


def test_missing_column_and_single_target_class(raw_frame, tmp_path):
    with pytest.raises(ValueError, match="Missing"):
        read_validated(write_fixture(raw_frame.drop(columns="Region"), tmp_path), RAW_COLUMNS)
    raw_frame[TARGET] = False
    with pytest.raises(ValueError, match="both target classes"):
        read_validated(write_fixture(raw_frame, tmp_path), RAW_COLUMNS)


def test_splits_are_reproducible_and_separate(raw_frame, tmp_path):
    raw = read_validated(write_fixture(raw_frame, tmp_path), RAW_COLUMNS)
    duplicated = pd.concat([raw, raw.iloc[[0]]], ignore_index=True)
    splits = build_splits(raw)
    reordered = build_splits(duplicated.sample(frac=1, random_state=12))
    for name, frame in splits.items():
        pd.testing.assert_frame_equal(frame, reordered[name])
        assert list(frame.columns) == [ROW_ID, *FEATURES, TARGET]
    assert set(splits["v1"][ROW_ID]) < set(splits["v2"][ROW_ID])
    assert sum(len(splits[name]) for name in ("v2", "validation", "test")) == len(raw)


@pytest.mark.parametrize("copy_id", [True, False])
def test_evaluation_overlap_is_rejected(raw_frame, copy_id):
    splits = build_splits(raw_frame)
    columns = [ROW_ID, *FEATURES] if copy_id else list(FEATURES)
    splits["test"].loc[0, columns] = splits["validation"].loc[0, columns]
    with pytest.raises(ValueError, match="Row ID overlap" if copy_id else "context overlap"):
        validate_splits(splits)


def test_v1_must_match_v2(raw_frame):
    splits = build_splits(raw_frame)
    splits["v1"].loc[0, "Browser"] = 999
    with pytest.raises(ValueError, match="unchanged strict subset"):
        validate_splits(splits)


def test_malformed_csv_is_rejected(raw_frame, tmp_path):
    path = write_fixture(raw_frame, tmp_path)
    with path.open("a", encoding="utf-8") as csv_file:
        csv_file.write("too,few,fields\n")
    with pytest.raises(ValueError, match="field count"):
        read_validated(path, RAW_COLUMNS)


def test_snapshot_detects_modified_training_data(raw_frame, tmp_path, monkeypatch):
    source = write_fixture(raw_frame, tmp_path)
    output = tmp_path / "prepared"
    with pytest.raises(ValueError, match="Unexpected SHA-256"):
        data.prepare(source, output)
    monkeypatch.setattr(data, "UCI_SHA256", data.sha256(source.read_bytes()))
    expected = data.prepare(source, output)
    loaded, manifest = data.load_splits(output)
    assert manifest == expected
    assert len(loaded["v2"]) == manifest["splits"]["v2"]["rows"]
    with (output / data.SPLIT_FILES["v2"]).open("ab") as csv_file:
        csv_file.write(b"\n")
    with pytest.raises(ValueError, match="Checksum.*v2"):
        data.load_splits(output)
