from pathlib import Path
import pytest
import pandas as pd

from src.config import RAW_DATA_PATH, REQUIRED_COLUMNS
from src.data_loader import load_panel_data, validate_panel_contract


def test_load_panel_data_real_dataset():
    df = load_panel_data(RAW_DATA_PATH)
    assert df.shape == (96, 8)
    assert list(df.columns) == list(REQUIRED_COLUMNS)
    assert df.isna().sum().sum() == 0
    assert pd.api.types.is_string_dtype(df["kode_bps"])
    assert df["kode_bps"].str.len().eq(4).all()
    assert pd.api.types.is_float_dtype(df["kemiskinan"])
    assert pd.api.types.is_float_dtype(df["lpe"])
    assert pd.api.types.is_integer_dtype(df["pad"])
    assert pd.api.types.is_float_dtype(df["ln_pad"])

    pku_2020 = df[(df["kode_bps"] == "1471") & (df["tahun"] == 2020)].iloc[0]
    assert pku_2020["lpe"] == pytest.approx(-4.41)
    pku_2025 = df[(df["kode_bps"] == "1471") & (df["tahun"] == 2025)].iloc[0]
    assert pku_2025["pad"] == 1_301_267_044_523


def test_rejects_unbalanced_panel(tmp_path: Path):
    raw_lines = RAW_DATA_PATH.read_text(encoding="utf-8").splitlines()
    bad_csv = tmp_path / "unbalanced.csv"
    bad_csv.write_text("\n".join(raw_lines[:-1]), encoding="utf-8")
    with pytest.raises(ValueError, match="balanced"):
        load_panel_data(bad_csv)


def test_rejects_duplicate_key(tmp_path: Path):
    raw_lines = RAW_DATA_PATH.read_text(encoding="utf-8").splitlines()
    dup_lines = raw_lines[:-1] + [raw_lines[1]]
    bad_csv = tmp_path / "dup.csv"
    bad_csv.write_text("\n".join(dup_lines), encoding="utf-8")
    with pytest.raises(ValueError, match="duplikat"):
        load_panel_data(bad_csv)


def test_rejects_out_of_range_kemiskinan():
    df = load_panel_data(RAW_DATA_PATH)
    df.loc[0, "kemiskinan"] = 105.0
    with pytest.raises(ValueError, match="kemiskinan"):
        validate_panel_contract(df)


def test_rejects_ln_pad_mismatch():
    df = load_panel_data(RAW_DATA_PATH)
    df.loc[0, "ln_pad"] = df.loc[0, "ln_pad"] + 0.5
    with pytest.raises(ValueError, match="ln_pad"):
        validate_panel_contract(df)


def test_rejects_negative_kemiskinan_nonpositive_pad_and_kabkot_mismatch():
    df = load_panel_data(RAW_DATA_PATH)

    neg_kem = df.copy()
    neg_kem.loc[0, "kemiskinan"] = -0.5
    with pytest.raises(ValueError, match="kemiskinan"):
        validate_panel_contract(neg_kem)

    zero_pad = df.copy()
    zero_pad.loc[0, "pad"] = 0
    with pytest.raises(ValueError, match="pad"):
        validate_panel_contract(zero_pad)

    bad_name = df.copy()
    bad_name.loc[0, "kabkot"] = "Nama Berbeda"
    with pytest.raises(ValueError, match="kode_bps"):
        validate_panel_contract(bad_name)
