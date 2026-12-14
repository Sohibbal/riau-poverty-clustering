"""CSV ingestion and strict balanced-panel contract validation."""

from pathlib import Path
import numpy as np
import pandas as pd

from src.config import (
    EXPECTED_REGION_COUNT,
    EXPECTED_YEARS,
    RAW_DATA_PATH,
    REQUIRED_COLUMNS,
)


def _parse_indonesian_float(series: pd.Series) -> pd.Series:
    cleaned = series.astype(str).str.strip().str.replace(",", ".", regex=False)
    return cleaned.astype(np.float64)


def _parse_indonesian_int(series: pd.Series) -> pd.Series:
    cleaned = series.astype(str).str.strip().str.replace(".", "", regex=False)
    return cleaned.astype(np.int64)


def validate_panel_contract(df: pd.DataFrame) -> None:
    """Validate schema, balanced-panel integrity, and numeric sanity checks."""
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Kolom wajib tidak ditemukan: {missing_cols}")

    if df.isna().any().any():
        null_cols = df.columns[df.isna().any()].tolist()
        raise ValueError(f"Terdapat missing values pada kolom: {null_cols}")

    if df.duplicated(subset=["kode_bps", "tahun"]).any():
        raise ValueError("Ditemukan duplikat kunci panel (kode_bps, tahun).")

    region_years = df.groupby("kode_bps")["tahun"].apply(lambda s: sorted(s.tolist()))
    if len(region_years) != EXPECTED_REGION_COUNT:
        raise ValueError(
            f"Panel harus balanced dengan {EXPECTED_REGION_COUNT} kab/kota, "
            f"ditemukan {len(region_years)}."
        )
    for kode, years in region_years.items():
        if years != EXPECTED_YEARS:
            raise ValueError(
                f"Panel tidak balanced pada kode_bps={kode}: "
                f"tahun={years}, diharapkan={EXPECTED_YEARS}."
            )

    kabkot_per_kode = df.groupby("kode_bps")["kabkot"].nunique()
    if (kabkot_per_kode != 1).any():
        raise ValueError("Satu kode_bps harus memetakan tepat satu nama kabkot.")

    if ((df["kemiskinan"] < 0) | (df["kemiskinan"] > 100)).any():
        raise ValueError("Nilai kemiskinan harus berada pada rentang [0, 100].")

    if (df["pad"] <= 0).any():
        raise ValueError("Nilai pad harus lebih besar dari 0.")

    max_ln_diff = float(np.abs(np.log(df["pad"].to_numpy(dtype=np.float64)) - df["ln_pad"]).max())
    if max_ln_diff >= 1e-5:
        raise ValueError(
            f"Nilai ln_pad tidak konsisten dengan ln(pad) (selisih maks={max_ln_diff:.6f})."
        )


def load_panel_data(csv_path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load, parse Indonesian numeric formats, sort, and validate panel CSV."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Berkas dataset tidak ditemukan: {path}")

    df = pd.read_csv(path, sep=";", dtype=str)
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Kolom wajib tidak ditemukan di CSV: {missing_cols}")

    df = df.copy()
    df["id"] = df["id"].str.strip().astype(np.int64)
    df["kode_bps"] = df["kode_bps"].str.strip().astype(str)
    df["kabkot"] = df["kabkot"].str.strip().astype(str)
    df["tahun"] = df["tahun"].str.strip().astype(np.int64)
    df["kemiskinan"] = _parse_indonesian_float(df["kemiskinan"])
    df["lpe"] = _parse_indonesian_float(df["lpe"])
    df["pad"] = _parse_indonesian_int(df["pad"])
    df["ln_pad"] = _parse_indonesian_float(df["ln_pad"])

    df = df.sort_values(["kode_bps", "tahun"]).reset_index(drop=True)
    validate_panel_contract(df)
    return df
