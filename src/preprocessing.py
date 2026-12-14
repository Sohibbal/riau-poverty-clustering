"""Panel feature engineering, scaling, and tensor preparation."""

from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler, StandardScaler

from src.config import EXPECTED_YEARS, MODEL_FEATURES

LONGITUDINAL_FEATURE_COLS: list[str] = [
    "kemiskinan_mean",
    "kemiskinan_slope",
    "kemiskinan_delta",
    "kemiskinan_std",
    "lpe_mean",
    "lpe_std",
    "lpe_min",
    "ln_pad_mean",
    "ln_pad_slope",
]


@dataclass(frozen=True)
class PanelInputs:
    """Bundled preprocessed views of the balanced panel for clustering."""

    clean_df: pd.DataFrame
    regional_df: pd.DataFrame
    scaled_regional_matrix: np.ndarray
    tensor_3d: np.ndarray
    flattened_3d: np.ndarray
    pooled_scaled: np.ndarray
    scaler_type: str


def _make_scaler(scaler_type: str) -> StandardScaler | RobustScaler:
    if scaler_type == "standard":
        return StandardScaler()
    if scaler_type == "robust":
        return RobustScaler()
    raise ValueError(f"scaler_type tidak dikenal: {scaler_type!r}. Gunakan 'standard' atau 'robust'.")


def _linear_slope(years: np.ndarray, values: np.ndarray) -> float:
    centered_x = years - years.mean()
    denom = float(np.sum(centered_x ** 2))
    if denom == 0.0:
        return 0.0
    return float(np.sum(centered_x * (values - values.mean())) / denom)


def build_regional_features(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate 8-year panel into 12 region-level longitudinal summary vectors."""
    ordered = df.sort_values(["kode_bps", "tahun"]).reset_index(drop=True)
    rows: list[dict[str, object]] = []
    for kode, grp in ordered.groupby("kode_bps", sort=True):
        grp = grp.sort_values("tahun")
        years = grp["tahun"].to_numpy(dtype=np.float64)
        kem = grp["kemiskinan"].to_numpy(dtype=np.float64)
        lpe = grp["lpe"].to_numpy(dtype=np.float64)
        ln_pad = grp["ln_pad"].to_numpy(dtype=np.float64)
        pad = grp["pad"].to_numpy(dtype=np.float64)
        rows.append(
            {
                "kode_bps": kode,
                "kabkot": grp["kabkot"].iloc[0],
                "kemiskinan_2018": float(kem[0]),
                "kemiskinan_2025": float(kem[-1]),
                "kemiskinan_mean": float(kem.mean()),
                "kemiskinan_slope": _linear_slope(years, kem),
                "kemiskinan_delta": float(kem[-1] - kem[0]),
                "kemiskinan_std": float(kem.std(ddof=1)),
                "lpe_mean": float(lpe.mean()),
                "lpe_std": float(lpe.std(ddof=1)),
                "lpe_min": float(lpe.min()),
                "ln_pad_mean": float(ln_pad.mean()),
                "ln_pad_slope": _linear_slope(years, ln_pad),
                "pad_mean_miliar": float(pad.mean() / 1e9),
            }
        )
    return pd.DataFrame(rows).sort_values("kode_bps").reset_index(drop=True)


def prepare_clustering_inputs(df: pd.DataFrame, scaler_type: str = "standard") -> PanelInputs:
    """Create scaled longitudinal matrix (12x9), 3D tensor (12x8x3), and pooled matrix (96x3)."""
    ordered = df.sort_values(["kode_bps", "tahun"]).reset_index(drop=True)
    regional_df = build_regional_features(ordered)

    reg_scaler = _make_scaler(scaler_type)
    scaled_regional = reg_scaler.fit_transform(
        regional_df[LONGITUDINAL_FEATURE_COLS].to_numpy(dtype=np.float64)
    )

    pooled_scaler = _make_scaler(scaler_type)
    pooled_scaled = pooled_scaler.fit_transform(
        ordered[MODEL_FEATURES].to_numpy(dtype=np.float64)
    )

    n_regions = regional_df.shape[0]
    n_years = len(EXPECTED_YEARS)
    tensor_3d = pooled_scaled.reshape(n_regions, n_years, len(MODEL_FEATURES))
    flattened_3d = tensor_3d.reshape(n_regions, n_years * len(MODEL_FEATURES))

    return PanelInputs(
        clean_df=ordered,
        regional_df=regional_df,
        scaled_regional_matrix=scaled_regional,
        tensor_3d=tensor_3d,
        flattened_3d=flattened_3d,
        pooled_scaled=pooled_scaled,
        scaler_type=scaler_type,
    )
