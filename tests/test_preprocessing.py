import numpy as np
import pytest

from src.config import RAW_DATA_PATH
from src.data_loader import load_panel_data
from src.preprocessing import (
    LONGITUDINAL_FEATURE_COLS,
    build_regional_features,
    prepare_clustering_inputs,
)


def test_longitudinal_features_exclude_raw_pad_and_capture_trends():
    df = load_panel_data(RAW_DATA_PATH)
    reg = build_regional_features(df)
    assert reg.shape[0] == 12
    assert "pad" not in LONGITUDINAL_FEATURE_COLS
    assert "pad_mean" not in LONGITUDINAL_FEATURE_COLS
    for col in LONGITUDINAL_FEATURE_COLS:
        assert col in reg.columns
    meranti = reg[reg["kode_bps"] == "1410"].iloc[0]
    assert meranti["kemiskinan_delta"] == pytest.approx(20.51 - 27.79)
    assert meranti["kemiskinan_slope"] < 0
    pku = reg[reg["kode_bps"] == "1471"].iloc[0]
    assert pku["lpe_min"] == pytest.approx(-4.41)


def test_prepare_clustering_inputs_shapes_and_scalers():
    df = load_panel_data(RAW_DATA_PATH)
    std_inputs = prepare_clustering_inputs(df, scaler_type="standard")
    rob_inputs = prepare_clustering_inputs(df, scaler_type="robust")

    assert std_inputs.scaled_regional_matrix.shape == (12, len(LONGITUDINAL_FEATURE_COLS))
    assert std_inputs.tensor_3d.shape == (12, 8, 3)
    assert std_inputs.flattened_3d.shape == (12, 24)
    assert std_inputs.pooled_scaled.shape == (96, 3)
    assert np.allclose(std_inputs.pooled_scaled.mean(axis=0), 0.0, atol=1e-7)
    assert not np.allclose(std_inputs.scaled_regional_matrix, rob_inputs.scaled_regional_matrix)


def test_rejects_unknown_scaler():
    df = load_panel_data(RAW_DATA_PATH)
    with pytest.raises(ValueError, match="scaler_type"):
        prepare_clustering_inputs(df, scaler_type="minmax")
