import json
from pathlib import Path
import folium

from src.config import GEOJSON_PATH, RAW_DATA_PATH
from src.data_loader import load_panel_data
from src.preprocessing import build_regional_features
from app.map_view import build_riau_map, load_riau_geojson


def _sample_merged_df():
    df = load_panel_data(RAW_DATA_PATH)
    reg = build_regional_features(df)
    yr = df[df["tahun"] == 2025][["kode_bps", "kemiskinan", "lpe", "pad"]].copy()
    merged = reg[["kode_bps", "kabkot", "kemiskinan_delta"]].merge(yr, on="kode_bps")
    merged["cluster_id"] = (merged.index % 3) + 1
    return merged


def test_real_geojson_loads_all_12_regions():
    loaded = load_riau_geojson(GEOJSON_PATH)
    assert loaded is not None
    assert len(loaded["features"]) == 12
    m, used_geo = build_riau_map(_sample_merged_df(), color_by="cluster_id", geojson_data=loaded)
    assert isinstance(m, folium.Map)
    assert used_geo is True


def test_build_map_fallback_when_geojson_missing(tmp_path: Path):
    assert load_riau_geojson(tmp_path / "missing.geojson") is None
    m, used_geo = build_riau_map(_sample_merged_df(), color_by="cluster_id", geojson_data=None)
    assert isinstance(m, folium.Map)
    assert used_geo is False


def test_build_map_handles_corrupt_geojson(tmp_path: Path):
    bad_file = tmp_path / "bad.geojson"
    bad_file.write_text("{not valid json", encoding="utf-8")
    assert load_riau_geojson(bad_file) is None


def test_build_map_with_valid_geojson_uses_choropleth(tmp_path: Path):
    merged = _sample_merged_df()
    features = []
    for kode in merged["kode_bps"]:
        features.append(
            {
                "type": "Feature",
                "properties": {"kode_bps": kode},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[101.0, 0.0], [101.1, 0.0], [101.1, 0.1], [101.0, 0.0]]],
                },
            }
        )
    geo = {"type": "FeatureCollection", "features": features}
    geo_path = tmp_path / "riau.geojson"
    geo_path.write_text(json.dumps(geo), encoding="utf-8")

    loaded = load_riau_geojson(geo_path)
    assert loaded is not None
    m, used_geo = build_riau_map(merged, color_by="kemiskinan", geojson_data=loaded)
    assert isinstance(m, folium.Map)
    assert used_geo is True


def test_geojson_includes_popup_and_delta_and_handles_partial_or_malformed():
    merged = _sample_merged_df()
    loaded = load_riau_geojson(GEOJSON_PATH)
    m, used_geo = build_riau_map(merged, color_by="cluster_id", geojson_data=loaded)
    assert used_geo is True
    html = m.get_root().render()
    assert "1471" in html
    assert "2018-2025" in html
    assert "color:#000000" in html
    assert "Tipologi Klaster" in html

    for metric in ("lpe", "pad"):
        m_num, used_num = build_riau_map(merged, color_by=metric, geojson_data=loaded)
        assert used_num is True
        assert isinstance(m_num, folium.Map)

    # Malformed geojson passed directly should fall back safely
    m_bad, used_bad = build_riau_map(merged, color_by="cluster_id", geojson_data={"bad": 1})
    assert used_bad is False
    assert isinstance(m_bad, folium.Map)

    # Partial geojson (only 1 feature) should still render all 12 kabkot on the map
    partial = {"type": "FeatureCollection", "features": [loaded["features"][0]]}
    m_partial, _ = build_riau_map(merged, color_by="cluster_id", geojson_data=partial)
    partial_html = m_partial.get_root().render()
    for kab in merged["kabkot"]:
        assert kab in partial_html
