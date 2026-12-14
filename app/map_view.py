"""Interactive Folium map builder for Riau 12 kab/kota with graceful centroid fallback."""

import json
from pathlib import Path
from typing import Any
import folium
import pandas as pd

from src.config import GEOJSON_PATH, RIAU_CENTROIDS

CLUSTER_PALETTE: dict[int, str] = {
    1: "#1b9e77",
    2: "#386cb0",
    3: "#d95f02",
    4: "#e7298a",
}
VALID_COLOR_BY: tuple[str, ...] = ("cluster_id", "kemiskinan", "lpe", "pad")
NUMERIC_RAMP: list[str] = ["#2b83ba", "#abdda4", "#ffffbf", "#fdae61", "#d7191c"]


def load_riau_geojson(path: Path = GEOJSON_PATH) -> dict[str, Any] | None:
    """Safely load Riau kabupaten/kota GeoJSON; return None if missing or invalid."""
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        features = data.get("features", [])
        if not isinstance(features, list) or len(features) == 0:
            return None
        codes = {
            str(feat.get("properties", {}).get("kode_bps", "")).strip()
            for feat in features
            if isinstance(feat, dict) and isinstance(feat.get("properties"), dict)
        }
        if not codes.intersection(RIAU_CENTROIDS.keys()):
            return None
        return data
    except Exception:
        return None


def _numeric_color(value: float, vmin: float, vmax: float) -> str:
    if vmax <= vmin:
        return "#386cb0"
    ratio = (value - vmin) / (vmax - vmin)
    idx = min(len(NUMERIC_RAMP) - 1, max(0, int(ratio * (len(NUMERIC_RAMP) - 1e-6))))
    return NUMERIC_RAMP[idx]


def _add_map_legend(fmap: folium.Map, color_by: str, cluster_ids: list[int], vmin: float, vmax: float) -> None:
    if color_by == "cluster_id":
        items = "".join(
            f"<div style='display:flex;align-items:center;margin-top:4px;color:#000000;'>"
            f"<span style='background:{CLUSTER_PALETTE.get(cid, '#666')};"
            f"width:14px;height:14px;display:inline-block;margin-right:8px;"
            f"border:1px solid #000000;border-radius:2px;flex-shrink:0;'></span>"
            f"<span style='color:#000000;font-weight:500;'>Klaster {cid}</span></div>"
            for cid in cluster_ids
        )
        title = "Tipologi Klaster"
    else:
        label_map = {"kemiskinan": "Kemiskinan (%)", "lpe": "LPE (%)", "pad": "PAD (Rp Miliar)"}
        title = label_map[color_by]
        swatches = "".join(
            f"<span style='background:{c};width:24px;height:12px;display:inline-block;'></span>"
            for c in NUMERIC_RAMP
        )
        items = (
            f"<div style='display:flex;margin-top:6px;border:1px solid #000000;'>{swatches}</div>"
            f"<div style='display:flex;justify-content:space-between;font-size:11px;margin-top:3px;color:#000000;font-weight:500;'>"
            f"<span>{vmin:.2f}</span><span>{vmax:.2f}</span></div>"
        )

    html = (
        f"<div style='position:fixed;bottom:20px;left:20px;z-index:9999;"
        f"background:#ffffff;color:#000000;padding:10px 14px;"
        f"border:1.5px solid #334155;border-radius:8px;font-size:13px;"
        f"line-height:1.35;box-shadow:0 2px 10px rgba(0,0,0,0.28);'>"
        f"<div style='color:#000000;font-weight:700;margin-bottom:2px;'>{title}</div>"
        f"{items}</div>"
    )
    fmap.get_root().html.add_child(folium.Element(html))


def build_riau_map(
    merged_df: pd.DataFrame,
    color_by: str = "cluster_id",
    geojson_data: dict[str, Any] | None = None,
) -> tuple[folium.Map, bool]:
    """Build an interactive Folium map colored by cluster_id or a numeric indicator."""
    if color_by not in VALID_COLOR_BY:
        raise ValueError(f"color_by tidak dikenal: {color_by!r}. Pilih dari {VALID_COLOR_BY}.")

    fmap = folium.Map(location=[0.55, 101.7], zoom_start=7, tiles="OpenStreetMap")

    df = merged_df.copy()
    df["kode_bps"] = df["kode_bps"].astype(str)
    df["pad_miliar"] = df["pad"] / 1e9
    lookup = df.set_index("kode_bps").to_dict(orient="index")

    metric_col = "pad_miliar" if color_by == "pad" else color_by
    if color_by != "cluster_id":
        vmin = float(df[metric_col].min())
        vmax = float(df[metric_col].max())
    else:
        vmin, vmax = 1.0, 4.0

    def _color_for_row(row: dict[str, Any]) -> str:
        if color_by == "cluster_id":
            return CLUSTER_PALETTE.get(int(row["cluster_id"]), "#666666")
        return _numeric_color(float(row[metric_col]), vmin, vmax)

    def _popup_html(kode: str, row: dict[str, Any]) -> str:
        return (
            f"<b>{row['kabkot']} ({kode})</b><br>"
            f"Klaster Utama: <b>Klaster {int(row['cluster_id'])}</b><br>"
            f"Kemiskinan: {float(row['kemiskinan']):.2f}% "
            f"(Δ 2018-2025: {float(row['kemiskinan_delta']):+.2f} pp)<br>"
            f"LPE: {float(row['lpe']):.2f}%<br>"
            f"PAD: Rp {float(row['pad_miliar']):,.2f} M"
        )

    matched_codes: set[str] = set()
    used_geojson = False

    if isinstance(geojson_data, dict) and isinstance(geojson_data.get("features"), list):
        enriched: dict[str, Any] = {"type": "FeatureCollection", "features": []}
        for feat in geojson_data["features"]:
            if not isinstance(feat, dict):
                continue
            props_raw = feat.get("properties")
            geom = feat.get("geometry")
            if not isinstance(props_raw, dict) or not isinstance(geom, dict):
                continue
            props = dict(props_raw)
            kode = str(props.get("kode_bps", "")).strip()
            if kode in lookup:
                row = lookup[kode]
                matched_codes.add(kode)
                props.update(
                    {
                        "kode_bps": kode,
                        "kabkot": row["kabkot"],
                        "cluster_label": f"Klaster {int(row['cluster_id'])}",
                        "kemiskinan_str": f"{float(row['kemiskinan']):.2f}%",
                        "delta_str": f"{float(row['kemiskinan_delta']):+.2f} pp",
                        "lpe_str": f"{float(row['lpe']):.2f}%",
                        "pad_str": f"Rp {float(row['pad_miliar']):,.2f} M",
                        "ringkasan_2018_2025": f"2018-2025: {float(row['kemiskinan_delta']):+.2f} pp",
                        "_fill": _color_for_row(row),
                    }
                )
                enriched["features"].append(
                    {"type": "Feature", "properties": props, "geometry": geom}
                )

        if enriched["features"]:
            used_geojson = True
            folium.GeoJson(
                enriched,
                name="Kabupaten/Kota Riau",
                style_function=lambda feat: {
                    "fillColor": feat["properties"].get("_fill", "#888888"),
                    "color": "#222222",
                    "weight": 1.2,
                    "fillOpacity": 0.72,
                },
                highlight_function=lambda _: {"weight": 3, "color": "#000000", "fillOpacity": 0.9},
                tooltip=folium.GeoJsonTooltip(
                    fields=["kabkot", "kode_bps", "cluster_label", "kemiskinan_str", "delta_str", "lpe_str", "pad_str"],
                    aliases=["Wilayah:", "Kode BPS:", "Tipologi:", "Kemiskinan:", "Δ 2018-2025:", "LPE:", "PAD:"],
                    localize=True,
                ),
                popup=folium.GeoJsonPopup(
                    fields=["kabkot", "kode_bps", "cluster_label", "kemiskinan_str", "ringkasan_2018_2025", "lpe_str", "pad_str"],
                    aliases=["Wilayah", "Kode BPS", "Klaster", "Kemiskinan", "Tren", "LPE", "PAD"],
                    localize=True,
                ),
            ).add_to(fmap)

    # Fallback CircleMarkers for missing GeoJSON or any unmatched region in partial GeoJSON
    for kode, row in lookup.items():
        if kode in matched_codes:
            continue
        lat, lon = RIAU_CENTROIDS.get(kode, (0.5, 101.5))
        color = _color_for_row(row)
        folium.CircleMarker(
            location=[lat, lon],
            radius=13,
            color="#222222",
            weight=1.5,
            fill=True,
            fill_color=color,
            fill_opacity=0.82,
            tooltip=f"{row['kabkot']} ({kode}) — Klaster {int(row['cluster_id'])} ({float(row['kemiskinan']):.2f}%)",
            popup=folium.Popup(_popup_html(kode, row), max_width=280),
        ).add_to(fmap)

    cluster_ids = sorted({int(v) for v in df["cluster_id"].unique()})
    _add_map_legend(fmap, color_by, cluster_ids, vmin, vmax)
    return fmap, used_geojson
