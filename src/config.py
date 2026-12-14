"""Project-wide paths, schema constants, and Riau geographic metadata."""

from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_PATH: Path = DATA_DIR / "data_panel_riau_2018_2025 FIX.csv"
GEOJSON_PATH: Path = DATA_DIR / "geo" / "riau_kabkot.geojson"
PROCESSED_DIR: Path = DATA_DIR / "processed"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"
REPORT_PATH: Path = REPORTS_DIR / "laporan_clustering_riau.md"

REQUIRED_COLUMNS: tuple[str, ...] = (
    "id",
    "kode_bps",
    "kabkot",
    "tahun",
    "kemiskinan",
    "lpe",
    "pad",
    "ln_pad",
)
MODEL_FEATURES: list[str] = ["kemiskinan", "lpe", "ln_pad"]
EXPECTED_YEARS: list[int] = list(range(2018, 2026))
EXPECTED_REGION_COUNT: int = 12
K_VALUES: tuple[int, ...] = (2, 3, 4)
RANDOM_STATE: int = 42

# Approximate administrative centroids (lat, lon) for the 12 Riau kab/kota
# used as graceful fallback when GeoJSON polygons are unavailable.
RIAU_CENTROIDS: dict[str, tuple[float, float]] = {
    "1401": (-0.514, 101.495),  # Kuantan Singingi
    "1402": (-0.506, 102.313),  # Indragiri Hulu
    "1403": (-0.334, 103.164),  # Indragiri Hilir
    "1404": (0.208, 102.165),   # Pelalawan
    "1405": (0.869, 101.999),   # Siak
    "1406": (0.335, 101.025),   # Kampar
    "1407": (0.883, 100.388),   # Rokan Hulu
    "1408": (1.481, 102.111),   # Bengkalis
    "1409": (1.849, 100.816),   # Rokan Hilir
    "1410": (0.916, 102.708),  # Kepulauan Meranti
    "1471": (0.507, 101.448),   # Pekanbaru
    "1473": (1.667, 101.450),   # Dumai
}
