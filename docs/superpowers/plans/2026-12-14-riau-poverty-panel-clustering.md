# Riau Poverty Panel Clustering Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a modular, reproducible panel clustering pipeline, synced Markdown/Notebook research report, and interactive Streamlit dashboard (with Riau choropleth/centroid map) for the 2018–2025 Riau poverty panel dataset.

**Architecture:** A single-source-of-truth Python package (`src/`) ingests and validates the semicolon/comma-formatted panel CSV, extracts longitudinal region-level features and 3D trajectories while dropping raw `pad` to prevent collinearity, runs 4 clustering algorithms (`K-Means`, `K-Medoids PAM`, `Hierarchical Ward`, `Multivariate DTW`) across $k \in \{2,3,4\}$ alongside annual transition analysis, and exports processed artifacts plus the Markdown report. The Streamlit application (`app/`) and research notebook (`notebooks/`) import the exact same `src/` modules so dashboard visuals and report figures are 100% consistent.

**Tech Stack:** Python 3.11, `numpy` (1.26.x compatible), `pandas`, `scikit-learn`, `scipy`, `matplotlib`, `seaborn`, `plotly`, `folium`, `streamlit`, `streamlit-folium`, `pyarrow`, `pytest`.

**Spec:** `docs/superpowers/specs/2026-12-14-riau-poverty-panel-clustering-design.md`

## Global Constraints

- Raw file `data/data_panel_riau_2018_2025 FIX.csv` MUST remain read-only and unmodified.
- Keep existing `numpy==1.26.4` compatible (do NOT install `scikit-learn-extra` or `tslearn`; implement deterministic K-Medoids PAM and Multivariate DTW directly in `numpy`/`scipy`).
- Exclude raw `pad` from distance-based clustering inputs; use `ln_pad` alongside `kemiskinan` and `lpe`.
- Valid cluster range is $k \in \{2, 3, 4\}$ (`2 <= k < 12`), with `RANDOM_STATE = 42` and cluster labels deterministically ordered `1..k` by ascending cluster mean `kemiskinan`.
- Workspace is not a git repository; skip `git commit` steps and verify each task via `pytest` / CLI execution.

## Review Focus

- **Indonesian CSV numeric formatting:** semicolon `;` delimiter, comma `,` decimals on `kemiskinan`/`lpe`/`ln_pad`, thousand dots `.` on `pad`, and negative `lpe` values must parse cleanly into numeric dtypes (`tests/test_data_loader.py`).
- **Corrupted or unbalanced panel rejection:** missing year for any `kode_bps`, duplicate `(kode_bps, tahun)`, out-of-range `kemiskinan`, or `ln_pad != ln(pad)` must raise descriptive `ValueError` (`tests/test_data_loader.py`).
- **Raw `pad` leakage & scaler sensitivity:** `pad` must never enter clustering feature matrices, and `standard` vs `robust` scaling must produce distinct matrices given the Kepulauan Meranti outlier (`tests/test_preprocessing.py`).
- **Invalid $k$ & deterministic label ordering:** passing `k < 2` or `k >= 12` must raise `ValueError`, cluster IDs `1..k` must sort ascending by mean poverty across runs, and singleton clusters must be flagged (`tests/test_clustering.py`).
- **Missing or invalid GeoJSON fallback:** missing, malformed, or unmatched GeoJSON must gracefully fall back to centroid `CircleMarker` map rendering without crashing (`tests/test_map_view.py`).

---

### Task 1: Project Scaffolding, Dependencies, & `src/config.py`

**Files:**
- Create: `requirements.txt`
- Create: `src/__init__.py`
- Create: `src/config.py`
- Create: `app/__init__.py`
- Create: `tests/__init__.py`
- Create directories: `data/geo/`, `data/processed/`, `reports/figures/`, `notebooks/`

**Interfaces:**
- Produces in `src/config.py`:
  - `PROJECT_ROOT: Path`
  - `RAW_DATA_PATH: Path`
  - `GEOJSON_PATH: Path`
  - `PROCESSED_DIR: Path`
  - `REPORTS_DIR: Path`
  - `FIGURES_DIR: Path`
  - `REPORT_PATH: Path`
  - `REQUIRED_COLUMNS: tuple[str, ...]`
  - `MODEL_FEATURES: list[str]`
  - `EXPECTED_YEARS: list[int]`
  - `EXPECTED_REGION_COUNT: int`
  - `K_VALUES: tuple[int, ...]`
  - `RANDOM_STATE: int`
  - `RIAU_CENTROIDS: dict[str, tuple[float, float]]`

- [ ] **Step 1: Create directory skeleton and `requirements.txt`**

Write `requirements.txt` pinning `numpy<2` compatibility:
```text
numpy>=1.26.0,<2.0.0
pandas>=2.2.0
scikit-learn>=1.5.0
scipy>=1.13.0
matplotlib>=3.8.0
seaborn>=0.13.0
plotly>=5.22.0
folium>=0.16.0
streamlit>=1.36.0
streamlit-folium>=0.20.0
pyarrow>=16.0.0
requests>=2.31.0
pytest>=8.0.0
nbformat>=5.10.0
```

Create empty `__init__.py` files for `src/__init__.py`, `app/__init__.py`, `tests/__init__.py`, and `.gitkeep` in `data/geo/`, `data/processed/`, `reports/figures/`, `notebooks/`.

- [ ] **Step 2: Install missing dashboard/testing packages without upgrading numpy>=2**

Run: `python -m pip install "numpy<2" plotly folium streamlit streamlit-folium pyarrow pytest nbformat`
Expected: Packages install cleanly and `python -c "import numpy, streamlit, plotly, folium, pytest; print(numpy.__version__)"` prints `1.26.4`.

- [ ] **Step 3: Write `src/config.py`**

```python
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
```

- [ ] **Step 4: Verify config imports cleanly**

Run: `python -c "from src.config import RAW_DATA_PATH, RIAU_CENTROIDS; assert RAW_DATA_PATH.exists(); assert len(RIAU_CENTROIDS) == 12; print('OK')"`
Expected: `OK`

---

### Task 2: Data Ingestion & Panel Contract Validator (`src/data_loader.py`)

**Files:**
- Create: `src/data_loader.py`
- Test: `tests/test_data_loader.py`

**Interfaces:**
- Consumes: `RAW_DATA_PATH`, `REQUIRED_COLUMNS`, `EXPECTED_YEARS`, `EXPECTED_REGION_COUNT` from `src/config.py`.
- Produces:
  - `load_panel_data(csv_path: Path = RAW_DATA_PATH) -> pd.DataFrame`
  - `validate_panel_contract(df: pd.DataFrame) -> None`

- [ ] **Step 1: Write failing tests in `tests/test_data_loader.py`**

```python
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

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
    # Verify negative LPE and large PAD parsed accurately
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_data_loader.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.data_loader'`

- [ ] **Step 3: Implement `src/data_loader.py`**

```python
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_data_loader.py -v`
Expected: 5 passed.

---

### Task 3: Panel Preprocessing, Longitudinal Feature Extraction, & 3D Tensor (`src/preprocessing.py`)

**Files:**
- Create: `src/preprocessing.py`
- Test: `tests/test_preprocessing.py`

**Interfaces:**
- Consumes: `load_panel_data` (`pd.DataFrame`) and `MODEL_FEATURES`, `EXPECTED_YEARS` from `src/config.py`.
- Produces:
  - `LONGITUDINAL_FEATURE_COLS: list[str]`
  - `PanelInputs` dataclass with fields:
    - `clean_df: pd.DataFrame` (96 rows sorted by `kode_bps, tahun`)
    - `regional_df: pd.DataFrame` (12 rows with unscaled summary stats + `kode_bps`, `kabkot`)
    - `scaled_regional_matrix: np.ndarray` shape `(12, 9)`
    - `tensor_3d: np.ndarray` shape `(12, 8, 3)`
    - `flattened_3d: np.ndarray` shape `(12, 24)`
    - `pooled_scaled: np.ndarray` shape `(96, 3)`
    - `scaler_type: str`
  - `build_regional_features(df: pd.DataFrame) -> pd.DataFrame`
  - `prepare_clustering_inputs(df: pd.DataFrame, scaler_type: str = "standard") -> PanelInputs`

- [ ] **Step 1: Write failing tests in `tests/test_preprocessing.py`**

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_preprocessing.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.preprocessing'`

- [ ] **Step 3: Implement `src/preprocessing.py`**

```python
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_preprocessing.py -v`
Expected: 3 passed.

---

### Task 4: Panel Clustering Engine — 4 Algorithms & Evaluation Metrics (`src/clustering.py`)

**Files:**
- Create: `src/clustering.py`
- Test: `tests/test_clustering.py`

**Interfaces:**
- Consumes: `PanelInputs` from `src/preprocessing.py`; `K_VALUES`, `RANDOM_STATE` from `src/config.py`.
- Produces:
  - `ALGORITHM_NAMES: tuple[str, ...]` = `("K-Means", "K-Medoids (PAM)", "Hierarchical (Ward)", "Multivariate DTW")`
  - `ClusteringResult` dataclass (`algorithm`, `k`, `scaler_type`, `labels`, `silhouette`, `davies_bouldin`, `calinski_harabasz`, `min_cluster_size`, `has_singleton`, `cluster_sizes`)
  - `reorder_labels_by_poverty(labels: np.ndarray, poverty_means: np.ndarray) -> np.ndarray`
  - `compute_dtw_distance_matrix(tensor_3d: np.ndarray) -> np.ndarray`
  - `compute_ward_linkage(X: np.ndarray) -> np.ndarray`
  - `run_clustering(panel_inputs: PanelInputs, algorithm: str, k: int, random_state: int = RANDOM_STATE) -> ClusteringResult`
  - `run_all_clustering(panel_inputs: PanelInputs, k_values: tuple[int, ...] = K_VALUES) -> tuple[list[ClusteringResult], pd.DataFrame]`

- [ ] **Step 1: Write failing tests in `tests/test_clustering.py`**

```python
import numpy as np
import pytest

from src.config import RAW_DATA_PATH
from src.data_loader import load_panel_data
from src.preprocessing import prepare_clustering_inputs
from src.clustering import (
    ALGORITHM_NAMES,
    compute_dtw_distance_matrix,
    reorder_labels_by_poverty,
    run_all_clustering,
    run_clustering,
)


def test_reorder_labels_by_poverty_is_monotonic():
    raw_labels = np.array([2, 2, 0, 1])
    poverty = np.array([25.0, 8.0, 3.0, 3.5])
    ordered = reorder_labels_by_poverty(raw_labels, poverty)
    # Cluster means: raw=0 -> 3.0 (1), raw=1 -> 3.5 (2), raw=2 -> 16.5 (3)
    assert ordered.tolist() == [3, 3, 1, 2]


def test_dtw_distance_matrix_is_symmetric_and_zero_diagonal():
    df = load_panel_data(RAW_DATA_PATH)
    inputs = prepare_clustering_inputs(df, "standard")
    dist = compute_dtw_distance_matrix(inputs.tensor_3d)
    assert dist.shape == (12, 12)
    assert np.allclose(np.diag(dist), 0.0)
    assert np.allclose(dist, dist.T)
    assert np.all(dist >= 0.0)


def test_all_four_algorithms_produce_valid_deterministic_results():
    df = load_panel_data(RAW_DATA_PATH)
    inputs = prepare_clustering_inputs(df, "standard")
    results, summary_df = run_all_clustering(inputs, k_values=(2, 3, 4))
    assert len(results) == 4 * 3
    assert summary_df.shape[0] == 12
    assert not summary_df[["silhouette", "davies_bouldin", "calinski_harabasz"]].isna().any().any()

    for alg in ALGORITHM_NAMES:
        r1 = run_clustering(inputs, alg, k=3)
        r2 = run_clustering(inputs, alg, k=3)
        assert np.array_equal(r1.labels, r2.labels)
        assert set(r1.labels.tolist()) == {1, 2, 3}
        # Check ascending poverty mean by cluster id
        pov = inputs.regional_df["kemiskinan_mean"].to_numpy()
        means = [pov[r1.labels == cid].mean() for cid in (1, 2, 3)]
        assert means == sorted(means)


def test_rejects_invalid_k_and_unknown_algorithm():
    df = load_panel_data(RAW_DATA_PATH)
    inputs = prepare_clustering_inputs(df, "standard")
    with pytest.raises(ValueError, match="k"):
        run_clustering(inputs, "K-Means", k=1)
    with pytest.raises(ValueError, match="k"):
        run_clustering(inputs, "K-Means", k=12)
    with pytest.raises(ValueError, match="Algoritma"):
        run_clustering(inputs, "DBSCAN", k=3)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_clustering.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.clustering'`

- [ ] **Step 3: Implement `src/clustering.py`**

```python
"""Panel clustering algorithms (K-Means, K-Medoids PAM, Hierarchical Ward, Multivariate DTW)."""

from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import cdist
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score

from src.config import K_VALUES, RANDOM_STATE
from src.preprocessing import PanelInputs

ALGORITHM_NAMES: tuple[str, ...] = (
    "K-Means",
    "K-Medoids (PAM)",
    "Hierarchical (Ward)",
    "Multivariate DTW",
)


@dataclass(frozen=True)
class ClusteringResult:
    """Container for one clustering run and its validation metrics."""

    algorithm: str
    k: int
    scaler_type: str
    labels: np.ndarray
    silhouette: float
    davies_bouldin: float
    calinski_harabasz: float
    min_cluster_size: int
    has_singleton: bool
    cluster_sizes: dict[int, int]


def reorder_labels_by_poverty(labels: np.ndarray, poverty_means: np.ndarray) -> np.ndarray:
    """Remap arbitrary cluster IDs to 1..k sorted by ascending mean poverty."""
    unique_ids = np.unique(labels)
    ordered_ids = sorted(unique_ids, key=lambda cid: float(poverty_means[labels == cid].mean()))
    mapping = {old: new_idx + 1 for new_idx, old in enumerate(ordered_ids)}
    return np.array([mapping[cid] for cid in labels], dtype=np.int64)


def _pam_from_distance_matrix(dist_matrix: np.ndarray, k: int, max_iter: int = 100) -> np.ndarray:
    """Deterministic Partitioning Around Medoids (Build + Swap) on a square distance matrix."""
    n = dist_matrix.shape[0]
    # Build phase: first medoid minimizes total distance to all others
    medoids: list[int] = [int(np.argmin(dist_matrix.sum(axis=1)))]
    while len(medoids) < k:
        best_candidate = -1
        best_gain = -np.inf
        cur_min_dist = dist_matrix[:, medoids].min(axis=1)
        for cand in range(n):
            if cand in medoids:
                continue
            gain = float(np.maximum(0.0, cur_min_dist - dist_matrix[:, cand]).sum())
            if gain > best_gain:
                best_gain = gain
                best_candidate = cand
        medoids.append(best_candidate)

    # Swap phase
    medoid_set = list(medoids)
    for _ in range(max_iter):
        cur_cost = float(dist_matrix[:, medoid_set].min(axis=1).sum())
        best_swap: tuple[int, int] | None = None
        best_cost = cur_cost
        for m_idx in range(k):
            for cand in range(n):
                if cand in medoid_set:
                    continue
                trial = medoid_set.copy()
                trial[m_idx] = cand
                cost = float(dist_matrix[:, trial].min(axis=1).sum())
                if cost + 1e-12 < best_cost:
                    best_cost = cost
                    best_swap = (m_idx, cand)
        if best_swap is None:
            break
        medoid_set[best_swap[0]] = best_swap[1]

    assigned = np.argmin(dist_matrix[:, medoid_set], axis=1)
    return assigned.astype(np.int64)


def _multivariate_dtw(seq_a: np.ndarray, seq_b: np.ndarray) -> float:
    """Exact multivariate DTW distance between two (T, F) sequences using Euclidean step cost."""
    t_a, t_b = seq_a.shape[0], seq_b.shape[0]
    step_cost = cdist(seq_a, seq_b, metric="euclidean")
    dp = np.full((t_a + 1, t_b + 1), np.inf, dtype=np.float64)
    dp[0, 0] = 0.0
    for i in range(1, t_a + 1):
        for j in range(1, t_b + 1):
            dp[i, j] = step_cost[i - 1, j - 1] + min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])
    return float(dp[t_a, t_b])


def compute_dtw_distance_matrix(tensor_3d: np.ndarray) -> np.ndarray:
    """Compute symmetric (N, N) pairwise multivariate DTW distance matrix."""
    n = tensor_3d.shape[0]
    dist = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            d = _multivariate_dtw(tensor_3d[i], tensor_3d[j])
            dist[i, j] = d
            dist[j, i] = d
    return dist


def compute_ward_linkage(X: np.ndarray) -> np.ndarray:
    """Compute Ward hierarchical linkage matrix for dendrogram plotting."""
    return linkage(X, method="ward")


def run_clustering(
    panel_inputs: PanelInputs,
    algorithm: str,
    k: int,
    random_state: int = RANDOM_STATE,
) -> ClusteringResult:
    """Run one clustering algorithm for k clusters and compute evaluation metrics."""
    n_regions = panel_inputs.regional_df.shape[0]
    if k < 2 or k >= n_regions:
        raise ValueError(f"Jumlah klaster k={k} tidak valid; harus memenuhi 2 <= k < {n_regions}.")
    if algorithm not in ALGORITHM_NAMES:
        raise ValueError(f"Algoritma tidak dikenal: {algorithm!r}. Pilih dari {ALGORITHM_NAMES}.")

    X_long = panel_inputs.scaled_regional_matrix
    poverty_means = panel_inputs.regional_df["kemiskinan_mean"].to_numpy(dtype=np.float64)

    if algorithm == "K-Means":
        model = KMeans(n_clusters=k, n_init=20, random_state=random_state)
        raw_labels = model.fit_predict(X_long)
        labels = reorder_labels_by_poverty(raw_labels, poverty_means)
        sil = float(silhouette_score(X_long, labels))
        dbi = float(davies_bouldin_score(X_long, labels))
        chi = float(calinski_harabasz_score(X_long, labels))
    elif algorithm == "K-Medoids (PAM)":
        dist_euc = cdist(X_long, X_long, metric="euclidean")
        raw_labels = _pam_from_distance_matrix(dist_euc, k=k)
        labels = reorder_labels_by_poverty(raw_labels, poverty_means)
        sil = float(silhouette_score(dist_euc, labels, metric="precomputed"))
        dbi = float(davies_bouldin_score(X_long, labels))
        chi = float(calinski_harabasz_score(X_long, labels))
    elif algorithm == "Hierarchical (Ward)":
        model = AgglomerativeClustering(n_clusters=k, linkage="ward")
        raw_labels = model.fit_predict(X_long)
        labels = reorder_labels_by_poverty(raw_labels, poverty_means)
        sil = float(silhouette_score(X_long, labels))
        dbi = float(davies_bouldin_score(X_long, labels))
        chi = float(calinski_harabasz_score(X_long, labels))
    else:  # Multivariate DTW
        dist_dtw = compute_dtw_distance_matrix(panel_inputs.tensor_3d)
        raw_labels = _pam_from_distance_matrix(dist_dtw, k=k)
        labels = reorder_labels_by_poverty(raw_labels, poverty_means)
        sil = float(silhouette_score(dist_dtw, labels, metric="precomputed"))
        dbi = float(davies_bouldin_score(panel_inputs.flattened_3d, labels))
        chi = float(calinski_harabasz_score(panel_inputs.flattened_3d, labels))

    unique, counts = np.unique(labels, return_counts=True)
    cluster_sizes = {int(cid): int(cnt) for cid, cnt in zip(unique, counts)}
    min_size = int(counts.min())

    return ClusteringResult(
        algorithm=algorithm,
        k=k,
        scaler_type=panel_inputs.scaler_type,
        labels=labels,
        silhouette=sil,
        davies_bouldin=dbi,
        calinski_harabasz=chi,
        min_cluster_size=min_size,
        has_singleton=(min_size == 1),
        cluster_sizes=cluster_sizes,
    )


def run_all_clustering(
    panel_inputs: PanelInputs,
    k_values: tuple[int, ...] = K_VALUES,
) -> tuple[list[ClusteringResult], pd.DataFrame]:
    """Run all 4 algorithms across k_values and return results + summary table."""
    results: list[ClusteringResult] = []
    rows: list[dict[str, object]] = []
    for alg in ALGORITHM_NAMES:
        for k in k_values:
            res = run_clustering(panel_inputs, algorithm=alg, k=k)
            results.append(res)
            rows.append(
                {
                    "algorithm": res.algorithm,
                    "k": res.k,
                    "scaler_type": res.scaler_type,
                    "silhouette": round(res.silhouette, 4),
                    "davies_bouldin": round(res.davies_bouldin, 4),
                    "calinski_harabasz": round(res.calinski_harabasz, 4),
                    "min_cluster_size": res.min_cluster_size,
                    "has_singleton": res.has_singleton,
                    "cluster_sizes": str(res.cluster_sizes),
                }
            )
    return results, pd.DataFrame(rows)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_clustering.py -v`
Expected: 4 passed.

---

### Task 5: Annual Transition Analysis & Sankey Flows (`src/transition.py`)

**Files:**
- Create: `src/transition.py`
- Test: `tests/test_transition.py`

**Interfaces:**
- Consumes: `PanelInputs` from `src/preprocessing.py`; `reorder_labels_by_poverty` from `src/clustering.py`; `RANDOM_STATE` from `src/config.py`.
- Produces:
  - `TransitionResult` dataclass (`k`, `panel_labeled_df`, `migration_matrix`, `yearly_transitions`, `period_sankey_flows`, `movers_summary`)
  - `compute_annual_transitions(panel_inputs: PanelInputs, k: int = 3, random_state: int = RANDOM_STATE) -> TransitionResult`

- [ ] **Step 1: Write failing tests in `tests/test_transition.py`**

```python
from src.config import RAW_DATA_PATH
from src.data_loader import load_panel_data
from src.preprocessing import prepare_clustering_inputs
from src.transition import compute_annual_transitions


def test_annual_transition_shapes_and_sankey_conservation():
    df = load_panel_data(RAW_DATA_PATH)
    inputs = prepare_clustering_inputs(df, "standard")
    res = compute_annual_transitions(inputs, k=3)

    assert res.panel_labeled_df.shape[0] == 96
    assert set(res.panel_labeled_df["cluster_id"].unique()) == {1, 2, 3}
    assert res.migration_matrix.shape == (12, 8)
    # 7 year-to-year pairs * 12 regions = 84 transitions total
    assert res.yearly_transitions["count"].sum() == 84
    # Period Sankey has 2 transitions per region (Pra->Syok, Syok->Pemulihan) = 24
    assert res.period_sankey_flows["count"].sum() == 24
    assert "n_transitions" in res.movers_summary.columns
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_transition.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.transition'`

- [ ] **Step 3: Implement `src/transition.py`**

```python
"""Annual pooled panel clustering and cluster migration/Sankey analysis."""

from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from src.clustering import reorder_labels_by_poverty
from src.config import RANDOM_STATE
from src.preprocessing import PanelInputs


@dataclass(frozen=True)
class TransitionResult:
    """Outputs of annual panel cluster migration analysis."""

    k: int
    panel_labeled_df: pd.DataFrame
    migration_matrix: pd.DataFrame
    yearly_transitions: pd.DataFrame
    period_sankey_flows: pd.DataFrame
    movers_summary: pd.DataFrame


def _period_label(year: int) -> str:
    if year <= 2019:
        return "Pra-Pandemi (2018-2019)"
    if year <= 2021:
        return "Syok Pandemi (2020-2021)"
    return "Pemulihan (2022-2025)"


def compute_annual_transitions(
    panel_inputs: PanelInputs,
    k: int = 3,
    random_state: int = RANDOM_STATE,
) -> TransitionResult:
    """Cluster all 96 (region, year) observations and track cluster transitions over time."""
    if k < 2 or k >= 12:
        raise ValueError(f"Jumlah klaster k={k} tidak valid.")

    df = panel_inputs.clean_df.copy()
    model = KMeans(n_clusters=k, n_init=20, random_state=random_state)
    raw_labels = model.fit_predict(panel_inputs.pooled_scaled)
    poverty_vals = df["kemiskinan"].to_numpy(dtype=np.float64)
    ordered_labels = reorder_labels_by_poverty(raw_labels, poverty_vals)

    df["cluster_id"] = ordered_labels
    df["cluster_label"] = df["cluster_id"].map(lambda c: f"Status {c}")
    df["periode"] = df["tahun"].map(_period_label)

    migration_matrix = df.pivot(index="kabkot", columns="tahun", values="cluster_id").sort_index()

    # Year-to-year transitions
    pair_rows: list[dict[str, object]] = []
    for _, grp in df.groupby("kode_bps"):
        grp = grp.sort_values("tahun")
        years = grp["tahun"].tolist()
        clusters = grp["cluster_id"].tolist()
        for idx in range(len(years) - 1):
            pair_rows.append(
                {
                    "tahun_from": years[idx],
                    "tahun_to": years[idx + 1],
                    "cluster_from": clusters[idx],
                    "cluster_to": clusters[idx + 1],
                }
            )
    yearly_transitions = (
        pd.DataFrame(pair_rows)
        .groupby(["tahun_from", "tahun_to", "cluster_from", "cluster_to"], as_index=False)
        .size()
        .rename(columns={"size": "count"})
    )

    # Period modal cluster per region for Sankey diagram
    period_order = [
        "Pra-Pandemi (2018-2019)",
        "Syok Pandemi (2020-2021)",
        "Pemulihan (2022-2025)",
    ]
    period_mode = (
        df.groupby(["kode_bps", "kabkot", "periode"], as_index=False)["cluster_id"]
        .agg(lambda s: int(s.mode().iloc[0]))
        .pivot(index=["kode_bps", "kabkot"], columns="periode", values="cluster_id")
        .reset_index()
    )

    sankey_rows: list[dict[str, str]] = []
    for _, row in period_mode.iterrows():
        for i in range(len(period_order) - 1):
            p_from, p_to = period_order[i], period_order[i + 1]
            sankey_rows.append(
                {
                    "source": f"{p_from}: Status {int(row[p_from])}",
                    "target": f"{p_to}: Status {int(row[p_to])}",
                }
            )
    period_sankey_flows = (
        pd.DataFrame(sankey_rows)
        .groupby(["source", "target"], as_index=False)
        .size()
        .rename(columns={"size": "count"})
    )

    # Movers summary
    mover_rows: list[dict[str, object]] = []
    for kode, grp in df.groupby("kode_bps"):
        grp = grp.sort_values("tahun")
        seq = grp["cluster_id"].tolist()
        n_changes = sum(1 for a, b in zip(seq, seq[1:]) if a != b)
        mover_rows.append(
            {
                "kode_bps": kode,
                "kabkot": grp["kabkot"].iloc[0],
                "status_2018": seq[0],
                "status_2020": seq[2],
                "status_2025": seq[-1],
                "n_transitions": n_changes,
                "lintasan_status": " -> ".join(str(x) for x in seq),
            }
        )
    movers_summary = pd.DataFrame(mover_rows).sort_values(
        ["n_transitions", "kode_bps"], ascending=[False, True]
    ).reset_index(drop=True)

    return TransitionResult(
        k=k,
        panel_labeled_df=df,
        migration_matrix=migration_matrix,
        yearly_transitions=yearly_transitions,
        period_sankey_flows=period_sankey_flows,
        movers_summary=movers_summary,
    )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_transition.py -v`
Expected: 1 passed.

---

### Task 6: GeoJSON Boundary Preparation & Interactive Map View (`app/map_view.py`)

**Files:**
- Create: `data/geo/riau_kabkot.geojson` (fetched/verified for Riau's 12 `kode_bps` if online, or optional with graceful fallback)
- Create: `app/map_view.py`
- Test: `tests/test_map_view.py`

**Interfaces:**
- Consumes: `GEOJSON_PATH`, `RIAU_CENTROIDS` from `src/config.py`.
- Produces:
  - `load_riau_geojson(path: Path = GEOJSON_PATH) -> dict | None`
  - `build_riau_map(merged_df: pd.DataFrame, color_by: str, geojson_data: dict | None = None) -> tuple[folium.Map, bool]`
  - `merged_df` must contain columns: `kode_bps`, `kabkot`, `cluster_id`, `kemiskinan`, `lpe`, `pad`, `kemiskinan_delta`.

- [ ] **Step 1: Fetch or check Riau 12 kab/kota GeoJSON into `data/geo/riau_kabkot.geojson`**

Attempt to fetch a public BPS-coded Indonesia kabupaten/kota GeoJSON (filtered strictly to `kode_bps` in `1401..1473`, normalized property `kode_bps` as 4-digit string, verified against all 12 `RIAU_CENTROIDS` keys). If network/source fails or lacks all 12 codes, proceed cleanly with `map_view.py`'s centroid fallback and document it.

- [ ] **Step 2: Write failing tests in `tests/test_map_view.py`**

```python
import json
from pathlib import Path
import folium

from src.config import RAW_DATA_PATH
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
```

- [ ] **Step 3: Run test to verify it fails**

Run: `pytest tests/test_map_view.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'app.map_view'`

- [ ] **Step 4: Implement `app/map_view.py`**

```python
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
    # 5-step blue-to-red ramp
    ramp = ["#2b83ba", "#abdda4", "#ffffbf", "#fdae61", "#d7191c"]
    idx = min(len(ramp) - 1, max(0, int(ratio * (len(ramp) - 1e-6))))
    return ramp[idx]


def build_riau_map(
    merged_df: pd.DataFrame,
    color_by: str = "cluster_id",
    geojson_data: dict[str, Any] | None = None,
) -> tuple[folium.Map, bool]:
    """Build an interactive Folium map colored by cluster_id or a numeric indicator."""
    fmap = folium.Map(location=[0.55, 101.7], zoom_start=7, tiles="CartoDB positron")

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

    if geojson_data is not None:
        enriched = {"type": "FeatureCollection", "features": []}
        for feat in geojson_data["features"]:
            props = dict(feat.get("properties", {}))
            kode = str(props.get("kode_bps", "")).strip()
            if kode in lookup:
                row = lookup[kode]
                props.update(
                    {
                        "kabkot": row["kabkot"],
                        "cluster_label": f"Klaster {int(row['cluster_id'])}",
                        "kemiskinan_str": f"{float(row['kemiskinan']):.2f}%",
                        "lpe_str": f"{float(row['lpe']):.2f}%",
                        "pad_str": f"Rp {float(row['pad_miliar']):,.2f} M",
                        "_fill": _color_for_row(row),
                    }
                )
                enriched["features"].append(
                    {"type": "Feature", "properties": props, "geometry": feat["geometry"]}
                )

        if enriched["features"]:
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
                    fields=["kabkot", "cluster_label", "kemiskinan_str", "lpe_str", "pad_str"],
                    aliases=["Wilayah:", "Tipologi:", "Kemiskinan:", "LPE:", "PAD:"],
                    localize=True,
                ),
            ).add_to(fmap)
            return fmap, True

    # Graceful fallback: centroid CircleMarkers
    for kode, row in lookup.items():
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
            tooltip=f"{row['kabkot']} — Klaster {int(row['cluster_id'])} ({float(row['kemiskinan']):.2f}%)",
            popup=folium.Popup(_popup_html(kode, row), max_width=280),
        ).add_to(fmap)

    return fmap, False
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `pytest tests/test_map_view.py -v`
Expected: 3 passed.

---

### Task 7: Reporting, End-to-End CLI Pipeline, Notebook, & `README.md`

**Files:**
- Create: `src/reporting.py`
- Create: `src/pipeline.py`
- Create: `notebooks/01_eksplorasi_dan_evaluasi_panel.ipynb`
- Create: `README.md`

**Interfaces:**
- Consumes: `load_panel_data`, `prepare_clustering_inputs`, `run_all_clustering`, `compute_ward_linkage`, `compute_annual_transitions`, and path constants from `src/config.py`.
- Produces:
  - `generate_figures(...) -> list[Path]` (saves PNGs to `reports/figures/`)
  - `generate_markdown_report(...) -> Path` (writes `reports/laporan_clustering_riau.md`)
  - `run_full_pipeline(scaler_type: str = "standard", default_alg: str = "K-Medoids (PAM)", default_k: int = 3) -> dict[str, Path]`

- [ ] **Step 1: Implement `src/reporting.py`**

```python
"""Generate publication-ready figures and Markdown research report from pipeline results."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram

from src.clustering import ClusteringResult, compute_ward_linkage
from src.config import FIGURES_DIR, REPORT_PATH
from src.preprocessing import PanelInputs
from src.transition import TransitionResult


def generate_figures(
    panel_inputs: PanelInputs,
    summary_df: pd.DataFrame,
    selected_result: ClusteringResult,
    transition_result: TransitionResult,
    figures_dir: Path = FIGURES_DIR,
) -> list[Path]:
    """Export 4 static PNG figures for the Markdown report."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    df = panel_inputs.clean_df
    reg = panel_inputs.regional_df.copy()
    reg["cluster_id"] = selected_result.labels

    # 1. Poverty trajectory colored by selected cluster
    fig, ax = plt.subplots(figsize=(10, 5.5))
    merged = df.merge(reg[["kode_bps", "cluster_id"]], on="kode_bps")
    for kab, grp in merged.groupby("kabkot"):
        cid = int(grp["cluster_id"].iloc[0])
        ax.plot(grp["tahun"], grp["kemiskinan"], marker="o", linewidth=1.8, label=f"{kab} (K{cid})")
    ax.set_title(f"Lintasan Persentase Kemiskinan Riau 2018-2025 ({selected_result.algorithm}, k={selected_result.k})")
    ax.set_xlabel("Tahun")
    ax.set_ylabel("Kemiskinan (%)")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    ax.grid(alpha=0.3)
    p1 = figures_dir / "01_tren_kemiskinan_riau.png"
    fig.tight_layout()
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1)

    # 2. Algorithm evaluation comparison (Silhouette & DBI)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    sns.barplot(data=summary_df, x="k", y="silhouette", hue="algorithm", ax=axes[0])
    axes[0].set_title("Silhouette Score (Lebih Tinggi Lebih Baik)")
    sns.barplot(data=summary_df, x="k", y="davies_bouldin", hue="algorithm", ax=axes[1])
    axes[1].set_title("Davies-Bouldin Index (Lebih Rendah Lebih Baik)")
    p2 = figures_dir / "02_evaluasi_algoritma_clustering.png"
    fig.tight_layout()
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2)

    # 3. Ward dendrogram
    fig, ax = plt.subplots(figsize=(10, 4.8))
    linkage_mat = compute_ward_linkage(panel_inputs.scaled_regional_matrix)
    dendrogram(linkage_mat, labels=reg["kabkot"].tolist(), leaf_rotation=35, ax=ax)
    ax.set_title("Dendrogram Hierarchical Clustering (Ward)")
    ax.set_ylabel("Jarak Euclidean")
    p3 = figures_dir / "03_dendrogram_ward_riau.png"
    fig.tight_layout()
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(p3)

    # 4. Annual transition heatmap
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    sns.heatmap(transition_result.migration_matrix, annot=True, fmt="d", cmap="YlGnBu", ax=ax)
    ax.set_title("Dinamika Status Klaster Tahunan Kab/Kota Riau (2018-2025)")
    p4 = figures_dir / "04_heatmap_transisi_tahunan.png"
    fig.tight_layout()
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved.append(p4)

    return saved


def generate_markdown_report(
    panel_inputs: PanelInputs,
    summary_std: pd.DataFrame,
    summary_rob: pd.DataFrame,
    selected_result: ClusteringResult,
    transition_result: TransitionResult,
    report_path: Path = REPORT_PATH,
) -> Path:
    """Write complete research report synced with computed pipeline numbers."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    reg = panel_inputs.regional_df.copy()
    reg["cluster_id"] = selected_result.labels

    profile = (
        reg.groupby("cluster_id")
        .agg(
            jumlah_wilayah=("kode_bps", "count"),
            wilayah=("kabkot", lambda s: ", ".join(s.tolist())),
            rata_kemiskinan=("kemiskinan_mean", "mean"),
            rata_delta_kemiskinan=("kemiskinan_delta", "mean"),
            rata_lpe=("lpe_mean", "mean"),
            rata_pad_miliar=("pad_mean_miliar", "mean"),
        )
        .reset_index()
    )

    lines = [
        "# Laporan Analisis Clustering Data Panel Kemiskinan Provinsi Riau (2018–2025)",
        "",
        "## 1. Ringkasan Data Panel & Kualitas Data",
        f"- **Struktur:** Balanced panel `12` kabupaten/kota × `8` tahun (`2018–2025`) = `{len(panel_inputs.clean_df)}` observasi, `0` missing values.",
        "- **Penanganan Fitur:** `pad` mentah dikeluarkan dari matriks jarak; pemodelan menggunakan `kemiskinan`, `lpe`, dan `ln_pad`.",
        "",
        "## 2. Evaluasi 4 Algoritma Panel Clustering (`StandardScaler`)",
        summary_std.to_markdown(index=False),
        "",
        "## 3. Uji Sensitivitas Outlier (`RobustScaler`)",
        summary_rob.to_markdown(index=False),
        "",
        f"## 4. Profil Tipologi Wilayah Terpilih ({selected_result.algorithm}, k={selected_result.k})",
        profile.round(3).to_markdown(index=False),
        "",
        "## 5. Dinamika Transisi Tahunan (2018–2025)",
        transition_result.movers_summary.to_markdown(index=False),
        "",
        "## 6. Visualisasi Terlampir",
        "- `reports/figures/01_tren_kemiskinan_riau.png`",
        "- `reports/figures/02_evaluasi_algoritma_clustering.png`",
        "- `reports/figures/03_dendrogram_ward_riau.png`",
        "- `reports/figures/04_heatmap_transisi_tahunan.png`",
        "",
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path
```

- [ ] **Step 2: Implement `src/pipeline.py`**

```python
"""End-to-end CLI pipeline producing processed data, figures, and Markdown report."""

import json
from pathlib import Path

from src.clustering import run_all_clustering
from src.config import PROCESSED_DIR, RAW_DATA_PATH, REPORT_PATH
from src.data_loader import load_panel_data
from src.preprocessing import prepare_clustering_inputs
from src.reporting import generate_figures, generate_markdown_report
from src.transition import compute_annual_transitions


def run_full_pipeline(
    scaler_type: str = "standard",
    default_alg: str = "K-Medoids (PAM)",
    default_k: int = 3,
) -> dict[str, Path]:
    """Execute ingestion, preprocessing, clustering, transition, and report export."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    clean_df = load_panel_data(RAW_DATA_PATH)
    inputs_std = prepare_clustering_inputs(clean_df, scaler_type="standard")
    inputs_rob = prepare_clustering_inputs(clean_df, scaler_type="robust")

    active_inputs = inputs_std if scaler_type == "standard" else inputs_rob
    results_active, summary_active = run_all_clustering(active_inputs)
    _, summary_std = run_all_clustering(inputs_std)
    _, summary_rob = run_all_clustering(inputs_rob)

    selected = next(
        r for r in results_active if r.algorithm == default_alg and r.k == default_k
    )
    transition_res = compute_annual_transitions(active_inputs, k=default_k)

    clean_parquet = PROCESSED_DIR / "clean_panel.parquet"
    clean_csv = PROCESSED_DIR / "clean_panel.csv"
    reg_csv = PROCESSED_DIR / "regional_features.csv"
    summary_json = PROCESSED_DIR / "clustering_summary.json"
    transition_csv = PROCESSED_DIR / "transition_labels.csv"

    clean_df.to_parquet(clean_parquet, index=False)
    clean_df.to_csv(clean_csv, index=False)

    reg_out = active_inputs.regional_df.copy()
    reg_out["selected_cluster"] = selected.labels
    reg_out.to_csv(reg_csv, index=False)

    summary_json.write_text(
        json.dumps(summary_active.to_dict(orient="records"), indent=2),
        encoding="utf-8",
    )
    transition_res.panel_labeled_df.to_csv(transition_csv, index=False)

    generate_figures(active_inputs, summary_active, selected, transition_res)
    generate_markdown_report(
        active_inputs, summary_std, summary_rob, selected, transition_res, REPORT_PATH
    )

    return {
        "clean_parquet": clean_parquet,
        "clean_csv": clean_csv,
        "regional_features": reg_csv,
        "clustering_summary": summary_json,
        "transition_labels": transition_csv,
        "report": REPORT_PATH,
    }


if __name__ == "__main__":
    outputs = run_full_pipeline()
    for name, path in outputs.items():
        print(f"{name}: {path}")
```

- [ ] **Step 3: Generate `notebooks/01_eksplorasi_dan_evaluasi_panel.ipynb` and write `README.md`**

Create `notebooks/01_eksplorasi_dan_evaluasi_panel.ipynb` via `nbformat` with cells importing `src.data_loader`, `src.preprocessing`, `src.clustering`, and `src.transition`:
```python
import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()
nb["cells"] = [
    nbf.v4.new_markdown_cell("# Eksplorasi & Evaluasi Clustering Data Panel Kemiskinan Provinsi Riau (2018–2025)"),
    nbf.v4.new_code_cell(
        "import sys\nfrom pathlib import Path\n"
        "sys.path.insert(0, str(Path('..').resolve()))\n"
        "from src.data_loader import load_panel_data\n"
        "from src.preprocessing import prepare_clustering_inputs\n"
        "from src.clustering import run_all_clustering, run_clustering\n"
        "from src.transition import compute_annual_transitions\n\n"
        "df = load_panel_data()\ndf.head()"
    ),
    nbf.v4.new_code_cell(
        "inputs_std = prepare_clustering_inputs(df, scaler_type='standard')\n"
        "_, summary_std = run_all_clustering(inputs_std)\nsummary_std"
    ),
    nbf.v4.new_code_cell(
        "res = run_clustering(inputs_std, algorithm='K-Medoids (PAM)', k=3)\n"
        "reg = inputs_std.regional_df.copy()\nreg['cluster_id'] = res.labels\n"
        "reg[['kode_bps', 'kabkot', 'kemiskinan_mean', 'kemiskinan_delta', 'lpe_mean', 'pad_mean_miliar', 'cluster_id']]"
    ),
    nbf.v4.new_code_cell(
        "trans = compute_annual_transitions(inputs_std, k=3)\ntrans.migration_matrix"
    ),
]
Path("notebooks/01_eksplorasi_dan_evaluasi_panel.ipynb").write_text(nbf.writes(nb), encoding="utf-8")
```

Write `README.md` with project overview, folder structure, setup (`pip install -r requirements.txt`), pipeline command (`python -m src.pipeline`), test command (`pytest -v`), and dashboard launch (`streamlit run app/streamlit_app.py`).

- [ ] **Step 4: Run the full pipeline and verify all exported files**

Run: `python -m src.pipeline`
Expected: Exits 0 and generates `data/processed/clean_panel.parquet`, `data/processed/regional_features.csv`, `data/processed/clustering_summary.json`, `data/processed/transition_labels.csv`, 4 PNG files in `reports/figures/`, and `reports/laporan_clustering_riau.md`.

---

### Task 8: Interactive Streamlit Dashboard (`app/charts.py`, `app/streamlit_app.py`) & End-to-End Verification

**Files:**
- Create: `app/charts.py`
- Create: `app/streamlit_app.py`
- Test: `tests/test_streamlit_app.py`

**Interfaces:**
- Consumes: `src.data_loader`, `src.preprocessing`, `src.clustering`, `src.transition`, `app.map_view`.
- Produces:
  - `app/charts.py`: Plotly builders (`plot_trajectories`, `plot_3d_scatter`, `plot_cluster_radar`, `plot_ward_dendrogram`, `plot_transition_heatmap`, `plot_sankey_periods`, `plot_model_comparison`).
  - `app/streamlit_app.py`: 4-tab Streamlit UI with sidebar controls (`algorithm`, `k`, `scaler_type`, `year`, `color_by`).

- [ ] **Step 1: Implement `app/charts.py`**

```python
"""Interactive Plotly chart builders for the Riau panel clustering dashboard."""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy.cluster.hierarchy import dendrogram

from app.map_view import CLUSTER_PALETTE
from src.clustering import compute_ward_linkage


def plot_trajectories(
    clean_df: pd.DataFrame,
    region_clusters: pd.DataFrame,
    metric: str = "kemiskinan",
) -> go.Figure:
    """Line chart of 2018-2025 indicator trajectories colored by cluster."""
    merged = clean_df.merge(region_clusters[["kode_bps", "cluster_id"]], on="kode_bps")
    merged["Klaster"] = merged["cluster_id"].map(lambda c: f"Klaster {int(c)}")
    color_map = {f"Klaster {cid}": col for cid, col in CLUSTER_PALETTE.items()}
    fig = px.line(
        merged,
        x="tahun",
        y=metric,
        color="Klaster",
        line_group="kabkot",
        hover_name="kabkot",
        markers=True,
        color_discrete_map=color_map,
        title=f"Lintasan {metric.upper()} Kabupaten/Kota Riau (2018–2025)",
    )
    fig.update_layout(height=430, margin=dict(l=20, r=20, t=50, b=20))
    return fig


def plot_3d_scatter(regional_df: pd.DataFrame, labels: np.ndarray) -> go.Figure:
    """3D scatter of regional mean poverty, LPE, and ln(PAD)."""
    df = regional_df.copy()
    df["Klaster"] = [f"Klaster {int(c)}" for c in labels]
    color_map = {f"Klaster {cid}": col for cid, col in CLUSTER_PALETTE.items()}
    fig = px.scatter_3d(
        df,
        x="kemiskinan_mean",
        y="lpe_mean",
        z="ln_pad_mean",
        color="Klaster",
        text="kabkot",
        color_discrete_map=color_map,
        title="Posisi Wilayah pada Ruang Fitur Rata-Rata (2018–2025)",
    )
    fig.update_layout(height=480, margin=dict(l=10, r=10, t=50, b=10))
    return fig


def plot_cluster_profiles(regional_df: pd.DataFrame, labels: np.ndarray) -> go.Figure:
    """Grouped bar chart summarizing standardized regional cluster profiles."""
    df = regional_df.copy()
    df["Klaster"] = [f"Klaster {int(c)}" for c in labels]
    summary = (
        df.groupby("Klaster", as_index=False)[["kemiskinan_mean", "lpe_mean", "ln_pad_mean"]]
        .mean()
        .melt(id_vars="Klaster", var_name="Indikator", value_name="Rata-Rata")
    )
    fig = px.bar(
        summary,
        x="Indikator",
        y="Rata-Rata",
        color="Klaster",
        barmode="group",
        title="Profil Rata-Rata Indikator per Klaster",
    )
    fig.update_layout(height=380, margin=dict(l=20, r=20, t=50, b=20))
    return fig


def plot_ward_dendrogram_plotly(scaled_matrix: np.ndarray, labels_text: list[str]) -> go.Figure:
    """Render Ward hierarchical dendrogram in Plotly using SciPy linkage coordinates."""
    z = compute_ward_linkage(scaled_matrix)
    dend = dendrogram(z, labels=labels_text, no_plot=True)
    fig = go.Figure()
    for xs, ys in zip(dend["icoord"], dend["dcoord"]):
        fig.add_trace(
            go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="#386cb0", width=2), showlegend=False)
        )
    tick_vals = [5 + 10 * i for i in range(len(dend["ivl"]))]
    fig.update_layout(
        title="Dendrogram Hierarchical Clustering (Ward)",
        xaxis=dict(tickmode="array", tickvals=tick_vals, ticktext=dend["ivl"], tickangle=-30),
        yaxis_title="Jarak Euclidean",
        height=380,
        margin=dict(l=20, r=20, t=50, b=60),
    )
    return fig


def plot_transition_heatmap(migration_matrix: pd.DataFrame) -> go.Figure:
    """Heatmap of annual cluster membership (12 kab/kota x 8 years)."""
    fig = px.imshow(
        migration_matrix,
        text_auto=True,
        aspect="auto",
        color_continuous_scale="YlGnBu",
        title="Matriks Status Klaster Tahunan (2018–2025)",
    )
    fig.update_layout(height=440, margin=dict(l=20, r=20, t=50, b=20))
    return fig


def plot_sankey_periods(sankey_df: pd.DataFrame) -> go.Figure:
    """Sankey diagram of cluster migration across 3 pandemic phases."""
    nodes = sorted(set(sankey_df["source"]).union(set(sankey_df["target"])))
    node_idx = {name: i for i, name in enumerate(nodes)}
    fig = go.Figure(
        go.Sankey(
            node=dict(label=nodes, pad=18, thickness=18),
            link=dict(
                source=[node_idx[s] for s in sankey_df["source"]],
                target=[node_idx[t] for t in sankey_df["target"]],
                value=sankey_df["count"].tolist(),
            ),
        )
    )
    fig.update_layout(title="Alur Migrasi Klaster Antar-Periode", height=420, margin=dict(l=20, r=20, t=50, b=20))
    return fig


def plot_model_comparison(summary_df: pd.DataFrame, metric: str = "silhouette") -> go.Figure:
    """Bar chart comparing clustering algorithms across k values."""
    fig = px.bar(
        summary_df,
        x="k",
        y=metric,
        color="algorithm",
        barmode="group",
        title=f"Perbandingan {metric.replace('_', ' ').title()} Across k=2..4",
    )
    fig.update_layout(height=380, margin=dict(l=20, r=20, t=50, b=20))
    return fig
```

- [ ] **Step 2: Implement `app/streamlit_app.py`**

```python
"""Interactive Streamlit dashboard for Riau poverty panel clustering."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
from streamlit_folium import st_folium

from app.charts import (
    plot_3d_scatter,
    plot_cluster_profiles,
    plot_model_comparison,
    plot_sankey_periods,
    plot_trajectories,
    plot_transition_heatmap,
    plot_ward_dendrogram_plotly,
)
from app.map_view import build_riau_map, load_riau_geojson
from src.clustering import ALGORITHM_NAMES, run_all_clustering, run_clustering
from src.config import EXPECTED_YEARS, RAW_DATA_PATH
from src.data_loader import load_panel_data
from src.preprocessing import prepare_clustering_inputs
from src.transition import compute_annual_transitions

st.set_page_config(page_title="Clustering Data Panel Kemiskinan Riau", layout="wide")


@st.cache_data
def _load_clean_panel():
    return load_panel_data(RAW_DATA_PATH)


@st.cache_data
def _load_geojson():
    return load_riau_geojson()


def main() -> None:
    st.title("Clustering Data Panel Kemiskinan Provinsi Riau (2018–2025)")
    clean_df = _load_clean_panel()
    geojson_data = _load_geojson()

    with st.sidebar:
        st.header("Parameter Pemodelan")
        algorithm = st.selectbox("Algoritma Klaster Utama", ALGORITHM_NAMES, index=1)
        k = st.radio("Jumlah Klaster (k)", [2, 3, 4], index=1, horizontal=True)
        scaler_type = st.selectbox("Metode Scaling", ["standard", "robust"], index=0)
        focus_year = st.slider("Tahun Fokus Peta", min_value=2018, max_value=2025, value=2025)
        color_by = st.selectbox(
            "Pewarnaan Peta",
            ["cluster_id", "kemiskinan", "lpe", "pad"],
            format_func=lambda v: {
                "cluster_id": "Klaster Utama",
                "kemiskinan": "Kemiskinan (%)",
                "lpe": "LPE (%)",
                "pad": "PAD (Miliar Rp)",
            }[v],
        )

    panel_inputs = prepare_clustering_inputs(clean_df, scaler_type=scaler_type)
    result = run_clustering(panel_inputs, algorithm=algorithm, k=int(k))
    _, summary_df = run_all_clustering(panel_inputs)
    transition_res = compute_annual_transitions(panel_inputs, k=int(k))

    reg_df = panel_inputs.regional_df.copy()
    reg_df["cluster_id"] = result.labels
    yr_df = clean_df[clean_df["tahun"] == focus_year][["kode_bps", "kemiskinan", "lpe", "pad"]]
    map_df = reg_df[["kode_bps", "kabkot", "cluster_id", "kemiskinan_delta"]].merge(yr_df, on="kode_bps")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Kabupaten/Kota", f"{len(reg_df)} wilayah")
    c2.metric("Silhouette Score", f"{result.silhouette:.4f}")
    c3.metric("Davies-Bouldin Index", f"{result.davies_bouldin:.4f}")
    c4.metric("Singleton Outlier", "Ya" if result.has_singleton else "Tidak")

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Peta Interaktif Riau",
            "Tipologi Lintasan Wilayah",
            "Dinamika & Transisi Tahunan",
            "Evaluasi Model & Data Explorer",
        ]
    )

    with tab1:
        fmap, used_geo = build_riau_map(map_df, color_by=color_by, geojson_data=geojson_data)
        if not used_geo:
            st.info("Berkas GeoJSON batas kab/kota Riau belum tersedia; menampilkan peta titik koordinat centroid.")
        st_folium(fmap, width=None, height=480, returned_objects=[])
        st.dataframe(map_df.sort_values(["cluster_id", "kemiskinan"]), use_container_width=True)

    with tab2:
        metric_line = st.selectbox("Indikator Lintasan", ["kemiskinan", "lpe", "ln_pad"])
        st.plotly_chart(plot_trajectories(clean_df, reg_df, metric=metric_line), use_container_width=True)
        col_a, col_b = st.columns(2)
        col_a.plotly_chart(plot_3d_scatter(reg_df, result.labels), use_container_width=True)
        col_b.plotly_chart(plot_cluster_profiles(reg_df, result.labels), use_container_width=True)
        st.plotly_chart(
            plot_ward_dendrogram_plotly(panel_inputs.scaled_regional_matrix, reg_df["kabkot"].tolist()),
            use_container_width=True,
        )

    with tab3:
        st.plotly_chart(plot_transition_heatmap(transition_res.migration_matrix), use_container_width=True)
        st.plotly_chart(plot_sankey_periods(transition_res.period_sankey_flows), use_container_width=True)
        st.dataframe(transition_res.movers_summary, use_container_width=True)

    with tab4:
        col_m1, col_m2 = st.columns(2)
        col_m1.plotly_chart(plot_model_comparison(summary_df, "silhouette"), use_container_width=True)
        col_m2.plotly_chart(plot_model_comparison(summary_df, "davies_bouldin"), use_container_width=True)
        st.dataframe(summary_df, use_container_width=True)
        st.download_button(
            "Unduh Data Panel Bersih (CSV)",
            data=clean_df.to_csv(index=False).encode("utf-8"),
            file_name="clean_panel_riau_2018_2025.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: Write headless Streamlit smoke test in `tests/test_streamlit_app.py`**

```python
from streamlit.testing.v1 import AppTest


def test_streamlit_app_renders_without_exceptions():
    at = AppTest.from_file("app/streamlit_app.py", default_timeout=30)
    at.run()
    assert not at.exception
    assert len(at.tabs) == 4
```

- [ ] **Step 4: Run full test suite & verify pipeline + app**

Run: `pytest -v`
Expected: All tests across `tests/test_data_loader.py`, `tests/test_preprocessing.py`, `tests/test_clustering.py`, `tests/test_transition.py`, `tests/test_map_view.py`, and `tests/test_streamlit_app.py` pass 100%.

Run: `python -m src.pipeline`
Expected: Pipeline finishes cleanly with zero warnings/errors and up-to-date artifacts + report.
