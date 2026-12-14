# Spesifikasi Desain: Sistem Clustering Data Panel Kemiskinan Provinsi Riau (2018–2025)

**Tanggal:** 2026-12-14  
**Status:** Draft untuk Review Pengguna  
**Pendekatan Terpilih:** Opsi A (Modular Python Pipeline + Streamlit Dinamis) dengan Metodologi Pendekatan 3 (Tipologi Lintasan Wilayah sebagai hasil utama + Dinamika Transisi Tahunan sebagai pelengkap)

---

## 1. Tujuan & Ruang Lingkup

Proyek ini membangun sistem analisis dan *clustering* data panel untuk 12 kabupaten/kota di Provinsi Riau periode 2018–2025 dengan dua output yang selalu sinkron dari satu sumber kebenaran (*single source of truth*):

1. **Laporan Riset & Notebook Reproduksibel**: dokumentasi metodologis lengkap berisi audit data panel, perbandingan algoritma clustering, evaluasi sensitivitas outlier, profil tipologi wilayah, dinamika transisi tahunan, dan rekomendasi kebijakan.
2. **Dashboard Interaktif Streamlit (`app/`)**: aplikasi web interaktif dengan peta *choropleth* 12 kabupaten/kota Riau, eksplorasi lintasan multi-tahun, *Sankey/heatmap* transisi klaster, serta kontrol parameter clustering secara *real-time*.

### Batasan Desain
- Berkas mentah `data/data_panel_riau_2018_2025 FIX.csv` diperlakukan sebagai sumber *read-only* dan tidak dimodifikasi.
- Implementasi algoritma K-Medoids (PAM) dan *Multivariate Dynamic Time Warping (DTW)* dibangun langsung di atas `numpy` dan `scipy` agar deterministik, ringan, dan bebas konflik dependensi dengan ekosistem `numpy 1.26` di lingkungan lokal.

---

## 2. Kontrak Data & Audit Input

- **Sumber data:** `data/data_panel_riau_2018_2025 FIX.csv`
- **Format fisik CSV:** pemisah kolom `;`, koma `,` sebagai pemisah desimal pada `kemiskinan`, `lpe`, `ln_pad`, dan titik `.` sebagai pemisah ribuan pada `pad`.
- **Struktur panel:** *Balanced Panel* dengan $N = 12$ kabupaten/kota (`kode_bps`: `1401`–`1410`, `1471`, `1473`) dan $T = 8$ tahun (`2018`–`2025`), total `96` baris, `0` *missing values*.

### Aturan Validasi Wajib (`data_loader.py`)
1. Kolom yang harus ada: `id`, `kode_bps`, `kabkot`, `tahun`, `kemiskinan`, `lpe`, `pad`, `ln_pad`.
2. Konversi tipe:
   - `kode_bps` → `str` 4 digit (tanpa spasi).
   - `tahun`, `id` → `int64`.
   - `kemiskinan`, `lpe`, `ln_pad` → `float64` (konversi `,` → `.`).
   - `pad` → `int64` / `float64` (hapus `.` ribuan).
3. Validasi integritas panel (*fail-fast* dengan `ValueError` deskriptif jika gagal):
   - Tidak ada *null/NaN* di seluruh kolom.
   - Tidak ada duplikat kunci `(kode_bps, tahun)`.
   - Setiap `kode_bps` memiliki jumlah tahun yang identik dan rentang `tahun` lengkap berurutan (`2018`–`2025`).
   - Satu `kode_bps` memetakan tepat satu nama `kabkot`.
   - Rentang logis: `0 <= kemiskinan <= 100` dan `pad > 0`.
   - *Sanity check* konsistensi matematis: $\max |\ln(\text{pad}) - \text{ln\_pad}| < 10^{-5}$.

---

## 3. Arsitektur Sistem & Struktur Folder

```text
Clustering-Kemiskinan-Riau/
├── data/
│   ├── data_panel_riau_2018_2025 FIX.csv
│   ├── geo/
│   │   └── riau_kabkot.geojson
│   └── processed/
│       ├── clean_panel.parquet
│       ├── clean_panel.csv
│       ├── regional_features.csv
│       ├── clustering_summary.json
│       └── transition_labels.csv
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── clustering.py
│   ├── transition.py
│   ├── reporting.py
│   └── pipeline.py
├── app/
│   ├── streamlit_app.py
│   ├── map_view.py
│   └── charts.py
├── notebooks/
│   └── 01_eksplorasi_dan_evaluasi_panel.ipynb
├── reports/
│   ├── laporan_clustering_riau.md
│   └── figures/
├── docs/
│   ├── pemahaman-data-panel.md
│   └── superpowers/
│       └── specs/
│           └── 2026-12-14-riau-poverty-panel-clustering-design.md
├── tests/
│   ├── test_data_loader.py
│   ├── test_preprocessing.py
│   ├── test_clustering.py
│   ├── test_transition.py
│   └── test_map_view.py
├── requirements.txt
└── README.md
```

---

## 4. Desain Pipeline Analisis (`src/`)

### 4.1 `config.py`
Menyimpan seluruh path proyek berbasis `Path(__file__).resolve().parent.parent`, daftar fitur pemodelan (`["kemiskinan", "lpe", "ln_pad"]`), daftar nilai $k$ (`[2, 3, 4]`), `RANDOM_STATE = 42`, dan tabel koordinat centroid 12 kab/kota Riau untuk *fallback* peta.

### 4.2 `preprocessing.py`
Menyiapkan fitur bebas multikolinearitas `pad`–`ln_pad` (hanya memakai `kemiskinan`, `lpe`, `ln_pad`) dengan opsi scaler `standard` (`StandardScaler`) atau `robust` (`RobustScaler`):
1. **Representasi Utama — Fitur Statistik Longitudinal ($12 \times F$)**:
   Untuk setiap kabupaten/kota ($N=12$), hitung metrik level dan dinamika selama 2018–2025:
   - `kemiskinan_mean`, `kemiskinan_slope` (kemiringan regresi linear terhadap tahun), `kemiskinan_delta` (`nilai_2025 - nilai_2018`), `kemiskinan_std`
   - `lpe_mean`, `lpe_std`, `lpe_min` (menangkap kedalaman kontraksi 2020)
   - `ln_pad_mean`, `ln_pad_slope`
   Matriks fitur kemudian di-scale menggunakan scaler terpilih.
2. **Representasi Utama — Tensor Time-Series 3D ($12 \times 8 \times 3$)**:
   Data diurutkan menurut `(kode_bps, tahun)`, di-scale secara global per fitur (`kemiskinan`, `lpe`, `ln_pad`) pada 96 titik observasi, lalu di-reshape menjadi array `(12, 8, 3)` agar DTW menilai kemiripan bentuk sekaligus level lintas tahun.
3. **Representasi Pelengkap — Panel Terstandarisasi ($96 \times 3$)**:
   Matriks 96 baris `(kode_bps, tahun)` pada 3 fitur utama untuk menghitung klaster dinamis per tahun / *pooled*.

### 4.3 `clustering.py`
Membandingkan **4 algoritma** untuk setiap $k \in \{2, 3, 4\}$ dengan label klaster diurutkan ulang secara deterministik berdasarkan rata-rata `kemiskinan` klaster (dari terendah ke tertinggi, `Klaster 1`..`Klaster k`) agar penomoran konsisten di tabel, laporan, dan peta:
1. **K-Means** (`sklearn.cluster.KMeans`, `n_init=20`, `random_state=42`) pada fitur longitudinal.
2. **K-Medoids (PAM)** berbasis `scipy.spatial.distance.cdist` (Euclidean pada fitur longitudinal) untuk ketahanan terhadap outlier ekstrem Kepulauan Meranti.
3. **Hierarchical Agglomerative (Ward)** (`sklearn.cluster.AgglomerativeClustering` + `scipy.cluster.hierarchy.linkage` untuk dendrogram) pada fitur longitudinal.
4. **Multivariate DTW Clustering**: menghitung matriks jarak *pairwise* $12 \times 12$ menggunakan *Multivariate Dynamic Time Warping* pada tensor `(12, 8, 3)` (biaya langkah antar-titik waktu adalah jarak Euclidean pada vektor 3 fitur), lalu mengelompokkannya memakai PAM/Medoids di atas matriks jarak DTW (*precomputed*).

**Metrik Evaluasi**:
- *Silhouette Score* (menggunakan matriks jarak yang sesuai: Euclidean untuk fitur longitudinal, matriks jarak DTW untuk DTW clustering)
- *Davies-Bouldin Index* (untuk DTW dihitung pada tensor `(12, 8, 3)` yang di-*flatten* menjadi matriks `(12, 24)` terstandarisasi agar konsisten)
- *Calinski-Harabasz Index*
- Indikator *singleton cluster* (`min_cluster_size == 1`) sebagai sinyal diagnostik outlier Kepulauan Meranti.

### 4.4 `transition.py`
Mengelola analisis pelengkap dinamika tahunan (`2018–2025`):
- Melakukan *pooled clustering* (K-Means pada 96 baris terstandarisasi) dengan pengurutan label konsisten (berdasarkan rata-rata `kemiskinan` klaster dari rendah ke tinggi) sehingga setiap pasangan `(kabkot, tahun)` mendapat label status tahunan.
- Membentuk tabel matriks `kabkot × tahun` (12 × 8) dan daftar pasangan transisi antar-tahun berurutan `(tahun_t, klaster_t) -> (tahun_t+1, klaster_t+1)` untuk grafik *Sankey* dan identifikasi wilayah yang mengalami migrasi klaster (terutama pada periode 2019→2020→2021).

### 4.5 `reporting.py` & `pipeline.py`
- `pipeline.py` menjalankan seluruh alur secara berurutan (`load -> preprocess -> cluster all methods k=2..4 -> transition -> export artifacts & figures -> generate markdown report`) dan dapat dijalankan lewat `python -m src.pipeline`.
- `reporting.py` menyimpan grafik PNG statis beresolusi tinggi ke `reports/figures/` (tren kemiskinan, dekomposisi *between/within*, komparasi skor evaluasi, dendrogram, peta/profil klaster, heatmap transisi) serta menulis `reports/laporan_clustering_riau.md` dengan seluruh angka diambil langsung dari hasil kalkulasi Python.

---

## 5. Desain Dashboard Interaktif Streamlit (`app/`)

### 5.1 Kontrol Global (Sidebar)
- **Algoritma Klaster Utama:** pilihan `K-Means`, `K-Medoids (PAM)`, `Hierarchical (Ward)`, `Multivariate DTW`.
- **Jumlah Klaster ($k$):** pilihan `2`, `3`, `4` (default: `3`, disertai indikator $k$ dengan skor Silhouette terbaik).
- **Metode Scaling:** `StandardScaler` vs `RobustScaler`.
- **Filter Eksplorasi:** pilih tahun fokus (`2018–2025`) untuk peta indikator tahunan dan pilih kabupaten/kota sorotan.

### 5.2 Struktur 4 Tab Dashboard
1. **Tab 1 — Peta Interaktif Riau & Ringkasan**:
   - **Peta Interaktif (`map_view.py`)**: memakai **Folium (`streamlit-folium`)** dengan layer *Choropleth* GeoJSON (`data/geo/riau_kabkot.geojson`, dicocokkan melalui `kode_bps`).
   - Mode pewarnaan peta dapat diganti pengguna: *Label Klaster Utama*, *Kemiskinan (%)*, *LPE (%)*, atau *PAD (Miliar Rp)* pada tahun terpilih.
   - Hover/klik poligon menampilkan *tooltip* & *popup* lengkap: nama kab/kota, kode BPS, klaster, kemiskinan, LPE, PAD, dan tren 2018→2025.
   - **Graceful Fallback**: jika berkas GeoJSON belum tersedia atau tidak valid, `map_view.py` menampilkan peringatan informatif ringan dan beralih otomatis ke peta interaktif *CircleMarker* berbasis koordinat centroid 12 kab/kota Riau sehingga dashboard tetap berjalan penuh tanpa error.
2. **Tab 2 — Tipologi Lintasan Wilayah (Hasil Utama)**:
   - Grafik garis interaktif Plotly 2018–2025 (kemiskinan, LPE, `ln_pad`) yang dikelompokkan/diwarnai berdasarkan klaster.
   - Scatter 3D interaktif (`kemiskinan_mean × lpe_mean × ln_pad_mean`) dan grafik radar/bar perbandingan profil tiap klaster.
   - Dendrogram interaktif/statis untuk melihat hirarki kedekatan 12 kab/kota serta tabel daftar anggota per klaster.
3. **Tab 3 — Dinamika & Transisi Tahunan (Pelengkap)**:
   - *Year slider* / pemilih periode (`2018–2025`), *heatmap* posisi klaster `12 kabkot × 8 tahun`, dan *Sankey diagram* perpindahan klaster antar-periode (pra-pandemi `2018–2019`, syok `2020–2021`, pemulihan `2022–2025`).
4. **Tab 4 — Evaluasi Model & Data Explorer**:
   - Grafik perbandingan *Silhouette*, *Davies-Bouldin*, dan *Calinski-Harabasz* untuk $k=2,3,4$ lintas 4 metode, catatan uji sensitivitas outlier Meranti, serta tabel data bersih lengkap dengan tombol unduh CSV.

---

## 6. Desain Notebook (`notebooks/`)

`notebooks/01_eksplorasi_dan_evaluasi_panel.ipynb` berfungsi sebagai pendamping naratif dan eksperimen interaktif yang mengimpor langsung modul `src.data_loader`, `src.preprocessing`, `src.clustering`, dan `src.transition` (tanpa menduplikasi logika pembersihan atau rumus metrik).

---

## 7. Penanganan Error & Strategi Pengujian (`tests/`)

### Penanganan Error
- **Data input rusak/berubah format:** `data_loader.py` melempar `ValueError` atau `FileNotFoundError` dengan konteks baris/kolom yang gagal.
- **GeoJSON hilang/offline:** `map_view.py` menangkap error baca GeoJSON dan otomatis menggunakan peta *CircleMarker* centroid 12 kab/kota.
- **Jumlah klaster tak valid:** validasi eksplisit $2 \le k < N$ sebelum menjalankan clustering.

### Cakupan Unit Test (`pytest`)
1. `test_data_loader.py`: verifikasi parsing `;`, `,`, `.`, jumlah baris `96`, `0` null, *balanced panel* $12 \times 8$, serta penolakan data duplikat/rusak.
2. `test_preprocessing.py`: verifikasi `pad` mentah tidak ikut ke fitur pemodelan jarak, hasil scaling (`StandardScaler` & `RobustScaler`), bentuk matriks fitur `(12, F)` dan tensor `(12, 8, 3)`.
3. `test_clustering.py`: verifikasi semua 4 algoritma menghasilkan tepat $k$ klaster valid untuk $k \in \{2, 3, 4\}$, deterministik dengan `random_state`, metrik terhitung tanpa `NaN`, dan pengurutan label klaster konsisten.
4. `test_transition.py`: verifikasi matriks transisi $12 \times 8$ dan konsistensi agregasi alur *Sankey*.
5. `test_map_view.py`: verifikasi pembuatan objek peta Folium berhasil baik dalam mode GeoJSON maupun mode *fallback* centroid.

---

## 8. Kriteria Keberhasilan (Acceptance Criteria)

1. Menjalankan `python -m src.pipeline` selesai tanpa error dan menghasilkan data olahan di `data/processed/`, grafik di `reports/figures/`, serta laporan di `reports/laporan_clustering_riau.md`.
2. Seluruh test di `tests/` lulus (`pytest`) 100%.
3. `streamlit run app/streamlit_app.py` dapat dijalankan, menampilkan seluruh 4 tab dan peta interaktif Riau tanpa error runtime (baik dengan GeoJSON maupun dalam skenario fallback).
4. Angka statistik utama, jumlah klaster, dan keanggotaan wilayah di Laporan Markdown dan Dashboard Streamlit konsisten 100%.
