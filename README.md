# Clustering Data Panel Kemiskinan Provinsi Riau (2018–2025)

Proyek analisis dan visualisasi *clustering* data panel untuk 12 kabupaten/kota di Provinsi Riau periode 2018–2025 (`kemiskinan`, `lpe`, dan `ln_pad`), dilengkapi laporan riset terintegrasi serta dashboard interaktif Streamlit dengan peta wilayah Riau.

## Struktur Proyek

```text
Clustering-Kemiskinan-Riau/
├── data/
│   ├── data_panel_riau_2018_2025 FIX.csv      # Data panel mentah (read-only)
│   ├── geo/riau_kabkot.geojson                # Batas 12 kab/kota Riau (kode_bps)
│   └── processed/                             # Hasil data bersih & label klaster
├── src/                                       # Pipeline modular (loader, preprocessing, clustering, transition, reporting)
├── app/                                       # Dashboard interaktif Streamlit & komponen peta/grafik
├── notebooks/                                 # Notebook eksplorasi sinkron dengan modul src/
├── reports/                                   # Laporan Markdown & grafik ekspor
├── docs/                                      # Dokumentasi awal data panel, spesifikasi, & rencana
└── tests/                                     # Pengujian otomatis pytest
```

## Cara Menjalankan

1. **Instalasi dependensi:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Jalankan pipeline analisis end-to-end (ekspor data olahan, grafik, & laporan):**
   ```bash
   python -m src.pipeline
   ```
3. **Jalankan pengujian unit & smoke test:**
   ```bash
   pytest -v
   ```
4. **Jalankan Dashboard Interaktif Streamlit:**
   ```bash
   streamlit run app/streamlit_app.py
   ```
