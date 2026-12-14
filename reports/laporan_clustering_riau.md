# Laporan Analisis Clustering Data Panel Kemiskinan Provinsi Riau (2018–2025)

## 1. Ringkasan Data Panel & Kualitas Data
- **Struktur:** Balanced panel `12` kabupaten/kota × `8` tahun (`2018–2025`) = `96` observasi, `0` *missing values*.
- **Validasi Format:** Pemisah `;`, koma desimal pada `kemiskinan`, `lpe`, `ln_pad`, dan titik ribuan pada `pad` terparsing bersih; `ln_pad` terverifikasi konsisten dengan $\ln(\text{pad})$.
- **Penghindaran Redundansi:** `pad` mentah dikeluarkan dari matriks jarak karena berkorelasi kuat dengan `ln_pad` ($r = 0.9287$) dan berdistribusi sangat miring ke kanan; pemodelan menggunakan `kemiskinan`, `lpe`, dan `ln_pad`.

### Dekomposisi Varians Panel (*Between* vs. *Within*)
| variabel   |   overall_std |   between_std |   within_std | dominasi                |
|:-----------|--------------:|--------------:|-------------:|:------------------------|
| kemiskinan |        5.4617 |        5.6129 |       0.8045 | Antar-Wilayah (Between) |
| lpe        |        2.2202 |        1.2777 |       1.8485 | Antar-Waktu (Within)    |
| ln_pad     |        0.6929 |        0.6475 |       0.3029 | Antar-Wilayah (Between) |

### Rata-Rata Tahunan Provinsi Riau (12 Kab/Kota)
|   tahun |   rata_kemiskinan |   rata_lpe |   rata_pad_miliar |
|--------:|------------------:|-----------:|------------------:|
|    2018 |             8.767 |      2.947 |           206.112 |
|    2019 |             8.445 |      3.302 |           218.174 |
|    2020 |             8.077 |     -0.435 |           213.03  |
|    2021 |             8.342 |      3.596 |           242.524 |
|    2022 |             7.885 |      4.485 |           246.391 |
|    2023 |             7.72  |      4.194 |           320.55  |
|    2024 |             7.708 |      3.308 |           355.691 |
|    2025 |             7.036 |      4.865 |           413.554 |

## 2. Evaluasi 4 Algoritma Panel Clustering (`StandardScaler`)
- Kombinasi dengan Silhouette tertinggi pada `StandardScaler`: **Multivariate DTW** (`k=2`, Silhouette = `0.5158`, DBI = `0.3117`, singleton = `True`). *(Catatan: Silhouette pada Multivariate DTW dihitung di ruang jarak lintasan DTW, sedangkan 3 algoritma lainnya di ruang fitur longitudinal 12×9.)*

| algorithm           |   k | scaler_type   |   silhouette |   davies_bouldin |   calinski_harabasz |   min_cluster_size | has_singleton   | cluster_sizes            |
|:--------------------|----:|:--------------|-------------:|-----------------:|--------------------:|-------------------:|:----------------|:-------------------------|
| K-Means             |   2 | standard      |       0.2662 |           1.1495 |              6.115  |                  6 | False           | {1: 6, 2: 6}             |
| K-Means             |   3 | standard      |       0.2564 |           0.8157 |              7.7637 |                  1 | True            | {1: 6, 2: 5, 3: 1}       |
| K-Means             |   4 | standard      |       0.3173 |           0.6859 |              8.1839 |                  1 | True            | {1: 2, 2: 2, 3: 7, 4: 1} |
| K-Medoids (PAM)     |   2 | standard      |       0.4572 |           0.3445 |              6.0033 |                  1 | True            | {1: 11, 2: 1}            |
| K-Medoids (PAM)     |   3 | standard      |       0.2067 |           0.8184 |              6.5492 |                  1 | True            | {1: 7, 2: 4, 3: 1}       |
| K-Medoids (PAM)     |   4 | standard      |       0.1701 |           0.7579 |              6.62   |                  1 | True            | {1: 1, 2: 6, 3: 4, 4: 1} |
| Hierarchical (Ward) |   2 | standard      |       0.2662 |           1.1495 |              6.115  |                  6 | False           | {1: 6, 2: 6}             |
| Hierarchical (Ward) |   3 | standard      |       0.2564 |           0.8157 |              7.7637 |                  1 | True            | {1: 6, 2: 5, 3: 1}       |
| Hierarchical (Ward) |   4 | standard      |       0.2171 |           0.728  |              7.737  |                  1 | True            | {1: 1, 2: 5, 3: 5, 4: 1} |
| Multivariate DTW    |   2 | standard      |       0.5158 |           0.3117 |              7.38   |                  1 | True            | {1: 11, 2: 1}            |
| Multivariate DTW    |   3 | standard      |       0.378  |           0.5654 |              9.2658 |                  1 | True            | {1: 2, 2: 9, 3: 1}       |
| Multivariate DTW    |   4 | standard      |       0.3212 |           0.7091 |             12.1984 |                  1 | True            | {1: 2, 2: 3, 3: 6, 4: 1} |

## 3. Uji Sensitivitas Outlier (`RobustScaler`)
Kepulauan Meranti memiliki tingkat kemiskinan rata-rata jauh di atas wilayah lain (`24.52%` vs `2.92%–10.02%`). Perbandingan di bawah menguji stabilitas metrik ketika fitur dinormalisasi dengan median/IQR (`RobustScaler`):

| algorithm           |   k | scaler_type   |   silhouette |   davies_bouldin |   calinski_harabasz |   min_cluster_size | has_singleton   | cluster_sizes            |
|:--------------------|----:|:--------------|-------------:|-----------------:|--------------------:|-------------------:|:----------------|:-------------------------|
| K-Means             |   2 | robust        |       0.5376 |           0.2817 |              8.9898 |                  1 | True            | {1: 11, 2: 1}            |
| K-Means             |   3 | robust        |       0.249  |           0.8678 |              9.7515 |                  1 | True            | {1: 5, 2: 6, 3: 1}       |
| K-Means             |   4 | robust        |       0.3362 |           0.6494 |             10.5411 |                  1 | True            | {1: 2, 2: 2, 3: 7, 4: 1} |
| K-Medoids (PAM)     |   2 | robust        |       0.5376 |           0.2817 |              8.9898 |                  1 | True            | {1: 11, 2: 1}            |
| K-Medoids (PAM)     |   3 | robust        |       0.1864 |           0.7444 |              7.8978 |                  1 | True            | {1: 8, 2: 3, 3: 1}       |
| K-Medoids (PAM)     |   4 | robust        |       0.1515 |           0.6928 |              7.5669 |                  1 | True            | {1: 1, 2: 7, 3: 3, 4: 1} |
| Hierarchical (Ward) |   2 | robust        |       0.5376 |           0.2817 |              8.9898 |                  1 | True            | {1: 11, 2: 1}            |
| Hierarchical (Ward) |   3 | robust        |       0.277  |           0.9059 |              8.7634 |                  1 | True            | {1: 3, 2: 8, 3: 1}       |
| Hierarchical (Ward) |   4 | robust        |       0.2697 |           0.5875 |              8.9092 |                  1 | True            | {1: 1, 2: 2, 3: 8, 4: 1} |
| Multivariate DTW    |   2 | robust        |       0.6695 |           0.1856 |             20.772  |                  1 | True            | {1: 11, 2: 1}            |
| Multivariate DTW    |   3 | robust        |       0.399  |           0.4881 |             20.8059 |                  1 | True            | {1: 2, 2: 9, 3: 1}       |
| Multivariate DTW    |   4 | robust        |       0.2817 |           0.7295 |             23.1508 |                  1 | True            | {1: 2, 2: 5, 3: 4, 4: 1} |

## 4. Profil Tipologi Wilayah Terpilih (K-Medoids (PAM), k=3)
|   cluster_id |   jumlah_wilayah | wilayah                                                                |   rata_kemiskinan_pct |   rata_delta_kemiskinan_pp |   rata_lpe_pct |   rata_lpe_min_pct |   rata_pad_miliar |
|-------------:|-----------------:|:-----------------------------------------------------------------------|----------------------:|---------------------------:|---------------:|-------------------:|------------------:|
|            1 |                7 | Indragiri Hulu, Siak, Kampar, Bengkalis, Rokan Hilir, Pekanbaru, Dumai |                 5.427 |                     -0.533 |          2.959 |             -1.551 |           371.73  |
|            2 |                4 | Kuantan Singingi, Indragiri Hilir, Pelalawan, Rokan Hulu               |                 8.364 |                     -2.44  |          3.901 |              1.302 |           157.65  |
|            3 |                1 | Kepulauan Meranti                                                      |                24.52  |                     -7.28  |          3.074 |              0.43  |            91.327 |

### Ringkasan Kebijakan Strategis per Tipologi
- **Klaster 1 — Kemiskinan Relatif Rendah (Indragiri Hulu, Siak, Kampar, Bengkalis, Rokan Hilir, Pekanbaru, Dumai):** Rata-rata kemiskinan 5.43% dengan pertumbuhan LPE lebih moderat/rentan (2.96%). Perlu diversifikasi penggerak ekonomi lokal dan ketahanan terhadap guncangan makro (rata-rata PAD Rp 371.7 M, perubahan kemiskinan -0.53 pp).
- **Klaster 2 — Kemiskinan Menengah (Kuantan Singingi, Indragiri Hilir, Pelalawan, Rokan Hulu):** Rata-rata kemiskinan 8.36% dengan pertumbuhan LPE relatif kuat (3.90%). Pertahankan momentum pertumbuhan inklusif dan percepat penguatan kapasitas PAD (rata-rata Rp 157.6 M, perubahan kemiskinan -2.44 pp).
- **Klaster 3 — Kemiskinan Ekstrem / Tinggi (Kepulauan Meranti):** Rata-rata kemiskinan 24.52% dengan pertumbuhan LPE lebih moderat/rentan (3.07%). Prioritas utama penguatan transfer fiskal, infrastruktur konektivitas, dan perlindungan sosial terarah untuk menjaga momentum penurunan kemiskinan (-7.28 pp).

## 5. Dinamika Transisi Tahunan (2018–2025)
Tabel berikut merangkum perubahan status tahunan masing-masing kabupaten/kota dari klaster *pooled* (Status `1` = kemiskinan terendah s.d. Status tertinggi):

|   kode_bps | kabkot            |   status_2018 |   status_2020 |   status_2025 |   n_transitions | lintasan_status                      |
|-----------:|:------------------|--------------:|--------------:|--------------:|----------------:|:-------------------------------------|
|       1406 | Kampar            |             2 |             2 |             1 |               3 | 2 -> 2 -> 2 -> 2 -> 1 -> 2 -> 1 -> 1 |
|       1408 | Bengkalis         |             2 |             2 |             1 |               3 | 2 -> 2 -> 2 -> 2 -> 2 -> 1 -> 2 -> 1 |
|       1471 | Pekanbaru         |             1 |             2 |             1 |               2 | 1 -> 1 -> 2 -> 1 -> 1 -> 1 -> 1 -> 1 |
|       1473 | Dumai             |             1 |             2 |             1 |               2 | 1 -> 1 -> 2 -> 1 -> 1 -> 1 -> 1 -> 1 |
|       1403 | Indragiri Hilir   |             2 |             2 |             1 |               1 | 2 -> 2 -> 2 -> 2 -> 2 -> 2 -> 2 -> 1 |
|       1404 | Pelalawan         |             2 |             2 |             1 |               1 | 2 -> 2 -> 2 -> 2 -> 2 -> 2 -> 2 -> 1 |
|       1405 | Siak              |             2 |             2 |             1 |               1 | 2 -> 2 -> 2 -> 2 -> 2 -> 1 -> 1 -> 1 |
|       1407 | Rokan Hulu        |             2 |             2 |             1 |               1 | 2 -> 2 -> 2 -> 2 -> 2 -> 2 -> 2 -> 1 |
|       1401 | Kuantan Singingi  |             2 |             2 |             2 |               0 | 2 -> 2 -> 2 -> 2 -> 2 -> 2 -> 2 -> 2 |
|       1402 | Indragiri Hulu    |             2 |             2 |             2 |               0 | 2 -> 2 -> 2 -> 2 -> 2 -> 2 -> 2 -> 2 |
|       1409 | Rokan Hilir       |             2 |             2 |             2 |               0 | 2 -> 2 -> 2 -> 2 -> 2 -> 2 -> 2 -> 2 |
|       1410 | Kepulauan Meranti |             3 |             3 |             3 |               0 | 3 -> 3 -> 3 -> 3 -> 3 -> 3 -> 3 -> 3 |

## 6. Visualisasi Terlampir
- `reports/figures/01_tren_kemiskinan_riau.png`
- `reports/figures/02_evaluasi_algoritma_clustering.png`
- `reports/figures/03_dendrogram_ward_riau.png`
- `reports/figures/04_heatmap_transisi_tahunan.png`
