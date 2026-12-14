# Pemahaman Awal Data Panel: Kemiskinan Kabupaten/Kota Provinsi Riau (2018–2025)

Dokumen ini merangkum konsep **data panel**, audit teknis dan statistik atas dataset `data/data_panel_riau_2018_2025 FIX.csv`, insight penting bagi Data Scientist, serta peta arah proyek *clustering* yang dapat dikembangkan dari data ini.

---

## 1. Apa Itu Data Panel, Perbedaannya, dan Karakteristiknya?

**Data panel** (*longitudinal data*) adalah data yang mengamati **banyak entitas/individu** ($N$, dimensi *cross-section*) secara berulang pada **beberapa periode waktu** ($T$, dimensi *time series*). Total baris pengamatan pada data panel seimbang adalah $N \times T$.

### Perbandingan dengan Tipe Data Lain

| Aspek | Cross-Section | Time Series | Data Panel |
| :--- | :--- | :--- | :--- |
| **Struktur Pengamatan** | Banyak entitas pada **1 titik waktu** | **1 entitas** pada banyak titik waktu | **Banyak entitas** pada **banyak titik waktu** |
| **Contoh di Kasus Ini** | 12 kab/kota di Riau hanya pada tahun 2025 | Kemiskinan Riau total dari 2018–2025 | 12 kab/kota di Riau × 8 tahun (2018–2025) |
| **Indeks Observasi** | $i = 1, \dots, N$ | $t = 1, \dots, T$ | $(i, t)$ — kombinasi entitas & waktu |
| **Fokus Informasi** | Perbedaan antar-wilayah saat ini | Dinamika/tren dari waktu ke waktu | **Keduanya**: perbedaan antar-wilayah *sekaligus* evolusinya antar-waktu |

### Karakteristik Utama Data Panel

1. **Balanced vs. Unbalanced Panel**:
   - *Balanced*: setiap entitas memiliki jumlah periode waktu yang sama persis tanpa celah.
   - *Unbalanced*: ada entitas yang tidak tercatat pada tahun tertentu.
2. **Dua Sumber Variasi (*Between* vs. *Within Variation*)**:
   - **Between variation**: variasi *antar-entitas* (misalnya Pekanbaru vs. Kepulauan Meranti).
   - **Within variation**: variasi *dalam entitas yang sama antar-waktu* (misalnya perubahan LPE Pekanbaru dari 2019 ke 2020 lalu 2022).
3. **Ketergantungan Observasi (Autokorelasi & Heterogenitas)**:
   - Baris-baris dari kabupaten yang sama **tidak independen (non-i.i.d.)**; kemiskinan tahun $t$ sangat dipengaruhi tahun $t-1$.
   - Setiap wilayah punya karakteristik struktural tetap (*unobserved heterogeneity*), misalnya wilayah kepulauan vs. perkotaan vs. sentra migas/perkebunan.
4. **Implikasi Kritis untuk Clustering**:
   - Algoritma clustering klasik (K-Means, Hierarchical, DBSCAN) mengasumsikan setiap baris adalah entitas independen. Jika 96 baris langsung di-cluster begitu saja (*pooled clustering*), satu kabupaten bisa berpindah-pindah klaster tiap tahun, dan informasi "lintasan waktu" (*trajectory*) hilang.

---

## 2. Cakupan Dataset, Kamus Kolom, dan Audit Teknis

- **Sumber berkas**: `data/data_panel_riau_2018_2025 FIX.csv`
- **Tipe panel**: **Balanced Panel** ($N = 12$ kabupaten/kota × $T = 8$ tahun = **96 baris observasi**)
- **Cakupan spasial**: Seluruh 12 kabupaten/kota di Provinsi Riau (`kode_bps`: `1401`–`1410`, `1471`, `1473`)
- **Cakupan temporal**: Tahun `2018`–`2025` (8 tahun berturut-turut, mencakup masa pra-pandemi, guncangan COVID-19 tahun 2020, hingga fase pemulihan)
- **Kelengkapan**: **0 missing values** pada seluruh 8 kolom

### Kamus Data & Catatan Parsing

| Kolom | Peran Panel | Tipe Mentah (CSV) | Tipe Target | Deskripsi & Satuan | Rentang Nilai Aktual |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `id` | ID internal | `int64` | `int` / ID | Nomor urut entitas wilayah (`1`–`12`) | `1` s.d. `12` |
| `kode_bps` | Cross-section key | `int64` | `str` / kategori | Kode wilayah standar BPS (4 digit) | `1401` s.d. `1473` |
| `kabkot` | Label entitas | `str` | `str` | Nama Kabupaten/Kota di Provinsi Riau | 12 wilayah unik |
| `tahun` | Time key | `int64` | `int` | Tahun pengamatan | `2018` s.d. `2025` |
| `kemiskinan` | Fitur utama | `str` (koma desimal) | `float` | Persentase penduduk miskin (%) | `2,52` s.d. `27,79` |
| `lpe` | Fitur utama | `str` (koma desimal) | `float` | Laju Pertumbuhan Ekonomi (%) | `-4,41` s.d. `6,79` |
| `pad` | Fitur utama (mentah) | `str` (titik ribuan) | `int64` / `float` | Pendapatan Asli Daerah (Rupiah) | `68.006.356.887` s.d. `1.301.267.044.523` |
| `ln_pad` | Fitur utama (transformasi) | `str` (koma desimal) | `float` | Logaritma natural dari `pad` ($\ln(\text{pad})$) | `24,94` s.d. `27,89` |

> **Peringatan Teknis (Data Ingestion)**:
> 1. Separator kolom menggunakan titik koma (`;`), bukan koma.
> 2. Kolom `kemiskinan`, `lpe`, dan `ln_pad` memakai **koma (`,`)** sebagai pemisah desimal.
> 3. Kolom `pad` memakai **titik (`.`)** sebagai pemisah ribuan. Jika dibaca dengan `pd.read_csv()` standar tanpa `sep=';'`, `decimal=','`, dan pembersihan pemisah ribuan pada `pad`, keempat kolom numerik akan terbaca sebagai string (`str`/`object`).

---

## 3. Insight Statistik & Temuan untuk Data Scientist

### A. Ringkasan Statistik Global ($n = 96$)

| Variabel | Mean | Std. Dev | Min | Median (Q2) | Max |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `kemiskinan` (%) | 8,00 | 5,46 | 2,52 | 6,68 | 27,79 |
| `lpe` (%) | 3,28 | 2,22 | -4,41 | 3,78 | 6,79 |
| `pad` (Rp Miliar) | 277,00 | 223,58 | 68,01 | 193,81 | 1.301,27 |
| `ln_pad` | 26,09 | 0,69 | 24,94 | 25,99 | 27,89 |

### B. Dekomposisi Varians Panel (*Between* vs. *Within*)

| Variabel | Overall Std | Between Std (Antar-Wilayah) | Within Std (Antar-Waktu) | Dominasi Variasi |
| :--- | ---: | ---: | ---: | :--- |
| `kemiskinan` | 5,4617 | **5,6129** | 0,8045 | **Antar-wilayah** (ketimpangan struktural sangat kuat) |
| `lpe` | 2,2202 | 1,2777 | **1,8485** | **Antar-waktu** (sensitif guncangan makro/COVID-19) |
| `ln_pad` | 0,6929 | **0,6475** | 0,3029 | **Antar-wilayah** (kapasitas fiskal kota vs. kabupaten) |

**Makna bagi modeling**:
- Variasi `kemiskinan` dan `ln_pad` didominasi oleh perbedaan antar-kabupaten/kota (*between*), sedangkan `lpe` lebih banyak bergejolak dari tahun ke tahun (*within*).
- Jika dilakukan *pooled clustering*, fluktuasi tahunan `lpe` (misalnya tahun 2020 saat rata-rata `lpe` turun menjadi `-0,44%`) dapat mengacaukan pengelompokan struktural wilayah.

### C. Redundansi & Kollinearitas Fitur (`pad` vs. `ln_pad`)

- Verifikasi matematis menunjukkan `ln_pad` adalah transformasi eksak $\ln(\text{pad})$ dengan selisih maksimum hanya $4{,}98 \times 10^{-9}$, dan korelasi linear keduanya $r = 0{,}9287$.
- **Aturan wajib**: **Jangan memasukkan `pad` dan `ln_pad` secara bersamaan** ke dalam algoritma clustering berbasis jarak (K-Means, Hierarchical, GMM, DBSCAN), karena akan menyebabkan *double-counting* bobot PAD. Gunakan salah satu saja — **`ln_pad` sangat direkomendasikan** karena `pad` sangat *right-skewed* (dari Rp68 M ke Rp1,30 T) sedangkan `ln_pad` lebih simetris serta berkorelasi linear lebih kuat dengan `kemiskinan` ($r = -0{,}6126$ vs. $r = -0{,}4856$).

### D. Profil Wilayah & Outlier Struktural (2018–2025)

| Kode | Kabupaten/Kota | Kemiskinan 2018 | Kemiskinan 2025 | Rata-rata Kemiskinan | Rata-rata LPE | LPE Min | Rata-rata PAD (Rp M) |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `1410` | **Kepulauan Meranti** | 27,79% | 20,51% | **24,52%** | 3,07% | 0,43% | 91,33 |
| `1407` | Rokan Hulu | 10,95% | 8,71% | 10,02% | 4,28% | 1,52% | 146,55 |
| `1404` | Pelalawan | 9,73% | 7,24% | 8,87% | 4,03% | 2,25% | 176,80 |
| `1401` | Kuantan Singingi | 9,92% | 6,99% | 8,57% | 3,76% | 1,01% | 115,71 |
| `1406` | Kampar | 8,18% | 6,29% | 7,31% | 3,14% | -0,90% | 304,68 |
| `1409` | Rokan Hilir | 7,06% | 7,16% | 6,99% | 1,49% | -0,99% | 183,80 |
| `1408` | Bengkalis | 6,22% | 6,08% | 6,33% | **0,31%** | -3,30% | 362,90 |
| `1402` | Indragiri Hulu | 6,30% | 5,83% | 6,07% | 3,63% | -0,12% | 121,84 |
| `1403` | Indragiri Hilir | 7,05% | 4,95% | 5,99% | 3,54% | 0,43% | 191,55 |
| `1405` | Siak | 5,44% | 4,40% | 5,07% | 2,89% | -0,10% | 376,79 |
| `1473` | Dumai | 3,71% | 3,08% | 3,31% | **4,86%** | -1,04% | 444,88 |
| `1471` | **Pekanbaru** | 2,85% | 3,19% | **2,92%** | 4,40% | **-4,41%** | **807,23** |

**Empat pola menonjol**:
1. **Outlier Kemiskinan Ekstrem — Kepulauan Meranti (`1410`)**: rata-rata kemiskinan 24,52% (lebih dari 2,4× lipat kabupaten tertinggi kedua, Rokan Hulu 10,02%). Meski mencatat penurunan paling besar (-7,28 poin persentase dari 27,79% ke 20,51%), Meranti hampir pasti cenderung membentuk klaster tersendiri pada metode berbasis centroid (K-Means) jika sensitivitas outlier tidak diuji (mis. membandingkan dengan K-Medoids / PAM atau Hierarchical).
2. **Kutub Urban & Fiskal — Pekanbaru (`1471`) & Dumai (`1473`)**: kemiskinan sangat rendah (~2,9%–3,3%), PAD tertinggi, namun Pekanbaru sempat mengalami kontraksi LPE terdalam saat pandemi 2020 (-4,41%) dan kemiskinan sedikit naik tipis 2018→2025 (+0,34 poin persentase).
3. **Stagnasi Pertumbuhan — Bengkalis (`1408`) & Rokan Hilir (`1409`)**: rata-rata LPE Bengkalis hanya 0,31% (sempat kontraksi beruntun 2018–2020: -1,69%, -1,89%, -3,30%) dan kemiskinan Rokan Hilir relatif stagnan (+0,10 poin persentase).
4. **Dinamika Makro Tahun ke Tahun**: rata-rata kemiskinan Riau turun dari 8,77% (2018) ke 7,04% (2025), dengan gangguan singkat pada 2020–2021 akibat pandemi (LPE jatuh ke rata-rata -0,44% di 2020, lalu kemiskinan sempat naik kembali ke 8,34% di 2021 sebelum kembali turun).

### E. Catatan Skala Sampel Kecil ($N = 12$)

Jumlah entitas hanya **12 kabupaten/kota**. Dalam clustering:
- Jumlah klaster ($k$) yang masuk akal secara statistik dan kebijakan biasanya berkisar pada **$k = 2, 3,$ atau $4$** (jika $k \ge 5$, rata-rata anggota per klaster terlalu kecil untuk interpretasi yang stabil).
- Evaluasi validitas klaster (*Silhouette Score*, *Davies-Bouldin Index*, *Calinski-Harabasz*) wajib dibarengi **validitas substantif/interpretabilitas wilayah**, bukan sekadar mengejar skor metrik tertinggi ketika $k$ besar atau ketika 1 outlier memisahkan diri.

---

## 4. Ke Arah Mana Data Ini Bisa Dibawa?

Karena bentuknya data panel dengan hanya 3 variabel ekonomi inti (`kemiskinan`, `lpe`, `ln_pad`), ada **4 arah pengembangan utama** yang bisa dipilih atau dikombinasikan sesuai tujuan proyek:

### Arah 1 — Panel / Longitudinal Clustering (Fokus Utama Sesuai Judul)
Mengelompokkan **12 kabupaten/kota** dengan memperhitungkan dimensi waktu, alih-alih merata-ratakan atau mengabaikan urutan tahun:
- **Pendekatan A (Feature-Engineered Cross-Sectional Summary)**: mengubah setiap wilayah menjadi vektor ringkasan yang menangkap level sekaligus dinamika, misalnya: *mean*, *trend/slope* (laju penurunan kemiskinan 2018–2025), *volatilitas/std* (ketahanan LPE saat syok 2020), dan perubahan (*delta*), lalu di-cluster dengan K-Means / K-Medoids (PAM) / Hierarchical (Ward).
- **Pendekatan B (Multivariate Time-Series / Trajectory Clustering)**: meng-cluster langsung matriks $12 \times (8 \text{ tahun} \times 3 \text{ fitur})$ menggunakan **Dynamic Time Warping (DTW)** atau **K-Means / Hierarchical pada 3D longitudinal data** (seperti `tslearn` TimeSeriesKMeans, atau pendekatan KmL3D). Cocok jika ingin mengelompokkan wilayah berdasarkan *kesamaan lintasan waktu*.
- **Pendekatan C (Pooled / Year-by-Year Cluster Migration)**: melakukan clustering per tahun atau pada 96 baris untuk melihat **perpindahan klaster** (*transition matrix*) — misalnya apakah ada kabupaten yang "naik kelas" dari klaster rentan ke klaster stabil setelah 2021.

### Arah 2 — Analisis Kebijakan & Tipologi Wilayah (Policy & Storytelling)
Menjadikan hasil clustering sebagai tipologi strategis daerah di Riau, misalnya:
- Mengidentifikasi kelompok **Kemiskinan Tinggi–PAD Rendah** (prioritas intervensi jaring pengaman & dana transfer), **Kemiskinan Rendah–PAD Tinggi** (pusat pertumbuhan), dan **Kemiskinan Menengah–LPE Rentan/Stagnan** (butuh diversifikasi ekonomi).
- Menyusun rekomendasi kebijakan spesifik per klaster serta membandingkan ketangguhan masing-masing klaster menghadapi guncangan 2020.

### Arah 3 — Kombinasi dengan Regresi Panel / Ekonometrika (Opsional / Pengembangan Lanjut)
Jika proyek juga bertujuan akademis atau kausal:
- Menguji pengaruh `lpe` dan `ln_pad` terhadap `kemiskinan` menggunakan **Regresi Data Panel** (*Pooled OLS*, *Fixed Effects*, *Random Effects* + uji Chow/Hausman), lalu menggunakan hasil klaster untuk melihat apakah efek LPE dan PAD terhadap penurunan kemiskinan **berbeda antar-klaster** (heterogenitas efek).

### Arah 4 — Bentuk Produk / Output Proyek
1. **Riset / Portofolio Notebook & Laporan Analisis**: pipeline Python bersih dan reproduksibel (ingestion → EDA panel → perbandingan metode clustering & pemilihan $k$ optimal → profil klaster & visualisasi lintasan waktu).
2. **Dashboard Interaktif / Web App**: aplikasi (misalnya Streamlit) dengan peta/grafik interaktif per kabupaten/kota, slider tahun 2018–2025, perbandingan klaster, dan simulator parameter clustering.
3. **Paket / CLI Pipeline Otomatis**: skrip modular teruji untuk memproses pembaruan data tahunan dan menghasilkan laporan klaster otomatis.
