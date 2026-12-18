# Segmentasi Individu pada Data Sensus *Adult*: Gower–PAM vs K-prototypes

**Final Project Unsupervised Machine Learning (USML)** · S1 Sains Analitika dan Data (SADA) · Semester Gasal 2026/2027
Kelompok: **3**

> **Ringkasan.** Kami mengelompokkan 5.000 individu dari data Sensus AS (*Adult*) berdasarkan 8 variabel demografi, sosial, dan ekonomi bertipe campuran, lalu membandingkan dua metode clustering untuk data campuran: **Gower–PAM** dan **K-prototypes**. Solusi yang direkomendasikan adalah **Gower–PAM dengan k = 4**. Solusi ini menghasilkan empat segmen yang stabil dan mudah ditafsirkan. Strukturnya nyata, tetapi lemah (silhouette 0,189), sehingga segmen sebaiknya dibaca sebagai **tipologi kasar**.

![Ringkasan solusi akhir Gower–PAM k = 4](ringkasan_k4.png)

---

## Daftar Isi

1. [Tujuan Proyek](#1-tujuan-proyek)
2. [Anggota dan Kontribusi](#2-anggota-dan-kontribusi)
3. [Data](#3-data)
4. [Alur Analisis](#4-alur-analisis)
5. [Hasil Utama](#5-hasil-utama)
6. [Rekomendasi dan Keterbatasan](#6-rekomendasi-dan-keterbatasan)
7. [Struktur Repositori](#7-struktur-repositori)
8. [Cara Menjalankan](#8-cara-menjalankan)
9. [Deklarasi Penggunaan AI](#9-deklarasi-penggunaan-ai)
10. [Referensi](#10-referensi)

---

## 1. Tujuan Proyek

**Pertanyaan analisis:** Segmen individu apa yang dapat diidentifikasi dari karakteristik demografi, sosial, dan ekonomi? Pendekatan clustering data campuran mana, Gower–PAM atau K-prototypes, yang paling layak dipertahankan untuk tujuan tersebut?

| Aspek | Keterangan |
|---|---|
| Yang dikelompokkan | Individu, berdasarkan karakteristik demografi, sosial, dan ekonomi |
| Unit observasi | Satu baris data = satu individu |
| Manfaat | (1) mengidentifikasi segmen individu; (2) memahami persamaan dan perbedaan antarsegmen; (3) menggambarkan keragaman kondisi sosial ekonomi |

## 2. Anggota dan Kontribusi

| Nama | NRP | Kontribusi |
|---|---|---|
| Kiranna Indy | 5052241014 | Persiapan data (EDA, penanganan data, pemilihan variabel), README |
| Inessa Regina Angelica Munda | 5052241037 | Perbandingan pendekatan: matriks jarak Gower, Gower–PAM, K-prototypes, pemilihan k dan γ |
| Ghisele Valerin Sharent Milano | 5052241005 | Evaluasi dan interpretasi, rekomendasi |

## 3. Data

- **Dataset:** *Adult* (Census Income), UCI Machine Learning Repository: <https://archive.ics.uci.edu/dataset/2/adult> (Becker & Kohavi, 1996). Data berasal dari Sensus AS tahun 1994.
- **Salinan yang dipakai:** `adult-all.csv` dari <https://github.com/jbrownlee/Datasets>. File ini tidak memiliki baris header, jadi nama kolom didefinisikan di notebook.
- **Ukuran:** 48.842 baris × 15 kolom. Setelah 52 duplikat dihapus, tersisa 48.790 baris.

### Variabel pembentuk cluster

| Tipe | Variabel | Alasan |
|---|---|---|
| Numerik (3) | `age`, `education_num`, `hours_per_week` | Distribusinya wajar dan korelasinya rendah (\|ρ\| ≤ 0,16) |
| Nominal (4) | `workclass`, `occupation`, `relationship`, `capital_status` | Menggambarkan pekerjaan, posisi dalam keluarga, dan transaksi modal |
| Biner simetris (1) | `income` (≤50K / >50K) | Menggambarkan kategori pendapatan |

**Variabel yang dikeluarkan:**
- `sex`: berasosiasi kuat dengan `relationship` (Cramér's V = 0,65).
- `marital_status`: berkaitan dengan `relationship` (V = 0,49).
- `race` dan `native_country`: sangat timpang (85,5% White; 89,8% United-States).
- `education`: identik dengan `education_num`.
- `fnlwgt`: bobot sampling, bukan karakteristik individu.

**Penanganan data:**
- Nilai `?` pada `workclass` dan `occupation` dijadikan kategori **Unknown** (±5,7%).
- `capital_gain` dan `capital_loss` sangat miring dan tidak pernah bernilai positif bersamaan. Keduanya diringkas menjadi satu variabel `capital_status` (`gain` / `loss` / `none`).

## 4. Alur Analisis

```
Load data → EDA & persiapan → Sampling 5.000 (random_state = 42)
   → Matriks jarak (Gower; K-prototypes) → Gower–PAM & K-prototypes (k = 2..8, γ ∈ {0,25; 0,5; 1})
   → Evaluasi (silang, stabilitas, ARI, profil, baseline acak, generalisasi) → Rekomendasi
```

| Aspek | Gower–PAM | K-prototypes |
|---|---|---|
| Jarak | Gower: numerik = \|selisih\| / rentang; kategorik = cocok/tidak; lalu dirata-rata | Euclidean kuadrat (numerik z-score) + γ × jumlah ketidakcocokan kategorik |
| Pusat cluster | Medoid (individu nyata) | Mean (numerik) + modus (kategorik) |
| Inisialisasi | `build` (deterministik) | `Cao`, `n_init = 10` |
| Parameter terpilih | **k = 4** | **k = 3, γ = 1** |

**Aturan pemilihan k** (sama untuk kedua metode):
1. Hanya k dengan cluster terkecil ≥ 2% sampel (100 individu) yang dipertimbangkan.
2. Cari silhouette tertinggi di antara k tersebut.
3. Dari k yang silhouette-nya berselisih ≤ 0,01 dari nilai tertinggi, pilih **k terkecil**.

Silhouette hanya dipakai untuk memilih k **di dalam** satu metode. Antarmetode, perbandingan memakai bukti lain: evaluasi silang (2 label × 2 ruang jarak), stabilitas subsampel 80% × 10 (ARI dan Jaccard), sensitivitas terhadap parameter dan titik awal, ARI antarmetode, profil dalam variabel asli, dan pembanding data acak.

**Validasi implementasi:**
- Fungsi jarak Gower yang ditulis sendiri dicocokkan dengan library `gower` (selisih maksimum ~3e-8).
- Biaya K-prototypes yang dihitung manual sama dengan `cost_` dari `kmodes` (18.574,47).

## 5. Hasil Utama

### Ringkasan bukti

| Bukti | Gower–PAM k = 4 ✅ | Gower–PAM k = 7 | K-prototypes k = 3 |
|---|---|---|---|
| Silhouette ruang Gower | **0,189** | 0,193 | 0,103 |
| Silhouette ruang K-prototypes | 0,106 | 0,054 | **0,295** |
| ARI subsampel, rata-rata (min) | 0,924 (0,881) | 0,888 (0,777) | 0,924 (0,806) |
| Jaccard cluster terlemah | 0,888 | 0,753 | 0,932 |
| Cluster terkecil | 988 | 403 | 1.413 |
| Profil | Tajam: tahap hidup × pekerjaan × penghasilan | Segmen inti dipecah lagi, ada cluster "Unknown" | Didominasi usia dan pendidikan |

Hal penting dari tabel ini:
- **Silhouette tidak bisa memilih metode.** Tiap metode hanya unggul di ruang jaraknya sendiri.
- **Stabilitas juga tidak membedakan metode.** Kedua metode sama-sama memiliki ARI rata-rata 0,924. Di dalam PAM, k = 4 adalah yang paling stabil di antara k = 3 sampai 7.
- **Kesepakatan antarmetode rendah (ARI 0,242).** Pada jarak Gower, variabel numerik hanya menyumbang ±16% jarak. Pada K-prototypes (γ = 1), porsinya ±69%. Akibatnya kedua metode menangkap struktur yang berbeda.

### Empat segmen (Gower–PAM k = 4)

| Cluster | Segmen | n (%) | Ciri utama |
|---|---|---|---|
| C0 | Suami pekerja kerah biru | 1.399 (28,0%) | 80% Husband, 58% kerah biru, usia ±44, pendidikan ±9,2 th, 6% >50K |
| C1 | Lajang pekerja administrasi | 1.462 (29,2%) | 76% Not-in-family, 44% administrasi & penjualan, usia ±38, 3% >50K |
| C2 | Profesional menikah berpenghasilan tinggi | 1.151 (23,0%) | 94% >50K, 79% Husband, 57% profesional/manajer, pendidikan ±12,1 th, ±45 jam/minggu |
| C3 | Anak muda pekerja jasa | 988 (19,8%) | 68% Own-child, 36% jasa, usia ±26, ±34 jam/minggu, 1% >50K |

### Seberapa kuat strukturnya?

- **Dibandingkan data acak:** pada data yang kolomnya diacak (sehingga tidak punya cluster), silhouette rata-ratanya 0,128. Data asli mencapai 0,189 dan selalu lebih tinggi di semua 10 ulangan. Artinya struktur cluster **nyata, tetapi tambahannya kecil**.
- **Keanggotaan per segmen:** ±12% individu memiliki silhouette negatif. C2 dan C3 paling jelas, sedangkan C0 paling kabur (21% negatif).
- **Generalisasi:** ke-48.790 individu ditempatkan ke medoid terdekat. Proporsi tiap segmen bergeser paling banyak 1,4 poin persen dibanding sampel.

## 6. Rekomendasi dan Keterbatasan

**Rekomendasi: Gower–PAM, k = 4.** Alasannya:
- Solusi ini paling sesuai dengan tujuan segmentasi sosial ekonomi.
- Hasilnya paling stabil di dalam PAM dan deterministik.
- Medoid tiap segmen adalah individu nyata, sehingga mudah dikomunikasikan.
- Hasilnya berlaku pada seluruh data, bukan hanya sampel.

K-prototypes tetap merupakan alternatif yang sah jika tujuannya segmentasi berdasarkan tahap usia. Solusi k = 7 bisa dilaporkan sebagai rincian eksploratif.

**Contoh pemanfaatan:**
- Pelatihan dan jenjang karier untuk C3.
- Peningkatan pendapatan atau sertifikasi untuk C0.
- Analisis ketimpangan pendapatan, misalnya C2 dibandingkan segmen lain.

**Keterbatasan:**
- **Struktur lemah.** Segmen dibaca sebagai tipologi kasar, dan individu di perbatasan sebaiknya ditandai "ambigu".
- **Jarak Gower didominasi `occupation` dan `relationship` (±50%).** Usia, pendidikan, dan jam kerja hanya menyumbang ±16%.
- **Informasi gender masuk kembali lewat `relationship`.** C0 dan C2 terdiri dari ±86–88% laki-laki. Karena itu, segmen tidak boleh dipakai untuk membedakan perlakuan berdasarkan jenis kelamin.
- **Rentang γ terbatas.** γ hanya diuji pada {0,25; 0,5; 1}, dan nilai terpilih ada di batas atas rentang.
- **Tanpa bobot sampling.** Clustering tidak memakai `fnlwgt`, sehingga proporsi segmen menggambarkan data, bukan populasi AS.
- **Data tahun 1994.** Kesesuaian segmen dengan kondisi saat ini perlu diperiksa dengan data baru. Batas >50K juga sudah tidak setara nilainya karena inflasi.

## 7. Struktur Repositori

```
.
├── README.md
├── Final Project_USML.ipynb   # notebook utama: load data → EDA → clustering → evaluasi → rekomendasi
├── adult-all.csv              # data (tanpa header)
├── requirements.txt           # dependensi dengan versi tetap
├── ringkasan_k4.png           # gambar ringkasan (dihasilkan notebook, 300 dpi)
└── .gitignore
```

Notebook: [`Final Project_USML.ipynb`](https://github.com/inessamunda2006-web/Final-Project-Unsupervised-Machine-Learning/blob/main/Final%20Project_USML.ipynb)

## 8. Cara Menjalankan

**Prasyarat:** Python 3.12 (teruji pada 3.12.2). Jika `scikit-learn-extra` gagal terpasang pada Python yang lebih baru, gunakan Python 3.11 atau 3.12.

```bash
git clone https://github.com/inessamunda2006-web/Final-Project-Unsupervised-Machine-Learning.git
cd Final-Project-Unsupervised-Machine-Learning

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install notebook               # opsional; di VS Code cukup pilih kernel .venv

jupyter notebook "Final Project_USML.ipynb"
```

1. Pastikan `adult-all.csv` berada di folder yang sama dengan notebook. Jika tidak ada, unduh dari <https://raw.githubusercontent.com/jbrownlee/Datasets/master/adult-all.csv>.
2. Pilih kernel dari environment tadi, lalu jalankan **Run All**.
3. Total waktu eksekusi sekitar 20 menit. Sel K-prototypes (21 model) adalah yang paling lama, sekitar 10 menit.
4. Hasilnya selalu sama karena `random_state = 42`. Versi library dicetak oleh sel tepat setelah sel import.

| Library | Versi |
|---|---|
| numpy | 1.26.4 |
| pandas | 2.2.2 |
| scipy | 1.13.1 |
| scikit-learn | 1.5.1 |
| scikit-learn-extra | 0.3.1 |
| kmodes | 0.12.2 |
| gower | 0.1.2 |
| matplotlib | 3.9.2 |
| seaborn | 0.13.2 |

## 9. Deklarasi Penggunaan AI

- **Alat AI:** Claude.
- **Tujuan penggunaan:**
  - Membantu menulis dan menyunting kode serta teks bagian Perbandingan Pendekatan (jarak Gower, Gower–PAM, K-prototypes, pemilihan k dan γ).
  - Memeriksa kebenaran fungsi jarak.
  - Memeriksa konsistensi angka.
  - Menyesuaikan notebook agar dapat dijalankan dari repositori.
  - Merevisi README.
  - Membantu menyunting interpretasi EDA.
  - Menyusun kerangka analisis.

Tim bertanggung jawab atas seluruh kode, analisis, visualisasi, dan kesimpulan yang dikumpulkan.

## 10. Referensi

- Becker, B., & Kohavi, R. (1996). *Adult* [Dataset]. UCI Machine Learning Repository. <https://doi.org/10.24432/C5XW20>
- Gower, J. C. (1971). A general coefficient of similarity and some of its properties. *Biometrics, 27*(4), 857–871.
- Huang, Z. (1998). Extensions to the k-means algorithm for clustering large data sets with categorical values. *Data Mining and Knowledge Discovery, 2*(3), 283–304.
- Kaufman, L., & Rousseeuw, P. J. (1990). *Finding Groups in Data: An Introduction to Cluster Analysis*. Wiley.
- Hennig, C. (2007). Cluster-wise assessment of cluster stability. *Computational Statistics & Data Analysis, 52*(1), 258–271.
