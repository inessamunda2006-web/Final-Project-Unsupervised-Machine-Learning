# Segmentasi Individu pada Data Sensus Adult: Gower–PAM vs K-prototypes

Final Project USML, S1-SADA, Gasal 2026–2027
Kelompok: [isi nomor/nama kelompok]

## 1. Tujuan Proyek

**Pertanyaan analisis:** [Segmen individu apa yang dapat diidentifikasi dari karakteristik demografi, sosial, dan ekonomi, dan pendekatan clustering data campuran manakah (Gower–PAM atau K-prototypes) yang paling layak dipertahankan untuk tujuan tersebut?] *(samakan redaksinya dengan rumusan masalah di notebook dan infografis)*

- **Yang dikelompokkan:** individu berdasarkan karakteristik demografi, sosial, dan ekonomi.
- **Unit observasi:** individu; setiap baris data mewakili satu individu.
- **Manfaat hasil pengelompokan:**
  1. Mengidentifikasi segmen individu berdasarkan karakteristik demografi, sosial, dan ekonomi.
  2. Mengetahui persamaan dan perbedaan karakteristik antarcluster.
  3. Memberikan gambaran mengenai keragaman kondisi sosial ekonomi individu.

### Ringkasan metode dan hasil

- **Data:** 48.842 baris, 15 kolom. Setelah 52 duplikat dihapus tersisa 48.790 baris; clustering dijalankan pada sampel acak 5.000 individu (`random_state = 42`) dengan 8 variabel pembentuk cluster (3 numerik, 4 nominal, 1 biner).
- **Dua pendekatan (sampel dan variabel sama):**
  - **Gower–PAM:** jarak Gower, pusat cluster berupa medoid (individu nyata).
  - **K-prototypes:** Euclidean kuadrat (numerik, z-score) + γ × ketidakcocokan (kategorik dan biner); pusat berupa mean dan modus.
- **Pemilihan parameter:** k = 2 sampai 8 untuk kedua metode (aturan: silhouette tertinggi, atau k terkecil yang selisihnya ≤ 0,01, dengan cluster minimal 2% sampel); γ ∈ {0,25; 0,5; 1} pada K-prototypes. Hasilnya Gower–PAM k = 4 dan K-prototypes γ = 1, k = 3.
- **Evaluasi:** silhouette pada ruang jarak masing-masing hanya dipakai untuk memilih k dalam satu metode; perbandingan antarmetode memakai evaluasi silang (2 label × 2 ruang jarak), ukuran cluster, stabilitas terhadap perubahan sampel dan parameter, ARI antarmetode, profil dalam variabel asli, dan pembanding data acak.
- **Rekomendasi:** Gower–PAM dengan k = 4, menghasilkan empat segmen (suami pekerja kerah biru, lajang pekerja administrasi, profesional menikah berpenghasilan tinggi, anak muda pekerja jasa).
- **Keterbatasan:** struktur cluster lemah (silhouette k = 4 hanya 0,189), sehingga segmen dibaca sebagai tipologi kasar.
- **Perlu diperiksa sebelum dipakai:** kesesuaian segmen dengan kondisi saat ini, karena data berasal dari Sensus AS 1994.

Penjelasan lengkap, angka, dan grafik ada di notebook.

## 2. Anggota dan Kontribusi

| Nama | NRP | Kontribusi |
|---|---|---|
| Kiranna Indy | 5052241014 | Persiapan data (EDA, penanganan data, pemilihan variabel), README |
| Inessa Regina Angelica Munda | 5052241037 | Perbandingan pendekatan: matriks jarak Gower, Gower–PAM, K-prototypes, pemilihan k dan γ|
| Ghisele Valerin Sharent Milano | 5052241005 | Evaluasi dan interpretasi, rekomendasi |

## 3. Sumber Data

- **Dataset:** *Adult* (Census Income), UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/2/adult (Becker, B. dan Kohavi, R., 1996).
- **Salinan CSV yang dipakai:** `adult-all.csv` dari https://github.com/jbrownlee/datasets (tanpa baris header; nama kolom didefinisikan di notebook).
- Data bersifat publik dan tidak memuat identitas langsung (nama atau alamat). Berkas disertakan di repositori agar notebook dapat langsung dijalankan.

## 4. Tautan Notebook

[isi: URL notebook di GitHub, pastikan repositori bersifat publik]

## 5. Struktur Repositori

```
.
├── README.md
├── Final_Project_USML.ipynb   # notebook utama (dari load data hingga rekomendasi)
├── adult-all.csv              # data
├── requirements.txt           # dependensi
└── ringkasan_k4.png           # gambar ringkasan, dihasilkan oleh notebook
```

## 6. Cara Menjalankan Analisis

Prasyarat: Python 3.12 (teruji pada 3.12.2). Jika `scikit-learn-extra` gagal terpasang pada Python yang lebih baru, gunakan Python 3.11 atau 3.12.

```bash
git clone <url-repositori>
cd <nama-folder-repositori>

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install notebook             # opsional, jika membuka lewat browser; di VS Code cukup pilih kernel .venv

jupyter notebook Final_Project_USML.ipynb
```

1. Pastikan `adult-all.csv` berada di folder yang sama dengan notebook.
2. Pilih kernel Python dari environment tadi, lalu jalankan semua sel dari atas (**Run All**).
3. Waktu eksekusi total sekitar 20 menit; sel K-prototypes (21 model) paling lama, sekitar 10 menit.
4. Hasil bersifat tetap karena `random_state = 42`. Notebook menghasilkan angka yang sama pada dua lingkungan dengan versi library berbeda. Daftar versi library dicetak oleh sel tepat setelah sel import di notebook.

## 7. Deklarasi Penggunaan AI

- **Alat AI:** ChatGPT dan Claude (Claude Sonnet 5.5, pengaturan *medium*).
- **Tujuan penggunaan:**
  - Claude: membantu menulis dan menyunting kode serta teks bagian Perbandingan Pendekatan (jarak Gower, Gower–PAM, K-prototypes, pemilihan k dan γ), memeriksa kebenaran fungsi jarak, menjalankan ulang notebook dan memeriksa konsistensi angka, menyesuaikan notebook agar dapat dijalankan dari repositori, dan menyusun draf README.
  - ChatGPT: [isi tujuan penggunaan, misalnya menelusuri galat kode atau menyunting teks].
- **Bagian yang dibantu:**
  - Notebook: bagian Perbandingan Pendekatan (Claude); [isi bagian lain yang dibantu ChatGPT atau Claude, jika ada].
  - README: draf awal (Claude).
  - Infografis: [isi, atau tulis tidak ada].
- **Verifikasi oleh tim:** Tim menjalankan ulang seluruh notebook dari sel pertama di VS Code (Python 3.12.2) tanpa galat, dan mencocokkan angka utama (silhouette, ukuran cluster, ARI, biaya model) dengan hasil proses pengembangan pada lingkungan berbeda; hasilnya identik. [Pastikan sebelum dikumpulkan: seluruh angka pada infografis dicocokkan dengan output notebook.]

Tim bertanggung jawab atas seluruh kode, analisis, visualisasi, dan kesimpulan yang dikumpulkan.
