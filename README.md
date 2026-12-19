# Segmentasi Individu pada Data Sensus *Adult*: Gower–PAM vs K-prototypes

**Final Project Unsupervised Machine Learning (USML)** · S1 Sains Analitika dan Data (SADA) · Semester Gasal 2026/2027 · **Kelompok 3**

---

## 1. Tujuan Proyek

**Pertanyaan analisis:** Segmen individu apa yang dapat diidentifikasi dari karakteristik demografi, sosial, dan ekonomi? Pendekatan clustering data campuran mana, Gower–PAM atau K-prototypes, yang paling layak dipertahankan untuk tujuan tersebut?

| Aspek | Keterangan |
|---|---|
| Yang dikelompokkan | Individu, berdasarkan karakteristik demografi, sosial, dan ekonomi |
| Unit observasi | Satu baris data = satu individu |
| Tujuan | (1) mengidentifikasi segmen individu; (2) memahami persamaan dan perbedaan antarsegmen; (3) memilih metode clustering data campuran yang paling sesuai |

## 2. Anggota dan Kontribusi

| Nama | NRP | Kontribusi |
|---|---|---|
| Kiranna Indy | 5052241014 | Persiapan data (EDA, penanganan data, pemilihan variabel), README |
| Inessa Regina Angelica Munda | 5052241037 | Perbandingan pendekatan: matriks jarak Gower, Gower–PAM, K-prototypes, pemilihan k dan γ |
| Ghisele Valerin Sharent Milano | 5052241005 | Evaluasi dan interpretasi, rekomendasi |

Infografis disusun bersama oleh seluruh anggota.

## 3. Sumber Data

- **Dataset:** *Adult* (Census Income), UCI Machine Learning Repository: <https://archive.ics.uci.edu/dataset/2/adult> (Becker, B., & Kohavi, R., 1996, <https://doi.org/10.24432/C5XW20>). Data berasal dari Sensus AS tahun 1994.
- **Salinan yang dipakai:** `adult-all.csv` dari <https://github.com/jbrownlee/Datasets>, sudah disertakan di repositori ini. File tidak memiliki baris header, sehingga nama kolom didefinisikan di notebook.
- **Ukuran:** 48.842 baris × 15 kolom (48.790 baris setelah 52 duplikat dihapus). Clustering dilakukan pada sampel acak 5.000 individu (`random_state = 42`).
- **Privasi:** data bersifat publik dan tidak memuat identitas langsung seperti nama atau alamat.

## 4. Notebook

Notebook utama: [`Final Project_USML.ipynb`](https://github.com/inessamunda2006-web/Final-Project-Unsupervised-Machine-Learning/blob/main/Final%20Project_USML.ipynb)

Isi notebook: pemuatan data → EDA dan persiapan data → perbandingan pendekatan (Gower–PAM dan K-prototypes) → evaluasi dan interpretasi → rekomendasi.

## 5. Cara Menjalankan Analisis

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
3. Total waktu eksekusi sekitar 40-50 menit. Sel K-prototypes (21 model) adalah yang paling lama.
4. Hasilnya selalu sama karena `random_state = 42`. Versi library dicetak oleh sel tepat setelah sel import.

Dependensi dengan versi tetap tercantum di `requirements.txt`: numpy 1.26.4, pandas 2.2.2, scipy 1.13.1, scikit-learn 1.5.1, scikit-learn-extra 0.3.1, kmodes 0.12.2, gower 0.1.2, matplotlib 3.9.2, seaborn 0.13.2.

## 6. Deklarasi Penggunaan AI

**Alat AI:** Claude (Anthropic).

**Tujuan dan bagian yang dibantu:**
- Membantu menyusun kerangka analisis.
- Membantu menulis dan menyunting kode serta teks bagian Perbandingan Pendekatan (jarak Gower, Gower–PAM, K-prototypes, pemilihan k dan γ).
- Membantu menyunting interpretasi EDA.
- Memeriksa kebenaran fungsi jarak dan konsistensi angka antara notebook, README, dan infografis.
- Menyesuaikan notebook agar dapat dijalankan dari repositori.
- Membantu merevisi README.

**Cara verifikasi:**
- Fungsi jarak Gower yang ditulis sendiri dicocokkan dengan library `gower` (selisih maksimum ~3e-8).
- Biaya K-prototypes yang dihitung manual dicocokkan dengan `cost_` dari `kmodes` (18.574,47).
- Angka di README dan infografis dicocokkan dengan output notebook.
- Setiap saran AI didiskusikan oleh tim, dan keputusan analisis diambil oleh tim.

Tim bertanggung jawab atas seluruh kode, analisis, visualisasi, dan kesimpulan yang dikumpulkan.
