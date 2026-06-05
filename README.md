# UMKM AI - Dashboard Finansial & Exploratory Data Analysis (EDA)

[![Streamlit App](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white)](https://umkm-fintech-eda.streamlit.app/)

Repositori ini memuat *source code* untuk **Dashboard Finansial UMKM**, sebuah prototipe analisis data interaktif yang dikembangkan sebagai bagian dari Minimum Viable Product (MVP) Tim Capstone **CC26-PRU453**. 

Proyek ini berfokus pada tahapan *Data Science* yang mencakup *Data Wrangling*, *Exploratory Data Analysis* (EDA), serta analisis fitur linguistik (NLP) guna memastikan *dataset* transaksi keuangan UMKM siap diumpankan ke dalam model kecerdasan buatan (*Multi-Task Deep Learning*).

## 🔗 Tautan Penting
* **Live Demo Dashboard:** [umkm-fintech-eda.streamlit.app](https://umkm-fintech-eda.streamlit.app/)
* **Laporan Teknis Data Science (PDF):** [Baca Laporan Lengkap di sini](https://drive.google.com/file/d/1LUwBlPBIQV3zag9yLetIPtYCAXBHKVU4/view?usp=sharing)

---

## 🚀 Fitur Utama Dashboard

Dashboard ini dibangun menggunakan Python dan Streamlit, terbagi ke dalam 4 halaman analisis utama:

1. **Ringkasan Eksekutif Bisnis UMKM:** Menampilkan metrik KPI (Key Performance Indicator) riil seperti Total Pemasukan, Total Pengeluaran, dan kalkulasi *Net Profit/Loss* secara otomatis.
2. **Analisis Deskriptif Keuangan (EDA):** Eksplorasi proporsi transaksi kas dan agregasi nominal dana per kategori. Halaman ini juga memuat **Matriks Korelasi Multi-Task** untuk memvalidasi ketiadaan kebocoran data (*zero data leakage*) antara target jenis transaksi dan kategori keuangan.
3. **Eksplorasi Fitur Deskripsi Teks (NLP):** Menganalisis kerapatan panjang karakter dan kata (*token length*) menggunakan statistik deskriptif untuk menentukan batas pemrosesan sekuensial optimal (`MAX_LEN`) pada model *Deep Learning*.
4. **Kamus Data (Data Dictionary):** Dokumentasi teknis interaktif mengenai definisi, tipe data, dan fungsi operasional dari setiap kolom di dalam *dataset*.

---

## 📂 Struktur Direktori

```text
📦 umkm-keuangan-eda
 ┣ 📜 app.py               # Main script untuk menjalankan aplikasi web Streamlit
 ┣ 📜 dataset_v1.csv       # Dataset operasional UMKM yang telah dibersihkan (2.674 baris data)
 ┣ 📜 requirements.txt     # Daftar dependensi library Python untuk deployment
 ┗ 📜 README.md            # Dokumentasi repositori
```

---

## 💻 Instalasi & Cara Menjalankan di Lokal (Localhost)

Jika Anda ingin mengkloning dan menjalankan *dashboard* ini di komputer lokal, ikuti langkah-langkah berikut:

**1. Clone Repositori**
```bash
git clone [https://github.com/misbachrye/umkm-keuangan-eda.git](https://github.com/misbachrye/umkm-keuangan-eda.git)
cd umkm-keuangan-eda
```

**2. Instalasi Dependensi**
Pastikan Anda sudah menginstal Python di komputer. Jalankan perintah berikut untuk menginstal seluruh *library* yang dibutuhkan (seperti pandas, matplotlib, seaborn, dan streamlit):
```bash
pip install -r requirements.txt
```

**3. Jalankan Aplikasi Streamlit**
Eksekusi *script* utama menggunakan Streamlit:
```bash
streamlit run app.py
```
Aplikasi akan secara otomatis terbuka di peramban (*browser*) Anda pada tautan `http://localhost:8501`.

---

## 🛠️ Teknologi yang Digunakan
* **Bahasa Pemrograman:** Python 3.x
* **Data Manipulation:** Pandas, NumPy
* **Data Visualization:** Matplotlib, Seaborn
* **Web Framework:** Streamlit
* **Deployment:** Streamlit Community Cloud

---
*Dikembangkan oleh divisi Data Science untuk Capstone Project CC26-PRU453.*
