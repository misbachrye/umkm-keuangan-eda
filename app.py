import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import re

# ==========================================
# 1. KONFIGURASI HALAMAN & THEME
# ==========================================
st.set_page_config(
    page_title="UMKM AI - Dashboard Finansial",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded"
)

# Kustomisasi CSS untuk tampilan yang modern (Dark/Slate Theme)
st.markdown("""
    <style>
    .main { background-color: #0f172a; color: #ffffff; }
    .stTabs [data-baseweb="tab"] { color: #ccc; font-weight: 600; }
    .stTabs [data-baseweb="tab"][aria-selected="true"] { color: #38bdf8; }
    div[data-testid="stMetricValue"] { color: #38bdf8; font-weight: bold; }
    </style>
    """, unsafe_allow_html=True)

# ==========================================
# 2. MEMUAT DATASET (CACHING UNTUK PERFORMA)
# ==========================================
@st.cache_data
def load_data():
    df = pd.read_csv('dataset_v1.csv')
    df['text_length'] = df['transaction_description'].astype(str).apply(len)
    df['token_length'] = df['transaction_description'].astype(str).apply(lambda x: len(x.split()))
    return df

try:
    df = load_data()
except FileNotFoundError:
    st.error("File 'dataset_v1.csv' tidak ditemukan. Pastikan file berada di folder yang sama dengan app.py")
    st.stop()

# ==========================================
# 3. SIDEBAR NAVIGATION
# ==========================================
st.sidebar.title("UMKM Keuangan AI")
st.sidebar.markdown("Capstone Team CC26-PRU453")
st.sidebar.write("---")

menu = st.sidebar.radio(
    "Pilih Halaman Navigasi:",
    ["Ringkasan Eksekutif", "Analisis Keuangan (EDA)", "Analisis Fitur Teks (NLP)", "Kamus Data (Data Dictionary)"]
)

# ==========================================
# 4. HALAMAN 1: RINGKASAN EKSEKUTIF
# ==========================================
if menu == "Ringkasan Eksekutif":
    st.title("Ringkasan Eksekutif Bisnis UMKM")
    st.markdown("Analisis gambaran umum perputaran kas dan performa kesehatan finansial mitra usaha.")
    st.write("---")
    
    # Perhitungan KPI Finansial Riil
    total_transaksi = len(df)
    total_pemasukan_nominal = df[df['jenis_transaksi_label'] == 'Pemasukan']['amount_absolute'].sum()
    total_pengeluaran_nominal = df[df['jenis_transaksi_label'] == 'Pengeluaran']['amount_absolute'].sum()
    net_profit = total_pemasukan_nominal - total_pengeluaran_nominal
    
    # Tampilan Grid 2x2 agar ruang horizontal lega dan tidak terpotong
    row1_col1, row1_col2 = st.columns(2)
    with row1_col1:
        st.metric("Total Transaksi", f"{total_transaksi:,} Data")
    with row1_col2:
        st.metric("Net Profit / Loss", f"Rp {net_profit:,.0f}", delta=f"{net_profit:,.0f}")
        
    st.write("") 
    
    row2_col1, row2_col2 = st.columns(2)
    with row2_col1:
        st.metric("Total Pemasukan", f"Rp {total_pemasukan_nominal:,.0f}")
    with row2_col2:
        st.metric("Total Pengeluaran", f"Rp {total_pengeluaran_nominal:,.0f}")
    
    st.write("---")
    st.subheader("Ringkasan Rekomendasi AI")
    st.info("""
    * Kesehatan Kas: Aliran dana masuk didominasi penuh oleh sektor Penjualan. Diperlukan perluasan saluran pemasaran digital untuk meningkatkan volume transaksi.
    * Evaluasi Biaya: Sektor Pengeluaran memiliki frekuensi tinggi pada pos operasional. Disarankan untuk memantau pengeluaran Bahan Baku dan Cicilan modal bulanan secara lebih ketat guna mengoptimalkan Net Profit.
    """)

# ==========================================
# 5. HALAMAN 2: ANALISIS KEUANGAN (EDA) 
# ==========================================
elif menu == "Analisis Keuangan (EDA)":
    st.title("Analisis Deskriptif Keuangan")
    st.markdown("Eksplorasi grafik proporsi transaksi dan pemetaan target Multi-Task Learning.")
    st.write("---")
    
    tab1, tab2 = st.tabs(["Distribusi Kelas & Kategori", "Matriks Korelasi Multi-Task"])
    
    with tab1:
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Proporsi Jenis Transaksi**")
            fig, ax = plt.subplots(figsize=(6, 5))
            sns.countplot(data=df, x="jenis_transaksi_label", hue="jenis_transaksi_label", palette="Set2", ax=ax, legend=False)
            ax.set_title("Proporsi Pemasukan vs Pengeluaran")
            st.pyplot(fig)
            
            st.markdown("""
            ❓ **Pertanyaan Bisnis 2:** Bagaimana proporsi dan distribusi antara transaksi Pemasukan dan Pengeluaran secara keseluruhan pada operasional UMKM?

            💡 **Insight & Analisis:**
            * Frekuensi aktivitas operasional UMKM didominasi oleh transaksi Pengeluaran sebanyak 1.533 data (57,33%), sedangkan transaksi Pemasukan tercatat sebanyak 1.141 data (42,67%).
            * Distribusi kelas dengan rasio mendekati 57% : 43% ini mengonfirmasi bahwa dataset berada dalam kondisi seimbang (*balanced*). Rekan AI Engineer dapat langsung melakukan proses pelatihan model tanpa perlu mengimplementasikan teknik penanganan ketidakseimbangan data (*handling imbalanced data*) seperti SMOTE, karena risiko bias prediksi terhadap salah satu jenis transaksi sangat minim.
            """)
            
        with col2:
            st.write("**Akumulasi Dana per Kategori**")
            kategori_agregat = df.groupby('category')['amount_absolute'].sum().sort_values(ascending=False).reset_index()
            fig, ax = plt.subplots(figsize=(8, 5))
            sns.barplot(data=kategori_agregat, x='amount_absolute', y='category', hue='category', palette="viridis", ax=ax, legend=False)
            ax.set_title("Total Nominal (Rupiah)")
            st.pyplot(fig)
            
            st.markdown("""
            ❓ **Pertanyaan Bisnis 3:** Kategori transaksi manakah yang memakan porsi anggaran atau menghasilkan pemasukan paling besar?

            💡 **Insight & Analisis:**
            * Aktivitas perputaran dana terbesar dikuasai secara mutlak oleh kategori *Penjualan* pada sektor pemasukan, dengan akumulasi nominal tertinggi mencapai lebih dari 2 Miliar Rupiah (> 2.0e9). Sementara itu, pada sektor pengeluaran, aliran dana terbesar berturut-turut terserap untuk pos *Gaji Karyawan* (mendekati 0,75e9), *Pinjaman & Cicilan*, serta *Pembelian Bahan Baku*.
            * Pengetahuan mengenai rentang nilai nominal ini krusial untuk mengonfirmasi fungsi fitur `amount_absolute`. Bagi pemilik usaha, visualisasi agregasi nominal ini memberikan peringatan instan mengenai tiga pos pengeluaran terbesar yang paling menguras likuiditas mereka, sehingga keputusan efisiensi anggaran dapat diambil secara tepat sasaran.
            """)
            
    with tab2:
        st.write("**Matriks Hubungan Silang Target Ganda**")
        st.markdown("Validasi pemetaan antara output Jenis Transaksi dengan Kategori Detail Keuangan untuk memastikan tidak terjadi kebocoran data (*data leakage*).")
        
        fig, ax = plt.subplots(figsize=(10, 6))
        cross_tab = pd.crosstab(df['category'], df['jenis_transaksi_label'])
        sns.heatmap(cross_tab, annot=True, fmt="d", cmap="Blues", cbar=True, ax=ax)
        st.pyplot(fig)
        
        st.markdown("""
        ❓ **Pertanyaan Bisnis 1:** Apakah sistem memiliki akurasi yang cukup tinggi untuk mengklasifikasikan Jenis Transaksi dan Kategori secara bersamaan dari satu deskripsi teks?

        💡 **Insight & Analisis (Konsistensi Pemetaan Target):**
        * Matriks hubungan silang (*crosstabulation heatmap*) membuktikan integritas penabelan data yang sempurna tanpa *error*. Kategori *Penjualan* (697 data) dan *Pendapatan Lain-lain* (444 data) murni terpetakan pada jenis *Pemasukan*. Di sisi lain, enam kategori lainnya (*Biaya Operasional*: 239, *Gaji Karyawan*: 276, *Pajak & Administrasi*: 239, *Pemasaran & Promosi*: 241, *Pembelian Bahan Baku*: 266, dan *Pinjaman & Cicilan*: 272) secara mutlak terkunci pada jenis *Pengeluaran*.
        * Korelasi silang yang tegas dengan tingkat kesalahan nol persen (*zero label mismatch*) ini membuktikan bahwa tidak ada kebocoran data (*data leakage*) pada level target. Sinyal fitur yang sangat jernih ini memberikan garansi awal bahwa arsitektur *Multi-Task Learning* akan mampu melakukan proses konvergensi bobot secara optimal untuk mengklasifikasikan Jenis Transaksi (*Output Head 1*) sekaligus Kategori Keuangan (*Output Head 2*) secara simultan.
        """)

# ==========================================
# 6. HALAMAN 3: ANALISIS FITUR TEKS (NLP) 
# ==========================================
elif menu == "Analisis Fitur Teks (NLP)":
    st.title("Eksplorasi Fitur Deskripsi Teks")
    st.markdown("Analisis karakteristik linguistik teks untuk menentukan parameter pemodelan jaringan saraf tiruan (Deep Learning).")
    st.write("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Kerapatan Panjang Karakter & Kata**")
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        sns.histplot(df['text_length'], bins=20, kde=True, ax=axes[0], color='blue')
        axes[0].set_title('Distribusi Panjang Karakter')
        
        sns.histplot(df['token_length'], bins=10, kde=True, ax=axes[1], color='orange')
        axes[1].set_title('Distribusi Jumlah Kata')
        st.pyplot(fig)
        
        st.markdown("""
        ❓ **Pertanyaan Bisnis 4:** Bagaimana distribusi panjang teks (jumlah kata dan karakter) yang biasa diketik oleh UMKM saat mencatat transaksi?

        💡 **Insight & Analisis:**
        * Berdasarkan statistik deskriptif terhadap panjang kata (*token length*), rata-rata pencatatan transaksi yang diketik oleh pengguna adalah 5,36 kata. Rentang variasi pencatatan sangat pendek, dengan jumlah kata minimum sebanyak 2 kata dan maksimum hanya mencapai 9 kata.
        * Angka statistik ini memberikan landasan ilmiah yang valid bagi penentuan parameter pemodelan. Nilai Persentil ke-95 menunjukkan angka 8,0 kata, yang berarti 95% dari total data deskripsi transaksi diselesaikan dalam 8 kata atau kurang. Oleh karena itu, pengaturan batas maksimal urutan teks (`MAX_LEN`) sangat direkomendasikan berada di angka 8 hingga 10 untuk efisiensi memori komputasi.
        """)
        
    with col2:
        st.write("**15 Kata Kunci Dominan**")
        all_text = " ".join(df["transaction_description"].astype(str)).lower()
        all_text_clean = re.sub(r'[^a-z\s]', '', all_text)
        kata_terpisah = all_text_clean.split()
        frekuensi_kata = Counter(kata_terpisah)
        top_words = pd.DataFrame(frekuensi_kata.most_common(15), columns=['Kata', 'Frekuensi'])
        
        fig, ax = plt.subplots(figsize=(8, 5.5))
        sns.barplot(data=top_words, x='Frekuensi', y='Kata', hue='Kata', palette="magma", ax=ax, legend=False)
        st.pyplot(fig)
        
        st.markdown("""
        ❓ **Pertanyaan Bisnis 5:** Seberapa beragam variasi kata (*vocabulary*) dalam catatan transaksi UMKM, dan apakah data sintetik berhasil memperkaya pola kalimat model?

        💡 **Insight & Analisis:**
        * Pola penulisan deskripsi didominasi oleh kata-kata fungsional dan transaksional yang khas dalam aktivitas ekonomi sehari-hari. Sepuluh kata dengan frekuensi kemunculan tertinggi meliputi kata *via, dari, ini, transfer, byr, toko, untuk, lunas, penerimaan,* dan *pembayaran*.
        * Dominasi kata seperti *transfer, byr* (singkatan dari bayar), dan *lunas* mengindikasikan bahwa data sintetis yang dibentuk melalui augmentasi berhasil meniru variasi bahasa natural manusia. Keragaman kosakata ini memastikan model *Deep Learning* BiLSTM memiliki bahan pembelajaran pola kalimat yang kaya, sehingga tidak akan kaku atau mengalami kegagalan deteksi ketika menghadapi variasi singkatan.
        """)

# ==========================================
# 7. HALAMAN 4: KAMUS DATA (DATA DICTIONARY)
# ==========================================
elif menu == "Kamus Data (Data Dictionary)":
    st.title("Kamus Data (Data Dictionary) Proyek")
    st.markdown("Dokumentasi teknis mengenai struktur kolom, tipe data, dan definisi operasional variabel di dalam dataset.")
    st.write("---")
    
    data_dict = [
        {"Nama Kolom": "account_id", "Tipe Data": "Object / String", "Definisi": "ID unik penanda akun rekening pelaku UMKM."},
        {"Nama Kolom": "transaction_date", "Tipe Data": "Object / Date", "Definisi": "Tanggal terjadinya transaksi finansial."},
        {"Nama Kolom": "amount", "Tipe Data": "Float", "Definisi": "Nilai nominal transaksi (negatif penanda uang keluar, positif penanda uang masuk)."},
        {"Nama Kolom": "transaction_description", "Tipe Data": "Object / Text", "Definisi": "Deskripsi atau catatan teks natural yang diketik oleh pelaku usaha (Fitur Utama NLP)."},
        {"Nama Kolom": "category", "Tipe Data": "Object / String", "Definisi": "Label kategori detail keuangan (Target Klasifikasi Output Head 2)."},
        {"Nama Kolom": "jenis_transaksi_label", "Tipe Data": "Object / String", "Definisi": "Label makro jenis transaksi: Pemasukan atau Pengeluaran (Target Klasifikasi Output Head 1)."},
        {"Nama Kolom": "amount_absolute", "Tipe Data": "Float", "Definisi": "Nilai mutlak nominal transaksi tanpa tanda minus untuk keperluan agregasi matematika finansial."},
        {"Nama Kolom": "text_length", "Tipe Data": "Integer (Fitur Turunan)", "Definisi": "Jumlah karakter huruf dalam satu baris deskripsi transaksi."},
        {"Nama Kolom": "token_length", "Tipe Data": "Integer (Fitur Turunan)", "Definisi": "Jumlah potongan kata dalam satu baris deskripsi transaksi."}
    ]
    
    dict_df = pd.DataFrame(data_dict)
    st.table(dict_df)
