# Klasifikasi Keaslian Uang Rupiah Menggunakan CNN (PyTorch)

Aplikasi Computer Vision untuk mengklasifikasikan citra area tanda air (watermark) uang kertas Rupiah pecahan Rp 50.000 dan Rp 100.000 ke dalam kelas **Asli** dan **Palsu** menggunakan Convolutional Neural Network (Custom CNN dan MobileNetV2), dilengkapi evaluasi preprocessing CLAHE serta visualisasi Grad-CAM.

## Ruang Lingkup dan Keterbatasan

- Input model adalah foto *close-up* area tanda air (watermark) pecahan Rp 50.000 atau Rp 100.000 saat diterawang (sesuai isi dataset Money2).
- Setelah audit hash MD5, 160 file duplikat identik pada folder `100 P` dan `50 P` dihapus sehingga dataset bersih berisi 200 citra unik (180 Asli dan 20 Palsu dari 4 lembar/grup uang palsu).
- Aplikasi ini berfungsi sebagai alat bantu eksperimen Pengolahan Citra Digital dan tidak menggantikan metode verifikasi resmi Bank Indonesia (3D: Dilihat, Diraba, Diterawang, serta pemeriksaan UV dan magnetik).

## Struktur Folder Project

```text
PCD_PROJECT/
├── .streamlit/
│   └── config.toml                # Konfigurasi tema tampilan Streamlit
├── app/
│   └── streamlit_app.py           # Aplikasi web interaktif Streamlit
├── data/
│   ├── clean/                     # 200 citra unik hasil deduplikasi + metadata CSV
│   └── splits/                    # Pembagian Group-Aware (train/val/test & 4-fold CV)
├── documentation/
│   ├── laporan_crisp_dm.md        # Laporan lengkap 6 tahapan CRISP-DM
│   └── panduan_presentasi.md      # Penjelasan kode dan persiapan tanya jawab dosen
├── models/
│   ├── best_model.pt              # Salinan model terbaik (mobilenet_v2_rgb)
│   ├── custom_cnn_rgb.pt          # Model Custom CNN tanpa CLAHE
│   ├── custom_cnn_clahe.pt        # Model Custom CNN dengan CLAHE
│   ├── mobilenet_v2_rgb.pt        # Model MobileNetV2 tanpa CLAHE
│   └── mobilenet_v2_clahe.pt      # Model MobileNetV2 dengan CLAHE
├── notebooks/
│   └── 01_eda_and_training.ipynb  # Notebook CRISP-DM (audit, EDA, training, evaluasi)
├── results/                       # Grafik EDA, kurva training, confusion matrix, Grad-CAM, CSV/JSON metrik
├── src/
│   ├── config.py                  # Konfigurasi path, seed, ukuran citra, dan kelas
│   ├── data_audit.py              # Audit duplikasi MD5 dan pembagian Group-Aware
│   ├── eda_plots.py               # Pembuatan grafik EDA dan perbandingan CLAHE
│   ├── preprocessing.py           # Transformasi CLAHE (LAB), resize, normalisasi, augmentasi
│   ├── models.py                  # Arsitektur CustomWatermarkCNN dan MobileNetV2
│   ├── train.py                   # Pipeline training Holdout dan 4-Fold Group CV
│   ├── evaluate.py                # Evaluasi metrik, confusion matrix, kurva, dan Grad-CAM
│   └── gradcam.py                 # Implementasi Grad-CAM berbasis tensor gradient hook
├── requirements.txt
└── README.md
```

## Kebutuhan Sistem

- Python 3.13 (telah diuji pada Python 3.13.0 di Windows dengan PyTorch CPU).
- Library Python pada `requirements.txt`.

## Instalasi

Buka PowerShell, arahkan ke folder project, lalu pasang dependensi:

```powershell
cd C:\Users\USER\Downloads\PCD\PCD_PROJECT
python -m pip install -r requirements.txt
```

## Cara Menjalankan Aplikasi Streamlit

Model terlatih sudah tersedia di folder `models/`, sehingga aplikasi web dapat langsung dijalankan:

```powershell
cd C:\Users\USER\Downloads\PCD\PCD_PROJECT
python -m streamlit run app/streamlit_app.py
```

Setelah server aktif, buka alamat lokal yang tampil di terminal (umumnya `http://localhost:8501`).

Fitur di dalam aplikasi:
1. **Uji Klasifikasi**: unggah gambar JPG/PNG area watermark uang atau pilih sampel dari data uji holdout, pilih salah satu dari 4 model terlatih di sidebar, atur ambang batas klasifikasi Palsu, dan aktifkan/nonaktifkan visualisasi Grad-CAM.
2. **Hasil Eksperimen & Evaluasi**: menampilkan tabel metrik aktual dan seluruh grafik evaluasi dari folder `results/`.
3. **Ringkasan Dataset & Keterbatasan**: menampilkan bukti audit 160 duplikat MD5, pembagian Group-Aware, perbandingan visual CLAHE, dan keterbatasan model.

## Cara Menjalankan Ulang Pipeline dari Awal (Opsional)

Jika ingin mereproduksi audit data, training keempat model, dan evaluasi dari awal:

```powershell
cd C:\Users\USER\Downloads\PCD\PCD_PROJECT
python -m src.data_audit
python -m src.eda_plots
python -m src.train
python -m src.evaluate
```

Catatan: untuk mempercepat percobaan ulang tanpa 4-Fold Group Cross-Validation, jalankan `python -m src.train --skip-cv`.
