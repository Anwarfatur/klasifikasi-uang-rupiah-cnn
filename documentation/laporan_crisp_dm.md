# LAPORAN PROJECT AKHIR PENGOLAHAN CITRA DIGITAL (PCD)

## Klasifikasi Keaslian Uang Rupiah Menggunakan Convolutional Neural Network (CNN)

Disusun oleh:

| No | Nama Mahasiswa | NIM | Peran | Kelas |
| :--- | :--- | :--- | :--- | :--- |
| 1 | [Diisi Nama Ketua Kelompok] | [Diisi NIM] | Ketua | [Pagi / Malam A/B] |
| 2 | [Diisi Nama Anggota 1] | [Diisi NIM] | Anggota | [Pagi / Malam A/B] |
| 3 | [Diisi Nama Anggota 2] | [Diisi NIM] | Anggota | [Pagi / Malam A/B] |

Program Studi Teknik Informatika  
Sekolah Tinggi Teknologi Wastukancana  
Purwakarta  
[Diisi Tahun]

---

## BAB I. BUSINESS UNDERSTANDING

### 1.1 Latar Belakang Masalah

Peredaran uang kertas Rupiah palsu menimbulkan kerugian langsung bagi masyarakat maupun pelaku usaha kecil yang menerima transaksi tunai setiap hari. Pemeriksaan keaslian uang secara konvensional mengandalkan metode 3D (Dilihat, Diraba, Diterawang) yang bergantung pada ketelitian visual masing-masing individu. Salah satu fitur keamanan utama yang diamati saat uang diterawang adalah tanda air (watermark) berupa gambar pahlawan dan angka pecahan (electrotype).

Pada penelitian referensi oleh Harsani, Muhammad, dan Negara (Jurnal Sains dan Teknologi, Vol. 13 No. 2, 2024, hal. 328-337), klasifikasi uang asli dan palsu menggunakan Convolutional Neural Network (CNN) dibangun dengan dataset uang utuh yang kelas palsunya dibuat melalui penyuntingan Photoshop. Model terbaik pada jurnal tersebut memperoleh akurasi pelatihan 97,8% tetapi akurasi validasi 82,65% dengan validation loss 69,9%, yang menunjukkan adanya overfitting.

Project ini mengembangkan pendekatan yang berbeda dan lebih dekat dengan ciri fisik uang saat diterawang, yaitu mengklasifikasikan citra close-up area tanda air (watermark) pecahan Rp 50.000 dan Rp 100.000 menggunakan PyTorch CNN, ditambah audit kebersihan dataset, evaluasi preprocessing CLAHE khas Pengolahan Citra Digital, validasi bebas kebocoran data (Group-Aware), serta visualisasi Grad-CAM di dalam aplikasi web Streamlit.

### 1.2 Identifikasi Masalah

1. Pemeriksaan visual tanda air uang secara manual bersifat subjektif dan rentan kesalahan saat pencahayaan kurang baik.
2. Dataset publik uang palsu Rupiah sering memiliki masalah kualitas data, seperti duplikasi file dan ketidakseimbangan jumlah kelas, yang dapat menghasilkan evaluasi semu (data leakage) jika langsung dilatih tanpa audit.
3. Belum terukur secara empiris apakah teknik peningkatan kontras lokal CLAHE membantu atau justru mengganggu klasifikasi citra area watermark pada arsitektur CNN berbeda.

### 1.3 Tujuan Project

1. Membangun aplikasi Computer Vision berbasis web (Streamlit) yang dapat menerima gambar area watermark uang Rupiah pecahan Rp 50.000 dan Rp 100.000, memprosesnya, dan menampilkan prediksi kelas (Asli atau Palsu) beserta confidence score dalam persentase.
2. Mengaudit dan membersihkan dataset Money2 secara objektif tanpa menghilangkan citra unik serta menerapkan pembagian data Group-Aware untuk mencegah data leakage.
3. Membandingkan performa arsitektur Custom CNN (dibangun dari awal) dan Transfer Learning MobileNetV2, masing-masing dengan input RGB standar dan CLAHE.
4. Menyediakan interpretabilitas model melalui visualisasi Grad-CAM agar pengguna melihat area citra yang mempengaruhi prediksi CNN.

### 1.4 Solusi yang Ditawarkan

Solusi berupa pipeline Pengolahan Citra Digital dan Deep Learning berbasis Python dan PyTorch yang mencakup deduplikasi berbasis MD5, preprocessing LAB-CLAHE, augmentasi dan penyeimbangan sampling khusus data latih, pelatihan empat konfigurasi model CNN, evaluasi menggunakan Holdout Test dan 4-Fold Group Cross-Validation, serta antarmuka web lokal menggunakan Streamlit.

### 1.5 Pengguna dan Manfaat Project

- Mahasiswa dan akademisi Pengolahan Citra Digital: sebagai studi kasus nyata pengaruh audit data, preprocessing kontras lokal (CLAHE), dan transfer learning pada dataset berukuran kecil.
- Pelaku usaha dan pengguna umum (konteks edukasi/eksperimen): sebagai purwarupa alat bantu penyaringan awal citra watermark uang Rp 50.000 dan Rp 100.000 saat diterawang.

### 1.6 Business Objectives, Assess Situation, Data Mining Goals, dan Project Plan

- **Business Objectives**: menyediakan aplikasi penyaringan awal keaslian citra watermark uang Rupiah yang mudah dioperasikan secara lokal dan transparan terhadap tingkat keyakinan serta keterbatasannya.
- **Assess Situation**: lingkungan pengembangan menggunakan PC Windows dengan Python 3.13.0 (CPU, tanpa GPU CUDA) dan dataset Money2 yang tersedia secara lokal di folder `DATASET/archive/MONEY`. Karena komputasi berbasis CPU dan ukuran dataset kecil, arsitektur ringan (Custom CNN 4 blok dan MobileNetV2) dipilih agar proses training dan inferensi tetap cepat.
- **Data Mining Goals**: mencapai kinerja klasifikasi biner (Asli vs Palsu) yang seimbang dengan memantau Macro F1-Score, Recall kelas Palsu, Precision kelas Palsu, dan ROC-AUC pada skema pengujian bebas kebocoran lembar uang.
- **Project Plan**: dikerjakan dalam 6 tahapan CRISP-DM secara berurutan, dimulai dari persiapan lingkungan, audit dan pembersihan data, pelatihan dan perbandingan 4 konfigurasi model, evaluasi lengkap dan Grad-CAM, deployment aplikasi Streamlit, hingga penyusunan laporan dan materi presentasi.

---

## BAB II. DATA UNDERSTANDING

### 2.1 Sumber Data dan Referensi

- **Sumber Dataset**: Money2 (Kaggle), tautan: `https://www.kaggle.com/datasets/hashimatulzaria/money2` (salinan lokal di `DATASET/archive/MONEY/`). *Catatan: lengkapi halaman ini dengan tangkapan layar halaman Kaggle Money2 saat menyusun dokumen Word akhir.*
- **Referensi Jurnal Utama**: Harsani, P., Muhammad, M., & Negara, T. P. (2024). *Identifikasi Citra untuk Membedakan Uang Asli dan Palsu Menggunakan Algoritma Convolutional Neural Network (CNN)*. Jurnal Sains dan Teknologi, 13(2), 328-337. DOI: `https://doi.org/10.23887/jstundiksha.v13i2.83416`.
- **Sumber Kode**: seluruh kode pipeline (`src/`) dan aplikasi (`app/streamlit_app.py`) dibangun secara mandiri menggunakan PyTorch, OpenCV, Scikit-learn, Matplotlib, dan Streamlit.

### 2.2 Deskripsi Data

Dataset mentah Money2 terdiri atas 4 subfolder dengan total 360 file gambar berformat JPEG (`.jpg`) dan mode warna 3 kanal (RGB). Resolusi citra bervariasi dari minimum `981 x 986` piksel hingga maksimum `2754 x 3867` piksel, dengan resolusi median `1632 x 1539` piksel. Tidak ditemukan file rusak (corrupt = 0).

Secara visual, seluruh gambar merupakan potongan close-up area tanda air (watermark) pecahan Rp 50.000 dan Rp 100.000 yang difoto dalam kondisi diterawang:

| Folder Mentah | Kelas Target | Pecahan | Jumlah File Mentah | Duplikat Identik (MD5) | Citra Unik | Jumlah Lembar/Grup |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `100` | Asli | Rp 100.000 | 90 | 0 | 90 | 18 |
| `50` | Asli | Rp 50.000 | 90 | 0 | 90 | 18 |
| `100 P` | Palsu | Rp 100.000 | 90 | 80 | 10 | 2 (`100P_2`, `100P_3`) |
| `50 P` | Palsu | Rp 50.000 | 90 | 80 | 10 | 2 (`50P_1`, `50P_3`) |
| **Total** | **2 Kelas** | **50k & 100k** | **360** | **160** | **200** | **40 grup (masing-masing 5 foto)** |

### 2.3 Eksplorasi dan Visualisasi Data

Hasil audit dan visualisasi data disimpan pada folder `results/`:

- **Gambar 1**: `results/eda_duplicate_audit.png` (perbandingan jumlah citra unik vs 160 duplikat identik MD5 per folder).
- **Gambar 2**: `results/eda_sample_grid.png` (sampel citra area watermark untuk kategori 100 Asli, 50 Asli, 100 Palsu, dan 50 Palsu).

Pengamatan visual menunjukkan perbedaan utama kedua kelas: pada uang Asli terlihat bayangan potret pahlawan (Soekarno-Hatta pada Rp 100.000 dan Ir. H. Djuanda pada Rp 50.000) serta angka elektrotype yang jelas, sedangkan pada uang Palsu area watermark tampak polos dengan tekstur serat kertas kasar dan tinta yang kurang tajam.

### 2.4 Analisis Kualitas Data

Pemeriksaan hash MD5 (skrip `src/data_audit.py`) mengungkap tiga temuan penting mengenai kualitas dataset Money2:

1. **Duplikasi massal pada kelas Palsu**: dari 180 file pada folder `100 P` dan `50 P`, terdapat **160 file duplikat identik** (ditandai akhiran `- Copy (2)` hingga `- Copy (9)` dengan nilai MD5 sama persis). Di folder `100 P`, 10 gambar unik masing-masing digandakan 9 kali (90 file); di folder `50 P`, 5 gambar dari lembar `50P_1` digandakan 10 kali dan 5 gambar dari lembar `50P_3` digandakan 8 kali (90 file). Hanya 20 file yang benar-benar unik.
2. **Ketidakseimbangan kelas berat (Severe Class Imbalance)**: setelah deduplikasi, perbandingan kelas menjadi **180 Asli : 20 Palsu (rasio 9 : 1)**. Ke-20 citra palsu hanya berasal dari 4 lembar fisik uang palsu (masing-masing difoto 5 kali).
3. **Salah ketik nama file pada dataset mentah**: ditemukan dua salah ketik penamaan grup, yaitu `50_3.5 - Copy (2).jpg` di folder `50 P` (milik lembar `50P_3`) dan `100_22.jpg` di folder `100` (tanda titik hilang dari `100_2.2.jpg`, diverifikasi secara visual milik lembar `100_2`). Keduanya dinormalisasi ke ID grup aslinya (`50P_3` dan `100_2`) sehingga seluruh 40 lembar fisik memiliki tepat 5 foto tanpa kebocoran antar-split.

---

## BAB III. DATA PREPARATION

### 3.1 Pemilihan dan Pembersihan Data

Seluruh 360 file mentah diaudit tanpa mengubah folder asal `DATASET/`. Setiap file dihitung hash MD5-nya. Untuk setiap hash unik, satu file representatif dipertahankan dan disalin ke `data/clean/Asli/` (180 file) dan `data/clean/Palsu/` (20 file). Total 160 duplikat identik disingkirkan dan dicatat lengkap di `data/clean/metadata_all_raw.csv`. Tidak ada citra unik yang dihapus.

### 3.2 Pembagian Data (Group-Aware Split)

Karena satu lembar uang difoto sekitar 5 kali, pembagian acak per gambar berisiko menempatkan lembar yang sama di data latih dan data uji (group leakage). Oleh karena itu diterapkan **Group-Aware Split** berbasis ID lembar (`group_id`), dengan hasil terverifikasi nol tumpang tindih grup:

- **Holdout Split** (untuk pelatihan model yang dideploy dan analisis kurva training):
  - **Train**: 130 citra (120 Asli dari 24 lembar, 10 Palsu dari grup `100P_2` sisi belakang dan `50P_3` sisi depan). Pemilihan kedua grup ini memastikan model melihat kedua pecahan dan kedua sisi uang palsu.
  - **Validation**: 35 citra (30 Asli dari 6 lembar, 5 Palsu dari grup `100P_3` sisi depan).
  - **Test**: 35 citra (30 Asli dari 6 lembar, 5 Palsu dari grup `50P_1` sisi belakang).
- **4-Fold Group Cross-Validation** (untuk evaluasi yang lebih andal terhadap seluruh 200 citra unik): setiap fold menahan 1 grup Palsu yang tidak terlihat saat pelatihan (5 citra) beserta 40 atau 50 citra Asli dari 8 atau 10 lembar terpisah (Fold 0: 55 citra, Fold 1: 55 citra, Fold 2: 45 citra, Fold 3: 45 citra; `results/eda_split_distribution.png`).

### 3.3 Tahapan Preprocessing Citra

Setiap tahapan preprocessing diimplementasikan pada `src/preprocessing.py`:

1. **CLAHE pada Ruang Warna LAB (khusus eksperimen CLAHE)**: citra RGB dikonversi ke ruang warna LAB, lalu *Contrast Limited Adaptive Histogram Equalization* (`clipLimit=2.0`, `tileGridSize=(8, 8)`) diterapkan hanya pada kanal Luminance (`L`) agar kontras pola tanda air menonjol tanpa mengubah rona warna uang, kemudian dikonversi kembali ke RGB (`results/eda_clahe_comparison.png`).
2. **Resize**: seluruh citra diubah ukurannya menjadi `224 x 224` piksel agar seragam dan kompatibel dengan arsitektur Custom CNN maupun MobileNetV2.
3. **Augmentasi Data (hanya pada set Training)**: *RandomHorizontalFlip* (`p=0.5`), *RandomRotation* (`±12°`), *RandomAffine* (translasi `±6%`, skala `0.92-1.08`), dan *ColorJitter* (kecerahan `0.2`, kontras `0.2`, saturasi `0.1`) untuk memperkaya variasi citra latih.
4. **Normalisasi**: nilai piksel diubah ke tensor rentang `[0, 1]` lalu dinormalisasi menggunakan mean `[0.485, 0.456, 0.406]` dan standar deviasi `[0.229, 0.224, 0.225]`.
5. **Penanganan Class Imbalance**: menggunakan `WeightedRandomSampler` pada *DataLoader* pelatihan sehingga tiap epoch mencuplik kelas Asli dan Palsu secara seimbang tanpa menggandakan file statis di disk.

---

## BAB IV. MODELING

### 4.1 Arsitektur Model yang Dibandingkan

Empat konfigurasi eksperimen dibangun menggunakan PyTorch (`src/models.py` dan `src/train.py`):

1. **Custom CNN (`CustomWatermarkCNN`)**: arsitektur CNN 4 blok yang dibangun dari awal, terdiri atas 4 lapisan `Conv2d` (filter 32, 64, 128, 256, kernel `3x3`, padding 1), masing-masing diikuti `BatchNorm2d`, aktivasi `ReLU`, dan `MaxPool2d(2x2)`. Peta fitur diringkas melalui `AdaptiveAvgPool2d(1x1)` lalu masuk ke classifier (`Dropout 0.4`, `Linear 256->64`, `ReLU`, `Dropout 0.3`, `Linear 64->2`). Total parameter: **405.474** (seluruhnya dilatih dari awal).
2. **Transfer Learning (`MobileNetV2`)**: menggunakan bobot pra-latih ImageNet (`MobileNet_V2_Weights.DEFAULT`). Lapisan awal backbone dibekukan (dengan statistik `BatchNorm2d` lapisan beku dijaga pada mode evaluasi agar tidak terganggu oleh batch kecil), 4 blok fitur terakhir dibuka untuk fine-tuning, dan lapisan klasifikasi diganti dengan `Dropout(0.3)` + `Linear(1280->2)`. Total parameter: **2.226.434**.

Masing-masing arsitektur diuji pada dua variasi input: **RGB Standar** (tanpa CLAHE) dan **CLAHE**, menghasilkan 4 konfigurasi: `custom_cnn_rgb`, `custom_cnn_clahe`, `mobilenet_v2_rgb`, dan `mobilenet_v2_clahe`.

### 4.2 Konfigurasi Pelatihan

- **Loss Function**: `CrossEntropyLoss(label_smoothing=0.05)`.
- **Optimizer**: `AdamW` (`weight_decay=1e-4`), dengan learning rate `0.001` untuk Custom CNN dan `0.0003` untuk MobileNetV2.
- **Scheduler**: `CosineAnnealingLR`.
- **Batch Size**: 16.
- **Epoch & Early Stopping**: maksimum 22 epoch (patience 7) untuk Custom CNN dan 16 epoch (patience 5) untuk MobileNetV2 pada Holdout; maksimum 14 epoch (patience 5) pada 4-Fold Group CV.
- **Kriteria Penyimpanan Model Terbaik**: checkpoint terbaik selama pelatihan dipilih berdasarkan nilai **Validation Macro F1-Score** tertinggi (memecah seri dengan Validation Loss terendah), bukan sekadar akurasi mentah, agar model yang menebak seluruh data sebagai kelas mayoritas tidak dipilih.

---

## BAB V. EVALUATION

### 5.1 Hasil Pengujian Kuantitatif

Seluruh hasil di bawah berasal langsung dari eksekusi `src/train.py` dan `src/evaluate.py` (`results/experiment_summary.csv`):

#### Tabel 1. Hasil Evaluasi pada Holdout Test (35 citra: 30 Asli, 5 Palsu)

| Model | Preprocessing | Parameter | Epoch Terbaik | Waktu Latih | Val Acc | Val Macro F1 | Test Acc | Test Precision (Macro) | Test Recall (Macro) | Test Macro F1 | Recall Palsu | ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Custom CNN (RGB) | RGB Standar | 405.474 | 6 / 13 | 72,11 dtk | 97,14% | 0,9461 | 100,00% | 1,0000 | 1,0000 | 1,0000 | 100,00% | 1,0000 |
| Custom CNN (CLAHE) | CLAHE (LAB) | 405.474 | 13 / 20 | 117,59 dtk | 100,00% | 1,0000 | 100,00% | 1,0000 | 1,0000 | 1,0000 | 100,00% | 1,0000 |
| **MobileNetV2 (RGB)** | **RGB Standar** | **2.226.434** | **2 / 7** | **25,34 dtk** | **100,00%** | **1,0000** | **100,00%** | **1,0000** | **1,0000** | **1,0000** | **100,00%** | **1,0000** |
| MobileNetV2 (CLAHE) | CLAHE (LAB) | 2.226.434 | 1 / 6 | 21,26 dtk | 100,00% | 1,0000 | 100,00% | 1,0000 | 1,0000 | 1,0000 | 100,00% | 1,0000 |

#### Tabel 2. Hasil Evaluasi Gabungan 4-Fold Group Cross-Validation (Seluruh 200 Citra Unik: 180 Asli, 20 Palsu)

| Model | Accuracy | Precision (Macro) | Recall (Macro) | Macro F1 | Precision Palsu | Recall Palsu | F1 Palsu | ROC-AUC | Confusion Matrix (TN / FP / FN / TP) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Custom CNN (RGB) | 94,00% | 0,8125 | 0,9667 | 0,8674 | 62,50% | 100,00% | 0,7692 | 0,9950 | 168 / 12 / 0 / 20 |
| Custom CNN (CLAHE) | 92,50% | 0,7857 | 0,9583 | 0,8419 | 57,14% | 100,00% | 0,7273 | 0,9997 | 165 / 15 / 0 / 20 |
| **MobileNetV2 (RGB)** | **100,00%** | **1,0000** | **1,0000** | **1,0000** | **100,00%** | **100,00%** | **1,0000** | **1,0000** | **180 / 0 / 0 / 20** |
| MobileNetV2 (CLAHE) | 99,50% | 0,9972 | 0,9750 | 0,9858 | 100,00% | 95,00% | 0,9744 | 1,0000 | 180 / 0 / 1 / 19 |

Visualisasi hasil evaluasi tersimpan pada:
- `results/eval_model_comparison.png` (perbandingan 4 konfigurasi model pada 4-Fold Group CV).
- `results/eval_cm_cv4.png` dan `results/eval_cm_holdout.png` (Confusion Matrix).
- `results/eval_training_curves.png` (grafik Training & Validation Accuracy dan Loss).
- `results/eval_gradcam_samples.png` (contoh peta fokus Grad-CAM pada sampel uji).

### 5.2 Analisis Pengaruh CLAHE (Membantu atau Menghilangkan Detail?)

Eksperimen 4-Fold Group CV bebas kebocoran lembar pada 200 citra unik menunjukkan temuan yang konsisten pada kedua arsitektur:

1. **Pada MobileNetV2, RGB Standar sedikit lebih unggul dari CLAHE pada ambang 0,50**: MobileNetV2 (RGB) memperoleh Accuracy 100,00% (200/200 benar, Macro F1 1,0000), sedangkan MobileNetV2 (CLAHE) memperoleh Accuracy 99,50% (199/200 benar, hanya 1 false negative pada Fold 1, Macro F1 0,9858). Keduanya tetap mencapai ROC-AUC 1,0000 dan Precision Palsu 100,00%.
2. **Pada Custom CNN, CLAHE justru sedikit menurunkan presisi**: Macro F1 pada 4-Fold Group CV turun dari 0,8674 (RGB, 12 false positive) menjadi 0,8419 (CLAHE, 15 false positive), meskipun ROC-AUC meningkat dari 0,9950 menjadi 0,9997. Hal ini terjadi karena penguatan kontras lokal CLAHE tidak hanya mempertegas kontur tanda air, tetapi juga memperkuat noise serat kertas pada sebagian uang asli yang lusuh sehingga lebih mudah dianggap Palsu pada ambang default 0,50.
3. **Kesimpulan evaluasi CLAHE**: secara visual CLAHE sangat membantu mata manusia melihat bayangan tanda air (`results/eda_clahe_comparison.png`), namun untuk ekstraksi fitur otomatis oleh CNN pada dataset Money2, citra **RGB Standar** sudah cukup mempertahankan detail halus tanpa memperkuat noise kertas.

### 5.3 Analisis Perbandingan Custom CNN vs MobileNetV2 dan Kesalahan Prediksi

- **MobileNetV2 (RGB)** terpilih secara otomatis sebagai model default terbaik (`models/best_model.pt`) karena mencapai Accuracy 100,00%, Macro F1 1,0000, Precision Palsu 100,00%, Recall Palsu 100,00%, dan ROC-AUC 1,0000 baik pada Holdout Test maupun 4-Fold Group CV, dengan waktu latih sekitar 3 hingga 4 kali lebih cepat (~25,3 detik dibanding ~72,1 hingga 117,6 detik pada Custom CNN).
- **MobileNetV2 (CLAHE)** menempati peringkat kedua yang sangat dekat (CV Accuracy 99,50%, Macro F1 0,9858, hanya 1 kesalahan dari 200 citra) dan tetap tersedia untuk dipilih langsung di sidebar aplikasi Streamlit.
- **Custom CNN (RGB & CLAHE)** yang dilatih dari awal tanpa bobot pra-latih mampu menangkap seluruh 20 citra uang palsu (Recall Palsu 100,00%, nol false negative), tetapi menghasilkan 12 hingga 15 false positive pada uang asli yang kondisinya lebih buram atau lusuh karena keterbatasan jumlah data latih untuk mempelajari fitur tekstur dari nol.
- **Validasi Grad-CAM**: peta aktivasi (`results/eval_gradcam_samples.png`) memperlihatkan bahwa pada citra uang Asli, MobileNetV2 memusatkan perhatian tepat pada area bayangan potret tanda air pahlawan dan angka elektrotype; sedangkan pada citra Palsu, aktivasi mengarah tepat ke bagian tengah kertas yang kosong tanpa tanda air.

### 5.4 Keterbatasan Model dan Dataset Akibat Ketidakseimbangan Kelas

1. **Skor sangat tinggi (99,5%-100%) harus dibaca secara kritis, bukan klaim kesempurnaan**: dengan hanya **20 citra unik Palsu dari 4 lembar uang palsu** (rasio 9:1 terhadap 180 citra Asli), setiap 1 lembar uang palsu mewakili 25% dari keseluruhan data kelas Palsu. Variasi jenis uang palsu (misalnya uang palsu berkualitas tinggi yang memiliki cetakan tanda air tiruan) belum terwakili di dalam dataset Money2.
2. **Sensitivitas metrik pada kelas minoritas**: pada Holdout Test yang hanya memiliki 5 gambar Palsu (1 lembar), satu kesalahan saja langsung menurunkan Recall Palsu sebesar 20%. Oleh karena itu evaluasi utama juga menyertakan 4-Fold Group CV pada seluruh 200 gambar unik dan ROC-AUC.
3. **Cakupan terbatas**: model hanya valid untuk foto close-up area tanda air pecahan Rp 50.000 dan Rp 100.000 saat diterawang, bukan foto uang utuh, pecahan lain (Rp 1.000 hingga Rp 20.000), atau kondisi pencahayaan refleksi biasa.
4. **Keterbatasan metode berbasis citra RGB**: kamera biasa tidak dapat memeriksa ciri fisik non-visual resmi Bank Indonesia seperti tekstur cetak intaglio (diraba), pendaran tinta di bawah sinar UV, maupun sifat magnetik kertas.

---

## BAB VI. DEPLOYMENT

### 6.1 Arsitektur Aplikasi Web Streamlit

Aplikasi deployment dibangun menggunakan Streamlit (`app/streamlit_app.py`) dengan konfigurasi tema pada `.streamlit/config.toml` dan berjalan secara lokal melalui perintah:

```powershell
python -m streamlit run app/streamlit_app.py
```

Aplikasi memiliki tiga tab fungsional yang seluruhnya terhubung ke model dan artefak hasil eksperimen sebenarnya:

1. **Tab Uji Klasifikasi**: menyediakan dua sumber input (unggah gambar JPG/PNG sendiri atau pilih sampel dari data uji holdout), tombol pemilihan salah satu dari 4 model terlatih di sidebar, checkbox visualisasi Grad-CAM, dan slider ambang batas klasifikasi Palsu (`0.10-0.90`). Sistem menangani kondisi kosong (empty state), proses inferensi (loading state), dan berkas rusak/tidak valid (error state). Output menampilkan label prediksi, confidence score (%), rincian probabilitas Asli vs Palsu, citra input, citra hasil preprocessing, dan overlay Grad-CAM.
2. **Tab Hasil Eksperimen & Evaluasi**: menampilkan tabel metrik aktual dari `results/experiment_summary.csv` beserta grafik perbandingan model, Confusion Matrix, kurva training/validation, dan contoh Grad-CAM.
3. **Tab Ringkasan Dataset & Keterbatasan**: menampilkan laporan audit 160 duplikat MD5, tabel pembagian Group-Aware, grafik EDA, dan pernyataan keterbatasan sistem.

### 6.2 Verifikasi Aplikasi

Pengujian fungsi inti dan server lokal telah dilakukan dan terverifikasi:
- Pembacaan berkas gambar JPG unggahan berhasil dan berkas rusak tertangkap dengan pesan error yang jelas.
- Keempat model (`custom_cnn_rgb`, `custom_cnn_clahe`, `mobilenet_v2_rgb`, `mobilenet_v2_clahe`) berhasil melakukan inferensi dan menghasilkan peta Grad-CAM `224 x 224 x 3` tanpa error.
- Server Streamlit lokal berhasil dijalankan dan merespons HTTP `200 OK` pada endpoint `/_stcore/health` dan halaman utama `/`.
