# Panduan Penjelasan Coding dan Persiapan Presentasi Dosen

Dokumen ini merangkum cara kerja setiap file kode serta daftar pertanyaan yang sering diajukan dosen saat presentasi Project Akhir Pengolahan Citra Digital (PCD), lengkap dengan jawaban singkat berbasis implementasi dan hasil eksperimen sebenarnya.

---

## 1. Alur Kerja Program dari Awal sampai Aplikasi Berjalan

Alur program terdiri atas lima langkah berurutan:

1. **`src/data_audit.py` (Audit & Pembagian Data)**
   - Membaca 360 file di `DATASET/archive/MONEY/` (`100`, `50`, `100 P`, `50 P`).
   - Menghitung hash MD5 tiap file untuk menemukan duplikat identik bit-per-bit. Ditemukan **160 duplikat identik** di `100 P` (80 file) dan `50 P` (80 file), menyisakan **200 citra unik** (180 Asli, 20 Palsu).
   - Memperbaiki dua typo nama file (`50_3.5` di folder `50 P` -> `50P_3` dan `100_22.jpg` di folder `100` -> `100_2`) sehingga seluruh 40 lembar fisik memiliki tepat 5 foto.
   - Membagi data menggunakan **Group-Aware Split** berdasarkan ID lembar (`group_id`) sehingga 5 foto dari lembar uang yang sama tidak pernah terpecah ke data latih, validasi, maupun uji.

2. **`src/preprocessing.py` (Pengolahan Citra Digital)**
   - `apply_clahe_rgb()`: mengubah RGB ke ruang warna **LAB**, menerapkan CLAHE (`clipLimit=2.0`, `tileGridSize=(8,8)`) khusus pada kanal `L` (kecerahan/luminance) agar warna asli uang tidak bergeser, lalu mengembalikan ke RGB.
   - `get_transforms()`: mengubah ukuran citra menjadi `224 x 224`, menerapkan augmentasi hanya pada data latih (flip horizontal, rotasi ±12°, translasi/skala kecil, variasi kecerahan/kontras), dan menormalisasi piksel ke skala standar ImageNet.
   - `make_balanced_sampler()`: memakai `WeightedRandomSampler` agar setiap batch pelatihan mencuplik kelas Asli dan Palsu secara seimbang meskipun rasio data aslinya 9:1.

3. **`src/models.py` (Arsitektur CNN PyTorch)**
   - `CustomWatermarkCNN`: CNN 4 blok konvolusi (`32 -> 64 -> 128 -> 256` filter `3x3`) + `BatchNorm2d` + `ReLU` + `MaxPool2d(2x2)` + `AdaptiveAvgPool2d(1x1)` + `Dropout` + `Linear(256->64->2)`. Jumlah parameter ringan (405.474 parameter) sehingga cepat dilatih di CPU dan mengurangi risiko overfitting.
   - `build_model("mobilenet_v2")`: memuat MobileNetV2 pra-latih ImageNet, membekukan lapisan awal untuk mempertahankan ekstraktor fitur umum, membuka 4 blok fitur terakhir untuk fine-tuning, dan mengganti lapisan klasifikasi akhir ke 2 kelas.

4. **`src/train.py` dan `src/evaluate.py` (Pelatihan, Validasi, Grad-CAM)**
   - Melatih 4 konfigurasi (`custom_cnn_rgb`, `custom_cnn_clahe`, `mobilenet_v2_rgb`, `mobilenet_v2_clahe`) pada Holdout Split dan **4-Fold Group Cross-Validation**.
   - Memilih checkpoint terbaik berdasarkan **Validation Macro F1-Score** (bukan akurasi mentah) agar model tidak curang dengan menebak semua citra sebagai kelas mayoritas (Asli).
   - `src/gradcam.py`: menghitung Grad-CAM menggunakan *forward hook* untuk menyimpan peta fitur lapisan konvolusi terakhir dan *tensor gradient hook* (`output.register_hook`) untuk menangkap gradien kelas prediksi, lalu memadukan peta panas ke citra input.

5. **`app/streamlit_app.py` (Aplikasi Web)**
   - Memuat model terlatih dari `models/` menggunakan `@st.cache_resource` agar tidak perlu memuat ulang bobot setiap interaksi.
   - Memproses gambar unggahan pengguna atau sampel holdout melalui fungsi `preprocess_pil_image()` yang sama persis dengan tahap evaluasi, menampilkan prediksi + confidence score + Grad-CAM, serta menampilkan tabel dan grafik evaluasi asli dari `results/`.

---

## 2. Daftar Pertanyaan Dosen dan Cara Menjawabnya

### Q1: Apa perbedaan dan pengembangan project kalian dibanding jurnal referensi Harsani et al. (2024)?
**Jawaban**: Jurnal referensi menggunakan citra uang utuh dengan kelas palsu hasil edit Photoshop, membandingkan AlexNet/GoogLeNet/CNN Modifikasi (val accuracy 82,65%, val loss 69,9%). Pengembangan yang kami lakukan ada lima:
1. Fokus pada fitur keamanan nyata **area tanda air (watermark) saat diterawang** dari dataset Money2.
2. Melakukan **audit duplikasi MD5** (menemukan dan membersihkan 160 duplikat identik) serta **Group-Aware Split + 4-Fold Group CV** agar evaluasi bebas kebocoran data.
3. Menambahkan dan mengevaluasi secara empiris teknik Pengolahan Citra Digital **CLAHE pada ruang warna LAB**.
4. Membandingkan **Custom CNN (dibangun dari awal)** dengan **Transfer Learning MobileNetV2** beserta **WeightedRandomSampler** dan seleksi model berbasis **Macro F1**.
5. Menyertakan **Grad-CAM** pada aplikasi **Streamlit** agar area citra yang mempengaruhi keputusan model dapat dilihat langsung.

### Q2: Mengapa dataset Money2 berkurang dari 360 gambar menjadi 200 gambar? Apakah data dihapus sembarangan?
**Jawaban**: Tidak. Kami memeriksa seluruh 360 file menggunakan hash MD5 (`src/data_audit.py`). Hasilnya, 80 file di folder `100 P` dan 80 file di folder `50 P` merupakan salinan identik 100% (`- Copy (2)` sampai `- Copy (9)`). Jika 160 duplikat itu dibiarkan, gambar yang identik akan masuk ke data latih dan data uji sekaligus (*data leakage*), sehingga akurasi menjadi palsu. Semua 200 citra unik dipertahankan utuh (180 Asli, 20 Palsu).

### Q3: Mengapa pembagian data menggunakan Group-Aware Split, bukan `train_test_split` biasa?
**Jawaban**: Karena satu lembar uang difoto sekitar 5 kali (`100_1.1` sampai `100_1.5`). Jika diacak per gambar, foto dari lembar yang sama bisa berada di data latih sekaligus data uji, membuat model hanya menghafal lembar tersebut. Dengan Group-Aware Split berdasarkan ID lembar (`group_id`), lembar uang di data validasi dan uji benar-benar belum pernah dilihat model saat training. Kami juga memverifikasi tidak ada irisan grup menggunakan `assert` di kode.

### Q4: Apakah preprocessing CLAHE terbukti membantu atau justru merugikan?
**Jawaban**: Berdasarkan pengujian 4-Fold Group CV bebas kebocoran lembar pada 200 citra unik, secara visual CLAHE memang menajamkan bayangan tanda air, tetapi pada klasifikasi CNN dengan ambang 0,50, input **RGB Standar sedikit lebih baik daripada CLAHE pada kedua arsitektur**:
- Pada **MobileNetV2**, RGB Standar mencapai Accuracy 100,00% (Macro F1 1,0000), sementara CLAHE mencapai 99,50% (Macro F1 0,9858, hanya 1 false negative; keduanya ROC-AUC 1,0000).
- Pada **Custom CNN**, RGB Standar mencapai Accuracy 94,00% (Macro F1 0,8674, 12 FP), sedangkan CLAHE turun menjadi 92,50% (Macro F1 0,8419, 15 FP) karena CLAHE ikut memperkuat tekstur serat kasar pada beberapa uang asli yang lusuh.

### Q5: Mengapa model default yang dipilih adalah MobileNetV2 (RGB)? Dan mengapa akurasinya bisa mencapai 100% tanpa data leakage?
**Jawaban**: MobileNetV2 (RGB) terpilih otomatis karena unggul di seluruh metrik 4-Fold Group CV (Accuracy 100%, Macro F1 1,0000, Precision Palsu 100%, Recall Palsu 100%, ROC-AUC 1,0000) dan waktu latih ~3-4 kali lebih cepat daripada Custom CNN. Namun kami menjelaskan secara jujur bahwa skor 100% ini terjadi karena perbedaan visual antara uang asli (memiliki bayangan potret tanda air jelas) dan 4 lembar uang palsu di dataset Money2 (area tanda air polos tanpa potret) sangat kontras, serta variasi uang palsu di dataset masih sangat terbatas (hanya 4 lembar). MobileNetV2 (CLAHE) dan kedua Custom CNN juga tetap dapat diuji langsung melalui menu sidebar Streamlit.

### Q6: Bagaimana cara kerja CLAHE pada kode kalian? Mengapa memakai LAB, bukan langsung RGB?
**Jawaban**: Jika ekualisasi histogram diterapkan langsung pada kanal R, G, dan B secara terpisah, rasio warna uang akan bergeser dan merusak tampilan warna. Dengan mengubah citra ke ruang warna **LAB**, informasi terang-gelap terpisah pada kanal **L (Luminance)** sedangkan warna berada di kanal **A** dan **B**. CLAHE hanya diterapkan pada kanal `L`, sehingga kontras bayangan tanda air lebih tajam sementara warna uang tetap terjaga.

### Q7: Bagaimana cara kerja Grad-CAM yang tampil di aplikasi Streamlit?
**Jawaban**: Grad-CAM mengambil peta aktivasi (*feature map*) dari lapisan konvolusi terakhir (`block4[2]` pada Custom CNN atau `features[-1]` pada MobileNetV2) dan menghitung gradien skor kelas prediksi terhadap peta fitur tersebut. Rata-rata gradien tiap kanal dijadikan bobot untuk menjumlahkan peta fitur, lalu dilewatkan ke `ReLU` agar hanya kontribusi positif yang ditampilkan sebagai *heatmap* di atas citra input. Area merah/kuning menunjukkan bagian gambar yang paling kuat mendukung prediksi model.

### Q8: Mengapa saat training memakai `WeightedRandomSampler` dan seleksi berdasarkan `Macro F1`?
**Jawaban**: Karena rasio data bersih tidak seimbang (180 Asli : 20 Palsu). Tanpa penyeimbangan, model cenderung menebak semua gambar sebagai Asli dan tetap mendapat akurasi 90%. `WeightedRandomSampler` membuat kelas Palsu tercuplik seimbang dengan augmentasi acak setiap epoch, sementara seleksi berbasis `Macro F1` menghukum model yang gagal mengenali kelas minoritas (Palsu).

### Q9: Apakah aplikasi ini bisa dipakai langsung di kasir untuk menjamin keaslian semua uang Rupiah?
**Jawaban**: Tidak. Kami menyatakan keterbatasannya secara tegas: model ini hanya dilatih pada citra close-up area tanda air pecahan Rp 50.000 dan Rp 100.000 saat diterawang dengan jumlah sampel palsu terbatas (20 citra unik dari 4 lembar). Deteksi keaslian uang resmi tetap memerlukan pemeriksaan fisik Bank Indonesia (3D: Dilihat, Diraba, Diterawang, serta detektor UV dan magnetik). Aplikasi ini adalah purwarupa Computer Vision untuk penyaringan awal dan pembelajaran PCD.
