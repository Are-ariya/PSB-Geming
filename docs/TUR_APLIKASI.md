# Tur aplikasi (screenshot)

Gambaran semua halaman dan fitur yang bisa diklik, untuk yang belum bisa menjalankan aplikasinya.

> **Catatan:** screenshot dibuat di komputer lain (font berbeda dari Windows/Segoe UI). Folder dataset diisi contoh 11 foto asli Kermany yang diulang, sehingga jumlah foto per folder sama dengan dataset asli (5.856) tetapi isinya berulang. Grafik Langkah 6 dan angka Langkah 7 di screenshot adalah **simulasi** karena TensorFlow tidak tersedia di komputer tersebut. **Hasil asli kelompok** (data dibagi per pasien, threshold 0,60): akurasi 93,9%, sensitivitas 93,5%, spesifisitas 94,4%, AUC 0,978.

## Beranda

**Beranda: judul proyek, anggota + NRP, dan 7 kotak langkah yang bisa diklik.**

![01_beranda](screenshots/01_beranda.jpg)

**Klik kotak langkah: panel kanan menjelaskan apa, kenapa, hasil, dan rumus yang dipakai.**

![02_beranda_klik_kotak](screenshots/02_beranda_klik_kotak.jpg)

**Klik rumus biru: terbuka jendela "Penjelasan rumus"; tiap rumus jadi tab (rumus, arti simbol, langkah, analogi).**

![03_jendela_rumus](screenshots/03_jendela_rumus.jpg)

## Langkah 1 · Muat dataset

**Langkah 1: jumlah foto per folder (5.856) dan contoh isi tabel data beserta ID pasien.**

![04_langkah1_muat_dataset](screenshots/04_langkah1_muat_dataset.jpg)

## Langkah 2 · EDA

**Langkah 2: jumlah per kelas, sebaran ukuran foto, contoh foto NORMAL dan PNEUMONIA.**

![05_langkah2_eda](screenshots/05_langkah2_eda.jpg)

## Langkah 3 · Bagi data per pasien

**Langkah 3 (pembanding): test = folder Kaggle asli → masih ada pasien di dua bagian (TIDAK VALID).**

![06_langkah3_mode_lama_bocor](screenshots/06_langkah3_mode_lama_bocor.jpg)

**Langkah 3: dibagi ulang per pasien + 1 foto per pasien → kebocoran 0/0/0 (VALID).**

![07_langkah3_per_pasien_valid](screenshots/07_langkah3_per_pasien_valid.jpg)

## Langkah 4 · Preprocessing

**Langkah 4 · Grayscale: geser garis putih untuk membandingkan sebelum (kiri) dan sesudah (kanan); panel kanan berisi rumus, contoh angka, dan validasi.**

![08_langkah4_grayscale](screenshots/08_langkah4_grayscale.jpg)

**Langkah 4 · CLAHE: geser garis putih untuk membandingkan sebelum (kiri) dan sesudah (kanan); panel kanan berisi rumus, contoh angka, dan validasi.**

![09_langkah4_clahe](screenshots/09_langkah4_clahe.jpg)

**Langkah 4 · Padding persegi: geser garis putih untuk membandingkan sebelum (kiri) dan sesudah (kanan); panel kanan berisi rumus, contoh angka, dan validasi.**

![10_langkah4_padding](screenshots/10_langkah4_padding.jpg)

**Langkah 4 · Resize 224×224: geser garis putih untuk membandingkan sebelum (kiri) dan sesudah (kanan); panel kanan berisi rumus, contoh angka, dan validasi.**

![11_langkah4_resize](screenshots/11_langkah4_resize.jpg)

**Langkah 4 · Tiga kanal (ubah bentuk): geser garis putih untuk membandingkan sebelum (kiri) dan sesudah (kanan); panel kanan berisi rumus, contoh angka, dan validasi.**

![12_langkah4_tigakanal](screenshots/12_langkah4_tigakanal.jpg)

**Langkah 4 · Coba augmentasi: slider rotasi, zoom, geser, kecerahan, kontras dengan hasil langsung.**

![13_langkah4_coba_augmentasi](screenshots/13_langkah4_coba_augmentasi.jpg)

**Langkah 4 · Ringkasan 5 tahap dengan ukuran, rentang nilai, dan kontras tiap tahap.**

![14_langkah4_ringkasan_5_tahap](screenshots/14_langkah4_ringkasan_5_tahap.jpg)

**Langkah 4 · Jumlah data: preprocessing tidak mengubah jumlah foto; augmentasi menambah variasi, bukan file.**

![15_langkah4_jumlah_data](screenshots/15_langkah4_jumlah_data.jpg)

## Langkah 5 · Bangun model

**Langkah 5: alur runtut dari preprocessing (di luar model) ke arsitektur (di dalam model). Setiap kotak bisa diklik.**

![16_langkah5_alur_arsitektur](screenshots/16_langkah5_alur_arsitektur.jpg)

**Langkah 5 · Tombol "Lihat cara kerjanya": MobileNetV2 = ekstraksi fitur.**

![17_langkah5_cara_kerja_backbone](screenshots/17_langkah5_cara_kerja_backbone.jpg)

**Langkah 5 · Tombol "Lihat cara kerjanya": Global Average Pooling.**

![18_langkah5_cara_kerja_gap](screenshots/18_langkah5_cara_kerja_gap.jpg)

**Langkah 5 · Tombol "Lihat cara kerjanya": Dropout.**

![19_langkah5_cara_kerja_drop](screenshots/19_langkah5_cara_kerja_drop.jpg)

**Langkah 5 · Tombol "Lihat cara kerjanya": Dense(1) · logit.**

![20_langkah5_cara_kerja_dense](screenshots/20_langkah5_cara_kerja_dense.jpg)

**Langkah 5 · Tombol "Lihat cara kerjanya": Sigmoid.**

![21_langkah5_cara_kerja_sig](screenshots/21_langkah5_cara_kerja_sig.jpg)

**Langkah 5 · Tombol "Lihat cara kerjanya": Threshold.**

![22_langkah5_cara_kerja_thr](screenshots/22_langkah5_cara_kerja_thr.jpg)

**Langkah 5 · Tombol "Lihat cara kerjanya": Normalisasi (ubah NILAI).**

![23_langkah5_cara_kerja_norm](screenshots/23_langkah5_cara_kerja_norm.jpg)

**Langkah 5 · Ekstraksi fitur: penjelasan mudah (analogi membaca), ukuran tiap tahap, dan tabel 17 blok MobileNetV2.**

![24_langkah5_ekstraksi_fitur](screenshots/24_langkah5_ekstraksi_fitur.jpg)

## Langkah 6 · Latih model

**Langkah 6: grafik loss, akurasi, sensitivitas, AUC per epoch (tahap 1 lalu fine-tuning); panel kanan menjelaskan tiap pengaturan.**

![25_langkah6_latih_model](screenshots/25_langkah6_latih_model.jpg)

## Langkah 7 · Evaluasi & Grad-CAM

**Langkah 7: klik nama metrik → kotak confusion matrix yang dipakai menyala, hitungan ditampilkan dengan angka.**

![26_langkah7_hasil_klik_metrik](screenshots/26_langkah7_hasil_klik_metrik.jpg)

**Langkah 7: contoh lain, spesifisitas = TN / (TN + FP).**

![27_langkah7_spesifisitas](screenshots/27_langkah7_spesifisitas.jpg)

**Langkah 7: klik salah satu kotak (misalnya FN) untuk arti kotak itu dan metrik yang memakainya.**

![28_langkah7_klik_kotak_FN](screenshots/28_langkah7_klik_kotak_FN.jpg)

**Langkah 7 · Kurva ROC dan sebaran skor, titik merah = threshold yang dipakai.**

![29_langkah7_roc_skor](screenshots/29_langkah7_roc_skor.jpg)

**Langkah 7 · Perbandingan 3 cara memilih threshold (semua dari data validasi).**

![30_langkah7_perbandingan_threshold](screenshots/30_langkah7_perbandingan_threshold.jpg)

**Langkah 7 · Grad-CAM dengan garis geser: kiri foto, kanan heatmap (merah = paling memengaruhi keputusan).**

![31_langkah7_gradcam](screenshots/31_langkah7_gradcam.jpg)

## Jendela rumus

**Jendela rumus untuk metrik: rumus, arti simbol, langkah hitung, dan contoh dengan angka hasil evaluasi.**

![32_rumus_sensitivitas](screenshots/32_rumus_sensitivitas.jpg)
