# Deteksi Pneumonia pada Citra X-Ray Dada Menggunakan Transfer Learning dengan Visualisasi Grad-CAM

Aplikasi desktop (Python + Tkinter) yang menunjukkan langkah demi langkah cara model **MobileNetV2** belajar mengenali pneumonia dari foto rontgen dada anak, lengkap dengan visualisasi **Grad-CAM**.

**Dosen pembimbing:** Prof. Adhi

| Nama | NRP |
|---|---|
| Rahmat Yuwanto | 5049251058 |
| M. Rangga Satria | 5049251051 |
| Ariya Abraham R | 5049251030 |
| Azka Afkarina | 5049251040 |
| Tsamara Rhea Maheswari | 5049251005 |
| Neina Nur Rahmania | 5049251048 |

## Unduh

Klik tombol hijau **Code → Download ZIP** di atas, lalu ekstrak.

## Tur aplikasi (tanpa perlu menjalankan)

Lihat semua halaman dan fitur yang bisa diklik di **[docs/TUR_APLIKASI.md](docs/TUR_APLIKASI.md)** (32 screenshot).

| Beranda | Preprocessing (geser sebelum–sesudah) |
|---|---|
| ![](docs/screenshots/01_beranda.jpg) | ![](docs/screenshots/09_langkah4_clahe.jpg) |
| **Alur arsitektur (kotak bisa diklik)** | **Evaluasi (klik metrik)** |
| ![](docs/screenshots/16_langkah5_alur_arsitektur.jpg) | ![](docs/screenshots/26_langkah7_hasil_klik_metrik.jpg) |

## Cara menjalankan (Windows)

1. Pasang **Python 3.12** dari https://www.python.org/downloads/ (centang *Add python.exe to PATH*).
2. Unduh dataset **Chest X-Ray Images (Pneumonia)** dari Kaggle:
   https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia
   lalu ekstrak ke folder `X` sehingga ada `X/train`, `X/val`, `X/test` (struktur bersarang `X/chest_xray/...` juga bisa).
3. Klik dua kali **`JALANKAN_APLIKASI.bat`**. Pertama kali akan memasang TensorFlow dan paket lain (butuh internet, 5–15 menit).
4. Jalankan Langkah 1 sampai 7 dari menu kiri.

Penjelasan lengkap tiap pengaturan ada di [`BACA_DULU.txt`](BACA_DULU.txt).

## Alur 7 langkah

1. **Muat dataset** – baca 5.856 foto beserta label dan ID pasien dari nama file.
2. **EDA** – jumlah per kelas, contoh foto, ukuran foto.
3. **Bagi data per pasien** – latih / validasi / test dengan StratifiedGroupKFold; laporan kebocoran 0 / 0 / 0.
4. **Preprocessing** – grayscale → CLAHE → padding persegi → resize 224 → 3 kanal + normalisasi, dengan slider sebelum–sesudah dan rumus tiap tahap; augmentasi interaktif.
5. **Bangun model** – MobileNetV2 (pretrained ImageNet) + GAP → Dropout → Dense(1) → Sigmoid; diagram bisa diklik.
6. **Latih model** – dua tahap (kepala, lalu fine-tuning), class weight, label smoothing, AdamW.
7. **Evaluasi & Grad-CAM** – confusion matrix interaktif, sensitivitas, spesifisitas, AUC, threshold dari data validasi, heatmap Grad-CAM.

## Isi folder

| File | Fungsi |
|---|---|
| `app_pneumonia.py` | tampilan aplikasi (7 langkah) |
| `pneumonia_core.py` | logika inti: baca data, bagi data, preprocessing, model, evaluasi, Grad-CAM |
| `ui.py` | komponen tampilan (slider sebelum–sesudah, kotak klik, jendela rumus) |
| `konten.py` | semua teks penjelasan dan rumus |
| `JALANKAN_APLIKASI.bat` | menjalankan aplikasi di Windows |
| `requirements.txt` | daftar paket Python |

> Dataset dan model hasil latihan tidak ikut diunggah (ukurannya besar). Alat bantu belajar, **bukan** alat diagnosis.
