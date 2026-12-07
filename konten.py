"""
Isi penjelasan aplikasi (bahasa sederhana). Dipisah dari kode tampilan supaya mudah dibaca dan diubah.

Format blok untuk panel penjelasan (dipakai RichPanel.set):
  ("h1", teks) judul besar      ("h2", teks) subjudul       ("p", teks) paragraf
  ("b", teks) poin bullet       ("n", teks) catatan kecil    ("ok", teks) kotak hijau
  ("warn", teks) kotak jingga   ("f", teks_rumus, kunci_rumus) rumus yang bisa diklik
  ("kv", [(label, nilai), ...]) tabel kecil                  ("btn", teks, fungsi)
"""

# =====================================================================================
# BERANDA: 7 kotak alur. Klik kotak -> penjelasan di panel kanan.
# =====================================================================================
HOME_STEPS = [
    dict(no=1, judul="Muat dataset", sub="baca 5.856 foto",
         apa="Aplikasi membaca semua file foto rontgen di folder X, lalu mencatat untuk tiap foto: "
             "letak filenya, foldernya (train / val / test), labelnya (NORMAL / PNEUMONIA), dan ID pasien.",
         kenapa="Komputer perlu 'daftar absen' semua foto sebelum bisa belajar. ID pasien dibaca dari nama file, "
                "misalnya person12_bacteria_45.jpeg berarti pasien person12.",
         hasil="Tabel jumlah foto per folder dan kelas.",
         rumus=[]),
    dict(no=2, judul="EDA", sub="kenali datanya",
         apa="EDA (Exploratory Data Analysis) = melihat-lihat data dulu: berapa foto tiap kelas, seperti apa contohnya, "
             "dan berapa ukurannya.",
         kenapa="Dari sini kita tahu masalahnya: foto pneumonia ±3 kali lebih banyak dari normal (tidak seimbang), "
                "dan ukuran foto berbeda-beda. Dua temuan ini menentukan langkah berikutnya.",
         hasil="Grafik jumlah per kelas, contoh foto, sebaran ukuran.",
         rumus=[]),
    dict(no=3, judul="Bagi data per pasien", sub="latih / validasi / test",
         apa="Foto dibagi menjadi 3 kelompok: LATIH (untuk belajar), VALIDASI (kuis tiap putaran belajar), "
             "dan TEST (ujian akhir). Pembagiannya berdasarkan PASIEN, bukan per foto.",
         kenapa="Satu anak bisa punya beberapa foto. Kalau foto anak yang sama ada di latih dan test, model seperti "
                "sudah melihat soal ujian, sehingga nilainya palsu. Ini yang disebut kebocoran data.",
         hasil="Jumlah foto dan pasien tiap kelompok, dan bukti 0 pasien di dua kelompok.",
         rumus=[("Tidak ada pasien di dua kelompok", "split"), ("Bobot kelas", "class_weight")]),
    dict(no=4, judul="Preprocessing", sub="rapikan foto",
         apa="Setiap foto dirapikan dengan 5 tahap: grayscale, CLAHE (opsional), padding persegi, resize 224×224, "
             "lalu dijadikan 3 kanal. Normalisasi (−1 … 1) dikerjakan lapisan pertama model. Saat latihan, foto juga divariasikan (augmentasi).",
         kenapa="Model hanya bisa menerima foto berukuran sama (224×224×3) dengan rentang angka tertentu. "
                "Augmentasi membuat model tidak menghafal satu posisi foto saja.",
         hasil="Foto siap masuk model. Jumlah foto tidak berubah.",
         rumus=[("Grayscale", "grayscale"), ("CLAHE", "clahe"), ("Padding", "padding"), ("Resize", "resize"),
                ("Tiga kanal", "tigakanal"), ("Normalisasi", "normalisasi"), ("Augmentasi rotasi", "rotasi")]),
    dict(no=5, judul="Bangun model", sub="MobileNetV2 + kepala baru",
         apa="Kita memakai MobileNetV2 yang sudah pintar mengenali gambar (dilatih dengan 1,2 juta foto ImageNet), "
             "lalu menambahkan 'kepala' baru yang tugasnya memutuskan Normal atau Pneumonia.",
         kenapa="Melatih dari nol butuh jutaan foto. Dengan transfer learning, kemampuan melihat garis dan bentuk "
                "dipinjam, sehingga cukup ±5.000 foto.",
         hasil="Model dengan 2,26 juta parameter; hanya 1.281 yang dilatih di tahap 1.",
         rumus=[("Konvolusi", "conv"), ("ReLU6", "relu6"), ("Global Average Pooling", "gap"),
                ("Dense", "dense"), ("Sigmoid", "sigmoid")]),
    dict(no=6, judul="Latih model", sub="belajar dari contoh",
         apa="Model melihat foto latih sedikit demi sedikit (batch), menebak, dicocokkan dengan jawaban (loss), "
             "lalu memperbaiki dirinya. Diulang beberapa putaran (epoch).",
         kenapa="Seperti murid mengerjakan soal latihan lalu dikoreksi. Tahap 1 hanya melatih kepala, tahap 2 "
                "(fine-tuning) ikut menyesuaikan sebagian MobileNetV2 dengan langkah sangat kecil.",
         hasil="Grafik loss, akurasi, sensitivitas, AUC tiap epoch; model terbaik disimpan.",
         rumus=[("Loss (binary cross-entropy)", "bce"), ("Label smoothing", "label_smoothing"),
                ("Bobot kelas", "class_weight")]),
    dict(no=7, judul="Evaluasi & Grad-CAM", sub="ujian akhir + alasan",
         apa="Model diuji dengan data TEST yang belum pernah dilihat. Hasilnya dihitung dengan confusion matrix, "
             "sensitivitas, spesifisitas, AUC. Grad-CAM menunjukkan bagian foto yang dilihat model.",
         kenapa="Kita perlu tahu seberapa sering model benar, dan apakah model melihat paru (bukan tulisan atau tepi foto).",
         hasil="Tabel metrik, kurva ROC, heatmap Grad-CAM.",
         rumus=[("Sensitivitas", "sens"), ("Spesifisitas", "spes"), ("Akurasi", "akurasi"),
                ("Threshold", "threshold"), ("Grad-CAM", "gradcam")]),
]

HOME_WELCOME = [
    ("h1", "Selamat datang"),
    ("p", "Aplikasi ini menunjukkan cara komputer belajar mengenali pneumonia dari foto rontgen dada anak, "
          "langkah demi langkah."),
    ("h2", "Cara memakai"),
    ("b", "Klik kotak langkah di sebelah kiri untuk membaca penjelasannya."),
    ("b", "Rumus berwarna biru bisa diklik: penjelasan lengkapnya terbuka di jendela baru (tiap rumus jadi tab)."),
    ("b", "Jalankan Langkah 1 sampai 7 secara berurutan dari menu kiri."),
    ("n", "Alat bantu belajar, bukan alat diagnosis."),
]

# =====================================================================================
# INFO SINGKAT tiap langkah (kotak biru di atas halaman)
# =====================================================================================
STEP_INFO = {
    1: "Baca semua foto di folder X dan catat label serta ID pasiennya.",
    2: "Lihat jumlah foto tiap kelas, contoh foto, dan ukurannya sebelum memutuskan langkah berikutnya.",
    3: "Bagi foto menjadi latih / validasi / test berdasarkan PASIEN, supaya tidak ada pasien di dua kelompok.",
    4: "Rapikan foto dengan 5 tahap. Pilih tahap, lalu geser garis putih di gambar untuk membandingkan sebelum dan sesudah.",
    5: "Susun model: hasil preprocessing masuk ke MobileNetV2 (ekstraksi fitur) lalu ke kepala klasifikasi. Klik kotak untuk melihat cara kerjanya.",
    6: "Latih model: tebak → cocokkan → perbaiki, diulang tiap epoch. Model terbaik disimpan otomatis.",
    7: "Uji model dengan data test. Klik kotak confusion matrix atau nama metrik untuk melihat cara menghitungnya.",
}

# =====================================================================================
# LANGKAH 1-3 dan 6: penjelasan panel kanan
# =====================================================================================
STEP_PANEL = {
    1: [("h1", "Langkah 1 · Muat dataset"),
        ("p", "Dataset: Chest X-Ray Images (Pneumonia), Kermany dkk., Kaggle. Foto rontgen dada anak usia 1–5 tahun "
              "dari Guangzhou, posisi AP (sinar dari depan)."),
        ("h2", "Yang dicatat untuk tiap foto"),
        ("b", "path: letak file di komputer"), ("b", "split: folder asal (train / val / test)"),
        ("b", "label: NORMAL atau PNEUMONIA (dari nama folder)"), ("b", "y: angka label (0 = normal, 1 = pneumonia)"),
        ("b", "pasien: ID pasien dari nama file"),
        ("h2", "Cara membaca ID pasien"),
        ("b", "person12_bacteria_45.jpeg → person12"), ("b", "IM-0115-0001.jpeg → IM-0115"),
        ("b", "NORMAL2-IM-0338-0001.jpeg → NORMAL2-IM-0338"),
        ("n", "Halaman Kaggle menulis 5.863 foto, tetapi saat dihitung isinya 5.856.")],
    2: [("h1", "Langkah 2 · Kenali datanya (EDA)"),
        ("h2", "Temuan dan keputusannya"),
        ("b", "Pneumonia ±3× lebih banyak dari normal → nanti dipakai bobot kelas (class weight)."),
        ("b", "Ukuran foto berbeda-beda → nanti semua di-resize ke 224×224."),
        ("b", "Folder val hanya 16 foto → validasi dibuat ulang di Langkah 3."),
        ("b", "Satu pasien bisa punya beberapa foto → data dibagi per pasien di Langkah 3."),
        ("f", "Bobot kelas: w = n / (2 × n_kelas)", "class_weight")],
    3: [("h1", "Langkah 3 · Bagi data per pasien"),
        ("p", "Ibarat sekolah: LATIH = buku latihan, VALIDASI = try out, TEST = ujian nasional yang hanya dibuka sekali di akhir."),
        ("h2", "Kenapa harus per pasien?"),
        ("p", "Satu anak bisa punya 2–3 foto. Kalau satu fotonya di latih dan foto lainnya di test, model bisa "
              "'mengenali anaknya', bukan penyakitnya. Nilainya jadi terlalu bagus dan palsu (kebocoran data)."),
        ("h2", "Caranya"),
        ("b", "ID pasien dibaca dari nama file."),
        ("b", "StratifiedGroupKFold menaruh SEMUA foto satu pasien di satu kelompok saja (group = ID pasien)."),
        ("b", "Proporsi normal : pneumonia dijaga mirip di tiap kelompok (stratified)."),
        ("f", "pasien(latih) ∩ pasien(test) = ∅", "split"),
        ("h2", "Opsi 1 foto per pasien"),
        ("p", "Kalau dicentang, tiap pasien hanya diwakili 1 foto, sehingga jumlah foto = jumlah pasien."),
        ("f", "w_k = n / (2 · n_k)", "class_weight")],
    6: [("h1", "Langkah 6 · Latih model"),
        ("h2", "Siklus belajar"),
        ("b", "Tebak: model melihat 1 batch foto dan memberi skor 0–1."),
        ("b", "Cocokkan: skor dibandingkan dengan jawaban → besar kesalahannya disebut loss."),
        ("b", "Perbaiki: bobot model digeser sedikit supaya loss turun (optimizer AdamW)."),
        ("b", "Ulangi untuk semua batch = 1 epoch."),
        ("f", "Loss: L = −[y′ log p + (1 − y′) log(1 − p)]", "bce"),
        ("h2", "Arti pengaturan"),
        ("kv", [("Epoch", "jumlah putaran melihat semua foto latih"),
                ("LR (learning rate)", "besar langkah perbaikan; tahap 2 dibuat sangat kecil"),
                ("Batch", "jumlah foto yang dilihat sekaligus"),
                ("Penyeimbang", "class weight: salah pada foto normal dihukum lebih berat"),
                ("Label smoothing", "jawaban dilunakkan (1 → 0,975) agar model tidak terlalu yakin"),
                ("Weight decay", "denda kecil untuk bobot besar, mencegah menghafal"),
                ("Early stopping", "berhenti kalau validasi tidak membaik beberapa epoch"),
                ("Pantau", "ukuran untuk memilih model terbaik (val_auc)")]),
        ("f", "Label smoothing: y′ = y(1 − ε) + ε/2", "label_smoothing"),
        ("f", "Bobot kelas: w_k = n / (2 · n_k)", "class_weight"),
        ("h2", "Membaca grafik"),
        ("b", "Garis latih dan validasi sama-sama turun (loss) → belajar dengan baik."),
        ("b", "Latih terus membaik tetapi validasi memburuk beberapa epoch berturut-turut → overfitting (menghafal)."),
        ("b", "Naik sekali lalu turun lagi → fluktuasi biasa.")],
}

# =====================================================================================
# LANGKAH 4: penjelasan tiap tahap preprocessing (contoh angka diisi aplikasi)
# =====================================================================================
PP_TEXT = {
    "grayscale": dict(
        judul="1 · Grayscale: warna jadi abu-abu",
        apa="Foto disimpan dengan 3 kanal warna (merah, hijau, biru). Rontgen sebenarnya hanya abu-abu, jadi ketiganya "
            "digabung menjadi satu nilai terang per piksel.",
        analogi="Seperti mengubah foto berwarna menjadi hitam-putih di aplikasi edit foto.",
        rumus=[("Y = 0,299·R + 0,587·G + 0,114·B", "grayscale")],
        cek="Jumlah kanal 3 → 1, rentang nilai tetap 0–255."),
    "clahe": dict(
        judul="2 · CLAHE: perjelas kontras per bagian",
        apa="Foto dibagi menjadi 8×8 kotak. Di tiap kotak, nilai terang diratakan supaya bagian yang tadinya "
            "sama-sama abu-abu jadi lebih terlihat bedanya. Tinggi histogram dibatasi (clip limit) agar bintik "
            "(noise) tidak ikut menguat.",
        analogi="Seperti fitur 'clarity' di aplikasi edit foto, tetapi dihitung per bagian foto, bukan sekaligus.",
        rumus=[("Batas potong: L = clip × N / 256", "clahe"), ("Nilai baru: T(v) = round(255 · C(v) / N)", "clahe")],
        cek="Rentang nilai melebar dan standar deviasi (ukuran kontras) naik."),
    "padding": dict(
        judul="3 · Padding persegi: jadikan persegi tanpa gepeng",
        apa="Foto rontgen tidak persegi. Kalau langsung dipaksa menjadi persegi, bentuk paru jadi tertekan. "
            "Maka ditambahkan tepi hitam di sisi yang pendek sampai foto persegi, dan foto tetap di tengah.",
        analogi="Seperti memasukkan foto ke bingkai persegi, bukan menariknya sampai pas.",
        rumus=[("S = max(W, H); kiri = ⌊(S − W)/2⌋", "padding")],
        cek="Rasio lebar : tinggi menjadi 1 : 1, isi foto tidak berubah bentuk."),
    "resize": dict(
        judul="4 · Resize: kecilkan ke 224×224",
        apa="MobileNetV2 meminta foto 224×224 piksel. Foto besar dikecilkan: setiap 1 piksel baru adalah "
            "rata-rata dari sekelompok piksel lama (INTER_AREA).",
        analogi="Seperti memperkecil mozaik: beberapa keping kecil digabung menjadi 1 keping dengan warna rata-ratanya.",
        rumus=[("y(i, j) = rata-rata piksel asli di blok s×s", "resize")],
        cek="Ukuran persis sama dengan input model."),
    "tigakanal": dict(
        judul="5 · Tiga kanal: ubah BENTUK (1 → 3 kanal)",
        apa="MobileNetV2 dilatih dengan foto berwarna (RGB), jadi masukannya harus 3 kanal. Nilai abu-abu yang sama disalin "
            "ke kanal R, G, dan B. Yang berubah hanya BENTUK data (224×224×1 → 224×224×3); NILAI piksel tetap 0–255, "
            "jadi gambarnya terlihat sama persis.",
        analogi="Seperti memfotokopi satu lembar menjadi tiga lembar yang isinya sama: jumlah lembarnya bertambah, isinya tidak berubah.",
        rumus=[("[x_R, x_G, x_B] = [x, x, x]", "tigakanal")],
        cek="Ukuran 224×224×1 → 224×224×3, rentang nilai tetap 0–255."),
}
PP_ORDER = ["grayscale", "clahe", "padding", "resize", "tigakanal"]
NORM_NOTE = ("Setelah tahap 5, NORMALISASI (mengubah NILAI 0–255 menjadi −1 … 1) tidak dikerjakan di sini, "
             "tetapi oleh lapisan pertama model setelah augmentasi. Lihat kotak 'Normalisasi' di Langkah 5.")

AUG_TEXT = [
    ("h1", "Augmentasi: variasi acak saat latihan"),
    ("p", "Setiap kali foto latih dipakai, foto itu diubah sedikit secara acak: diputar, diperbesar/diperkecil, digeser, "
          "dan diubah terang-kontrasnya. Tujuannya agar model mengenali paru dari berbagai posisi dan tidak menghafal."),
    ("b", "Hanya untuk data latih. Validasi dan test memakai foto asli."),
    ("b", "Tidak memakai flip (cermin), karena jantung selalu di sisi kiri pasien."),
    ("b", "Jumlah file tidak bertambah, tetapi setiap epoch fotonya sedikit berbeda."),
    ("h2", "Rumus (klik untuk detail)"),
    ("f", "Rotasi: x′ = cos θ (x − cx) − sin θ (y − cy) + cx", "rotasi"),
    ("f", "Zoom: p′ = c + z (p − c)", "zoom"),
    ("f", "Geser: p′ = p + (tx, ty)", "geser"),
    ("f", "Kecerahan: v′ = v + δ · 255", "kecerahan"),
    ("f", "Kontras: v′ = (v − μ) · k + μ", "kontras"),
    ("n", "Geser slider di atas gambar untuk mencoba nilai tertentu. Simulasi ini memakai rumus yang sama dengan lapisan augmentasi Keras."),
]

# =====================================================================================
# LANGKAH 5: tiap kotak arsitektur
# =====================================================================================
MODEL_BLOCKS = {
    "file": dict(judul="File JPEG", ringkas="Foto asli dari folder dataset, ukurannya bebas.",
                 kerja=["File dibaca menjadi tabel angka: tiap piksel punya nilai 0 (hitam) sampai 255 (putih).",
                        "Foto disimpan 3 kanal (R, G, B) walaupun isinya abu-abu."], rumus=[]),
    "gray": dict(judul="1 · Grayscale", ringkas="3 kanal warna digabung menjadi 1 kanal terang.",
                 kerja=["Setiap piksel dihitung dengan rumus Y = 0,299R + 0,587G + 0,114B."], rumus=[("Grayscale", "grayscale")]),
    "clahe": dict(judul="2 · CLAHE", ringkas="Kontras dinaikkan per kotak 8×8 (opsional).",
                  kerja=["Histogram tiap kotak dipotong pada batas L, lalu diratakan memakai CDF.",
                         "Hasil antar kotak dihaluskan supaya tidak terlihat seperti ubin."], rumus=[("CLAHE", "clahe")]),
    "pad": dict(judul="3 · Padding", ringkas="Tepi hitam ditambahkan supaya persegi.",
                kerja=["Sisi terpanjang S = max(W, H); sisa ruang dibagi rata kiri-kanan atau atas-bawah."],
                rumus=[("Padding", "padding")]),
    "resize": dict(judul="4 · Resize", ringkas="Diperkecil menjadi 224×224 dengan rata-rata blok.",
                   kerja=["Tiap piksel baru = rata-rata ±s×s piksel lama (s = S/224)."], rumus=[("Resize", "resize")]),
    "rgb": dict(judul="5 · Tiga kanal (ubah BENTUK)", ringkas="Nilai abu-abu disalin ke 3 kanal: 224×224×1 → 224×224×3. Nilai tetap 0–255.",
                kerja=["MobileNetV2 dilatih dengan foto RGB, jadi bentuk masukannya harus 3 kanal.",
                       "Contoh 1 piksel: 120 → [120, 120, 120]. Gambar terlihat sama, hanya jumlah kanalnya bertambah.",
                       "Dikerjakan saat foto dibaca (di luar model). Ini BUKAN normalisasi."],
                rumus=[("Tiga kanal", "tigakanal")]),
    "input": dict(judul="Input", ringkas="Pintu masuk model: tensor 224×224×3 bernilai 0–255.",
                  kerja=["Ukurannya sama persis dengan keluaran preprocessing, jadi alurnya nyambung.",
                         "Satu foto = 224 × 224 × 3 = 150.528 angka."], rumus=[]),
    "aug": dict(judul="Augmentasi", ringkas="Rotasi, zoom, geser, kecerahan, kontras acak — hanya saat latihan.",
                kerja=["Saat latihan: tiap foto diubah acak dengan rentang dari Langkah 4.",
                       "Saat validasi, test, dan prediksi: lapisan ini dilewati (foto asli)."],
                rumus=[("Rotasi", "rotasi"), ("Kecerahan", "kecerahan"), ("Kontras", "kontras")]),
    "norm": dict(judul="Normalisasi (ubah NILAI)", ringkas="Angka 0–255 diubah ke −1 … 1. Bentuk tetap 224×224×3.",
                 kerja=["x′ = x / 127,5 − 1. Contoh: 0 → −1, 120 → −0,06, 127,5 → 0, 255 → 1.",
                        "Rentang ini sama dengan yang dipakai MobileNetV2 saat dilatih di ImageNet.",
                        "Berbeda dengan tiga kanal: tiga kanal mengubah BENTUK, normalisasi mengubah NILAI.",
                        "Ditaruh di dalam model setelah augmentasi, karena rumus augmentasi (mis. kecerahan v + δ·255) "
                        "bekerja di skala 0–255, dan supaya normalisasi ikut tersimpan di file model."],
                 rumus=[("Normalisasi", "normalisasi")]),
    "backbone": dict(judul="MobileNetV2 = ekstraksi fitur", ringkas="Mengubah foto menjadi peta ciri 7×7×1280.",
                     kerja=["Filter kecil 3×3 digeser ke seluruh foto. Tiap filter mencari pola tertentu (garis, tepi, bercak).",
                            "Lapisan awal menemukan garis, lapisan tengah menemukan bentuk, lapisan akhir menemukan pola paru.",
                            "Ukuran foto mengecil (224 → 7) tetapi jumlah ciri bertambah (3 → 1.280)."],
                     rumus=[("Konvolusi", "conv"), ("ReLU6", "relu6"), ("Depthwise separable", "depthwise")]),
    "fmap": dict(judul="Peta fitur 7×7×1280", ringkas="1.280 'peta' kecil; tiap peta menunjukkan di mana satu ciri ditemukan.",
                 kerja=["Tiap peta 7×7 membagi foto menjadi 49 daerah. Nilai besar = ciri itu kuat di daerah tersebut.",
                        "Peta inilah yang dipakai Grad-CAM untuk membuat heatmap."], rumus=[]),
    "gap": dict(judul="Global Average Pooling", ringkas="Tiap peta 7×7 dirata-rata menjadi 1 angka → 1.280 angka.",
                kerja=["49 angka di satu peta dijumlah lalu dibagi 49.",
                       "Hasilnya 1.280 angka yang meringkas 'seberapa kuat tiap ciri' di seluruh foto."],
                rumus=[("Global Average Pooling", "gap")]),
    "drop": dict(judul="Dropout", ringkas="Sebagian angka dimatikan acak saat latihan.",
                 kerja=["Dengan dropout 0,2, kira-kira 20% dari 1.280 angka dibuat 0 setiap langkah latihan.",
                        "Model jadi tidak bergantung pada satu ciri saja (mencegah menghafal). Saat tes, dropout mati."],
                 rumus=[("Dropout", "dropout")]),
    "dense": dict(judul="Dense(1) · logit", ringkas="1.280 angka digabung menjadi 1 skor mentah z.",
                  kerja=["Tiap angka ciri dikali bobotnya lalu dijumlahkan, ditambah bias.",
                         "Bobot inilah (1.280 + 1 bias = 1.281) yang dilatih di tahap 1."],
                  rumus=[("Dense", "dense")]),
    "sig": dict(judul="Sigmoid", ringkas="Skor mentah z diubah ke 0–1.",
                kerja=["z besar positif → mendekati 1 (pneumonia). z besar negatif → mendekati 0 (normal). z = 0 → 0,5."],
                rumus=[("Sigmoid", "sigmoid")]),
    "thr": dict(judul="Threshold", ringkas="Skor dibandingkan dengan batas untuk memutuskan.",
                kerja=["Skor ≥ threshold → PNEUMONIA, di bawahnya → NORMAL.",
                       "Threshold dipilih dari data VALIDASI (bukan test) di Langkah 7."],
                rumus=[("Threshold", "threshold")]),
}

FEATURE_TEXT = [
    ("h1", "Apa itu ekstraksi fitur?"),
    ("p", "Fitur = ciri. Ekstraksi fitur = mencari ciri-ciri penting di dalam foto secara otomatis."),
    ("h2", "Analogi: cara kita membaca"),
    ("p", "Saat membaca, mata mengenali huruf dulu, lalu kata, lalu kalimat, lalu maknanya. "
          "MobileNetV2 bekerja mirip: dari hal kecil ke hal besar."),
    ("kv", [("Lapisan awal (112×112)", "garis, tepi, terang-gelap"),
            ("Lapisan tengah (28×28)", "bentuk: lengkung iga, batas jantung, diafragma"),
            ("Lapisan akhir (7×7)", "pola paru: bersih atau berkabut / berbercak")]),
    ("h2", "Apa yang terjadi pada ukurannya?"),
    ("p", "Foto 224×224 dengan 3 kanal (150.528 angka) diubah menjadi 7×7 dengan 1.280 kanal (62.720 angka). "
          "Gambarnya makin kecil, tetapi 'daftar ciri' di setiap tempat makin panjang."),
    ("h2", "Isi satu blok (diulang 17 kali)"),
    ("b", "Lebarkan (expand 1×1): satu ciri dipecah menjadi banyak sub-ciri."),
    ("b", "Lihat tetangga (depthwise 3×3): tiap sub-ciri dicek di daerah 3×3 sekitarnya."),
    ("b", "Ringkas lagi (project 1×1): sub-ciri digabung kembali menjadi sedikit ciri."),
    ("b", "Jalan pintas (skip): masukan ditambahkan ke hasil supaya informasi lama tidak hilang."),
    ("f", "ReLU6(x) = min(max(0, x), 6)", "relu6"),
    ("f", "Depthwise separable ≈ 8–9× lebih hemat", "depthwise"),
    ("h2", "Kenapa bobotnya dibekukan?"),
    ("p", "Kemampuan mengenali garis dan bentuk sudah dipelajari dari 1,2 juta foto ImageNet. "
          "Kita cukup melatih kepala barunya (1.281 angka) di tahap 1, lalu menyesuaikan sedikit lapisan akhir di tahap 2."),
]

MBV2_TABLE = [("Conv awal 3×3", "224²×3", "112²×32", "garis & tepi dasar"),
              ("Blok 1", "112²×32", "112²×16", "ciri sederhana"),
              ("Blok 2–3", "112²×16", "56²×24", "tepi & tekstur"),
              ("Blok 4–6", "56²×24", "28²×32", "bentuk kecil (iga, batas)"),
              ("Blok 7–10", "28²×32", "14²×64", "bentuk besar"),
              ("Blok 11–13", "14²×64", "14²×96", "gabungan bentuk"),
              ("Blok 14–16", "14²×96", "7²×160", "pola paru"),
              ("Blok 17", "7²×160", "7²×320", "pola kompleks"),
              ("Conv 1×1 (out_relu)", "7²×320", "7²×1280", "1.280 peta ciri (dipakai Grad-CAM)")]

# =====================================================================================
# LANGKAH 7: metrik
# =====================================================================================
METRICS = {
    "akurasi": dict(nama="Akurasi", sel=["TP", "TN", "FP", "FN"], hijau=["TP", "TN"], rumus="akurasi",
                    tanya="Dari semua foto test, berapa persen yang ditebak benar?",
                    hitung=lambda m: (f"(TP + TN) / semua = ({m['TP']} + {m['TN']}) / {m['TP'] + m['TN'] + m['FP'] + m['FN']}"),
                    arti="Ukuran umum. Hati-hati: kalau data tidak seimbang, akurasi bisa terlihat tinggi walaupun model buruk."),
    "sensitivitas": dict(nama="Sensitivitas (recall)", sel=["TP", "FN"], hijau=["TP"], rumus="sens",
                         tanya="Dari semua anak yang BENAR-BENAR pneumonia, berapa persen yang berhasil ditemukan?",
                         hitung=lambda m: f"TP / (TP + FN) = {m['TP']} / ({m['TP']} + {m['FN']})",
                         arti="Paling penting untuk skrining: makin tinggi, makin sedikit anak sakit yang terlewat (FN)."),
    "spesifisitas": dict(nama="Spesifisitas", sel=["TN", "FP"], hijau=["TN"], rumus="spes",
                         tanya="Dari semua anak yang BENAR-BENAR normal, berapa persen yang dinyatakan normal?",
                         hitung=lambda m: f"TN / (TN + FP) = {m['TN']} / ({m['TN']} + {m['FP']})",
                         arti="Makin tinggi, makin sedikit alarm palsu (anak sehat dikira sakit)."),
    "presisi": dict(nama="Presisi (PPV)", sel=["TP", "FP"], hijau=["TP"], rumus="presisi",
                    tanya="Kalau model bilang PNEUMONIA, seberapa sering itu benar?",
                    hitung=lambda m: f"TP / (TP + FP) = {m['TP']} / ({m['TP']} + {m['FP']})",
                    arti="Menunjukkan seberapa bisa dipercaya hasil 'positif' dari model."),
    "NPV": dict(nama="NPV", sel=["TN", "FN"], hijau=["TN"], rumus="npv",
                tanya="Kalau model bilang NORMAL, seberapa sering itu benar?",
                hitung=lambda m: f"TN / (TN + FN) = {m['TN']} / ({m['TN']} + {m['FN']})",
                arti="Menunjukkan seberapa aman hasil 'negatif' dari model."),
    "F1": dict(nama="F1-score", sel=["TP", "FP", "FN"], hijau=["TP"], rumus="f1",
               tanya="Satu angka yang menyeimbangkan presisi dan sensitivitas.",
               hitung=lambda m: f"2·TP / (2·TP + FP + FN) = {2 * m['TP']} / ({2 * m['TP']} + {m['FP']} + {m['FN']})",
               arti="Tinggi hanya kalau presisi DAN sensitivitas sama-sama tinggi."),
    "balanced_accuracy": dict(nama="Balanced accuracy", sel=["TP", "TN", "FP", "FN"], hijau=["TP", "TN"], rumus="balanced",
                              tanya="Rata-rata kemampuan menemukan yang sakit dan mengenali yang sehat.",
                              hitung=lambda m: f"(sensitivitas + spesifisitas) / 2 = ({m['sensitivitas']:.3f} + {m['spesifisitas']:.3f}) / 2",
                              arti="Lebih adil daripada akurasi untuk data yang tidak seimbang."),
    "AUC": dict(nama="AUC-ROC", sel=[], hijau=[], rumus="auc",
                tanya="Seberapa baik model membedakan foto pneumonia dan normal, untuk SEMUA threshold?",
                hitung=lambda m: "dihitung dari kurva ROC (tab 'Kurva ROC & skor')",
                arti="Ambil 1 foto pneumonia dan 1 foto normal secara acak: AUC = peluang skor foto pneumonia lebih tinggi. "
                     "0,5 = tebak koin, 1 = sempurna."),
}
METRIC_ORDER = ["akurasi", "sensitivitas", "spesifisitas", "presisi", "NPV", "F1", "balanced_accuracy", "AUC"]

CM_CELLS = {
    "TP": ("True Positive", "Asli PNEUMONIA, ditebak PNEUMONIA", "Benar menemukan anak sakit."),
    "TN": ("True Negative", "Asli NORMAL, ditebak NORMAL", "Benar menyatakan anak sehat."),
    "FP": ("False Positive", "Asli NORMAL, ditebak PNEUMONIA", "Alarm palsu: anak sehat dikira sakit."),
    "FN": ("False Negative", "Asli PNEUMONIA, ditebak NORMAL", "Paling berbahaya: anak sakit terlewat."),
}

EVAL_INTRO = [
    ("h1", "Cara membaca hasil"),
    ("p", "Setiap foto test diberi skor 0–1 oleh model. Skor ≥ threshold disebut PNEUMONIA, di bawahnya NORMAL. "
          "Lalu tebakan dibandingkan dengan label asli dari dokter, dan setiap foto masuk ke salah satu dari 4 kotak."),
    ("b", "Klik salah satu kotak confusion matrix untuk arti kotak itu."),
    ("b", "Klik nama metrik di daftar untuk melihat kotak mana yang dipakai dan hitungannya."),
    ("f", "Threshold: PNEUMONIA jika p ≥ t", "threshold"),
    ("n", "Threshold dipilih dari data VALIDASI. Memilih threshold sambil melihat test sama dengan mengintip kunci jawaban."),
]

# =====================================================================================
# RUMUS: dibuka di jendela "Rumus" (tiap rumus jadi tab). tex = matplotlib mathtext.
# =====================================================================================
FORMULAS = {
    "grayscale": dict(
        judul="Grayscale",
        tex=[r"$Y = 0{,}299\,R + 0{,}587\,G + 0{,}114\,B$"],
        simbol=[("Y", "nilai terang hasil (0 hitam – 255 putih)"), ("R, G, B", "nilai merah, hijau, biru piksel asli (0–255)"),
                ("0,299 / 0,587 / 0,114", "bobot sesuai kepekaan mata; jumlahnya 1")],
        langkah=["Ambil nilai R, G, B satu piksel.", "Kalikan masing-masing dengan bobotnya.", "Jumlahkan, lalu bulatkan."],
        analogi="Mata manusia paling peka pada warna hijau, jadi hijau diberi bobot paling besar."),
    "clahe": dict(
        judul="CLAHE (Contrast Limited Adaptive Histogram Equalization)",
        tex=[r"$L = \mathrm{clip} \times \frac{N}{256}$",
             r"$h'(v) = \min(h(v),\,L) + \frac{E}{256}$",
             r"$T(v) = \mathrm{round}(255 \cdot \frac{C(v)}{N})$",
             r"$y = (1-a)(1-b)\,T_{11} + a(1-b)\,T_{21} + (1-a)\,b\,T_{12} + a\,b\,T_{22}$"],
        simbol=[("N", "jumlah piksel di satu kotak (foto dibagi 8×8 kotak)"), ("h(v)", "berapa piksel di kotak itu yang bernilai v"),
                ("clip", "clip limit (di aplikasi 2,0)"), ("L", "batas tinggi histogram"),
                ("E", "jumlah kelebihan yang dipotong, lalu dibagi rata ke 256 nilai"),
                ("C(v)", "CDF: jumlah piksel yang nilainya ≤ v"), ("T(v)", "nilai baru untuk piksel bernilai v"),
                ("a, b", "posisi piksel di antara pusat 4 kotak terdekat (0–1)")],
        langkah=["Bagi foto menjadi 8×8 kotak.", "Hitung histogram tiap kotak.",
                 "Potong histogram yang lebih tinggi dari L, bagi rata kelebihannya.",
                 "Hitung CDF, lalu ubah tiap nilai v menjadi T(v).",
                 "Haluskan hasil antar kotak dengan interpolasi bilinear."],
        analogi="Seperti meratakan antrean: nilai yang menumpuk di satu tempat disebar, sehingga perbedaan kecil jadi terlihat."),
    "padding": dict(
        judul="Padding persegi",
        tex=[r"$S = \max(W,\,H)$", r"$\mathrm{kiri} = \lfloor (S - W)/2 \rfloor \qquad \mathrm{atas} = \lfloor (S - H)/2 \rfloor$"],
        simbol=[("W, H", "lebar dan tinggi foto"), ("S", "sisi persegi hasil"), ("⌊ ⌋", "dibulatkan ke bawah")],
        langkah=["Cari sisi terpanjang S.", "Buat kanvas hitam S×S.", "Taruh foto di tengah kanvas."],
        analogi="Bingkai persegi untuk foto persegi panjang."),
    "resize": dict(
        judul="Resize INTER_AREA",
        tex=[r"$s = S\,/\,224$", r"$y(i,j) = \frac{1}{|B|}\sum_{(x,y) \in B(i,j)} I(x,y)$"],
        simbol=[("s", "faktor skala"), ("B(i,j)", "blok piksel asli yang diwakili piksel hasil (i, j)"),
                ("|B|", "banyak piksel di blok"), ("I(x,y)", "nilai piksel asli")],
        langkah=["Hitung s.", "Untuk tiap piksel hasil, ambil blok s×s di foto asli.", "Rata-ratakan isi blok."],
        analogi="Mozaik: beberapa keping digabung menjadi 1 keping dengan warna rata-rata."),
    "tigakanal": dict(
        judul="Tiga kanal (ubah bentuk)",
        tex=[r"$[x_R,\,x_G,\,x_B] = [x,\,x,\,x]$", r"$224 \times 224 \times 1 \;\rightarrow\; 224 \times 224 \times 3$"],
        simbol=[("x", "nilai abu-abu satu piksel (0–255)"), ("x_R, x_G, x_B", "nilai di kanal merah, hijau, biru")],
        langkah=["Ambil nilai abu-abu tiap piksel.", "Salin nilai yang sama ke 3 kanal.", "Nilai tidak diubah, hanya bentuknya."],
        analogi="Fotokopi satu lembar menjadi tiga lembar yang sama."),
    "normalisasi": dict(
        judul="Normalisasi (ubah nilai)",
        tex=[r"$x' = \frac{x}{127{,}5} - 1$"],
        simbol=[("x", "nilai piksel 0–255"), ("x′", "nilai setelah normalisasi (−1 … 1)"), ("127,5", "setengah dari 255")],
        langkah=["Bagi nilai piksel dengan 127,5.", "Kurangi 1.", "Dikerjakan untuk ketiga kanal; bentuk tetap 224×224×3."],
        analogi="0 → −1, 127,5 → 0, 255 → 1: hanya mengganti skala, gambarnya tetap sama."),
    "rotasi": dict(
        judul="Rotasi",
        tex=[r"$x' = \cos\theta\,(x - c_x) - \sin\theta\,(y - c_y) + c_x$",
             r"$y' = \sin\theta\,(x - c_x) + \cos\theta\,(y - c_y) + c_y$"],
        simbol=[("θ", "sudut putar"), ("(c_x, c_y)", "titik pusat foto"), ("(x, y) → (x′, y′)", "posisi piksel sebelum → sesudah")],
        langkah=["Geser titik supaya pusat foto di (0, 0).", "Putar dengan cos dan sin.", "Kembalikan ke posisi semula."],
        analogi="Memutar kertas dengan jari di tengahnya."),
    "zoom": dict(judul="Zoom", tex=[r"$p' = c + z\,(p - c)$"],
                 simbol=[("z", "faktor zoom (> 1 diperbesar, < 1 diperkecil)"), ("c", "pusat foto"), ("p", "posisi piksel")],
                 langkah=["Ukur jarak piksel ke pusat.", "Kalikan jaraknya dengan z."], analogi="Mendekatkan atau menjauhkan kamera."),
    "geser": dict(judul="Geser (translasi)", tex=[r"$p' = p + (t_x,\,t_y)$"],
                  simbol=[("t_x, t_y", "jarak geser ke samping dan ke atas/bawah (piksel)")],
                  langkah=["Tambahkan t_x ke posisi x dan t_y ke posisi y."], analogi="Anak tidak selalu berdiri tepat di tengah."),
    "kecerahan": dict(judul="Kecerahan", tex=[r"$v' = v + \delta \cdot 255$"],
                      simbol=[("v", "nilai piksel"), ("δ", "perubahan kecerahan (mis. 0,05 = +5%)")],
                      langkah=["Tambahkan δ × 255 ke semua piksel.", "Batasi ke 0–255."], analogi="Mesin rontgen berbeda menghasilkan terang berbeda."),
    "kontras": dict(judul="Kontras", tex=[r"$v' = (v - \mu)\,k + \mu$"],
                    simbol=[("μ", "rata-rata nilai foto"), ("k", "faktor kontras (> 1 lebih tajam)")],
                    langkah=["Kurangi rata-rata.", "Kalikan dengan k.", "Tambahkan rata-rata kembali."],
                    analogi="Yang gelap makin gelap, yang terang makin terang, di sekitar rata-ratanya."),
    "split": dict(
        judul="Bagi data per pasien (StratifiedGroupKFold)",
        tex=[r"$\mathrm{pasien(latih)} \cap \mathrm{pasien(test)} = \emptyset$",
             r"$\frac{n_{pneumonia}}{n}\ \mathrm{di\ tiap\ kelompok} \approx \frac{n_{pneumonia}}{n}\ \mathrm{seluruh\ data}$"],
        simbol=[("∩", "irisan: pasien yang ada di dua kelompok"), ("∅", "himpunan kosong (tidak ada)"),
                ("group", "ID pasien dari nama file"), ("stratified", "proporsi kelas dijaga mirip")],
        langkah=["Baca ID pasien dari nama file.", "Kelompokkan semua foto per pasien.",
                 "Bagikan PASIEN (bukan foto) ke latih / validasi / test.", "Cek irisan pasien antar kelompok = 0."],
        analogi="Satu keluarga duduk di satu meja; tidak boleh dipisah ke dua meja."),
    "class_weight": dict(
        judul="Bobot kelas (class weight)",
        tex=[r"$w_k = \frac{n}{2\,n_k}$"],
        simbol=[("n", "jumlah foto latih"), ("n_k", "jumlah foto latih di kelas k"), ("w_k", "pengali loss untuk kelas k")],
        langkah=["Hitung jumlah foto tiap kelas.", "Kelas yang sedikit mendapat bobot lebih besar.",
                 "Saat latihan, kesalahan pada kelas itu dihitung lebih berat."],
        analogi="Soal yang jarang muncul diberi nilai lebih besar supaya tetap dipelajari."),
    "bce": dict(
        judul="Loss: binary cross-entropy",
        tex=[r"$L = -[\,y'\,\log p + (1 - y')\,\log(1 - p)\,]$"],
        simbol=[("p", "skor model (0–1)"), ("y′", "jawaban (setelah label smoothing)"), ("L", "besar kesalahan; makin kecil makin baik")],
        langkah=["Model memberi skor p.", "Kalau jawabannya 1, loss = −log p; kalau 0, loss = −log(1 − p).",
                 "Rata-ratakan untuk 1 batch."],
        analogi="Yakin tapi salah dihukum sangat besar; ragu-ragu dihukum sedang."),
    "label_smoothing": dict(
        judul="Label smoothing",
        tex=[r"$y' = y\,(1 - \varepsilon) + \varepsilon / 2$"],
        simbol=[("y", "jawaban asli (0 atau 1)"), ("ε", "besar pelunakan (di aplikasi 0,05)")],
        langkah=["1 menjadi 0,975 dan 0 menjadi 0,025 (untuk ε = 0,05)."],
        analogi="Model diajari untuk tidak 100% yakin, sehingga skornya lebih jujur."),
    "conv": dict(
        judul="Konvolusi (filter)",
        tex=[r"$y(i,j) = \sum_{u,v,c} w(u,v,c)\;x(i+u,\,j+v,\,c) + b$"],
        simbol=[("x", "nilai piksel / peta sebelumnya"), ("w", "bobot filter (mis. 3×3)"), ("b", "bias"),
                ("y(i,j)", "hasil di posisi (i, j)")],
        langkah=["Letakkan filter 3×3 di pojok foto.", "Kalikan tiap angka filter dengan piksel di bawahnya, lalu jumlahkan.",
                 "Geser filter ke posisi berikutnya, ulangi."],
        analogi="Seperti kaca pembesar kecil yang digeser ke seluruh foto untuk mencari pola tertentu."),
    "relu6": dict(judul="ReLU6", tex=[r"$\mathrm{ReLU6}(x) = \min(\max(0,\,x),\,6)$"],
                  simbol=[("x", "nilai masukan")], langkah=["Nilai negatif menjadi 0.", "Nilai di atas 6 dibatasi 6."],
                  analogi="Hanya sinyal positif yang diteruskan, dan tidak boleh terlalu besar."),
    "depthwise": dict(
        judul="Depthwise separable convolution",
        tex=[r"$\frac{D_K^2\,M\,D_F^2 + M\,N\,D_F^2}{D_K^2\,M\,N\,D_F^2} = \frac{1}{N} + \frac{1}{D_K^2} \approx \frac{1}{9}$"],
        simbol=[("D_K", "ukuran filter (3)"), ("M, N", "kanal masuk dan keluar"), ("D_F", "ukuran peta")],
        langkah=["Depthwise: tiap kanal disaring sendiri dengan filter 3×3.", "Pointwise 1×1: hasilnya digabung antar kanal.",
                 "Hitungannya ±8–9× lebih sedikit daripada konvolusi biasa."],
        analogi="Daripada satu orang mengerjakan semua, pekerjaan dibagi dua tahap yang lebih ringan."),
    "gap": dict(judul="Global Average Pooling", tex=[r"$f_k = \frac{1}{7 \times 7}\sum_{i,j} A^k_{ij}$"],
                simbol=[("A^k", "peta ciri ke-k (7×7)"), ("f_k", "satu angka ringkasan peta k"), ("k", "1 … 1.280")],
                langkah=["Jumlahkan 49 angka di satu peta.", "Bagi 49.", "Ulangi untuk 1.280 peta."],
                analogi="Nilai rata-rata satu kelas: 49 nilai diringkas jadi 1."),
    "dropout": dict(judul="Dropout", tex=[r"$\tilde{f}_k = \frac{m_k\,f_k}{1 - r}, \quad m_k \in \{0, 1\}$"],
                    simbol=[("r", "porsi yang dimatikan (0,2)"), ("m_k", "0 = dimatikan, 1 = dipakai (acak)")],
                    langkah=["Saat latihan, ±20% angka dibuat 0 secara acak.", "Sisanya diperbesar sedikit (÷ 0,8).",
                             "Saat tes, tidak ada yang dimatikan."],
                    analogi="Latihan tim dengan sebagian pemain diistirahatkan, supaya tim tidak bergantung pada satu orang."),
    "dense": dict(judul="Dense (lapisan penuh)", tex=[r"$z = \sum_{k=1}^{1280} w_k\,f_k + b$"],
                  simbol=[("f_k", "angka ciri ke-k"), ("w_k", "bobot ciri ke-k (dilatih)"), ("b", "bias"), ("z", "skor mentah (logit)")],
                  langkah=["Kalikan tiap ciri dengan bobotnya.", "Jumlahkan semuanya, tambah bias."],
                  analogi="Seperti nilai rapor: tiap mata pelajaran punya bobot, lalu dijumlahkan."),
    "sigmoid": dict(judul="Sigmoid", tex=[r"$p = \frac{1}{1 + e^{-z}}$"],
                    simbol=[("z", "skor mentah dari Dense"), ("p", "skor 0–1")],
                    langkah=["Masukkan z ke rumus.", "z = 0 → 0,5; z = 2 → 0,88; z = −2 → 0,12."],
                    analogi="Mengubah angka bebas menjadi skala 0–1."),
    "threshold": dict(judul="Threshold", tex=[r"$\hat{y} = 1\ (\mathrm{pneumonia})\ \ \mathrm{jika}\ \ p \geq t$"],
                      simbol=[("p", "skor model"), ("t", "threshold, batas keputusan"), ("ŷ", "tebakan akhir")],
                      langkah=["Bandingkan skor dengan t.", "Naikkan t → alarm palsu berkurang, tetapi lebih banyak yang terlewat."],
                      analogi="Seperti nilai kelulusan: batas dinaikkan, yang lulus makin sedikit."),
    "akurasi": dict(judul="Akurasi", tex=[r"$\mathrm{Akurasi} = \frac{TP + TN}{TP + TN + FP + FN}$"],
                    simbol=[("TP, TN", "tebakan benar"), ("FP, FN", "tebakan salah")], langkah=["Jumlah benar dibagi jumlah semua foto."],
                    analogi="Nilai ujian: benar berapa dari semua soal."),
    "sens": dict(judul="Sensitivitas (recall)", tex=[r"$\mathrm{Sensitivitas} = \frac{TP}{TP + FN}$"],
                 simbol=[("TP", "pneumonia yang ditemukan"), ("FN", "pneumonia yang terlewat")],
                 langkah=["Hanya melihat anak yang benar-benar pneumonia.", "Berapa persen yang ditemukan model?"],
                 analogi="Alarm kebakaran: dari semua kebakaran, berapa yang membuat alarm berbunyi."),
    "spes": dict(judul="Spesifisitas", tex=[r"$\mathrm{Spesifisitas} = \frac{TN}{TN + FP}$"],
                 simbol=[("TN", "normal yang dinyatakan normal"), ("FP", "normal yang dikira pneumonia")],
                 langkah=["Hanya melihat anak yang benar-benar normal.", "Berapa persen yang dinyatakan normal?"],
                 analogi="Dari semua hari tanpa kebakaran, berapa yang alarmnya diam."),
    "presisi": dict(judul="Presisi (PPV)", tex=[r"$\mathrm{Presisi} = \frac{TP}{TP + FP}$"],
                    simbol=[("TP", "tebakan pneumonia yang benar"), ("FP", "tebakan pneumonia yang salah")],
                    langkah=["Hanya melihat foto yang ditebak pneumonia.", "Berapa persen yang benar?"],
                    analogi="Dari semua alarm yang berbunyi, berapa yang memang kebakaran."),
    "npv": dict(judul="NPV", tex=[r"$\mathrm{NPV} = \frac{TN}{TN + FN}$"],
                simbol=[("TN", "tebakan normal yang benar"), ("FN", "tebakan normal yang salah")],
                langkah=["Hanya melihat foto yang ditebak normal.", "Berapa persen yang benar?"], analogi="Seberapa aman kalau alarm diam."),
    "f1": dict(judul="F1-score", tex=[r"$F1 = \frac{2\,P\,R}{P + R} = \frac{2\,TP}{2\,TP + FP + FN}$"],
               simbol=[("P", "presisi"), ("R", "sensitivitas (recall)")], langkah=["Rata-rata harmonik presisi dan sensitivitas."],
               analogi="Tinggi hanya kalau keduanya tinggi."),
    "balanced": dict(judul="Balanced accuracy", tex=[r"$\frac{\mathrm{Sensitivitas} + \mathrm{Spesifisitas}}{2}$"],
                     simbol=[], langkah=["Rata-rata sederhana dari keduanya."], analogi="Adil untuk data yang tidak seimbang."),
    "youden": dict(judul="Indeks Youden", tex=[r"$J(t) = \mathrm{Sens}(t) + \mathrm{Spes}(t) - 1$"],
                   simbol=[("t", "threshold yang dicoba")], langkah=["Coba semua threshold di data validasi.", "Pilih t dengan J terbesar."],
                   analogi="Mencari titik paling seimbang antara menemukan yang sakit dan mengenali yang sehat."),
    "auc": dict(judul="AUC-ROC", tex=[r"$\mathrm{AUC} = P(\,p_{pneumonia} > p_{normal}\,)$"],
                simbol=[("p_pneumonia", "skor foto pneumonia acak"), ("p_normal", "skor foto normal acak")],
                langkah=["Gambar kurva ROC: sensitivitas vs (1 − spesifisitas) untuk semua threshold.", "AUC = luas di bawah kurva."],
                analogi="0,5 = tebak koin; 1 = selalu bisa membedakan."),
    "tta": dict(judul="TTA (test-time augmentation)", tex=[r"$p = \frac{p_{asli} + p_{zoom\ in} + p_{zoom\ out}}{3}$"],
                simbol=[], langkah=["Foto dilihat 3 kali (asli, diperbesar 8%, diperkecil 8%).", "Skornya dirata-rata."],
                analogi="Minta pendapat 3 kali dari sudut sedikit berbeda."),
    "gradcam": dict(
        judul="Grad-CAM",
        tex=[r"$\alpha_k = \frac{1}{49}\sum_{i,j} \frac{\partial z}{\partial A^k_{ij}}$",
             r"$L_{\mathrm{GradCAM}} = \mathrm{ReLU}(\sum_k \alpha_k\,A^k)$"],
        simbol=[("A^k", "peta ciri ke-k dari lapisan out_relu (7×7)"), ("∂z/∂A", "seberapa besar skor berubah bila peta berubah"),
                ("α_k", "pentingnya peta k"), ("L", "heatmap 7×7, lalu diperbesar ke ukuran foto")],
        langkah=["Ambil 1.280 peta ciri terakhir.", "Hitung pentingnya tiap peta (rata-rata gradien).",
                 "Jumlahkan peta × pentingnya; ambil yang positif.", "Perbesar dan tumpuk di atas foto (merah = paling berpengaruh)."],
        analogi="Model diminta menunjuk bagian foto yang membuatnya memutuskan, seperti murid menandai jawabannya dengan stabilo."),
}
