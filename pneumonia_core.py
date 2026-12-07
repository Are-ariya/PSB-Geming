"""
pneumonia_core.py
Logika inti (tanpa tampilan) untuk aplikasi Deteksi Pneumonia.
Dipisah dari tampilan agar setiap tahap mudah dipahami dan diuji.

Langkah:
  1. Muat dataset          -> scan_dataset()
  2. Eksplorasi data (EDA) -> count_table(), sample_image_sizes()
  3. Bagi data             -> split_data(), leakage_report()
  4. Preprocessing         -> load_image(), make_dataset()
  5. Bangun model          -> build_model()
  6. Latih model           -> (di aplikasi, memakai model.fit)
  7. Evaluasi + Grad-CAM   -> compute_metrics(), choose_threshold(), grad_cam()
"""
import os
import re
import json
import numpy as np
import pandas as pd
from PIL import Image

IMG_SIZE = 224
CLASSES = ["NORMAL", "PNEUMONIA"]          # 0 = NORMAL, 1 = PNEUMONIA
IMG_EXT = (".jpeg", ".jpg", ".png")

try:
    import cv2                              # dipakai untuk CLAHE dan resize anti-aliasing
    HAS_CV2 = True
except Exception:                           # aplikasi tetap jalan tanpa OpenCV (CLAHE dimatikan)
    cv2 = None
    HAS_CV2 = False

_tf = None


def tf_module():
    """Impor TensorFlow hanya saat dibutuhkan (impor TF lambat)."""
    global _tf
    if _tf is None:
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        import tensorflow as tf
        _tf = tf
    return _tf


# ---------------------------------------------------------------------------
# LANGKAH 1 - MUAT DATASET
# ---------------------------------------------------------------------------
def find_dataset_root(folder, max_depth=3):
    """Cari folder yang berisi subfolder train dan test (huruf besar/kecil bebas).
    Dataset Kaggle sering bersarang, misalnya X/chest_xray/train/..."""
    folder = os.path.abspath(folder)
    for depth in range(max_depth + 1):
        for root, dirs, _ in os.walk(folder):
            if root[len(folder):].count(os.sep) != depth:
                continue
            lower = {d.lower(): d for d in dirs}
            if "train" in lower and "test" in lower and "__macosx" not in root.lower():
                return root
    return None


def patient_id(filename):
    """Ambil ID pasien dari nama file Kermany.
    person1_bacteria_1.jpeg  -> person1
    IM-0115-0001.jpeg        -> IM-0115
    NORMAL2-IM-0381-0001.jpeg-> NORMAL2-IM-0381
    Satu pasien bisa punya beberapa foto, jadi ID ini dipakai untuk membagi data per pasien."""
    base = os.path.splitext(os.path.basename(filename))[0]
    m = re.match(r"(person\d+)_", base, re.IGNORECASE)
    if m:
        return m.group(1).lower()
    m = re.match(r"((?:NORMAL2-)?IM-\d+)", base, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    return base


def scan_dataset(folder):
    """Kembalikan (root, DataFrame) berisi path, split, label, y, pasien."""
    root = find_dataset_root(folder)
    if root is None:
        raise FileNotFoundError(
            "Tidak menemukan subfolder 'train' dan 'test' di dalam:\n" + folder +
            "\n\nStruktur yang diharapkan:\n  X/train/NORMAL, X/train/PNEUMONIA,\n"
            "  X/val/NORMAL, X/val/PNEUMONIA (boleh tidak ada),\n  X/test/NORMAL, X/test/PNEUMONIA")
    rows = []
    for split_dir in os.listdir(root):
        split = split_dir.lower()
        if split not in ("train", "val", "test"):
            continue
        for cls_dir in os.listdir(os.path.join(root, split_dir)):
            label = cls_dir.upper()
            if label not in CLASSES:
                continue
            full = os.path.join(root, split_dir, cls_dir)
            for f in os.listdir(full):
                if f.lower().endswith(IMG_EXT) and not f.startswith("."):
                    rows.append({"path": os.path.join(full, f), "split": split, "label": label,
                                 "y": CLASSES.index(label), "pasien": patient_id(f)})
    if not rows:
        raise FileNotFoundError("Folder ditemukan, tetapi tidak ada gambar NORMAL/PNEUMONIA di dalamnya.")
    df = pd.DataFrame(rows).sort_values(["split", "label", "path"]).reset_index(drop=True)
    return root, df


# ---------------------------------------------------------------------------
# LANGKAH 2 - EKSPLORASI DATA
# ---------------------------------------------------------------------------
def count_table(df, col="split"):
    t = pd.crosstab(df[col], df["label"]).reindex(columns=CLASSES, fill_value=0)
    t["Total"] = t.sum(axis=1)
    return t


def sample_image_sizes(df, n=300, seed=0):
    """Baca ukuran (lebar, tinggi) sebagian gambar. Hanya membaca header, jadi cepat."""
    sub = df.sample(min(n, len(df)), random_state=seed)
    sizes = []
    for p in sub["path"]:
        try:
            with Image.open(p) as im:
                sizes.append(im.size)
        except Exception:
            pass
    return np.array(sizes)


# ---------------------------------------------------------------------------
# LANGKAH 3 - BAGI DATA
# ---------------------------------------------------------------------------
def split_data(df, val_frac=0.15, per_patient=True, seed=42):
    """Gabung folder train + val, lalu bagi menjadi latih dan validasi.
    Folder test TIDAK disentuh (dipakai sekali di akhir).
    per_patient=True : semua foto satu pasien masuk ke bagian yang sama (mencegah kebocoran data).
    per_patient=False: dibagi per gambar, terstratifikasi (seperti notebook awal)."""
    from sklearn.model_selection import train_test_split, StratifiedGroupKFold
    pool = df[df["split"].isin(["train", "val"])].reset_index(drop=True)
    test = df[df["split"] == "test"].reset_index(drop=True)
    if per_patient:
        n_splits = max(2, int(round(1.0 / val_frac)))
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        tr_idx, va_idx = next(sgkf.split(pool, pool["y"], groups=pool["pasien"]))
        train, val = pool.iloc[tr_idx], pool.iloc[va_idx]
    else:
        train, val = train_test_split(pool, test_size=val_frac, stratify=pool["y"], random_state=seed)
    return train.reset_index(drop=True), val.reset_index(drop=True), test


SPLIT_MODES = {
    "semua": "Per pasien, bagi ulang SEMUA data (latih/validasi/test) - tidak ada pasien di dua bagian",
    "pasien": "Per pasien untuk latih/validasi, test = folder test asli Kaggle",
    "gambar": "Per gambar (hanya untuk perbandingan, berisiko bocor)",
}


def split_all_by_patient(df, val_frac=0.15, test_frac=0.10, seed=42):
    """Gabung SEMUA folder (train+val+test), lalu bagi per pasien menjadi latih / validasi / test.
    Semua foto satu ID pasien masuk ke SATU bagian saja, sehingga kebocoran latih-test juga 0.
    Pembagian terstratifikasi (proporsi NORMAL:PNEUMONIA dijaga mirip) dengan StratifiedGroupKFold."""
    from sklearn.model_selection import StratifiedGroupKFold
    pool = df.reset_index(drop=True)
    n_test = max(2, int(round(1.0 / test_frac)))
    sg1 = StratifiedGroupKFold(n_splits=n_test, shuffle=True, random_state=seed)
    rest_idx, te_idx = next(sg1.split(pool, pool["y"], groups=pool["pasien"]))
    rest, test = pool.iloc[rest_idx].reset_index(drop=True), pool.iloc[te_idx]
    vf_rel = val_frac / max(1e-6, 1.0 - test_frac)
    n_val = max(2, int(round(1.0 / vf_rel)))
    sg2 = StratifiedGroupKFold(n_splits=n_val, shuffle=True, random_state=seed)
    tr_idx, va_idx = next(sg2.split(rest, rest["y"], groups=rest["pasien"]))
    return (rest.iloc[tr_idx].reset_index(drop=True), rest.iloc[va_idx].reset_index(drop=True),
            test.reset_index(drop=True))


def split_by_mode(df, mode="semua", val_frac=0.15, test_frac=0.10, seed=42):
    """Pilih cara bagi data: 'semua' | 'pasien' | 'gambar' (lihat SPLIT_MODES)."""
    if mode == "semua":
        return split_all_by_patient(df, val_frac, test_frac, seed)
    return split_data(df, val_frac, per_patient=(mode == "pasien"), seed=seed)


def image_stats(a):
    """Ringkasan angka 1 gambar untuk validasi sebelum-sesudah tiap tahap."""
    a = np.asarray(a)
    shape = "×".join(str(s) for s in (a.shape[1], a.shape[0]) + tuple(a.shape[2:]))
    return {"ukuran": shape, "min": float(a.min()), "maks": float(a.max()),
            "rata2": float(a.mean()), "std": float(a.std())}


def one_per_patient(df, how="pertama", seed=42, per_group=True):
    """Sisakan 1 foto per pasien.
    Pasien dihitung terpisah di kelompok (train+val) dan di test, karena folder test tidak boleh dicampur.
    how="pertama": foto dengan nomor terkecil di nama file; how="acak": dipilih acak (seed tetap).
    Kembalikan (df_baru, ringkasan) dengan ringkasan = jumlah gambar & pasien sebelum/sesudah."""
    d = df.copy()
    # per_group=True : pasien dihitung terpisah di (train+val) dan test (folder test Kaggle dipertahankan)
    # per_group=False: pasien dihitung di SELURUH dataset -> benar-benar 1 foto per ID pasien
    d["_grup"] = np.where(d["split"] == "test", "test", "latih") if per_group else "semua"
    d["_no"] = d["path"].map(lambda p: int((re.findall(r"\d+", os.path.basename(p)) or ["0"])[-1]))
    if how == "acak":
        d = d.sample(frac=1.0, random_state=seed)
    else:
        d = d.sort_values(["_grup", "label", "pasien", "_no"])
    out = d.drop_duplicates(subset=["_grup", "pasien"] if not per_group else ["_grup", "label", "pasien"],
                            keep="first")
    out = out.drop(columns=["_grup", "_no"]).sort_values(["split", "label", "path"]).reset_index(drop=True)
    ringkas = {"gambar_sebelum": len(df), "gambar_sesudah": len(out),
               "pasien": int(out["pasien"].nunique())}
    return out, ringkas


def leakage_report(train, val, test):
    """Hitung pasien yang muncul di lebih dari satu bagian data."""
    a, b, c = set(train["pasien"]), set(val["pasien"]), set(test["pasien"])
    return {"latih_validasi": len(a & b), "latih_test": len(a & c), "validasi_test": len(b & c)}


def class_weights(y):
    """Bobot kelas 'balanced': n_total / (2 * n_kelas). Kelas yang lebih sedikit mendapat bobot lebih besar."""
    y = np.asarray(y)
    n = len(y)
    return {k: float(n / (2.0 * max(1, np.sum(y == k)))) for k in (0, 1)}


# ---------------------------------------------------------------------------
# LANGKAH 4 - PREPROCESSING
# ---------------------------------------------------------------------------
def apply_clahe(gray_uint8, clip=2.0, tile=8):
    """CLAHE: menaikkan kontras lokal per blok kecil agar bercak samar lebih jelas."""
    if not HAS_CV2:
        return gray_uint8
    c = cv2.createCLAHE(clipLimit=float(clip), tileGridSize=(int(tile), int(tile)))
    return c.apply(gray_uint8)


def pad_to_square(gray):
    """Tambah tepi hitam agar gambar persegi TANPA memipihkan anatomi.
    Foto Kermany tidak persegi; resize langsung ke 224x224 membuat paru tampak lebih gemuk/kurus."""
    h, w = gray.shape
    m = max(h, w)
    out = np.zeros((m, m), dtype=gray.dtype)
    top, left = (m - h) // 2, (m - w) // 2
    out[top:top + h, left:left + w] = gray
    return out


def load_image(path, clahe=False, clip=2.0, size=IMG_SIZE, return_steps=False, pad_square=False):
    """Baca 1 gambar -> grayscale -> (CLAHE) -> (padding persegi) -> resize -> 3 channel, uint8 0..255.
    Normalisasi dilakukan DI DALAM model (layer pertama), sehingga gambar dari aplikasi
    dan dari data latih pasti diproses sama."""
    with Image.open(path) as im:
        gray = np.array(im.convert("L"))          # Y = 0,299 R + 0,587 G + 0,114 B (ITU-R 601)
        if return_steps:
            rgb0 = np.array(im.convert("RGB"))
            mode0 = im.mode
    steps = {"asli": gray}
    if return_steps:
        steps["rgb"] = rgb0
        steps["mode_asli"] = mode0
        steps["grayscale"] = gray
    if clahe:
        gray = apply_clahe(gray, clip)
        steps["clahe"] = gray
    if pad_square:
        gray = pad_to_square(gray)
        steps["padding"] = gray
    if HAS_CV2:   # INTER_AREA = rata-rata area, mengurangi aliasing saat memperkecil
        small = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    else:
        small = np.array(Image.fromarray(gray).resize((size, size), Image.LANCZOS))
    steps["resize"] = small
    rgb = np.repeat(small[:, :, None], 3, axis=2).astype(np.uint8)
    if return_steps:
        return rgb, steps
    return rgb


def _image_ds(frame, clahe, clip, size, pad_square):
    """path -> (gambar uint8 ukuran size x size x 3, label)."""
    tf = tf_module()
    paths = frame["path"].values.astype(str)
    labels = frame["y"].values.astype("float32")
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))

    def _py_load(p):
        return load_image(p.decode("utf-8"), clahe=clahe, clip=clip, size=size, pad_square=pad_square)

    def _load(p, y):
        img = tf.numpy_function(_py_load, [p], tf.uint8)
        img.set_shape((size, size, 3))
        return img, y

    return ds.map(_load, num_parallel_calls=tf.data.AUTOTUNE)


def make_dataset(frame, clahe=False, clip=2.0, batch=32, shuffle=False, cache=True, seed=42,
                 size=IMG_SIZE, pad_square=False):
    """Bangun tf.data: path -> gambar uint8 -> (cache di RAM) -> float32 -> batch."""
    tf = tf_module()
    ds = _image_ds(frame, clahe, clip, size, pad_square)
    if cache:
        ds = ds.cache()                      # simpan uint8 di RAM, epoch berikutnya jauh lebih cepat
    if shuffle:
        ds = ds.shuffle(len(frame), seed=seed, reshuffle_each_iteration=True)
    ds = ds.map(lambda x, y: (tf.cast(x, tf.float32), y), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch).prefetch(tf.data.AUTOTUNE)


def make_balanced_dataset(frame, clahe=False, clip=2.0, batch=32, cache=True, seed=42,
                          size=IMG_SIZE, pad_square=False):
    """OVERSAMPLING SEIMBANG: setiap batch berisi kira-kira 50% NORMAL dan 50% PNEUMONIA.
    Foto NORMAL (lebih sedikit) diulang lebih sering; augmentasi di dalam model membuat
    ulangannya tidak persis sama. Dipakai SEBAGAI PENGGANTI class weight (jangan keduanya).
    Kembalikan (dataset, steps_per_epoch)."""
    tf = tf_module()
    parts = []
    for k in (0, 1):
        sub = frame[frame["y"] == k]
        d = _image_ds(sub, clahe, clip, size, pad_square)
        if cache:
            d = d.cache()
        parts.append(d.shuffle(len(sub), seed=seed + k, reshuffle_each_iteration=True).repeat())
    ds = tf.data.Dataset.sample_from_datasets(parts, weights=[0.5, 0.5], seed=seed)
    ds = ds.map(lambda x, y: (tf.cast(x, tf.float32), y), num_parallel_calls=tf.data.AUTOTUNE)
    steps = int(np.ceil(len(frame) / batch))
    return ds.batch(batch).prefetch(tf.data.AUTOTUNE), steps


def predict_scores(model, frame, meta, batch=32, tta=False):
    """Skor pneumonia untuk setiap gambar.
    tta=True (Test-Time Augmentation): rata-rata skor dari 3 versi gambar
    (asli, sedikit diperbesar, sedikit diperkecil). Biasanya membuat skor lebih stabil
    dan menaikkan AUC sedikit. Tanpa flip, karena anatomi kiri-kanan harus dijaga."""
    tf = tf_module()
    size = int(meta.get("img_size", IMG_SIZE))
    ds = make_dataset(frame, meta.get("clahe", False), meta.get("clip", 2.0), batch, cache=False,
                      size=size, pad_square=meta.get("pad_square", False))
    if not tta:
        return model.predict(ds, verbose=0).ravel()
    out = []
    pad = int(round(size * 0.04))
    for x, _ in ds:
        p1 = model(x, training=False)
        x2 = tf.image.resize(tf.image.central_crop(x, 0.92), (size, size))           # diperbesar 8%
        p2 = model(x2, training=False)
        x3 = tf.image.pad_to_bounding_box(x, pad, pad, size + 2 * pad, size + 2 * pad)
        x3 = tf.image.resize(x3, (size, size))                                        # diperkecil 8%
        p3 = model(x3, training=False)
        out.append(((p1 + p2 + p3) / 3.0).numpy().ravel())
    return np.concatenate(out) if out else np.array([])

# ---------------------------------------------------------------------------
# LANGKAH 5 - BANGUN MODEL (TRANSFER LEARNING)
# ---------------------------------------------------------------------------
BACKBONES = {
    # nama: (konstruktor, nama layer konvolusi terakhir untuk Grad-CAM, keterangan)
    "MobileNetV2": ("MobileNetV2", "out_relu", "Ringan (~2,3 juta parameter), dirancang untuk HP"),
    "EfficientNetB0": ("EfficientNetB0", "top_activation", "Menyeimbangkan kedalaman, lebar, resolusi (~4 juta)"),
    "ResNet50": ("ResNet50", "conv5_block3_out", "Skip connection, model besar (~23,6 juta)"),
}


def _normalization_layer(name, keras):
    """Normalisasi sesuai cara model dilatih di ImageNet."""
    if name == "MobileNetV2":
        return keras.layers.Rescaling(1.0 / 127.5, offset=-1.0, name="normalisasi")      # 0..255 -> -1..1
    if name == "ResNet50":
        # gaya 'caffe': kurangi rata-rata ImageNet per channel (urutan BGR; channel kita identik/abu-abu)
        return keras.layers.Normalization(mean=[103.939, 116.779, 123.68], variance=[1.0, 1.0, 1.0],
                                          name="normalisasi")
    return keras.layers.Rescaling(1.0, name="normalisasi")   # EfficientNet sudah punya normalisasi sendiri


def build_model(backbone="MobileNetV2", fine_tune_layers=0, dropout=0.2,
                rot_deg=10, zoom_pct=10, shift_pct=5, weights="imagenet",
                size=IMG_SIZE, bc_pct=10):
    """Input 224x224x3 (0..255) -> augmentasi -> normalisasi -> backbone pretrained
    -> GlobalAveragePooling -> Dropout -> Dense(1) logit -> sigmoid."""
    tf = tf_module()
    keras = tf.keras
    ctor_name, conv_layer, _ = BACKBONES[backbone]
    inp = keras.Input((size, size, 3), name="gambar")
    x = keras.layers.RandomRotation(rot_deg / 360.0, fill_mode="constant", name="aug_rotasi")(inp)
    x = keras.layers.RandomZoom(zoom_pct / 100.0, fill_mode="constant", name="aug_zoom")(x)
    x = keras.layers.RandomTranslation(shift_pct / 100.0, shift_pct / 100.0, fill_mode="constant",
                                       name="aug_geser")(x)
    if bc_pct > 0:
        # variasi kecerahan & kontras: foto rontgen dari alat/pengaturan berbeda punya terang-gelap berbeda
        x = keras.layers.RandomBrightness(bc_pct / 100.0, value_range=(0, 255), name="aug_kecerahan")(x)
        x = keras.layers.RandomContrast(bc_pct / 100.0, name="aug_kontras")(x)
    x = _normalization_layer(backbone, keras)(x)
    ctor = getattr(keras.applications, ctor_name)
    base = ctor(include_top=False, weights=weights, input_tensor=x)
    set_trainable(base, fine_tune_layers)
    feat = keras.layers.GlobalAveragePooling2D(name="gap")(base.output)
    feat = keras.layers.Dropout(dropout, name="dropout")(feat)
    logit = keras.layers.Dense(1, name="logit")(feat)
    out = keras.layers.Activation("sigmoid", name="skor")(logit)
    model = keras.Model(inp, out, name=f"pneumonia_{backbone}")
    meta = {"backbone": backbone, "conv_layer": conv_layer, "img_size": int(size),
            "backbone_layers": [l.name for l in base.layers]}
    return model, meta


def set_trainable(base_or_layers, n_last):
    """n_last = 0  -> semua lapisan backbone dibekukan (feature extraction).
    n_last > 0  -> n lapisan terakhir dibuka (fine-tuning). BatchNorm tetap dibekukan
    agar statistiknya tidak rusak oleh batch kecil."""
    tf = tf_module()
    layers = base_or_layers.layers if hasattr(base_or_layers, "layers") else base_or_layers
    layers = [l for l in layers if not l.name.startswith(("aug_", "normalisasi", "gambar"))]
    for l in layers:
        l.trainable = False
    if n_last > 0:
        for l in layers[-n_last:]:
            if not isinstance(l, tf.keras.layers.BatchNormalization):
                l.trainable = True


def backbone_layers_of(model, meta):
    names = set(meta.get("backbone_layers", []))
    return [l for l in model.layers if l.name in names]


def count_params(model):
    tf = tf_module()
    tr = int(sum(np.prod(w.shape) for w in model.trainable_weights))
    nt = int(sum(np.prod(w.shape) for w in model.non_trainable_weights))
    return tr, nt


def save_meta(path, meta):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)


def load_meta(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# LANGKAH 7 - EVALUASI
# ---------------------------------------------------------------------------
def confusion(y_true, prob, thr=0.5):
    y_true = np.asarray(y_true).astype(int)
    pred = (np.asarray(prob) >= thr).astype(int)
    tp = int(np.sum((pred == 1) & (y_true == 1)))
    tn = int(np.sum((pred == 0) & (y_true == 0)))
    fp = int(np.sum((pred == 1) & (y_true == 0)))
    fn = int(np.sum((pred == 0) & (y_true == 1)))
    return tp, tn, fp, fn


def _div(a, b):
    return float(a) / b if b else 0.0


def compute_metrics(y_true, prob, thr=0.5):
    from sklearn.metrics import roc_auc_score
    tp, tn, fp, fn = confusion(y_true, prob, thr)
    sens, spec = _div(tp, tp + fn), _div(tn, tn + fp)
    prec, npv = _div(tp, tp + fp), _div(tn, tn + fn)
    f1 = _div(2 * prec * sens, prec + sens)
    try:
        auc = float(roc_auc_score(y_true, prob))
    except ValueError:
        auc = float("nan")
    return {"threshold": thr, "TP": tp, "TN": tn, "FP": fp, "FN": fn,
            "akurasi": _div(tp + tn, tp + tn + fp + fn), "sensitivitas": sens, "spesifisitas": spec,
            "presisi": prec, "NPV": npv, "F1": f1, "balanced_accuracy": (sens + spec) / 2, "AUC": auc}


def choose_threshold(y_val, prob_val, method="youden", min_sens=0.95):
    """Pilih threshold memakai DATA VALIDASI (bukan test).
    youden  : maksimalkan sensitivitas + spesifisitas - 1
    min_sens: spesifisitas tertinggi yang sensitivitasnya masih >= min_sens"""
    from sklearn.metrics import roc_curve
    fpr, tpr, thr = roc_curve(y_val, prob_val)
    thr = np.clip(thr, 0.0, 1.0)
    if method == "youden":
        i = int(np.argmax(tpr - fpr))
        return float(thr[i])
    ok = np.where(tpr >= min_sens)[0]
    if len(ok) == 0:
        return 0.5
    i = ok[np.argmin(fpr[ok])]
    return float(thr[i])


# ---------------------------------------------------------------------------
# LANGKAH 7 - GRAD-CAM
# ---------------------------------------------------------------------------
_grad_cache = {}


def grad_cam(model, meta, img_uint8, target="auto", thr=0.5, layer=None):
    """Hitung heatmap Grad-CAM (224x224, 0..1) untuk satu gambar.
    target='pneumonia' -> bukti untuk pneumonia (skor = logit)
    target='normal'    -> bukti untuk normal (skor = -logit)
    target='auto'      -> ikuti prediksi model memakai threshold thr"""
    tf = tf_module()
    layer = layer or meta["conv_layer"]
    key = (id(model), layer)
    if key not in _grad_cache:
        _grad_cache.clear()
        _grad_cache[key] = tf.keras.Model(model.inputs, [model.get_layer(layer).output,
                                                         model.get_layer("logit").output])
    gm = _grad_cache[key]
    x = tf.convert_to_tensor(img_uint8[None].astype("float32"))
    with tf.GradientTape() as tape:
        conv, logit = gm(x, training=False)
        z = logit[:, 0]
        prob = float(tf.sigmoid(z)[0].numpy())
        tgt = ("pneumonia" if prob >= thr else "normal") if target == "auto" else target
        score = z if tgt == "pneumonia" else -z
    grads = tape.gradient(score, conv)                       # d skor / d peta fitur
    weights = tf.reduce_mean(grads, axis=(1, 2))             # alpha_k: rata-rata gradien tiap peta fitur
    cam = tf.reduce_sum(conv * weights[:, None, None, :], axis=-1)[0]
    cam = tf.nn.relu(cam).numpy()                            # hanya yang MENAIKKAN skor
    small_shape = cam.shape
    grad_cam.last_raw = (float(cam.min()), float(cam.max()))
    cam = cam / (cam.max() + 1e-8)
    cam = tf.image.resize(cam[..., None], img_uint8.shape[:2]).numpy()[..., 0]
    return cam, prob, tgt, small_shape


def lung_focus_ratio(cam, top_frac=0.2):
    """Perkiraan kasar: porsi area 'panas' (20% teratas) yang berada di zona tengah gambar,
    tempat paru biasanya berada (bukan tepi/label). Hanya indikator, bukan segmentasi paru."""
    h, w = cam.shape
    thr = np.quantile(cam, 1 - top_frac)
    hot = cam >= thr
    zone = np.zeros_like(hot)
    zone[int(0.12 * h):int(0.92 * h), int(0.10 * w):int(0.90 * w)] = True
    return float(np.sum(hot & zone)) / max(1, np.sum(hot))


# ---------------------------------------------------------------------------
# TAMBAHAN v4: augmentasi dengan rumus eksplisit (untuk simulasi interaktif) dan peta fitur
# ---------------------------------------------------------------------------
def augment_image(img, theta_deg=0.0, zoom=1.0, tx=0.0, ty=0.0, delta=0.0, k=1.0):
    """Augmentasi dengan rumus yang sama seperti lapisan Keras, tetapi nilainya ditentukan sendiri.
    theta_deg: rotasi (derajat), zoom: faktor (1 = tetap), tx/ty: geser sebagai pecahan lebar/tinggi,
    delta: kecerahan (v + delta*255), k: kontras ((v - mu)*k + mu). Tepi kosong diisi hitam."""
    a = np.asarray(img)
    h, w = a.shape[:2]
    if HAS_CV2:
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), float(theta_deg), float(zoom))
        M[0, 2] += tx * w
        M[1, 2] += ty * h
        out = cv2.warpAffine(a, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    else:
        im = Image.fromarray(a).rotate(theta_deg, resample=Image.BILINEAR)
        out = np.asarray(im)
    v = out.astype("float32") + delta * 255.0
    mu = float(v.mean())
    v = (v - mu) * k + mu
    return np.clip(v, 0, 255).astype(np.uint8), mu


GRADCAM_LAYERS = {
    "MobileNetV2": [("out_relu", "7×7, lapisan terakhir"), ("block_13_expand_relu", "14×14, lebih halus"),
                    ("block_6_expand_relu", "28×28, paling halus")],
    "EfficientNetB0": [("top_activation", "7×7, lapisan terakhir"), ("block6a_expand_activation", "14×14, lebih halus")],
    "ResNet50": [("conv5_block3_out", "7×7, lapisan terakhir"), ("conv4_block6_out", "14×14, lebih halus")],
}


FEATURE_LAYERS = {
    "MobileNetV2": [("block_1_expand_relu", "awal"), ("block_6_expand_relu", "tengah"), ("out_relu", "akhir")],
    "EfficientNetB0": [("block2a_expand_activation", "awal"), ("block4a_expand_activation", "tengah"),
                       ("top_activation", "akhir")],
    "ResNet50": [("conv2_block3_out", "awal"), ("conv4_block6_out", "tengah"), ("conv5_block3_out", "akhir")],
}


def feature_maps(model, meta, img_uint8):
    """Ambil keluaran beberapa lapisan backbone untuk 1 gambar: [(nama, tahap, array HxWxC), ...]."""
    tf = tf_module()
    keras = tf.keras
    pairs = []
    for name, stage in FEATURE_LAYERS.get(meta.get("backbone", "MobileNetV2"), []):
        try:
            pairs.append((name, stage, model.get_layer(name).output))
        except Exception:
            continue
    if not pairs:
        return []
    sub = keras.Model(model.inputs, [p[2] for p in pairs])
    outs = sub(np.asarray(img_uint8, dtype="float32")[None], training=False)
    if not isinstance(outs, (list, tuple)):
        outs = [outs]
    return [(n, s, np.asarray(o)[0]) for (n, s, _), o in zip(pairs, outs)]
