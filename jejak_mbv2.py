"""Jejak MobileNetV2: menjalankan satu foto lewat model kalian lapisan demi lapisan dengan numpy.

Dipakai untuk animasi "Perjalanan 52 lapisan" di Langkah 5. Bobot dibaca dari model yang
sedang dimuat di aplikasi (atau dari file hasil/model_pneumonia.keras), jadi semua angka filter
dan peta fitur adalah milik model kalian sendiri. Tidak butuh TensorFlow untuk menghitung.
"""
import json
import zipfile

import numpy as np

KONV = ("Conv2D", "DepthwiseConv2D")
_GENERIK = {"Conv2D": "conv2d", "DepthwiseConv2D": "depthwise_conv2d", "BatchNormalization": "batch_normalization",
            "Dense": "dense"}


# ---------------------------------------------------------------- memuat bobot
def dari_file(path):
    """Baca config + bobot langsung dari file .keras (Keras 3)."""
    import h5py
    z = zipfile.ZipFile(path)
    cfg = json.loads(z.read("config.json"))["config"]["layers"]
    import io
    f = h5py.File(io.BytesIO(z.read("model.weights.h5")), "r")
    hitung, bobot = {}, {}
    for l in cfg:
        cls = l["class_name"]
        if cls not in _GENERIK:
            continue
        g = _GENERIK[cls]
        i = hitung.get(g, 0)
        hitung[g] = i + 1
        key = g if i == 0 else f"{g}_{i}"
        grp = f["layers"][key]["vars"]
        bobot[l["name"]] = [np.array(grp[str(j)]) for j in range(len(grp))]
    latih = {l["name"]: bool(l["config"].get("trainable", True)) for l in cfg}
    return cfg, bobot, latih


def dari_model(model):
    """Ambil config + bobot dari model Keras yang sedang dimuat."""
    cfg = model.get_config()["layers"]
    bobot = {l.name: [np.asarray(w) for w in l.get_weights()] for l in model.layers if l.get_weights()}
    latih = {l.name: bool(l.trainable) for l in model.layers}
    return cfg, bobot, latih


# ---------------------------------------------------------------- operasi
def _pad_same(x, k, s):
    h = x.shape[0]
    out = -(-h // s)
    tot = max((out - 1) * s + k - h, 0)
    a = tot // 2
    return np.pad(x, ((a, tot - a), (a, tot - a), (0, 0)))


def _conv(x, w, s, pad):
    k = w.shape[0]
    if k == 1 and s == 1:
        h, wd, c = x.shape
        return (x.reshape(-1, c) @ w[0, 0]).reshape(h, wd, -1)
    if pad == "same":
        x = _pad_same(x, k, s)
    h = (x.shape[0] - k) // s + 1
    out = np.zeros((h, h, w.shape[3]), np.float32)
    for dy in range(k):
        for dx in range(k):
            out += x[dy:dy + h * s:s, dx:dx + h * s:s, :] @ w[dy, dx]
    return out


def _dw(x, w, s, pad):
    k = w.shape[0]
    if pad == "same":
        x = _pad_same(x, k, s)
    h = (x.shape[0] - k) // s + 1
    out = np.zeros((h, h, x.shape[2]), np.float32)
    for dy in range(k):
        for dx in range(k):
            out += x[dy:dy + h * s:s, dx:dx + h * s:s, :] * w[dy, dx, :, 0]
    return out


def _sumber(l):
    nodes = l.get("inbound_nodes") or []
    if not nodes:
        return []
    args = nodes[0]["args"] if isinstance(nodes[0], dict) else nodes[0]
    out = []

    def cari(a):
        if isinstance(a, dict) and "config" in a and "keras_history" in a.get("config", {}):
            out.append(a["config"]["keras_history"][0])
        elif isinstance(a, (list, tuple)):
            for b in a:
                cari(b)
    cari(args)
    return out


# ---------------------------------------------------------------- jalankan
def jejak(cfg, bobot, latih, img):
    """img: uint8 224x224x3. Hasil: dict berisi daftar 52 lapisan konvolusi + skor akhir."""
    akt = {}
    lap = []
    x0 = img.astype(np.float32)
    for l in cfg:
        cls, nm, c = l["class_name"], l["name"], l["config"]
        src = _sumber(l)
        x = akt[src[0]] if src else x0
        if cls == "InputLayer":
            y = x0
        elif cls == "Rescaling":
            y = x * float(c["scale"]) + float(c["offset"])
        elif cls == "Conv2D":
            y = _conv(x, bobot[nm][0], c["strides"][0], c["padding"])
            if len(bobot[nm]) > 1:
                y = y + bobot[nm][1]
        elif cls == "DepthwiseConv2D":
            y = _dw(x, bobot[nm][0], c["strides"][0], c["padding"])
            if len(bobot[nm]) > 1:
                y = y + bobot[nm][1]
        elif cls == "BatchNormalization":
            g, b, m, v = bobot[nm]
            y = (x - m) / np.sqrt(v + float(c.get("epsilon", 1e-3))) * g + b
        elif cls == "ReLU":
            y = np.maximum(x, 0)
            if c.get("max_value") is not None:
                y = np.minimum(y, float(c["max_value"]))
        elif cls == "ZeroPadding2D":
            (t, bt), (lf, r) = c["padding"]
            y = np.pad(x, ((t, bt), (lf, r), (0, 0)))
        elif cls == "Add":
            y = akt[src[0]] + akt[src[1]]
        elif cls == "GlobalAveragePooling2D":
            y = x.mean(axis=(0, 1))
        elif cls == "Dense":
            y = x @ bobot[nm][0] + (bobot[nm][1] if len(bobot[nm]) > 1 else 0)
        elif cls == "Activation" and c.get("activation") == "sigmoid":
            y = 1 / (1 + np.exp(-x))
        else:  # augmentasi, dropout, dll: tidak aktif saat dipakai
            y = x
        akt[nm] = y.astype(np.float32) if isinstance(y, np.ndarray) else y
        if cls in KONV:
            lap.append(dict(nama=nm, jenis="dw" if cls == "DepthwiseConv2D" else ("1x1" if c["kernel_size"][0] == 1 else "3x3"),
                            k=c["kernel_size"][0], s=c["strides"][0], padding=c["padding"], sumber=src[0],
                            latih=latih.get(nm, False), w=bobot[nm][0]))
    # lengkapi: masukan, keluaran setelah BN(+ReLU), bentuk, jumlah perkalian
    anak = {}
    for l in cfg:
        for s in _sumber(l):
            anak.setdefault(s, []).append(l["name"])
    jenis_lapisan = {l["name"]: l["class_name"] for l in cfg}
    for r in lap:
        xin = akt[r["sumber"]]
        nm = r["nama"]
        bn = anak[nm][0]
        out_nm = bn
        nx = anak.get(bn, [])
        if nx and jenis_lapisan[nx[0]] == "ReLU":
            out_nm = nx[0]
        r["relu"] = out_nm != bn
        if jenis_lapisan.get(r["sumber"]) == "ZeroPadding2D":
            r["pad_kecil"] = True
            src0 = next(_sumber(l) for l in cfg if l["name"] == r["sumber"])[0]
            xin = akt[src0]
        r["bn"] = akt[bn]
        r["masuk"] = xin
        r["mentah"] = akt[nm]
        r["keluar"] = akt[out_nm]
        res = [a for a in anak.get(out_nm, []) if jenis_lapisan[a] == "Add"]
        r["shortcut"] = bool(res)
        if res:
            r["setelah_add"] = akt[res[0]]
        r["hin"], r["cin"] = xin.shape[0], xin.shape[2]
        r["hout"], r["cout"] = r["keluar"].shape[0], r["keluar"].shape[2]
        n = r["hout"] ** 2
        r["kali"] = n * 9 * r["cin"] if r["jenis"] == "dw" else n * r["k"] * r["k"] * r["cin"] * r["cout"]
        r["param"] = int(np.prod(r["w"].shape))
    gap = next(akt[l["name"]] for l in cfg if l["class_name"] == "GlobalAveragePooling2D")
    dense = next(l["name"] for l in cfg if l["class_name"] == "Dense")
    z = float(akt[dense][0])
    return dict(lapisan=lap, masuk=akt[next(l["name"] for l in cfg if l["class_name"] == "Rescaling")],
                gap=gap, w_dense=bobot[dense][0][:, 0], b_dense=float(bobot[dense][1][0]), z=z, p=1 / (1 + np.exp(-z)))
