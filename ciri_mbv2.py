"""Menebak 'apa yang ditangkap' satu kanal MobileNetV2 dari pola bobot dan pola aktivasinya.

Model tidak memberi nama pada filternya. Label di sini adalah perkiraan otomatis:
- filter 3x3 dibandingkan dengan pola klasik (Sobel tegak/datar/miring, titik, penghalus);
- peta aktivasi dilihat letaknya di foto (paru, tengah, bawah, tepi/padding) dan arah polanya.
"""
import numpy as np

_T = {
    "tegak": np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], float),
    "datar": np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], float),
    "miring1": np.array([[0, 1, 2], [-1, 0, 1], [-2, -1, 0]], float),
    "miring2": np.array([[-2, -1, 0], [-1, 0, 1], [0, 1, 2]], float),
    "titik": np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]], float),
    "garis_datar": np.array([[-1, -1, -1], [2, 2, 2], [-1, -1, -1]], float),
    "garis_tegak": np.array([[-1, 2, -1], [-1, 2, -1], [-1, 2, -1]], float),
    "halus": np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], float),
}
_LABEL_K = {
    "tegak": ("tepi tegak", "batas jantung, pinggir paru, tulang belakang"),
    "datar": ("tepi datar", "garis tulang iga, diafragma"),
    "miring1": ("tepi miring", "tulang iga yang melengkung"),
    "miring2": ("tepi miring", "tulang iga yang melengkung"),
    "titik": ("titik terang", "bintik kecil, ujung pembuluh darah"),
    "garis_datar": ("garis mendatar terang", "tulang iga"),
    "garis_tegak": ("garis tegak terang", "tulang belakang, tepi jantung"),
    "halus": ("terang-gelap halus", "kecerahan rata-rata daerah (paru gelap, tulang terang)"),
}


def pola_kernel(k):
    k = np.asarray(k, float)
    k = k - k.mean() if abs(k.sum()) < 1e-9 or True else k
    best, nama = 0.0, None
    for n, t in _T.items():
        tt = t - t.mean() if n != "halus" else t
        kk = np.asarray(k, float)
        a = (kk.ravel() - kk.mean()) if n != "halus" else kk.ravel()
        b = (tt.ravel() - tt.mean()) if n != "halus" else tt.ravel()
        c = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
        if abs(c) > abs(best):
            best, nama = c, n
    return nama, best


def _turun(m, h):
    f = m.shape[0] // h
    if f <= 1:
        return m[:h, :h]
    return m[:h * f, :h * f].reshape(h, f, h, f).mean((1, 3))


def tebak(akt, gambar, kernel=None):
    """akt: peta HxW (>=0). gambar: foto ternormalisasi 224x224 (-1..1). kernel: filter 3x3 (opsional).
    Hasil: (label pendek, contoh anatomi, cara menebak)."""
    a = np.maximum(np.asarray(akt, float), 0)
    h = a.shape[0]
    if kernel is not None and float(np.abs(kernel).max()) < 0.05:
        return ("filter kosong (bobot ≈ 0)", "filter ini hampir tidak dipakai model", "semua bobotnya mendekati 0")
    if a.max() <= 1e-9:
        return ("tidak aktif", "kanal ini tidak menyala di foto ini", "peta bernilai 0")
    g = _turun(gambar, h)
    pad = _turun((gambar < -0.9).astype(float), h)
    yy, xx = np.mgrid[0:h, 0:h] / max(h - 1, 1)
    tengah = ((xx > 0.38) & (xx < 0.62)).astype(float) * (1 - pad)
    bawah = (yy > 0.78).astype(float) * (1 - pad)
    badan = (1 - pad)
    med = np.median(g[badan > 0.5]) if (badan > 0.5).any() else 0
    paru = ((xx < 0.38) | (xx > 0.62)) * (yy > 0.12) * (yy < 0.8) * (g < med) * badan
    w = a / a.sum()

    def enr(m):
        luas = m.mean()
        return float((w * m).sum() / luas) if luas > 1e-6 else 0.0
    e_pad, e_ten, e_baw, e_par = enr(pad), enr(tengah), enr(bawah), enr(paru)
    corr = float(np.corrcoef(a.ravel(), g.ravel())[0, 1]) if a.std() > 0 and g.std() > 0 else 0.0
    if e_pad > 1.8:
        return ("tepi foto / padding", "pinggiran hitam hasil padding, bukan bagian paru", "menyala di daerah hitam")
    if kernel is not None and h >= 28:
        n, c = pola_kernel(kernel)
        if n and abs(c) > 0.6:
            lab, contoh = _LABEL_K[n]
            if n == "halus" and c < 0:
                lab = "kebalikan terang (menyala di daerah gelap)"
            return (lab, contoh, f"bobot filter mirip pola {lab} (kemiripan {abs(c):.2f})")
    gy, gx = np.gradient(a)
    ex, ey = float((gx ** 2).sum()), float((gy ** 2).sum())
    if h >= 14:
        k = max(1, h // 28)
        hal = a - _blur(a, k)
        halus_rasio = float(hal.var() / (a.var() + 1e-9))
        if h >= 28 and halus_rasio > 0.35 and e_par > 1.1:
            return ("bintik & corakan halus", "corakan pembuluh darah kecil di paru", "pola kecil-kecil di lapangan paru")
        if ey > 1.6 * ex:
            return ("garis mendatar", "tulang iga, diafragma", "pola memanjang ke samping")
        if ex > 1.6 * ey and e_ten > 1.2:
            return ("tepi tegak di tengah", "batas jantung, tulang belakang", "pola memanjang ke bawah di tengah")
    if e_ten > 1.5 and corr > 0.3:
        return ("daerah terang di tengah", "jantung, tulang belakang", "menyala di tengah yang terang")
    if e_baw > 1.5:
        return ("bagian bawah", "diafragma, perut", "menyala di bagian bawah foto")
    if e_par > 1.25 and corr > 0.15:
        return ("bagian paru yang memutih", "kabut / infiltrat (tanda pneumonia)", "menyala di paru yang lebih terang")
    if e_par > 1.25 and corr < -0.15:
        return ("lapangan paru yang gelap", "udara di paru yang bersih", "menyala di paru yang gelap")
    if corr > 0.4:
        return ("daerah terang", "tulang dan jaringan padat", "menyala di bagian putih foto")
    return ("pola gabungan", "ciri tingkat tinggi yang sulit dinamai manusia", "tidak cocok dengan satu pola sederhana")


def _blur(a, k):
    p = np.pad(a, k, mode="edge")
    out = np.zeros_like(a)
    n = 0
    for dy in range(2 * k + 1):
        for dx in range(2 * k + 1):
            out += p[dy:dy + a.shape[0], dx:dx + a.shape[1]]
            n += 1
    return out / n


TAHAP = {112: "tepi, garis, dan terang-gelap sederhana", 56: "tekstur dan tepi halus", 28: "bentuk kecil: garis iga, batas organ",
         14: "bentuk besar dan gabungan bentuk", 7: "pola paru keseluruhan: bersih atau berkabut"}
