"""Tab animasi "Filter Conv1 (bobot asli)": cara kerja konvolusi pertama MobileNetV2 pada foto X-ray.

Format sederhana: foto di kiri dengan kotak 3×3 yang bergerak, peta hasil di kanan yang terisi titik demi titik,
dan hitungan 9 angka × 9 bobot = Σ di bawah. Bobot diambil dari model kalian sendiri.
"""
from tkinter import ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib import patches as mpatches

import ciri_mbv2 as CI

KEC = {"Pelan": 140, "Sedang": 80, "Cepat": 40}
NF = 70        # frame untuk menyapu seluruh foto
TAHAN = 20     # frame diam sebelum pindah ke filter berikutnya
CM = LinearSegmentedColormap.from_list("pm", ["#4CC9F0", "#0B1530", "#000000", "#2A0A1C", "#FF3D7F"])


def angka(v, d=2):
    return f"{v:.{d}f}".replace(".", ",").replace("-", "−")


class JejakTab:
    def __init__(self, parent, fs, data, img, cek=None):
        self.fs, self.img = fs, img
        r = data["lapisan"][0]                       # Conv1
        self.x = data["masuk"][:, :, 0]              # foto ternormalisasi (R = G = B)
        self.w = r["w"]                              # 3×3×3×32
        self.wsum = self.w.sum(axis=2)               # 3×3×32: karena R=G=B, Σ = patch × (wR+wG+wB)
        self.raw = r["mentah"]                       # 112×112×32 = Σ(masuk × bobot)
        self.akhir = r["keluar"]                     # setelah BN + ReLU6
        self.latih = r["latih"]
        self.n = self.w.shape[3]
        self.f, self.fr, self.play, self.job = 0, 0, True, None
        last = data["lapisan"][-1]
        self.last = last["keluar"]                    # 7×7×1280 setelah ReLU6
        self.last_latih = last["latih"]
        self.top = list(np.argsort(self.last.reshape(-1, self.last.shape[2]).mean(0))[::-1][:20])
        self.mode = "akhir"

        mode = ttk.Frame(parent, style="Plain.TFrame")
        mode.pack(fill="x", pady=(0, 4))
        ttk.Label(mode, text="Tampilan:", style="Card.TLabel").pack(side="left")
        self.bm1 = ttk.Button(mode, text="Foto 224×224×3 → keluaran akhir 7×7×1280", command=lambda: self.set_mode("akhir"))
        self.bm1.pack(side="left", padx=6)
        self.bm2 = ttk.Button(mode, text="Filter Conv1: 224×224×3 → 112×112×32", command=lambda: self.set_mode("conv1"))
        self.bm2.pack(side="left")
        top = ttk.Frame(parent, style="Plain.TFrame")
        top.pack(fill="x", pady=(0, 4))
        ttk.Button(top, text="‹ Sebelumnya", command=lambda: self.go(self.f - 1)).pack(side="left")
        self.bplay = ttk.Button(top, text="⏸ Jeda", style="Accent.TButton", command=self.toggle)
        self.bplay.pack(side="left", padx=6)
        ttk.Button(top, text="Berikutnya ›", command=lambda: self.go(self.f + 1)).pack(side="left")
        self.lbl = ttk.Label(top, text="", style="Card.TLabel")
        self.lbl.pack(side="left", padx=14)
        self.kec = ttk.Combobox(top, values=list(KEC), state="readonly", width=8)
        self.kec.set("Sedang")
        self.kec.pack(side="right")
        ttk.Label(top, text="Kecepatan", style="CardMuted.TLabel").pack(side="right", padx=(10, 4))

        self.note = ttk.Label(parent, style="CardMuted.TLabel", wraplength=1100, justify="left", text="")
        self.note.pack(side="bottom", anchor="w", pady=(4, 0))
        self.fig = Figure(figsize=(11, 6.4), dpi=100, facecolor="#0D1F4A")
        self.cv = FigureCanvasTkAgg(self.fig, master=parent)
        self.cv.get_tk_widget().pack(fill="both", expand=True)
        self.go(0)
        self._tick()

    # ------------------------------------------------------------ kontrol
    def toggle(self):
        self.play = not self.play
        self.bplay.configure(text="⏸ Jeda" if self.play else "▶ Putar")

    def set_mode(self, m):
        self.mode = m
        self.go(0)

    def go(self, i):
        self.f = i % (len(self.top) if self.mode == "akhir" else self.n)
        self.fr = 0
        if self.mode == "akhir":
            self.bm1.configure(style="Accent.TButton")
            self.bm2.configure(style="TButton")
            self._setup_akhir()
            self._frame_akhir()
        else:
            self.bm1.configure(style="TButton")
            self.bm2.configure(style="Accent.TButton")
            self._setup()
            self._frame()

    def _nf(self):
        return 98 if self.mode == "akhir" else NF

    def _tick(self):
        wdg = self.cv.get_tk_widget()
        if not wdg.winfo_exists():
            return
        if self.play:
            self.fr += 1
            if self.fr > self._nf() + TAHAN:
                self.go(self.f + 1)
            elif self.fr <= self._nf():
                self._frame_akhir() if self.mode == "akhir" else self._frame()
        self.job = wdg.after(KEC[self.kec.get()], self._tick)

    # ------------------------------------------------------------ gambar
    def _setup(self):
        f, k = self.fig, self.f
        f.clear()
        if float(np.abs(self.wsum[:, :, k]).max()) < 0.05 and float(np.abs(self.w[:, :, :, k]).max()) > 0.1:
            lab = "filter warna (hasil ≈ 0 di X-ray)"
            contoh = ("membedakan merah/hijau/biru pada foto ImageNet; di X-ray abu-abu R = G = B, "
                      "jadi bobot R, G, B saling meniadakan")
        else:
            lab, contoh, _ = CI.tebak(self.akhir[:, :, k], self.x, self.wsum[:, :, k])
        self.lbl.configure(text=f"Filter {k + 1} dari {self.n}")
        status = ("bawaan ImageNet, dibekukan (tidak berubah saat latihan)" if not self.latih
                  else "ImageNet yang disetel ulang saat fine-tuning")
        self.note.configure(text=(f"Lapisan pertama MobileNetV2 (Conv1): {self.n} filter 3×3, stride 2, jadi foto 224×224×3 menjadi "
                                  f"112×112×{self.n}. Angka bobot adalah bobot asli dari model kalian ({status}). "
                                  "Label 'yang ditangkap' adalah perkiraan dari pola bobotnya."))
        f.text(0.03, 0.955, f"Filter ke-{k + 1} dari {self.n}: {lab}", color="white", fontsize=self.fs + 4, weight="bold")
        f.text(0.03, 0.915, contoh, color="#A9B8DE", fontsize=self.fs)
        gs = f.add_gridspec(2, 2, height_ratios=[3.3, 1.25], left=0.03, right=0.97, top=0.88, bottom=0.04,
                            hspace=0.2, wspace=0.06)
        a1, a2 = f.add_subplot(gs[0, 0]), f.add_subplot(gs[0, 1])
        for a in (a1, a2):
            a.set_facecolor("#030A1F")
            a.set_xticks([])
            a.set_yticks([])
            for sp in a.spines.values():
                sp.set_color("#22386E")
        a1.imshow(self.x, cmap="gray", vmin=-1, vmax=1, extent=(-0.5, 223.5, 223.5, -0.5))
        a1.set_xlabel("foto 224×224", color="#A9B8DE", fontsize=self.fs, loc="left")
        self.box = mpatches.Rectangle((0, 0), 3, 3, fill=False, ec="#FF3D7F", lw=2.5)
        a1.add_patch(self.box)
        m = self.raw[:, :, k]
        lim = max(float(np.percentile(np.abs(m), 99)), 0.3)
        self.full = m
        self.im = a2.imshow(np.full_like(m, np.nan), cmap=CM, vmin=-lim, vmax=lim, extent=(-0.5, 111.5, 111.5, -0.5))
        a2.set_xlabel(f"peta {lab} 112×112", color="#A9B8DE", fontsize=self.fs, loc="left")
        self.dot = mpatches.Rectangle((0, 0), 2, 2, fill=False, ec="white", lw=1.8)
        a2.add_patch(self.dot)
        # baris hitungan
        ac = f.add_subplot(gs[1, :])
        ac.axis("off")
        ac.set_xlim(0, 1)
        ac.set_ylim(0, 1)
        self.cells = []
        cw, ch = 0.055, 0.3
        for i in range(3):
            for j in range(3):
                rc = mpatches.Rectangle((0.01 + j * cw, 0.68 - i * ch), cw * 0.94, ch * 0.9, fc="#000000", ec="#0D1F4A")
                ac.add_patch(rc)
                t = ac.text(0.01 + j * cw + cw * 0.47, 0.68 - i * ch + ch * 0.45, "", ha="center", va="center",
                            fontsize=self.fs, weight="bold", color="white")
                self.cells.append((rc, t))
        ac.text(0.195, 0.53, "×", color="white", ha="center", va="center", fontsize=self.fs + 6, weight="bold")
        kern = self.wsum[:, :, k]
        lim_w = float(np.abs(kern).max()) or 1.0
        for i in range(3):
            for j in range(3):
                v = float(kern[i, j])
                a = min(1.0, abs(v) / lim_w)
                col = (1.0, 0.24 + 0.5 * (1 - a), 0.5 + 0.3 * (1 - a)) if v > 0 else \
                    (0.10 + 0.3 * (1 - a), 0.55 + 0.25 * (1 - a), 0.94)
                x0, y0 = 0.225 + j * cw, 0.68 - i * ch
                ac.add_patch(mpatches.Rectangle((x0, y0), cw * 0.94, ch * 0.9, fc=col, ec="#0D1F4A"))
                ac.text(x0 + cw * 0.47, y0 + ch * 0.45, angka(v), ha="center", va="center", fontsize=self.fs,
                        weight="bold", color="#071433")
        ac.text(0.01, -0.07, "9 angka foto di kotak merah", color="#A9B8DE", fontsize=self.fs - 2)
        ac.text(0.225, -0.07, "9 bobot asli filter ini (R + G + B)", color="#A9B8DE", fontsize=self.fs - 2)
        self.sum = ac.text(0.43, 0.62, "", color="#FF3D7F", fontsize=self.fs + 6, weight="bold", va="center")
        self.sub = ac.text(0.43, 0.24, "", color="#A9B8DE", fontsize=self.fs - 1, va="center")
        ac.text(0.73, 0.6, "Merah muda = Σ positif (cocok dengan pola filter)\nBiru = Σ negatif · hitam = mendekati 0",
                color="#A9B8DE", fontsize=self.fs - 2, va="center")

    def _frame(self):
        t = min(1.0, self.fr / NF)
        idx = int(t * (112 * 112 - 1))
        oy, ox = divmod(idx, 112)
        cy, cx = 2 * oy + 1, 2 * ox + 1                       # pusat kotak 3×3 di foto (stride 2)
        vis = 10.0                                            # dibesarkan supaya terlihat
        self.box.set_xy((cx - vis / 2, cy - vis / 2))
        self.box.set_width(vis)
        self.box.set_height(vis)
        img = np.full_like(self.full, np.nan)
        img[:oy] = self.full[:oy]
        img[oy, :ox + 1] = self.full[oy, :ox + 1]
        if t >= 1:
            img = self.full
        self.im.set_data(img)
        self.dot.set_xy((ox - 2, oy - 2))
        self.dot.set_width(4)
        self.dot.set_height(4)
        k = self.f
        for i in range(3):
            for j in range(3):
                yy, xx = 2 * oy + i, 2 * ox + j
                ada = yy < 224 and xx < 224
                v = float(self.x[yy, xx]) if ada else 0.0
                rc, tx = self.cells[i * 3 + j]
                g = (v + 1) / 2
                rc.set_facecolor((g, g, g))
                tx.set_text(angka(v) if ada else "0")
                tx.set_color("#071433" if g > 0.55 else "white")
        self.sum.set_text(f"= Σ {angka(float(self.raw[oy, ox, k]))}")
        self.sub.set_text(f"titik ({oy + 1}, {ox + 1}) dari 112×112  ·  setelah BN + ReLU6 = {angka(float(self.akhir[oy, ox, k]))}")
        self.cv.draw_idle()


    # ------------------------------------------------------------ perbandingan foto → 7×7×1280
    def _setup_akhir(self):
        f = self.fig
        f.clear()
        c = int(self.top[self.f])
        m = self.last[:, :, c]
        lab, contoh, _ = CI.tebak(m, self.x, None)
        self.lbl.configure(text=f"Kanal {c + 1} ({self.f + 1} dari {len(self.top)} paling aktif)")
        status = "disetel saat fine-tuning" if self.last_latih else "bawaan ImageNet"
        self.note.configure(text=("Kiri: foto masuk 224×224×3 = 150.528 angka. Kanan: satu dari 1.280 peta keluaran akhir MobileNetV2 "
                                  "(7×7×1.280 = 62.720 angka) setelah 52 lapisan konvolusi. Setiap kotak 7×7 merangkum daerah foto "
                                  f"32×32 piksel. Bobot lapisan terakhir: {status}. Label adalah perkiraan dari letak bagian yang menyala."))
        f.text(0.03, 0.955, f"Kanal ke-{c + 1} dari 1.280: {lab}", color="white", fontsize=self.fs + 4, weight="bold")
        f.text(0.03, 0.915, contoh, color="#A9B8DE", fontsize=self.fs)
        gs = f.add_gridspec(2, 2, height_ratios=[3.3, 1.0], left=0.03, right=0.97, top=0.88, bottom=0.04,
                            hspace=0.2, wspace=0.06)
        a1, a2 = f.add_subplot(gs[0, 0]), f.add_subplot(gs[0, 1])
        for a in (a1, a2):
            a.set_facecolor("#030A1F")
            a.set_xticks([])
            a.set_yticks([])
            for sp in a.spines.values():
                sp.set_color("#22386E")
        a1.imshow(self.x, cmap="gray", vmin=-1, vmax=1, extent=(0, 224, 224, 0))
        for i in range(1, 7):
            a1.axhline(32 * i, color="#4CC9F0", lw=0.6, alpha=0.5)
            a1.axvline(32 * i, color="#4CC9F0", lw=0.6, alpha=0.5)
        a1.set_xlabel("foto 224×224×3 (dibagi 7×7 daerah @ 32×32 piksel)", color="#A9B8DE", fontsize=self.fs, loc="left")
        self.box = mpatches.Rectangle((0, 0), 32, 32, fill=False, ec="#FF3D7F", lw=3)
        a1.add_patch(self.box)
        self.vmax = float(m.max()) or 1.0
        self.full = m
        self.im = a2.imshow(np.full_like(m, np.nan), cmap="magma", vmin=0, vmax=self.vmax, extent=(0, 7, 7, 0))
        self.vals = [[a2.text(j + 0.5, i + 0.5, "", ha="center", va="center", fontsize=self.fs, weight="bold")
                      for j in range(7)] for i in range(7)]
        a2.set_xlabel(f"keluaran akhir 7×7 · kanal {c + 1} dari 1.280", color="#A9B8DE", fontsize=self.fs, loc="left")
        self.dot = mpatches.Rectangle((0, 0), 1, 1, fill=False, ec="white", lw=2.5)
        a2.add_patch(self.dot)
        ac = f.add_subplot(gs[1, :])
        ac.axis("off")
        self.info = ac.text(0.01, 0.75, "", color="white", fontsize=self.fs + 2, weight="bold", va="center",
                            transform=ac.transAxes)
        self.info2 = ac.text(0.01, 0.3, "", color="#A9B8DE", fontsize=self.fs, va="center", transform=ac.transAxes)

    def _frame_akhir(self):
        idx = min(48, self.fr // 2)
        r, c = divmod(idx, 7)
        self.box.set_xy((32 * c, 32 * r))
        self.dot.set_xy((c, r))
        img = np.full_like(self.full, np.nan)
        flat = img.reshape(-1)
        flat[:idx + 1] = self.full.reshape(-1)[:idx + 1]
        self.im.set_data(img)
        for i in range(7):
            for j in range(7):
                k = i * 7 + j
                t = self.vals[i][j]
                if k <= idx:
                    v = float(self.full[i, j])
                    t.set_text(angka(v, 1))
                    t.set_color("#071433" if v > 0.55 * self.vmax else "white")
                else:
                    t.set_text("")
        v = float(self.full[r, c])
        self.info.set_text(f"Kotak ({r + 1}, {c + 1}) dari 7×7 = {angka(v)}")
        self.info2.set_text(f"merangkum foto baris {32 * r + 1}–{32 * r + 32}, kolom {32 * c + 1}–{32 * c + 32} "
                            f"(32×32 = 1.024 piksel × 3 kanal) setelah 52 lapisan konvolusi; terang = ciri ini kuat di daerah itu")
        self.cv.draw_idle()


# ====================================================================== tabel filter per tahap
TAHAPAN = [  # (judul, lapisan terakhir tahap ini, lapisan-lapisan di tahap ini)
    ("Conv awal 3×3", "Conv1", ["Conv1"]),
    ("Blok 1", "expanded_conv_project", ["expanded_conv_"]),
    ("Blok 2–3", "block_2_project", ["block_1_", "block_2_"]),
    ("Blok 4–6", "block_5_project", ["block_3_", "block_4_", "block_5_"]),
    ("Blok 7–10", "block_9_project", ["block_6_", "block_7_", "block_8_", "block_9_"]),
    ("Blok 11–13", "block_12_project", ["block_10_", "block_11_", "block_12_"]),
    ("Blok 14–16", "block_15_project", ["block_13_", "block_14_", "block_15_"]),
    ("Blok 17", "block_16_project", ["block_16_"]),
    ("Conv 1×1 (out_relu)", "Conv_1", ["Conv_1"]),
]


class TabelTahap:
    def __init__(self, parent, fs, data, img):
        import tkinter as tk
        self.fs, self.d, self.img = fs, data, img
        self.x = data["masuk"][:, :, 0]
        self.by = {r["nama"]: r for r in data["lapisan"]}
        top = ttk.Frame(parent, style="Plain.TFrame")
        top.pack(fill="x", pady=(0, 6))
        ttk.Label(top, text="Tahap:", style="Card.TLabel").pack(side="left")
        self.cb = ttk.Combobox(top, values=[t[0] for t in TAHAPAN], state="readonly", width=24)
        self.cb.pack(side="left", padx=6)
        self.cb.bind("<<ComboboxSelected>>", lambda e: self.isi(self.cb.current()))
        self.info = ttk.Label(top, text="", style="CardMuted.TLabel")
        self.info.pack(side="left", padx=10)
        body = ttk.Frame(parent, style="Plain.TFrame")
        body.pack(fill="both", expand=True)
        kiri = ttk.Frame(body, style="Plain.TFrame")
        kiri.pack(side="left", fill="both", expand=True)
        cols = ("kanal", "tangkap", "contoh", "aktif", "bobot")
        self.tv = ttk.Treeview(kiri, columns=cols, show="headings", height=18)
        for c, judul, w in zip(cols, ("Kanal", "Yang ditangkap (perkiraan)", "Contoh", "Seberapa aktif", "Bobot"),
                               (70, 230, 300, 110, 210)):
            self.tv.heading(c, text=judul)
            self.tv.column(c, width=w, anchor="center" if c in ("kanal", "aktif") else "w")
        sb = ttk.Scrollbar(kiri, command=self.tv.yview)
        self.tv.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.tv.pack(fill="both", expand=True)
        self.tv.bind("<<TreeviewSelect>>", lambda e: self.lihat())
        kanan = ttk.Frame(body, style="Plain.TFrame")
        kanan.pack(side="left", fill="both")
        self.fig = Figure(figsize=(4.6, 4.8), dpi=100)
        self.cv = FigureCanvasTkAgg(self.fig, master=kanan)
        self.cv.get_tk_widget().pack(fill="both", expand=True)
        ttk.Label(parent, style="CardMuted.TLabel", wraplength=1100, justify="left",
                  text=("Tabel diurutkan dari kanal yang paling aktif pada foto ini. 'Yang ditangkap' adalah perkiraan otomatis "
                        "dari letak dan bentuk bagian yang menyala (model tidak memberi nama filternya). Klik satu baris untuk "
                        "melihat petanya di atas foto.")).pack(anchor="w", pady=(4, 0))
        self.cb.current(1)
        self.isi(1)

    def isi(self, i):
        judul, akhir, awalan = TAHAPAN[i]
        r = self.by[akhir]
        self.peta = r.get("setelah_add", r["keluar"])
        if akhir == "Conv1":
            self.peta = r["keluar"]
        anggota = [x for x in self.d["lapisan"] if any(x["nama"].startswith(a) for a in awalan)]
        dibuka = sum(x["latih"] for x in anggota)
        status = ("bawaan ImageNet (dibekukan)" if dibuka == 0 else
                  "disetel saat fine-tuning" if dibuka == len(anggota) else f"{dibuka} dari {len(anggota)} lapisan disetel")
        h, c = self.peta.shape[0], self.peta.shape[2]
        self.info.configure(text=f"Keluaran {h}×{h}×{c} · {c} kanal · {len(anggota)} lapisan konvolusi · bobot {status}")
        pos = np.maximum(self.peta, 0)
        aktif = pos.reshape(-1, c).mean(0)
        top = float(aktif.max()) or 1.0
        self.tv.delete(*self.tv.get_children())
        kern = r["w"].sum(axis=2) if akhir == "Conv1" else None
        for k in np.argsort(aktif)[::-1]:
            kk = kern[:, :, k] if kern is not None else None
            if kk is not None and float(np.abs(kk).max()) < 0.05:
                lab = ("filter warna (≈0 di X-ray)", "bobot R, G, B saling meniadakan") if float(np.abs(r["w"][:, :, :, k]).max()) > 0.1 \
                    else ("filter kosong (bobot ≈ 0)", "hampir tidak dipakai model")
            else:
                lab = CI.tebak(pos[:, :, k], self.x, kk)[:2]
            batang = "█" * int(round(10 * aktif[k] / top))
            self.tv.insert("", "end", iid=str(k), values=(k + 1, lab[0], lab[1], f"{batang} {angka(float(aktif[k]))}", status))
        first = self.tv.get_children()[0]
        self.tv.selection_set(first)
        self.tv.see(first)

    def lihat(self):
        sel = self.tv.selection()
        if not sel:
            return
        k = int(sel[0])
        m = np.maximum(self.peta[:, :, k], 0)
        h = m.shape[0]
        f = self.fig
        f.clear()
        a = f.add_subplot(111)
        a.imshow(self.img)
        a.imshow(np.kron(m, np.ones((224 // h, 224 // h))), cmap="magma", alpha=0.6,
                 vmin=0, vmax=float(m.max()) or 1.0)
        vals = self.tv.item(sel[0], "values")
        a.set_title(f"Kanal {k + 1} ({h}×{h}): {vals[1]}", fontsize=self.fs - 1)
        a.axis("off")
        f.tight_layout()
        self.cv.draw_idle()


# ====================================================================== animasi stride 2
MODES = [("Klasik (P=0, S=1)", 0, 1), ("Padding (P=1, S=1)", 1, 1), ("Stride 2 (P=1, S=2)", 1, 2)]


class StrideTab:
    """Demo grid kecil: konvolusi klasik vs padding vs stride 2, dengan potongan foto X-ray asli."""

    def __init__(self, parent, fs, x224, kernel=None, nama_filter="tepi tegak (Sobel)"):
        self.fs = fs
        # potongan 8×8 dari daerah paru yang paling banyak tepinya (rata-rata blok 6×6 piksel)
        best, by, bx = -1, 80, 40
        for y in range(40, 150, 4):
            for x in range(20, 110, 4):
                p = x224[y:y + 48, x:x + 48].reshape(8, 6, 8, 6).mean((1, 3))
                g = float(np.abs(np.diff(p, axis=1)).mean())
                if g > best:
                    best, by, bx = g, y, x
        self.patch = x224[by:by + 48, bx:bx + 48].reshape(8, 6, 8, 6).mean((1, 3))
        self.k = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], float) if kernel is None else np.asarray(kernel, float)
        self.nama = nama_filter
        self.m, self.n, self.i, self.play = 2, 8, 0, True
        bar = ttk.Frame(parent, style="Plain.TFrame")
        bar.pack(fill="x", pady=(0, 4))
        self.bm = []
        for j, (t, _, _) in enumerate(MODES):
            b = ttk.Button(bar, text=t, command=lambda j=j: self.set(m=j))
            b.pack(side="left", padx=(0, 4))
            self.bm.append(b)
        ttk.Label(bar, text="   Masuk:", style="Card.TLabel").pack(side="left")
        self.bn = []
        for n in (8, 7):
            b = ttk.Button(bar, text=f"{n}×{n}" + (" (ganjil)" if n == 7 else ""), command=lambda n=n: self.set(n=n))
            b.pack(side="left", padx=(4, 0))
            self.bn.append((n, b))
        ttk.Button(bar, text="Ulang", command=lambda: self.set()).pack(side="right")
        ttk.Button(bar, text="Satu langkah", command=self.step).pack(side="right", padx=4)
        self.bp = ttk.Button(bar, text="⏸ Jeda", style="Accent.TButton", command=self.toggle)
        self.bp.pack(side="right")
        self.ket = ttk.Label(parent, style="CardMuted.TLabel", wraplength=1100, justify="left", text="")
        self.ket.pack(side="bottom", anchor="w", pady=(4, 0))
        self.fig = Figure(figsize=(11, 6.2), dpi=100, facecolor="#0D1F4A")
        self.cv = FigureCanvasTkAgg(self.fig, master=parent)
        self.cv.get_tk_widget().pack(fill="both", expand=True)
        self.set()
        self._tick()

    # ---------------------------------------------------------------- kontrol
    def set(self, m=None, n=None):
        if m is not None:
            self.m = m
        if n is not None:
            self.n = n
        self.i = 0
        for j, b in enumerate(self.bm):
            b.configure(style="Accent.TButton" if j == self.m else "TButton")
        for nn, b in self.bn:
            b.configure(style="Accent.TButton" if nn == self.n else "TButton")
        self._draw()

    def toggle(self):
        self.play = not self.play
        self.bp.configure(text="⏸ Jeda" if self.play else "▶ Putar")

    def step(self):
        self.play = False
        self.bp.configure(text="▶ Putar")
        self.i = (self.i + 1) % (self.out() ** 2)
        self._draw()

    def out(self):
        _, p, s = MODES[self.m]
        return (self.n + 2 * p - 3) // s + 1

    def _tick(self):
        w = self.cv.get_tk_widget()
        if not w.winfo_exists():
            return
        if self.play:
            self.i = (self.i + 1) % (self.out() ** 2)
            self._draw()
        w.after(900, self._tick)

    # ---------------------------------------------------------------- gambar
    def _val(self, y, x, p):
        yy, xx = y - p, x - p
        if 0 <= yy < self.n and 0 <= xx < self.n:
            return float(self.patch[yy, xx])
        return None

    def _draw(self):
        f = self.fig
        f.clear()
        judul, p, s = MODES[self.m]
        n, o = self.n, self.out()
        npd = n + 2 * p
        oy, ox = divmod(self.i, o)
        wy, wx = oy * s, ox * s
        f.text(0.03, 0.95, f"{judul}:  {n}×{n} → {o}×{o}", color="white", fontsize=self.fs + 4, weight="bold")
        f.text(0.03, 0.905, f"O = ⌊({n} + 2·{p} − 3) / {s}⌋ + 1 = ⌊{n + 2 * p - 3} / {s}⌋ + 1 = {o}     ·     filter: {self.nama}",
               color="#A9B8DE", fontsize=self.fs)
        a = f.add_axes([0.02, 0.12, 0.44, 0.74])
        kx = f.add_axes([0.495, 0.40, 0.15, 0.27])
        b = f.add_axes([0.70, 0.32, 0.28, 0.54])
        for ax, size in ((a, npd), (b, o)):
            ax.set_xlim(-0.5, size - 0.5)
            ax.set_ylim(size - 0.5, -0.5)
            ax.set_aspect("equal")
            ax.axis("off")
        fz = max(7, self.fs - (2 if npd > 8 else 0))
        for y in range(npd):
            for x in range(npd):
                v = self._val(y, x, p)
                if v is None:
                    a.add_patch(mpatches.Rectangle((x - 0.45, y - 0.45), 0.9, 0.9, fill=False, ec="#4CC9F0", ls="--"))
                    a.text(x, y, "0", ha="center", va="center", color="#4CC9F0", fontsize=fz)
                else:
                    g = (v + 1) / 2
                    a.add_patch(mpatches.Rectangle((x - 0.45, y - 0.45), 0.9, 0.9, fc=(g, g, g), ec="none"))
                    a.text(x, y, angka(v), ha="center", va="center", fontsize=fz - 1, color="#071433" if g > 0.55 else "white")
                if p == 0 and (y in (0, npd - 1) or x in (0, npd - 1)):
                    a.add_patch(mpatches.Rectangle((x - 0.45, y - 0.45), 0.9, 0.9, fc="#4CC9F0", alpha=0.25, ec="none"))
        a.add_patch(mpatches.Rectangle((wx - 0.5, wy - 0.5), 3, 3, fill=False, ec="#FF3D7F", lw=3))
        a.plot(wx + 1, wy + 1, "o", color="#FF3D7F", ms=7)
        a.text(-0.5, npd - 0.5 + 0.9, f"Masuk {n}×{n}" + (" + padding nol" if p else ""), color="white",
               fontsize=self.fs, weight="bold", va="top")
        lim = 1e-6
        vals = {}
        for i in range(o * o):
            yy, xx = divmod(i, o)
            sm = sum((self._val(yy * s + r, xx * s + c, p) or 0.0) * self.k[r, c] for r in range(3) for c in range(3))
            vals[i] = sm
            lim = max(lim, abs(sm))
        for i in range(o * o):
            yy, xx = divmod(i, o)
            b.add_patch(mpatches.Rectangle((xx - 0.45, yy - 0.45), 0.9, 0.9, fill=False, ec="#22386E"))
            if i <= self.i:
                v = vals[i]
                al = 0.25 + 0.75 * min(1, abs(v) / lim)
                b.add_patch(mpatches.Rectangle((xx - 0.45, yy - 0.45), 0.9, 0.9,
                                               fc=(1, 0.24, 0.5, al) if v > 0 else (0.3, 0.79, 0.94, al), ec="none"))
                b.text(xx, yy, angka(v, 1), ha="center", va="center", fontsize=fz - 1, color="#071433", weight="bold")
        b.add_patch(mpatches.Rectangle((ox - 0.5, oy - 0.5), 1, 1, fill=False, ec="white", lw=2.2))
        # filter pengali di tengah
        kx.set_xlim(-0.5, 2.5)
        kx.set_ylim(2.5, -0.5)
        kx.set_aspect("equal")
        kx.axis("off")
        klim = float(np.abs(self.k).max()) or 1.0
        for r in range(3):
            for c in range(3):
                v = float(self.k[r, c])
                al = 0.3 + 0.7 * min(1, abs(v) / klim)
                kx.add_patch(mpatches.Rectangle((c - 0.46, r - 0.46), 0.92, 0.92,
                                                fc=(1, 0.24, 0.5, al) if v > 0 else ((0.3, 0.79, 0.94, al) if v < 0 else (0.13, 0.2, 0.4, 1)),
                                                ec="none"))
                kx.text(c, r, angka(v), ha="center", va="center", fontsize=self.fs, weight="bold",
                        color="#071433" if v != 0 else "white")
        kx.text(1, -0.85, "Filter 3×3 (pengali)", ha="center", color="white", fontsize=self.fs, weight="bold")
        kx.text(1, 3.0, "9 angka di kotak merah × 9 bobot ini,\nlalu dijumlah", ha="center", va="top", color="#A9B8DE",
                fontsize=self.fs - 2)
        kx.text(-1.05, 1, "×", ha="center", va="center", color="white", fontsize=self.fs + 10, weight="bold")
        kx.text(3.05, 1, "=", ha="center", va="center", color="white", fontsize=self.fs + 10, weight="bold")
        b.text(-0.5, -0.9, f"Keluar {o}×{o}", color="#FF3D7F", fontsize=self.fs, weight="bold")
        b.text(-0.5, o - 0.5 + 0.9, f"posisi {self.i + 1} dari {o * o}   ·   Σ = {angka(vals[self.i])}", color="white",
               fontsize=self.fs, va="top")
        teks = [f"Klasik, tanpa padding: pusat filter 3×3 tidak bisa berada di cincin terluar (diarsir biru), jadi hilang 1 baris "
                f"dan 1 kolom di SETIAP sisi: {n} menjadi {o}.",
                f"Padding 1: cincin nol di sekeliling membuat filter bisa berpusat di setiap piksel, termasuk tepi. Ukuran tetap {n}.",
                f"Stride 2: tetap dengan padding, tetapi filter melompat 2 kotak setiap geser, jadi posisinya tinggal separuh: "
                f"{n} menjadi {o}" + (" (dibulatkan ke bawah)." if n % 2 else ". Di MobileNetV2 ini terjadi 5 kali: 224 → 112 → 56 → 28 → 14 → 7.")]
        self.ket.configure(text=teks[self.m] + "  Angka masuk adalah potongan 8×8 asli dari foto X-ray (sudah dinormalisasi −1…1).")
        self.cv.draw_idle()
