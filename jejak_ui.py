"""Tab animasi "Perjalanan 52 lapisan (bobot asli)" untuk jendela cara kerja MobileNetV2."""
import tkinter as tk
from tkinter import ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib import patches as mpatches

import ui
import ciri_mbv2 as CI

C = ui.C
KEC = {"Pelan": 260, "Sedang": 140, "Cepat": 70}
NF = 22          # jumlah frame animasi per lapisan
TAHAN = 10       # frame diam sebelum lanjut otomatis


def angka(v, d=2):
    return f"{v:.{d}f}".replace(".", ",").replace("-", "−")


def ribu(v):
    s = f"{int(round(v)):,}".replace(",", ".")
    return s


def juta(v):
    return angka(v / 1e6, 2) + " juta" if v >= 1e6 else ribu(v)


class JejakTab:
    def __init__(self, parent, fs, data, img, cek=None):
        self.fs, self.d, self.img, self.cek = fs, data, img, cek
        self.L = data["lapisan"]
        self.n = len(self.L) + 2        # 0 = input, 1..52 = lapisan, terakhir = GAP → skor
        self.step, self.fr, self.play, self.job = 0, 0, False, None
        top = ttk.Frame(parent, style="Plain.TFrame")
        top.pack(fill="x", pady=(0, 4))
        ttk.Button(top, text="‹", width=3, command=lambda: self.go(self.step - 1)).pack(side="left")
        self.bplay = ttk.Button(top, text="▶ Putar", style="Accent.TButton", command=self.toggle)
        self.bplay.pack(side="left", padx=4)
        ttk.Button(top, text="›", width=3, command=lambda: self.go(self.step + 1)).pack(side="left")
        self.var = tk.IntVar(value=0)
        self.sc = ttk.Scale(top, from_=0, to=self.n - 1, orient="horizontal", command=self._scale)
        self.sc.pack(side="left", fill="x", expand=True, padx=10)
        self.lbl = ttk.Label(top, text="", style="Card.TLabel", width=24)
        self.lbl.pack(side="left")
        ttk.Label(top, text="Kecepatan", style="CardMuted.TLabel").pack(side="left", padx=(10, 4))
        self.kec = ttk.Combobox(top, values=list(KEC), state="readonly", width=8)
        self.kec.set("Sedang")
        self.kec.pack(side="left")
        body = ttk.Frame(parent, style="Plain.TFrame")
        body.pack(fill="both", expand=True)
        self.fig = Figure(figsize=(11, 5.6), dpi=100)
        self.cv = FigureCanvasTkAgg(self.fig, master=body)
        self.cv.get_tk_widget().pack(fill="both", expand=True)
        self.panel = ui.RichPanel(parent, fs)
        self.panel.configure(height=int(210 * max(1.0, fs / 11)))
        self.panel.pack(fill="x")
        self.go(0)

    # ------------------------------------------------------------ navigasi
    def _scale(self, v):
        i = int(round(float(v)))
        if i != self.step:
            self.go(i, from_scale=True)

    def toggle(self):
        self.play = not self.play
        self.bplay.configure(text="⏸ Jeda" if self.play else "▶ Putar")
        if self.play:
            if self.step >= self.n - 1:
                self.go(0)
            self._tick()

    def go(self, i, from_scale=False):
        self.step = max(0, min(self.n - 1, i))
        if not from_scale:
            self.sc.set(self.step)
        self.fr = 0
        self._setup()
        self._frame()
        if not self.play:
            self._tick_once()

    def _tick_once(self):
        if self.job:
            try:
                self.cv.get_tk_widget().after_cancel(self.job)
            except Exception:
                pass
        self.job = self.cv.get_tk_widget().after(KEC[self.kec.get()], self._anim_only)

    def _anim_only(self):
        self.job = None
        if not self.cv.get_tk_widget().winfo_exists():
            return
        if self.fr < NF:
            self.fr += 1
            self._frame()
            if not self.play:
                self._tick_once()

    def _tick(self):
        if not self.play or not self.cv.get_tk_widget().winfo_exists():
            return
        self.fr += 1
        if self.fr > NF + TAHAN:
            if self.step >= self.n - 1:
                self.toggle()
                return
            self.go(self.step + 1)
        else:
            self._frame()
        self.job = self.cv.get_tk_widget().after(KEC[self.kec.get()], self._tick)

    # ------------------------------------------------------------ tiap lapisan
    def _setup(self):
        f = self.fig
        f.clear()
        s = self.step
        if s == 0:
            self.lbl.configure(text="Input")
            ax = f.add_subplot(1, 2, 1)
            ax.imshow(self.img)
            ax.set_title("Foto masuk 224×224×3 (0–255)", fontsize=self.fs)
            ax.axis("off")
            ax2 = f.add_subplot(1, 2, 2)
            ax2.imshow(self.d["masuk"][:, :, 0], cmap="gray", vmin=-1, vmax=1)
            ax2.set_title("Setelah normalisasi x/127,5 − 1 (−1…1)", fontsize=self.fs)
            ax2.axis("off")
            self._panel_input()
            self.cv.draw_idle()
            return
        if s == self.n - 1:
            self.lbl.configure(text="Akhir: GAP → skor")
            self._setup_akhir()
            return
        r = self.L[s - 1]
        self.r = r
        self.lbl.configure(text=f"Lapisan {s} dari {len(self.L)}")
        out = r["keluar"]
        flat = out.reshape(-1, out.shape[2])
        self.ch = int(np.argmax(flat.std(0)))
        if r["jenis"] == "dw":
            self.cin = self.ch
        else:
            w = r["w"][:, :, :, self.ch]
            kontrib = np.abs(w).sum((0, 1)) * np.abs(r["masuk"]).reshape(-1, r["cin"]).mean(0)
            self.cin = int(np.argmax(kontrib))
        self.gam = self.d["masuk"][:, :, 0]
        self.lab = CI.tebak(out[:, :, self.ch], self.gam, self._kern(self.ch))
        f.suptitle(f"Filter ke-{self.ch + 1} dari {r['cout']}: {self.lab[0]}   ·   {self.lab[1]}",
                   fontsize=self.fs + 1, weight="bold", x=0.02, ha="left", y=0.995)
        gs = f.add_gridspec(3, 8, height_ratios=[3.0, 1.25, 1.05], hspace=0.42, wspace=0.4, top=0.9, bottom=0.03,
                            left=0.02, right=0.98)
        self.ax_in = f.add_subplot(gs[0, 0:3])
        self.ax_w = f.add_subplot(gs[0, 3:5])
        self.ax_out = f.add_subplot(gs[0, 5:8])
        xin = r["masuk"][:, :, self.cin]
        if s == 1:
            self.ax_in.imshow(r["masuk"][:, :, 0], cmap="gray", vmin=-1, vmax=1)
            self.ax_in.set_title("Masuk: foto ternormalisasi", fontsize=self.fs - 1)
        else:
            self.ax_in.imshow(xin, cmap="magma")
            self.ax_in.set_title(f"Masuk {r['hin']}×{r['hin']}×{r['cin']} · kanal {self.cin + 1}", fontsize=self.fs - 1)
        self.ax_in.axis("off")
        k = r["k"]
        self.win = mpatches.Rectangle((0, 0), k, k, fill=False, ec="#22D3EE", lw=2.2)
        self.ax_in.add_patch(self.win)
        self._gambar_bobot()
        self.vmax = float(out[:, :, self.ch].max()) or 1.0
        self.full = out[:, :, self.ch]
        self.im_out = self.ax_out.imshow(np.full_like(self.full, np.nan), cmap="magma", vmin=0, vmax=self.vmax)
        self.ax_out.set_title(f"Keluar {r['hout']}×{r['hout']}×{r['cout']} · kanal {self.ch + 1}", fontsize=self.fs - 1)
        self.ax_out.axis("off")
        self.dot = mpatches.Rectangle((0, 0), 1, 1, fill=False, ec="#22D3EE", lw=1.8)
        self.ax_out.add_patch(self.dot)
        # baris hitungan
        self.ax_c = f.add_subplot(gs[1, 0:5])
        self.ax_c.axis("off")
        self.ax_c.set_xlim(0, 1)
        self.ax_c.set_ylim(0, 1)
        self._siap_hitung()
        ax_l = f.add_subplot(gs[1, 5:8])
        ax_l.axis("off")
        ax_l.text(0, 0.95, f"Yang ditangkap kanal {self.ch + 1}:", fontsize=self.fs - 1, color="#475569", va="top",
                  transform=ax_l.transAxes)
        ax_l.text(0, 0.68, self.lab[0], fontsize=self.fs + 2, weight="bold", color="#BE123C", va="top", transform=ax_l.transAxes)
        ax_l.text(0, 0.36, "contoh: " + self.lab[1], fontsize=self.fs - 1, va="top", transform=ax_l.transAxes, wrap=True)
        ax_l.text(0, 0.08, "dasar tebakan: " + self.lab[2], fontsize=self.fs - 3, color="#64748B", va="top",
                  transform=ax_l.transAxes, wrap=True)
        top8 = np.argsort(flat.std(0))[::-1][:8]
        self.small = []
        for j, c in enumerate(top8):
            a = f.add_subplot(gs[2, j])
            a.imshow(out[:, :, c], cmap="magma")
            lb = CI.tebak(out[:, :, c], self.gam, self._kern(c))[0]
            a.set_title(f"kanal {c + 1}\n{lb}", fontsize=self.fs - 3)
            a.axis("off")
            a.set_visible(False)
            self.small.append(a)
        self.txt = None
        self._panel_lapisan(r, s)

    def _kern(self, c):
        r = self.r
        if r["jenis"] == "dw":
            return r["w"][:, :, c, 0]
        if r["jenis"] == "3x3":
            return r["w"][:, :, :, c].sum(2)
        return None

    def _siap_hitung(self):
        ax, r = self.ax_c, self.r
        self.cells_in, self.cells_w, self.terms = [], [], []
        if r["k"] == 3:
            cw = 0.075
            for i in range(3):
                for j in range(3):
                    x0, y0 = 0.02 + j * cw, 0.68 - i * 0.3
                    rc = mpatches.Rectangle((x0, y0), cw * 0.95, 0.27, transform=ax.transAxes, fc="#E2E8F0", ec="white")
                    ax.add_patch(rc)
                    t = ax.text(x0 + cw * 0.47, y0 + 0.135, "", ha="center", va="center", fontsize=self.fs - 2,
                                transform=ax.transAxes)
                    self.cells_in.append((rc, t))
            ax.text(0.27, 0.5, "×", ha="center", va="center", fontsize=self.fs + 4, transform=ax.transAxes)
            kern = self._kern(self.ch) if r["jenis"] == "dw" else r["w"][:, :, 0, self.ch]
            lim = float(np.abs(kern).max()) or 1
            for i in range(3):
                for j in range(3):
                    x0, y0 = 0.31 + j * cw, 0.68 - i * 0.3
                    v = float(kern[i, j])
                    col = (1, 1 - min(1, v / lim) * 0.6, 1 - min(1, v / lim) * 0.6) if v > 0 else \
                        (1 + max(-1, v / lim) * 0.6, 1 + max(-1, v / lim) * 0.35, 1)
                    ax.add_patch(mpatches.Rectangle((x0, y0), cw * 0.95, 0.27, transform=ax.transAxes, fc=col, ec="white"))
                    ax.text(x0 + cw * 0.47, y0 + 0.135, angka(v), ha="center", va="center", fontsize=self.fs - 2,
                            weight="bold", transform=ax.transAxes)
            sub = "kanal R saja; + kanal G dan B" if r["jenis"] == "3x3" else "9 bobot asli kanal ini"
            ax.text(0.31, -0.08, f"bobot ({sub})", fontsize=self.fs - 3, color="#64748B", transform=ax.transAxes)
            ax.text(0.02, -0.08, "angka masuk (kotak biru muda)", fontsize=self.fs - 3, color="#64748B", transform=ax.transAxes)
            self.hasil = ax.text(0.57, 0.5, "", va="center", fontsize=self.fs, transform=ax.transAxes)
        else:
            ax.text(0.0, 0.97, f"1×1: {r['cin']} angka di satu titik × {r['cin']} bobot, lalu dijumlah (6 suku terbesar):",
                    fontsize=self.fs - 2, color="#475569", va="top", transform=ax.transAxes)
            for i in range(6):
                self.terms.append(ax.text(0.0 + (i % 2) * 0.5, 0.74 - (i // 2) * 0.22, "", fontsize=self.fs - 2,
                                          transform=ax.transAxes, va="center"))
            self.hasil = ax.text(0.0, -0.04, "", fontsize=self.fs - 1, weight="bold", transform=ax.transAxes, va="bottom")

    def _gambar_bobot(self):
        r, ax = self.r, self.ax_w
        w = r["w"]
        if r["jenis"] == "dw":
            m = w[:, :, self.ch, 0]
            judul = f"Filter depthwise kanal {self.ch + 1}\n(9 bobot asli)"
        elif r["k"] == 3:
            m = w[:, :, 0, self.ch]
            judul = f"Filter {self.ch + 1} dari 32 · kanal R\n(3×3×3 = 27 bobot asli)"
        else:
            v = w[0, 0, :, self.ch]
            cols = np.where(v >= 0, "#E11D48", "#0EA5E9")
            ax.bar(np.arange(len(v)), v, color=cols, width=1.0)
            ax.bar([self.cin], [v[self.cin]], color="#0F172A", width=max(1.0, len(v) / 60))
            ax.axhline(0, color="#94A3B8", lw=0.8)
            ax.set_title(f"Filter 1×1 ke-{self.ch + 1}: {len(v)} bobot asli\n(satu per kanal masuk)", fontsize=self.fs - 1)
            ax.set_xlabel("kanal masuk", fontsize=self.fs - 2)
            ax.tick_params(labelsize=self.fs - 3)
            return
        lim = float(np.abs(m).max()) or 1
        ax.imshow(m, cmap="coolwarm", vmin=-lim, vmax=lim)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, angka(m[i, j]), ha="center", va="center", fontsize=self.fs - 1, weight="bold")
        ax.set_title(judul, fontsize=self.fs - 1)
        ax.set_xticks([])
        ax.set_yticks([])

    def _frame(self):
        s = self.step
        if s == 0 or s == self.n - 1:
            return
        r = self.r
        h = r["hout"]
        t = min(1.0, self.fr / NF)
        idx = int(t * (h * h - 1))
        y, x = divmod(idx, h)
        k, st = r["k"], r["s"]
        if k == 1:
            cy, cx = y, x
        elif st == 2:
            cy, cx = 2 * y + 1, 2 * x + 1
        else:
            cy, cx = y, x
        vis = max(k, r["hin"] / 40)
        self.win.set_xy((cx - vis / 2, cy - vis / 2))
        self.win.set_width(vis)
        self.win.set_height(vis)
        img = np.full_like(self.full, np.nan)
        img[:y] = self.full[:y]
        img[y, :x + 1] = self.full[y, :x + 1]
        if t >= 1:
            img = self.full
        self.im_out.set_data(img)
        dv = max(1, h / 40)
        self.dot.set_xy((x - dv / 2, y - dv / 2))
        self.dot.set_width(dv)
        self.dot.set_height(dv)
        mentah, bn, keluar = r["mentah"][y, x, self.ch], r["bn"][y, x, self.ch], r["keluar"][y, x, self.ch]
        akt = "ReLU6" if r["relu"] else "tanpa ReLU"
        xin = r["masuk"]
        if k == 3:
            ch_in = 0 if r["jenis"] == "3x3" else self.ch
            for i in range(3):
                for j in range(3):
                    if st == 2:
                        yy, xx = 2 * y + i, 2 * x + j
                    else:
                        yy, xx = y + i - 1, x + j - 1
                    inside = 0 <= yy < xin.shape[0] and 0 <= xx < xin.shape[1]
                    v = float(xin[yy, xx, ch_in]) if inside else 0.0
                    rc, tt = self.cells_in[i * 3 + j]
                    tt.set_text(angka(v) if inside else "0 (pad)")
                    g = 0.55 + 0.4 * max(-1, min(1, v / 3)) if r["jenis"] != "3x3" else (v + 1) / 2
                    g = max(0.05, min(0.95, g))
                    rc.set_facecolor((g * 0.85, g * 0.92, 1.0))
            self.hasil.set_text(f"= Σ {angka(mentah)}\n→ BN {angka(bn)}\n→ {akt} {angka(keluar)}")
        else:
            vec = xin[y, x, :]
            wv = r["w"][0, 0, :, self.ch]
            prod = vec * wv
            top = np.argsort(np.abs(prod))[::-1][:6]
            for tt, c in zip(self.terms, top):
                tt.set_text(f"k{c + 1}: {angka(float(vec[c]))} × {angka(float(wv[c]))} = {angka(float(prod[c]))}")
            self.hasil.set_text(f"titik ({y + 1}, {x + 1}):  Σ semua {r['cin']} suku = {angka(mentah)}  →  BN {angka(bn)}  →  {akt} {angka(keluar)}")
        for a in self.small:
            a.set_visible(t >= 1)
        self.cv.draw_idle()

    # ------------------------------------------------------------ teks panel
    def _status(self, r):
        if r["latih"]:
            return ("warn", "Bobot ImageNet yang DISETEL ULANG saat fine-tuning (tahap 2, LR 1e-5): angkanya berawal dari "
                            "pretrained ImageNet lalu digeser sedikit oleh data X-ray kalian.")
        return ("ok", "Bobot BAWAAN ImageNet (dibekukan): angka ini persis hasil pelatihan Google pada 1,2 juta foto "
                      "ImageNet dan tidak berubah selama kalian melatih model.")

    def _panel_input(self):
        self.panel.set([("h2", "Input 224×224×3"),
                        ("p", "Foto contoh dari Langkah 4 (sudah grayscale, CLAHE, padding, resize, tiga kanal). Di dalam "
                              "model, nilainya dinormalisasi: x′ = x / 127,5 − 1, jadi 0–255 menjadi −1…1."),
                        ("p", f"Animasi ini memakai bobot ASLI model kalian ({len(self.L)} lapisan konvolusi). Tekan ▶ Putar "
                              "atau › untuk masuk ke lapisan pertama.")] + self._cek_blocks())

    def _cek_blocks(self):
        if self.cek is None:
            return [("n", f"Skor dari hitungan animasi: {angka(self.d['p'], 3)}. Muat model (Langkah 5–7) untuk "
                          "membandingkannya dengan model.predict.")]
        beda = abs(self.cek - self.d["p"])
        tipe = "ok" if beda < 1e-3 else "warn"
        return [(tipe, f"Cek: skor hitungan animasi {angka(self.d['p'], 4)} vs model.predict {angka(self.cek, 4)} "
                       f"(selisih {angka(beda, 5)}).")]

    def _panel_lapisan(self, r, s):
        I, K, S, Co, Ci = r["hin"], r["k"], r["s"], r["cout"], r["cin"]
        if K == 1:
            rum = f"O = ⌊({I} + 0 − 1) / 1⌋ + 1 = {r['hout']}"
            ket = "Filter 1×1 hanya melihat 1 titik: tanpa padding dan tanpa lompatan, ukuran tetap."
        elif S == 2:
            rum = f"O = ⌊({I} + 1 − 3) / 2⌋ + 1 = {r['hout']}"
            ket = ("Stride 2: Keras menambah 1 baris nol di bawah dan 1 kolom di kanan, lalu filter melompat 2 kotak. "
                   "Hasilnya sama dengan rumus P=1 di keempat sisi: ukuran menjadi separuh.")
        else:
            rum = f"O = ⌊({I} + 2 − 3) / 1⌋ + 1 = {r['hout']}"
            ket = "Padding 1 di setiap sisi (total 2) dan stride 1: ukuran tetap."
        nm = r["nama"]
        if r["jenis"] == "3x3":
            judul, isi = "Konvolusi awal 3×3 (Conv1)", (f"{Co} filter berukuran 3×3×3. Setiap filter membaca 3×3 piksel di ketiga "
                                                         "kanal sekaligus (27 angka), dikali bobot, dijumlah, lalu digeser.")
        elif r["jenis"] == "dw":
            judul, isi = "Depthwise 3×3", (f"Setiap dari {Ci} kanal disaring sendiri oleh filter 3×3 miliknya (9 bobot per "
                                           f"kanal, total {ribu(r['param'])} bobot). Jumlah kanal tetap {Co}.")
        elif nm == "Conv_1":
            judul, isi = "Konvolusi 1×1 terakhir (Conv_1)", (f"{Co} filter 1×1, masing-masing {Ci} bobot. Di setiap titik, {Ci} "
                                                             f"angka kanal digabung menjadi 1 angka, {Co} kali. Inilah peta fitur 7×7×1280.")
        elif Co > Ci:
            judul, isi = "Expand 1×1", (f"{Co} filter 1×1, masing-masing {Ci} bobot: kanal diperlebar {Ci} → {Co} "
                                        f"(×{Co // Ci}) supaya ada ruang kerja.")
        else:
            judul, isi = "Project 1×1", (f"{Co} filter 1×1, masing-masing {Ci} bobot: kanal diringkas {Ci} → {Co}. "
                                         "Tidak memakai ReLU6 (linear bottleneck) supaya informasi tidak terbuang.")
        blok = str(int(nm.split("_")[1]) + 1) if nm.startswith("block_") else ("1" if nm.startswith("expanded") else "")
        w = r["w"]
        blocks = [("h2", f"{s}. {judul}" + (f" · blok {blok} dari 17" if blok else "")),
                  ("big", f"{I}×{I}×{Ci}  →  {r['hout']}×{r['hout']}×{Co}"),
                  ("p", isi),
                  ("p", f"Rumus ukuran: {rum}. {ket}"),
                  self._status(r),
                  ("kv", [("Nama lapisan di model", nm), ("Jumlah bobot", ribu(r["param"])),
                          ("Bobot terkecil / terbesar", f"{angka(float(w.min()), 3)} / {angka(float(w.max()), 3)}"),
                          ("Perkalian lapisan ini", juta(r["kali"])),
                          ("Setelah konvolusi", "Batch Normalization lalu " + ("ReLU6" if r["relu"] else "tanpa aktivasi"))])]
        if r["shortcut"]:
            blocks.append(("b", "Shortcut: hasil blok ini ditambahkan dengan input blok (ukuran dan kanal sama)."))
        self.panel.set(blocks)

    # ------------------------------------------------------------ akhir
    def _setup_akhir(self):
        f, d = self.fig, self.d
        last = self.L[-1]["keluar"]
        contrib = d["gap"] * d["w_dense"]
        order = np.argsort(np.abs(contrib))[::-1][:12][::-1]
        gs = f.add_gridspec(1, 2, width_ratios=[1, 1.3], wspace=0.35)
        a = f.add_subplot(gs[0, 0])
        c = int(order[-1])
        a.imshow(self.img)
        a.imshow(np.kron(last[:, :, c], np.ones((32, 32))), cmap="magma", alpha=0.55)
        a.set_title(f"Peta 7×7 kanal {c + 1} (paling berpengaruh) di atas foto", fontsize=self.fs - 1)
        a.axis("off")
        b = f.add_subplot(gs[0, 1])
        cols = ["#E11D48" if v > 0 else "#0EA5E9" for v in contrib[order]]
        b.barh(range(len(order)), contrib[order], color=cols)
        b.set_yticks(range(len(order)), [f"ciri {i + 1}: {angka(d['gap'][i])} × {angka(d['w_dense'][i])}" for i in order],
                     fontsize=self.fs - 3)
        b.axvline(0, color="#94A3B8", lw=0.8)
        b.set_title(f"12 ciri paling berpengaruh: GAP × bobot Dense\nz = {angka(d['z'])}  →  p = {angka(d['p'], 3)}",
                    fontsize=self.fs - 1)
        b.tick_params(axis="x", labelsize=self.fs - 3)
        self.cv.draw_idle()
        self.panel.set([("h2", "Setelah 7×7×1280: GAP → Dropout → Dense(1) → Sigmoid"),
                        ("p", "GAP merata-rata setiap peta 7×7 menjadi 1 angka (1.280 angka). Dense mengalikan setiap angka dengan "
                              "bobotnya dan menjumlahkan semuanya ditambah bias; merah mendorong ke pneumonia, biru ke normal. "
                              "Dropout tidak aktif saat dipakai."),
                        ("big", f"z = {angka(d['z'])}   →   p = {angka(d['p'], 3)}"),
                        ("kv", [("Bias Dense", angka(d["b_dense"], 3)), ("Jumlah bobot Dense", "1.281 (1.280 + 1 bias)"),
                                ("Status bobot Dense", "dilatih dari nol oleh data kalian (tahap 1 dan 2)")])] + self._cek_blocks())
