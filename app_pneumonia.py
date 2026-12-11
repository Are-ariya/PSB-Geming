"""
Aplikasi Deteksi Pneumonia pada Citra X-Ray Dada
Transfer Learning + Visualisasi Grad-CAM — 7 langkah (versi 4, interaktif)

Jalankan:  python app_pneumonia.py [folder_dataset]
"""
import os
import sys
import time
import queue
import threading
import traceback

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

if sys.platform == "win32":
    try:
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass

import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
import matplotlib.patches as mpatches
from matplotlib import cm as mcm
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

import pneumonia_core as core
import konten as K
import ui
from ui import C

APP_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(APP_DIR, "hasil")
os.makedirs(OUT_DIR, exist_ok=True)

JUDUL = "Deteksi Pneumonia pada Citra X-Ray Dada Menggunakan Transfer Learning dengan Visualisasi Grad-CAM"
TIM = [("Rahmat Yuwanto", "5049251058"), ("M. Rangga Satria", "5049251051"),
       ("Ariya Abraham R", "5049251030"), ("Azka Afkarina", "5049251040"),
       ("Tsamara Rhea Maheswari", "5049251005"), ("Neina Nur Rahmania", "5049251048")]
PEMBIMBING = "Prof. Adhi"
STEP_NAMES = ["Muat Dataset", "Eksplorasi Data (EDA)", "Bagi Data per Pasien", "Preprocessing",
              "Bangun Model", "Latih Model", "Evaluasi & Grad-CAM"]
BLUE, ORANGE = "#3B82F6", "#F97316"


def fmt_int(n):
    return f"{int(n):,}".replace(",", ".")


def fmt_num(x, d=1):
    return f"{x:.{d}f}".replace(".", ",")


class App:
    def __init__(self, root, dataset_dir=""):
        self.root = root
        self.q = queue.Queue()
        self.busy = False
        self.stop_flag = False
        self.dataset_root = None
        self.df = None
        self.train = self.val = self.test = None
        self.model = None
        self.meta = None
        self.history = {}
        self.eval = None
        self.pp_res = None
        self.done = set()
        self.cur = -1
        self.canvas = None
        self.fig = None
        self.tree = None
        self._setup_window()
        ui.setup_style(root, self.fs)
        self.formula_win = ui.TabWindow(root, "Penjelasan rumus", self.fs)
        self.how_win = ui.TabWindow(root, "Cara kerja tiap proses", self.fs)
        self._build_layout()
        self.var_folder.set(dataset_dir or "")
        self.show_home()
        self.root.after(100, self._poll_queue)
        if dataset_dir and os.path.isdir(dataset_dir):
            self.log(f"Folder dataset dari file .bat: {dataset_dir}")

    # ================================================================== kerangka tampilan
    def _setup_window(self):
        r = self.root
        r.title("Deteksi Pneumonia pada Citra X-Ray Dada — Transfer Learning + Grad-CAM (v4.13)")
        self.sw, self.sh = r.winfo_screenwidth(), r.winfo_screenheight()
        self.dpi = r.winfo_fpixels("1i")
        self.scale = max(1.0, self.dpi / 96.0)
        r.tk.call("tk", "scaling", self.dpi / 72.0)
        w, h = int(self.sw * 0.94), int(self.sh * 0.9)
        r.geometry(f"{w}x{h}+{(self.sw - w) // 2}+{max(0, (self.sh - h) // 3)}")
        r.minsize(int(min(1150 * self.scale, self.sw * 0.7)), int(min(680 * self.scale, self.sh * 0.7)))
        if sys.platform == "win32":
            try:
                r.state("zoomed")
            except tk.TclError:
                pass
        self.fs = 10 if self.sh <= 800 else 11
        matplotlib.rcParams.update({
            "font.size": self.fs - 1, "axes.titlesize": self.fs + 1, "axes.titleweight": "bold",
            "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#CBD5E1",
            "axes.labelcolor": "#334155", "xtick.color": "#475569", "ytick.color": "#475569",
            "axes.grid": False, "grid.color": "#E2E8F0", "figure.facecolor": "white",
            "axes.prop_cycle": matplotlib.cycler(color=[BLUE, ORANGE, "#10B981", "#8B5CF6"])})

    def _build_layout(self):
        self.var_folder = tk.StringVar()
        fs = self.fs
        side = tk.Frame(self.root, bg=C["side"], width=int(min(290 * self.scale, self.sw * 0.19)))
        side.pack(side="left", fill="y")
        side.pack_propagate(False)
        tk.Label(side, text="Deteksi Pneumonia", bg=C["side"], fg="white", anchor="w",
                 font=(ui.FONT, fs + 4, "bold")).pack(fill="x", padx=20, pady=(22, 0))
        tk.Label(side, text="Rontgen dada · Transfer Learning · Grad-CAM", bg=C["side"], fg="#94A3B8",
                 anchor="w", font=(ui.FONT, fs - 2)).pack(fill="x", padx=20, pady=(2, 18))
        self.nav = []
        items = [("⌂", "Beranda")] + [(str(i + 1), n) for i, n in enumerate(STEP_NAMES)]
        for i, (num, name) in enumerate(items):
            f = tk.Frame(side, bg=C["side"], cursor="hand2")
            f.pack(fill="x", padx=10, pady=2)
            badge = tk.Label(f, text=num, width=3, bg="#1E293B", fg="#CBD5E1", font=(ui.FONT, fs - 1, "bold"))
            badge.pack(side="left", padx=(8, 10), pady=8)
            lab = tk.Label(f, text=name, bg=C["side"], fg=C["side_txt"], anchor="w", font=(ui.FONT, fs))
            lab.pack(side="left", fill="x", expand=True)
            cmd = (lambda: self.show_home()) if i == 0 else (lambda j=i - 1: self.show_step(j))
            for w in (f, badge, lab):
                w.bind("<Button-1>", lambda e, c=cmd: c())
            self.nav.append((f, badge, lab))
        tk.Label(side, text="Alat bantu belajar,\nbukan alat diagnosis.", bg=C["side"], fg="#64748B", justify="left",
                 font=(ui.FONT, fs - 2)).pack(side="bottom", anchor="w", padx=20, pady=14)

        main = ttk.Frame(self.root)
        main.pack(side="left", fill="both", expand=True)
        head = ttk.Frame(main)
        head.pack(fill="x", padx=22, pady=(16, 4))
        self.lbl_kick = ttk.Label(head, text="", style="Kicker.TLabel")
        self.lbl_kick.pack(anchor="w")
        self.lbl_title = ttk.Label(head, text="", style="Title.TLabel")
        self.lbl_title.pack(anchor="w")
        self.lbl_info = ttk.Label(head, text="", style="Info.TLabel", padding=(14, 9), justify="left")
        self.lbl_info.pack(fill="x", pady=(8, 0))
        head.bind("<Configure>", lambda e: self.lbl_info.configure(wraplength=max(300, e.width - 40)))
        self.controls = ttk.Frame(main)
        self.controls.pack(fill="x", padx=22, pady=(8, 6))

        bottom = ttk.Frame(main)
        bottom.pack(side="bottom", fill="x", padx=22, pady=(0, 10))
        bar = ttk.Frame(bottom)
        bar.pack(fill="x")
        self.prog = ttk.Progressbar(bar, mode="determinate", maximum=100)
        self.prog.pack(side="left", fill="x", expand=True, pady=4)
        self.lbl_status = ttk.Label(bar, text="Siap", width=42, anchor="e", style="Muted.TLabel")
        self.lbl_status.pack(side="right", padx=(10, 0))
        self.txt = tk.Text(bottom, height=4, font=(ui.MONO, fs - 2), bg="#0F172A", fg="#CBD5E1", bd=0,
                           insertbackground="white", wrap="word", padx=10, pady=6)
        self.txt.pack(fill="x")

        pw = ttk.PanedWindow(main, orient="horizontal")
        pw.pack(fill="both", expand=True, padx=22, pady=(4, 8))
        vcard = ttk.Frame(pw, style="Card.TFrame", padding=10)
        pcard = ttk.Frame(pw, style="Card.TFrame", padding=2)
        pw.add(vcard, weight=3)
        pw.add(pcard, weight=2)
        self.view = ttk.Frame(vcard, style="Plain.TFrame")
        self.view.pack(fill="both", expand=True)
        self.body = ttk.Frame(self.view, style="Plain.TFrame")
        self.body.pack(fill="both", expand=True)
        self.panel = ui.RichPanel(pcard, fs, on_formula=self.open_formula)
        self.panel.pack(fill="both", expand=True)

    # ================================================================== util
    def log(self, msg):
        self.txt.insert("end", time.strftime("[%H:%M:%S] ") + msg + "\n")
        self.txt.see("end")

    def status(self, msg, pct=None):
        self.lbl_status.configure(text=msg)
        if pct is not None:
            self.prog["value"] = pct

    def clear_controls(self):
        for w in self.controls.winfo_children():
            w.destroy()

    def clear_body(self):
        for w in self.body.winfo_children():
            w.destroy()
        self.canvas = None
        self.fig = None

    def show_table(self, columns, rows, height=8, parent=None, before=None):
        """Tabel (Treeview). Tanpa parent: di atas area gambar."""
        if parent is None:
            if self.tree is not None:
                try:
                    self.tree.master.destroy()
                except tk.TclError:
                    pass
                self.tree = None
            if columns is None:
                return None
        fr = ttk.Frame(parent or self.view, style="Plain.TFrame")
        if parent is None:
            fr.pack(side="top", fill="x", before=self.body, pady=(0, 8))
        else:
            fr.pack(side="top", fill="x", pady=(0, 8), before=before) if before else fr.pack(side="top", fill="x",
                                                                                              pady=(0, 8))
        tv = ttk.Treeview(fr, columns=columns, show="headings", height=min(height, max(1, len(rows))))
        for c in columns:
            tv.heading(c, text=c)
            tv.column(c, anchor="center", width=int(105 * self.scale), stretch=True)
        for i, r in enumerate(rows):
            tv.insert("", "end", values=r, tags=("odd" if i % 2 else "even",))
        tv.tag_configure("odd", background="#F8FAFC")
        if len(rows) > height:
            sb = ttk.Scrollbar(fr, orient="vertical", command=tv.yview)
            tv.configure(yscrollcommand=sb.set)
            sb.pack(side="right", fill="y")
        tv.pack(fill="x")
        if parent is None:
            self.tree = tv
        return tv

    def new_fig(self):
        if self.canvas is None:
            self.clear_body()
            self.fig = Figure(dpi=self.dpi * 0.85, facecolor="white")
            self.canvas = FigureCanvasTkAgg(self.fig, master=self.body)
            self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.fig.clear()
        return self.fig

    def draw(self, tight=True):
        if self.fig is None:
            return
        if tight:
            try:
                self.fig.tight_layout()
            except Exception:
                pass
        self.canvas.draw_idle()

    def embed_fig(self, parent, height=None):
        fig = Figure(dpi=self.dpi * 0.85, facecolor="white")
        cv = FigureCanvasTkAgg(fig, master=parent)
        w = cv.get_tk_widget()
        if height:
            w.configure(height=height)
        w.pack(fill="both", expand=True)
        state = {"job": None}

        def relayout():
            state["job"] = None
            if not fig.axes or not getattr(fig, "_auto_relayout", False):
                return
            try:
                rect = getattr(fig, "_rect", None)
                fig.tight_layout(rect=rect) if rect else fig.tight_layout()
            except Exception:
                pass
            cv.draw_idle()

        def on_resize(_e):
            if state["job"] is not None:
                w.after_cancel(state["job"])
            state["job"] = w.after(120, relayout)
        w.bind("<Configure>", on_resize, add="+")
        return fig, cv

    def need(self, cond, msg):
        if not cond:
            messagebox.showwarning("Belum bisa", msg)
        return cond

    def panel_set(self, blocks):
        self.panel.set(blocks)

    def run_bg(self, func, done_cb, label):
        if self.busy:
            messagebox.showinfo("Sedang bekerja", "Tunggu proses sebelumnya selesai.")
            return
        self.busy = True
        self.status(label, 0)
        self.prog.configure(mode="indeterminate")
        self.prog.start(15)

        def worker():
            try:
                res = func()
                self.q.put(("done", done_cb, res))
            except Exception as e:
                self.q.put(("error", f"{type(e).__name__}: {e}", traceback.format_exc()))
        threading.Thread(target=worker, daemon=True).start()

    def _poll_queue(self):
        try:
            while True:
                item = self.q.get_nowait()
                kind = item[0]
                if kind == "log":
                    self.log(item[1])
                elif kind == "epoch":
                    self._on_epoch(item[1])
                elif kind == "progress":
                    self.prog.stop()
                    self.prog.configure(mode="determinate")
                    self.status(item[1], item[2])
                elif kind in ("done", "error"):
                    self.busy = False
                    self.prog.stop()
                    self.prog.configure(mode="determinate")
                    if kind == "done":
                        self.status("Selesai", 100)
                        item[1](item[2])
                    else:
                        self.status("Terjadi kesalahan", 0)
                        self.log("ERROR: " + item[1])
                        print(item[2])
                        messagebox.showerror("Kesalahan", item[1])
        except queue.Empty:
            pass
        self.root.after(100, self._poll_queue)

    # ================================================================== navigasi
    def _header(self, kicker, title, info):
        self.lbl_kick.configure(text=kicker)
        self.lbl_title.configure(text=title)
        self.lbl_info.configure(text=info)

    def mark_nav(self):
        for i, (f, badge, lab) in enumerate(self.nav):
            active = (i == 0 and self.cur == -1) or (i > 0 and self.cur == i - 1)
            done = i > 0 and (i - 1) in self.done
            bg = C["side_hi"] if active else C["side"]
            for w in (f, lab):
                w.configure(bg=bg)
            lab.configure(fg="white" if active else C["side_txt"],
                          font=(ui.FONT, self.fs, "bold" if active else "normal"))
            badge.configure(text="✓" if done and not active else (["⌂"] + [str(k + 1) for k in range(7)])[i],
                            bg=C["pri"] if active else ("#14532D" if done else "#1E293B"),
                            fg="white" if (active or done) else "#CBD5E1")

    def _reset_page(self):
        self.clear_controls()
        self.show_table(None, [])
        self.clear_body()

    def show_home(self):
        self.cur = -1
        self._header("PROTOTYPE APLIKASI", "Beranda", "Klik kotak langkah untuk membaca penjelasannya. "
                     "Rumus berwarna biru di panel kanan bisa diklik dan terbuka sebagai tab di jendela baru.")
        self._reset_page()
        r = ttk.Frame(self.controls)
        r.pack(fill="x")
        ttk.Button(r, text="▶  Mulai dari Langkah 1", style="Accent.TButton",
                   command=lambda: self.show_step(0)).pack(side="left")
        top = ttk.Frame(self.body, style="Plain.TFrame")
        top.pack(fill="x", pady=(4, 8))
        tk.Label(top, text=JUDUL, bg=C["card"], fg=C["ink"], font=(ui.FONT, self.fs + 7, "bold"), justify="left",
                 wraplength=int(self.sw * 0.42), anchor="w").pack(fill="x", padx=8)
        tk.Label(top, text=f"Dosen pembimbing: {PEMBIMBING}", bg=C["card"], fg=C["mut"],
                 font=(ui.FONT, self.fs), anchor="w").pack(fill="x", padx=8, pady=(6, 10))
        grid = tk.Frame(top, bg=C["card"])
        grid.pack(fill="x", padx=8)
        for i, (n, nrp) in enumerate(TIM):
            cell = tk.Frame(grid, bg="#F8FAFC", highlightbackground=C["line"], highlightthickness=1)
            cell.grid(row=i // 3, column=i % 3, sticky="nsew", padx=4, pady=4)
            tk.Label(cell, text=n, bg="#F8FAFC", fg=C["ink"], font=(ui.FONT, self.fs, "bold"), anchor="w").pack(
                fill="x", padx=10, pady=(6, 0))
            tk.Label(cell, text=f"NRP {nrp}", bg="#F8FAFC", fg=C["mut"], font=(ui.FONT, self.fs - 1), anchor="w").pack(
                fill="x", padx=10, pady=(0, 6))
        for c in range(3):
            grid.columnconfigure(c, weight=1)
        tk.Label(self.body, text="Alur 7 langkah — klik kotak", bg=C["card"], fg=C["mut"],
                 font=(ui.FONT, self.fs - 1, "bold"), anchor="w").pack(fill="x", padx=8, pady=(10, 0))
        nodes = [dict(key=str(s["no"]), text=f"{s['no']}. {s['judul']}", sub=s["sub"],
                      fill=C["pri_soft"] if s["no"] in (3, 4, 5, 7) else "#F1F5F9") for s in K.HOME_STEPS]
        rows = [("", nodes[:4]), ("", nodes[4:])]
        self.home_flow = ui.FlowCanvas(self.body, self.fs, rows, self._home_click, height=int(250 * self.scale))
        self.home_flow.pack(fill="x", pady=(0, 4))
        tiles = tk.Frame(self.body, bg=C["card"])
        tiles.pack(fill="x", padx=8, pady=(10, 0))
        stats = [("5.856", "foto rontgen dada anak"), ("2 kelas", "NORMAL dan PNEUMONIA"),
                 ("0 pasien", "di dua kelompok (bagi per pasien)"), ("MobileNetV2", "transfer learning + Grad-CAM")]
        for i, (big, small) in enumerate(stats):
            cell = tk.Frame(tiles, bg=C["pri_soft"])
            cell.grid(row=0, column=i, sticky="nsew", padx=4)
            tk.Label(cell, text=big, bg=C["pri_soft"], fg=C["pri"], font=(ui.FONT, self.fs + 3, "bold"), anchor="w").pack(
                fill="x", padx=10, pady=(10, 0))
            sl = tk.Label(cell, text=small, bg=C["pri_soft"], fg="#334155", font=(ui.FONT, self.fs - 1), anchor="w",
                          justify="left")
            sl.pack(fill="x", padx=10, pady=(0, 10))
            sl.bind("<Configure>", lambda e, w=sl: w.configure(wraplength=max(60, e.width - 4)))
            tiles.columnconfigure(i, weight=1)
        self.panel_set(K.HOME_WELCOME)
        self.mark_nav()

    def _home_click(self, key):
        s = K.HOME_STEPS[int(key) - 1]
        blocks = [("h1", f"Langkah {s['no']} · {s['judul']}"), ("h2", "Apa yang dilakukan?"), ("p", s["apa"]),
                  ("h2", "Kenapa perlu?"), ("p", s["kenapa"]), ("h2", "Hasilnya"), ("p", s["hasil"])]
        if s["rumus"]:
            blocks.append(("h2", "Rumus yang dipakai (klik untuk detail)"))
            blocks += [("f", nama, key_) for nama, key_ in s["rumus"]]
        blocks.append(("btn", f"Buka Langkah {s['no']}  ›", lambda n=s["no"]: self.show_step(n - 1)))
        self.panel_set(blocks)

    def show_step(self, i):
        self.cur = i
        self._header(f"LANGKAH {i + 1} DARI 7", f"Langkah {i + 1}. {STEP_NAMES[i]}", K.STEP_INFO[i + 1])
        self._reset_page()
        self.panel_set(K.STEP_PANEL.get(i + 1, [("h1", STEP_NAMES[i])]))
        getattr(self, f"page{i + 1}")()
        self.mark_nav()

    def _row(self, parent=None):
        f = ttk.Frame(parent or self.controls)
        f.pack(fill="x", pady=3)
        return f

    def _spin(self, parent, label, var, frm, to, inc, width=6):
        ttk.Label(parent, text=label, style="Card.TLabel" if str(parent.cget("style")).startswith("Plain")
                  else "TLabel").pack(side="left", padx=(0, 4))
        ttk.Spinbox(parent, from_=frm, to=to, increment=inc, textvariable=var, width=width).pack(side="left",
                                                                                                padx=(0, 16))

    # ================================================================== RUMUS (jendela tab)
    def open_formula(self, key):
        f = K.FORMULAS.get(key)
        if not f:
            return

        def build(fr):
            n = len(f["tex"])
            fig, cv = self.embed_fig(fr, height=int((70 + 62 * n) * self.scale))
            cv.get_tk_widget().pack_configure(fill="x", expand=False)
            for i, t in enumerate(f["tex"]):
                fig.text(0.04, 1 - (i + 0.62) / n, t, fontsize=self.fs + 9, va="center", color=C["ink"])
            cv.draw_idle()
            p = ui.RichPanel(fr, self.fs, on_formula=self.open_formula)
            p.pack(fill="both", expand=True)
            blocks = [("h1", f["judul"])]
            if f.get("simbol"):
                blocks += [("h2", "Arti tiap simbol"), ("kv", f["simbol"])]
            if f.get("langkah"):
                blocks.append(("h2", "Langkah menghitung"))
                blocks += [("b", f"{i + 1}. {s}") for i, s in enumerate(f["langkah"])]
            if f.get("analogi"):
                blocks += [("h2", "Bayangkan seperti ini"), ("p", f["analogi"])]
            ctx = self.formula_context(key)
            if ctx:
                blocks.append(("h2", "Dengan angka dari aplikasi ini"))
                blocks += [("ok" if i == len(ctx) - 1 else "b", c) for i, c in enumerate(ctx)]
            p.set(blocks)
        self.formula_win.add(key, f["judul"][:28], build)

    def formula_context(self, key):
        """Contoh hitungan memakai angka sungguhan dari data yang sedang dibuka."""
        out = []
        try:
            if key in ("grayscale", "clahe", "padding", "resize", "tigakanal", "normalisasi") and self.pp_res is not None:
                d = {s["key"]: s for s in self._pp_stages()}[key]
                out = [d["contoh"]]
            elif key == "class_weight" and self.train is not None:
                n0, n1 = int((self.train.y == 0).sum()), int((self.train.y == 1).sum())
                n = n0 + n1
                out = [f"Data latih: n = {fmt_int(n)}, NORMAL = {fmt_int(n0)}, PNEUMONIA = {fmt_int(n1)}",
                       f"w_NORMAL = {fmt_int(n)} / (2 × {fmt_int(n0)}) = {fmt_num(n / (2 * n0), 2)};  "
                       f"w_PNEUMONIA = {fmt_int(n)} / (2 × {fmt_int(n1)}) = {fmt_num(n / (2 * n1), 2)}"]
            elif key == "split" and getattr(self, "leak", None) is not None:
                lk = self.leak
                out = [f"latih ∩ validasi = {lk['latih_validasi']}, latih ∩ test = {lk['latih_test']}, "
                       f"validasi ∩ test = {lk['validasi_test']} pasien"]
            elif key in ("rotasi", "zoom", "geser", "kecerahan", "kontras") and getattr(self, "aug_last", None):
                a = self.aug_last
                out = {"rotasi": [f"θ = {fmt_num(a['theta'])}°: cos θ = {fmt_num(np.cos(np.radians(a['theta'])), 3)}, "
                                  f"sin θ = {fmt_num(np.sin(np.radians(a['theta'])), 3)}"],
                       "zoom": [f"z = {fmt_num(a['zoom'], 2)}"],
                       "geser": [f"tx = {fmt_num(a['tx'] * 100)}% lebar, ty = {fmt_num(a['ty'] * 100)}% tinggi"],
                       "kecerahan": [f"δ = {fmt_num(a['delta'], 2)} → nilai 120 menjadi 120 + {fmt_num(a['delta'], 2)} × 255 = "
                                     f"{fmt_num(120 + a['delta'] * 255)}"],
                       "kontras": [f"k = {fmt_num(a['k'], 2)}, μ = {fmt_num(a['mu'])} → nilai 150 menjadi "
                                   f"(150 − {fmt_num(a['mu'])}) × {fmt_num(a['k'], 2)} + {fmt_num(a['mu'])} = "
                                   f"{fmt_num((150 - a['mu']) * a['k'] + a['mu'])}"]}[key]
            elif key in ("akurasi", "sens", "spes", "presisi", "npv", "f1", "balanced", "auc", "youden") and \
                    getattr(self, "metrics", None):
                mk = {"sens": "sensitivitas", "spes": "spesifisitas", "npv": "NPV", "f1": "F1",
                      "balanced": "balanced_accuracy", "auc": "AUC"}.get(key, key)
                m = self.metrics
                if key == "youden":
                    out = [f"Sens + Spes − 1 = {fmt_num(m['sensitivitas'], 3)} + {fmt_num(m['spesifisitas'], 3)} − 1 = "
                           f"{fmt_num(m['sensitivitas'] + m['spesifisitas'] - 1, 3)}"]
                else:
                    spec = K.METRICS[mk]
                    val = m[mk]
                    out = [f"TP = {m['TP']}, TN = {m['TN']}, FP = {m['FP']}, FN = {m['FN']}",
                           f"{spec['hitung'](m)} = {fmt_num(100 * val) + '%' if mk not in ('F1', 'AUC') else fmt_num(val, 3)}"]
            elif key == "threshold" and getattr(self, "metrics", None):
                out = [f"Threshold yang sedang dipakai: {fmt_num(float(self.var_thr.get()), 2)}"]
        except Exception:
            out = []
        return out

    # ================================================================== LANGKAH 1
    def page1(self):
        r = self._row()
        ttk.Label(r, text="Folder dataset (folder X):").pack(side="left")
        ttk.Entry(r, textvariable=self.var_folder).pack(side="left", fill="x", expand=True, padx=6)
        ttk.Button(r, text="Pilih folder…", command=self._browse).pack(side="left")
        r2 = self._row()
        ttk.Button(r2, text="▶  Jalankan Langkah 1", style="Accent.TButton", command=self.run1).pack(side="left")
        ttk.Label(r2, text="Struktur: X/train, X/val, X/test → NORMAL & PNEUMONIA", style="Muted.TLabel").pack(
            side="left", padx=12)
        if self.df is not None:
            self._show1()

    def _browse(self):
        d = filedialog.askdirectory(title="Pilih folder dataset (folder X)")
        if d:
            self.var_folder.set(d)

    def run1(self):
        folder = self.var_folder.get().strip()
        if not self.need(folder and os.path.isdir(folder), "Pilih folder dataset yang benar dulu."):
            return
        self.log(f"Membaca folder: {folder}")
        self.run_bg(lambda: core.scan_dataset(folder), self._done1, "Membaca daftar gambar…")

    def _done1(self, res):
        self.dataset_root, self.df = res
        self.train = self.val = self.test = None
        self.pp_res = None
        self.done = {0}
        self.log(f"Total gambar: {len(self.df)} | pasien unik: {self.df['pasien'].nunique()}")
        self._show1()
        self.mark_nav()

    def _show1(self):
        t = core.count_table(self.df)
        rows = [(idx, *[fmt_int(v) for v in t.loc[idx]]) for idx in t.index]
        rows.append(("TOTAL", *[fmt_int(v) for v in t.sum()]))
        self.show_table(["Folder", "NORMAL", "PNEUMONIA", "Total"], rows)
        fig = self.new_fig()
        ax = fig.add_subplot(121)
        idx = list(t.index)
        x = np.arange(len(idx))
        ax.bar(x - 0.2, t["NORMAL"], 0.4, label="NORMAL", color=BLUE)
        ax.bar(x + 0.2, t["PNEUMONIA"], 0.4, label="PNEUMONIA", color=ORANGE)
        ax.set_xticks(x, idx)
        ax.set_title("Jumlah foto per folder")
        ax.set_ylim(0, float(t.values.max()) * 1.3)
        ax.legend(frameon=False, loc="upper left", fontsize=self.fs - 2)
        ax2 = fig.add_subplot(122)
        ax2.axis("off")
        contoh = self.df.groupby(["split", "label"]).head(1)[["split", "label", "pasien", "path"]]
        lines = ["Contoh isi tabel data:", ""] + [f"{r.split:5s} {r.label:9s} pasien={r.pasien:15s}\n      {os.path.basename(r.path)}"
                                                  for r in contoh.itertuples()]
        ax2.text(0, 1, "\n".join(lines), va="top", family="monospace", fontsize=self.fs - 1)
        ax2.text(0, 0.05, f"Total: {fmt_int(len(self.df))} foto dari {fmt_int(self.df['pasien'].nunique())} ID pasien",
                 fontsize=self.fs + 1, weight="bold", color=C["pri"])
        self.draw()

    # ================================================================== LANGKAH 2
    def page2(self):
        r = self._row()
        ttk.Button(r, text="▶  Jalankan Langkah 2", style="Accent.TButton", command=self.run2).pack(side="left")
        ttk.Button(r, text="Contoh foto lain", command=self.run2).pack(side="left", padx=8)

    def run2(self):
        if not self.need(self.df is not None, "Jalankan Langkah 1 dulu."):
            return
        df = self.df
        seed = int(time.time()) % 1000

        def job():
            sizes = core.sample_image_sizes(df, 300, seed)
            samples = {}
            for lab in core.CLASSES:
                sub = df[(df.label == lab) & (df.split == "train")]
                samples[lab] = [core.load_image(p, size=256) for p in sub.sample(min(3, len(sub)), random_state=seed)["path"]]
            return sizes, samples
        self.run_bg(job, self._done2, "Membaca contoh gambar…")

    def _done2(self, res):
        sizes, samples = res
        df = self.df
        t = core.count_table(df)
        fig = self.new_fig()
        gs = fig.add_gridspec(2, 5)
        ax = fig.add_subplot(gs[0, 0:2])
        x = np.arange(len(t.index))
        ax.bar(x - 0.2, t["NORMAL"], 0.4, label="NORMAL", color=BLUE)
        ax.bar(x + 0.2, t["PNEUMONIA"], 0.4, label="PNEUMONIA", color=ORANGE)
        ax.set_xticks(x, list(t.index))
        ax.set_title("Jumlah foto per folder")
        ax.set_ylim(0, float(t.values.max()) * 1.3)
        ax.legend(frameon=False, loc="upper left", fontsize=self.fs - 2)
        ax2 = fig.add_subplot(gs[1, 0:2])
        if len(sizes):
            ax2.scatter(sizes[:, 0], sizes[:, 1], s=8, alpha=0.5, color=BLUE)
        ax2.set_title("Ukuran asli (300 sampel)")
        ax2.set_xlabel("lebar (px)")
        ax2.set_ylabel("tinggi (px)")
        for i, lab in enumerate(core.CLASSES):
            for j, im in enumerate(samples[lab][:3]):
                a = fig.add_subplot(gs[i, 2 + j])
                a.imshow(im[:, :, 0], cmap="gray")
                a.set_title(lab, fontsize=self.fs - 1, color=BLUE if lab == "NORMAL" else ORANGE)
                a.axis("off")
        self.draw()
        tr = df[df.split.isin(["train", "val"])]
        ratio = (tr.y == 1).sum() / max(1, (tr.y == 0).sum())
        rows = [("Rasio PNEUMONIA : NORMAL (train+val)", f"{fmt_num(ratio, 2)} : 1"),
                ("Foto di folder val", int((df.split == 'val').sum())),
                ("Lebar asli min–maks (px)", f"{sizes[:, 0].min()}–{sizes[:, 0].max()}" if len(sizes) else "-"),
                ("Rata-rata foto per pasien", fmt_num(len(df) / df['pasien'].nunique(), 2))]
        self.show_table(["Temuan EDA", "Nilai"], rows)
        self.done.add(1)
        self.mark_nav()

    # ================================================================== LANGKAH 3
    def page3(self):
        self.var_val = getattr(self, "var_val", tk.DoubleVar(value=0.15))
        self.var_testf = getattr(self, "var_testf", tk.DoubleVar(value=0.10))
        self.var_seed = getattr(self, "var_seed", tk.IntVar(value=42))
        self.var_one = getattr(self, "var_one", tk.BooleanVar(value=False))
        self.var_split = getattr(self, "var_split", tk.StringVar(value="semua"))
        r = self._row()
        ttk.Label(r, text="Cara bagi:").pack(side="left", padx=(0, 6))
        cb = ttk.Combobox(r, state="readonly", width=70, values=list(core.SPLIT_MODES.values()))
        cb.set(core.SPLIT_MODES[self.var_split.get()] if self.var_split.get() in core.SPLIT_MODES else
               self.var_split.get())
        cb.pack(side="left")
        r2 = self._row()
        self._spin(r2, "Porsi validasi:", self.var_val, 0.05, 0.4, 0.05)
        self._spin(r2, "Porsi test:", self.var_testf, 0.05, 0.3, 0.05)
        self._spin(r2, "Seed:", self.var_seed, 0, 9999, 1)
        ttk.Checkbutton(r2, text="1 foto per pasien saja", variable=self.var_one).pack(side="left", padx=(0, 16))
        ttk.Button(r2, text="▶  Jalankan Langkah 3", style="Accent.TButton", command=self.run3).pack(side="left")
        self._split_cb = cb
        if self.train is not None:
            self._show3()

    def _split_key(self):
        v = self._split_cb.get() if hasattr(self, "_split_cb") else self.var_split.get()
        for k, txt in core.SPLIT_MODES.items():
            if v in (k, txt):
                return k
        return "semua"

    def run3(self):
        if not self.need(self.df is not None, "Jalankan Langkah 1 dulu."):
            return
        vf, tf_, seed = float(self.var_val.get()), float(self.var_testf.get()), int(self.var_seed.get())
        one, mode = bool(self.var_one.get()), self._split_key()
        self.var_split.set(mode)

        def job():
            df, info = (core.one_per_patient(self.df, per_group=(mode != "semua")) if one else (self.df, None))
            tr, va, te = core.split_by_mode(df, mode, vf, tf_, seed)
            return tr, va, te, info, mode
        self.run_bg(job, self._done3, "Membagi data per pasien…")

    def _done3(self, res):
        self.train, self.val, self.test, self.one_info, self.split_mode = res
        self.leak = core.leakage_report(self.train, self.val, self.test)
        lk = self.leak
        self.pp_res = None
        total = lk["latih_validasi"] + lk["latih_test"] + lk["validasi_test"]
        self.log(f"Latih {len(self.train)}, validasi {len(self.val)}, test {len(self.test)}. "
                 f"Kebocoran: {lk['latih_validasi']}/{lk['latih_test']}/{lk['validasi_test']} pasien. "
                 + ("VALID." if total == 0 else "PERHATIAN: ada pasien di dua bagian."))
        self.done.add(2)
        self._show3()
        self.mark_nav()

    def _show3(self):
        rows = []
        for name, d in (("Latih", self.train), ("Validasi", self.val), ("Test", self.test)):
            n0, n1 = int((d.y == 0).sum()), int((d.y == 1).sum())
            asal = ", ".join(f"{k} {v}" for k, v in d["split"].value_counts().sort_index().items())
            rows.append((name, fmt_int(n0), fmt_int(n1), fmt_int(len(d)), d["pasien"].nunique(),
                         f"{100 * n1 / max(1, len(d)):.1f}%", asal))
        self.show_table(["Bagian", "NORMAL", "PNEUMONIA", "Foto", "Pasien", "% pneumonia", "Asal folder"], rows)
        fig = self.new_fig()
        ax = fig.add_subplot(121)
        names = [r[0] for r in rows]
        sets = (self.train, self.val, self.test)
        n0s = [int((d.y == 0).sum()) for d in sets]
        n1s = [int((d.y == 1).sum()) for d in sets]
        ax.bar(names, n0s, label="NORMAL", color=BLUE)
        ax.bar(names, n1s, bottom=n0s, label="PNEUMONIA", color=ORANGE)
        for i, d in enumerate(sets):
            ax.text(i, len(d), f"{fmt_int(len(d))} foto\n{fmt_int(d['pasien'].nunique())} pasien", ha="center",
                    va="bottom", fontsize=self.fs - 1)
        ax.set_ylim(0, max(len(d) for d in sets) * 1.2)
        ax.set_title("Hasil pembagian (per pasien)" if self.split_mode != "gambar" else "Hasil pembagian (per gambar)")
        ax.legend(frameon=False)
        ax2 = fig.add_subplot(122)
        ax2.axis("off")
        lk = self.leak
        total = lk["latih_validasi"] + lk["latih_test"] + lk["validasi_test"]
        ax2.text(0, 0.98, "Cek kebocoran: pasien yang sama di dua bagian", fontsize=self.fs + 1, weight="bold", va="top")
        for i, (lab, key) in enumerate((("latih ∩ validasi", "latih_validasi"), ("latih ∩ test", "latih_test"),
                                         ("validasi ∩ test", "validasi_test"))):
            y = 0.82 - i * 0.13
            ok = lk[key] == 0
            ax2.add_patch(mpatches.FancyBboxPatch((0, y - 0.05), 0.9, 0.1, boxstyle="round,pad=0.01",
                                                  fc="#ECFDF5" if ok else "#FEF2F2", ec="none"))
            ax2.text(0.03, y, lab, va="center", fontsize=self.fs + 1)
            ax2.text(0.86, y, f"{lk[key]} pasien", va="center", ha="right", fontsize=self.fs + 1, weight="bold",
                     color=C["ok"] if ok else C["bad"])
        ax2.text(0, 0.36, "VALID: tidak ada pasien di dua bagian" if total == 0 else
                 "TIDAK VALID: ada pasien di dua bagian", fontsize=self.fs + 2, weight="bold",
                 color=C["ok"] if total == 0 else C["bad"])
        if getattr(self, "one_info", None):
            ax2.text(0, 0.24, f"1 foto per pasien: {fmt_int(self.one_info['gambar_sebelum'])} → "
                              f"{fmt_int(self.one_info['gambar_sesudah'])} foto", fontsize=self.fs)
        ax2.set_xlim(0, 1)
        ax2.set_ylim(0, 1)
        self.draw()
        cw = core.class_weights(self.train.y)
        self.panel_set(K.STEP_PANEL[3] + [("h2", "Hasil kamu"),
                                          ("ok" if total == 0 else "warn",
                                           f"Kebocoran {lk['latih_validasi']} / {lk['latih_test']} / {lk['validasi_test']} pasien"),
                                          ("kv", [("Bobot kelas NORMAL", fmt_num(cw[0], 2)),
                                                  ("Bobot kelas PNEUMONIA", fmt_num(cw[1], 2))])])

    # ================================================================== LANGKAH 4
    def page4(self):
        self.var_clahe = getattr(self, "var_clahe", tk.BooleanVar(value=False))
        self.var_clip = getattr(self, "var_clip", tk.DoubleVar(value=2.0))
        self.var_rot = getattr(self, "var_rot", tk.DoubleVar(value=10))
        self.var_zoom = getattr(self, "var_zoom", tk.DoubleVar(value=10))
        self.var_shift = getattr(self, "var_shift", tk.DoubleVar(value=5))
        self.var_bc = getattr(self, "var_bc", tk.DoubleVar(value=10))
        self.var_pad = getattr(self, "var_pad", tk.BooleanVar(value=True))
        self.var_size = getattr(self, "var_size", tk.StringVar(value="224"))
        r = self._row()
        cb = ttk.Checkbutton(r, text="CLAHE", variable=self.var_clahe)
        cb.pack(side="left", padx=(0, 6))
        if not core.HAS_CV2:
            cb.state(["disabled"])
            self.var_clahe.set(False)
        self._spin(r, "clip limit:", self.var_clip, 1.0, 6.0, 0.5, 5)
        ttk.Checkbutton(r, text="Padding persegi", variable=self.var_pad).pack(side="left", padx=(0, 14))
        ttk.Label(r, text="Ukuran input:").pack(side="left")
        ttk.Combobox(r, textvariable=self.var_size, values=["224", "256", "320"], state="readonly", width=5).pack(
            side="left", padx=(4, 16))
        ttk.Button(r, text="▶  Jalankan Langkah 4", style="Accent.TButton", command=self.run4).pack(side="left")
        ttk.Button(r, text="Ganti contoh foto", command=self.run4).pack(side="left", padx=8)
        ra = self._row()
        ttk.Label(ra, text="Rentang augmentasi (latihan):", style="Muted.TLabel").pack(side="left", padx=(0, 8))
        self._spin(ra, "Rotasi ±°", self.var_rot, 0, 30, 1, 4)
        self._spin(ra, "Zoom ±%", self.var_zoom, 0, 30, 1, 4)
        self._spin(ra, "Geser ±%", self.var_shift, 0, 20, 1, 4)
        self._spin(ra, "Kecerahan/kontras ±%", self.var_bc, 0, 30, 5, 4)
        if self.pp_res is not None:
            self._build4()
        else:
            tk.Label(self.body, text="Klik  ▶ Jalankan Langkah 4  untuk mengambil satu contoh foto dan melihat\n"
                                     "setiap tahap preprocessing sebelum–sesudah.", bg=C["card"], fg=C["mut"],
                     font=(ui.FONT, self.fs + 1)).pack(expand=True)
            self.panel_set([("h1", "Langkah 4 · Preprocessing")] + [("b", K.PP_TEXT[k]["judul"]) for k in K.PP_ORDER] +
                           [("p", ""), ("f", "Grayscale: Y = 0,299R + 0,587G + 0,114B", "grayscale"),
                            ("f", "CLAHE: T(v) = round(255 · C(v) / N)", "clahe"),
                            ("f", "Tiga kanal: [x, x, x]", "tigakanal"), ("n", K.NORM_NOTE)])

    def run4(self):
        if not self.need(self.train is not None, "Jalankan Langkah 3 dulu."):
            return
        path = self.train.sample(1)["path"].iloc[0]
        clahe, clip = bool(self.var_clahe.get()), float(self.var_clip.get())
        pad, size = bool(self.var_pad.get()), int(self.var_size.get())

        def job():
            img, steps = core.load_image(path, clahe=clahe, clip=clip, size=size, pad_square=pad, return_steps=True)
            return path, img, steps
        self.run_bg(job, self._done4, "Memproses contoh foto…")

    def _done4(self, res):
        path, img, steps = res
        self.pp_res = dict(path=path, img=img, steps=steps, clahe=bool(self.var_clahe.get()),
                           clip=float(self.var_clip.get()), pad=bool(self.var_pad.get()), size=int(self.var_size.get()))
        self.log(f"Contoh: {os.path.basename(path)} — grayscale → {'CLAHE → ' if self.pp_res['clahe'] else ''}"
                 f"{'padding → ' if self.pp_res['pad'] else ''}resize {img.shape[0]} → tiga kanal (normalisasi dikerjakan di dalam model)")
        self.done.add(3)
        self.mark_nav()
        self.clear_body()
        self._build4()

    def _pp_stages(self):
        p = self.pp_res
        st, img, size = p["steps"], p["img"], p["size"]
        rgb, gray = st["rgb"], st["grayscale"]
        cl = st.get("clahe", gray)
        pd_ = st.get("padding", cl)
        rs = st["resize"]
        h, w = gray.shape
        cy, cx = h // 2, w // 2
        R0, G0, B0 = (int(v) for v in rgb[cy, cx, :3])
        ty, tx = max(1, h // 8), max(1, w // 8)
        y0, x0 = (cy // ty) * ty, (cx // tx) * tx
        tile = gray[y0:y0 + ty, x0:x0 + tx]
        N = tile.size
        L = max(1, int(p["clip"] * N / 256))
        hist = np.bincount(tile.ravel(), minlength=256)
        E = int(np.maximum(hist - L, 0).sum())
        hc = np.minimum(hist, L) + E / 256.0
        v = int(gray[cy, cx])
        Cv = float(hc[:v + 1].sum())
        S = max(cl.shape)
        sx, sy = pd_.shape[1] / size, pd_.shape[0] / size
        xv = int(rs[size // 2, size // 2])
        norm = img.astype("float32") / 127.5 - 1.0
        return [
            dict(key="grayscale", used=True, before=rgb, after=gray, lb="ASLI (RGB)", la="GRAYSCALE",
                 contoh=(f"Piksel tengah ({cx}, {cy}): R = {R0}, G = {G0}, B = {B0} → Y = 0,299×{R0} + 0,587×{G0} + "
                         f"0,114×{B0} = {fmt_num(0.299 * R0 + 0.587 * G0 + 0.114 * B0)} → {int(gray[cy, cx])}"
                         + (" (file asli sudah abu-abu, jadi R = G = B)" if R0 == G0 == B0 else ""))),
            dict(key="clahe", used=p["clahe"], before=gray, after=cl, lb="SEBELUM CLAHE", la="SESUDAH CLAHE",
                 contoh=(f"Kotak tengah: N = {tile.shape[1]}×{tile.shape[0]} = {fmt_int(N)} piksel; "
                         f"L = {fmt_num(p['clip'])} × {fmt_int(N)} / 256 = {L}; kelebihan E = {fmt_int(E)}. "
                         f"Piksel v = {v}: C(v) ≈ {fmt_int(Cv)} → T(v) ≈ {round(255 * Cv / max(1, N))}; "
                         f"setelah interpolasi = {int(cl[cy, cx])}") if p["clahe"] else
                 "CLAHE tidak dipakai (centang CLAHE lalu jalankan lagi untuk melihat efeknya)."),
            dict(key="padding", used=p["pad"], before=cl, after=pd_, lb=f"{cl.shape[1]}×{cl.shape[0]}",
                 la=f"{pd_.shape[1]}×{pd_.shape[0]}",
                 contoh=(f"W = {cl.shape[1]}, H = {cl.shape[0]} → S = max = {S}; tepi kiri = {(S - cl.shape[1]) // 2} px, "
                         f"atas = {(S - cl.shape[0]) // 2} px; rasio {fmt_num(cl.shape[1] / cl.shape[0], 2)} : 1 → 1 : 1")
                 if p["pad"] else "Padding tidak dipakai: foto langsung di-resize ke persegi (anatomi tertekan)."),
            dict(key="resize", used=True, before=pd_, after=rs, lb=f"{pd_.shape[1]}×{pd_.shape[0]}", la=f"{size}×{size}",
                 nearest=True,
                 contoh=(f"s = {pd_.shape[1]} / {size} = {fmt_num(sx, 2)}"
                         + (f" (lebar) dan {pd_.shape[0]} / {size} = {fmt_num(sy, 2)} (tinggi)" if abs(sx - sy) > 1e-3 else "")
                         + f"; ±{sx * sy:.0f} piksel lama dirata-rata menjadi 1; piksel tengah hasil = {xv}")),
            dict(key="tigakanal", used=True, before=rs, after=img, lb=f"{size}×{size}×1", la=f"{size}×{size}×3", nearest=True,
                 contoh=f"Piksel tengah x = {xv} → [{xv}, {xv}, {xv}]; ukuran {size}×{size}×1 → {size}×{size}×3; "
                        f"nilai tetap {int(img.min())}–{int(img.max())}"),
            dict(key="normalisasi", used=True, before=img, after=norm, lb="0 … 255", la="−1 … 1", nearest=True,
                 contoh=f"Piksel tengah x = {xv} → x′ = {xv} / 127,5 − 1 = {fmt_num(xv / 127.5 - 1, 3)}; "
                        f"bentuk tetap {size}×{size}×3"),
        ]

    def _build4(self):
        self.nb4 = ttk.Notebook(self.body)
        self.nb4.pack(fill="both", expand=True)
        t1 = ttk.Frame(self.nb4, style="Plain.TFrame", padding=6)
        t2 = ttk.Frame(self.nb4, style="Plain.TFrame", padding=6)
        t3 = ttk.Frame(self.nb4, style="Plain.TFrame", padding=6)
        t4 = ttk.Frame(self.nb4, style="Plain.TFrame", padding=6)
        self.nb4.add(t1, text="  Tahap preprocessing  ")
        self.nb4.add(t2, text="  Coba augmentasi  ")
        self.nb4.add(t3, text="  Ringkasan 5 tahap  ")
        self.nb4.add(t4, text="  Jumlah data  ")
        # --- tab 1: tombol tahap + slider before-after
        seg = ttk.Frame(t1, style="Plain.TFrame")
        seg.pack(fill="x", pady=(0, 8))
        self.seg4 = {}
        for i, k in enumerate(K.PP_ORDER):
            short = {"grayscale": "Grayscale", "clahe": "CLAHE", "padding": "Padding", "resize": "Resize",
                     "tigakanal": "Tiga kanal"}[k]
            b = ttk.Button(seg, text=f"{i + 1}. {short}",
                           style="Seg.TButton", command=lambda k=k: self._stage4(k))
            b.pack(side="left", padx=(0, 6))
            self.seg4[k] = b
        self.ba4 = ui.BeforeAfter(t1, self.fs, height=int(400 * self.scale))
        self.ba4.pack(fill="both", expand=True)
        self.stat4 = ttk.Label(t1, text="", style="CardMuted.TLabel")
        self.stat4.pack(fill="x", pady=(6, 0))
        # --- tab 2: augmentasi interaktif
        self._build_aug(t2)
        # --- tab 3: ringkasan
        fig, cv = self.embed_fig(t3)
        self._overview4(fig)
        cv.draw_idle()
        # --- tab 4: jumlah data
        self._count4(t4)
        self.nb4.bind("<<NotebookTabChanged>>", lambda e: self._tab4_changed())
        self._stage4("clahe" if self.pp_res["clahe"] else "grayscale")

    def _tab4_changed(self):
        i = self.nb4.index(self.nb4.select())
        if i == 0:
            self._stage4(getattr(self, "cur_stage", "grayscale"))
        elif i == 1:
            self._aug_update()
        elif i == 2:
            self.panel_set([("h1", "Ringkasan 5 tahap")] + [("b", K.PP_TEXT[k]["judul"]) for k in K.PP_ORDER] +
                           [("p", "Angka di bawah tiap gambar: ukuran, rentang nilai, dan standar deviasi (ukuran kontras)."),
                            ("n", "Tahap yang tidak dipakai digambar samar.")])
        else:
            self.panel_set([("h1", "Jumlah data setelah preprocessing"),
                            ("p", "Preprocessing mengubah BENTUK tiap foto, bukan JUMLAHNYA."),
                            ("p", "Augmentasi dikerjakan langsung saat latihan (on-the-fly): file tidak bertambah, "
                                  "tetapi setiap epoch tiap foto latih diubah acak, sehingga model melihat banyak variasi."),
                            ("b", "Variasi dilihat = jumlah foto latih × jumlah epoch."),
                            ("b", "Validasi dan test tidak diaugmentasi.")])

    def _stage4(self, key):
        self.cur_stage = key
        d = {s["key"]: s for s in self._pp_stages()}[key]
        for k, b in self.seg4.items():
            b.configure(style="SegOn.TButton" if k == key else "Seg.TButton")
        self.ba4.set(d["before"], d["after"], d["lb"], d["la"] + ("" if d["used"] else " (tidak dipakai)"),
                     nearest=d.get("nearest", False))
        sb, sa = core.image_stats(d["before"]), core.image_stats(d["after"])
        self.stat4.configure(text=f"Sebelum: {sb['ukuran']}, nilai {sb['min']:.4g}–{sb['maks']:.4g}, std {sb['std']:.3g}     "
                                  f"→     Sesudah: {sa['ukuran']}, nilai {sa['min']:.4g}–{sa['maks']:.4g}, std {sa['std']:.3g}"
                                  "      (geser garis putih atau slider)")
        t = K.PP_TEXT[key]
        blocks = [("h1", t["judul"]), ("ok" if d["used"] else "warn", "DIPAKAI" if d["used"] else "TIDAK DIPAKAI"),
                  ("h2", "Apa yang terjadi?"), ("p", t["apa"]), ("h2", "Bayangkan seperti ini"), ("p", t["analogi"]),
                  ("h2", "Rumus (klik untuk penjelasan lengkap)")]
        blocks += [("f", txt, k) for txt, k in t["rumus"]]
        blocks += [("h2", "Dengan angka foto ini"), ("p", d["contoh"]), ("h2", "Validasi sebelum → sesudah"),
                   ("kv", [("Ukuran", f"{sb['ukuran']}  →  {sa['ukuran']}"),
                           ("Rentang nilai", f"{sb['min']:.4g}–{sb['maks']:.4g}  →  {sa['min']:.4g}–{sa['maks']:.4g}"),
                           ("Rata-rata", f"{sb['rata2']:.4g}  →  {sa['rata2']:.4g}"),
                           ("Std (kontras)", f"{sb['std']:.4g}  →  {sa['std']:.4g}")]),
                   ("n", "Yang dicek: " + t["cek"])]
        if key == "tigakanal":
            blocks.append(("warn", K.NORM_NOTE))
        self.panel_set(blocks)

    def _build_aug(self, parent):
        left = ttk.Frame(parent, style="Plain.TFrame")
        left.pack(side="left", fill="both", expand=True)
        right = ttk.Frame(parent, style="Plain.TFrame", padding=(12, 0, 0, 0))
        right.pack(side="left", fill="y")
        self.ba_aug = ui.BeforeAfter(left, self.fs, height=int(400 * self.scale))
        self.ba_aug.pack(fill="both", expand=True)
        R, Z, S, B = (float(self.var_rot.get()), float(self.var_zoom.get()) / 100, float(self.var_shift.get()) / 100,
                      float(self.var_bc.get()) / 100)
        self.aug_vars = {}
        specs = [("theta", "Rotasi θ (°)", -max(R, 1), max(R, 1), 0.0), ("zoom", "Zoom z", 1 - max(Z, .01), 1 + max(Z, .01), 1.0),
                 ("tx", "Geser kanan-kiri", -max(S, .01), max(S, .01), 0.0), ("ty", "Geser atas-bawah", -max(S, .01), max(S, .01), 0.0),
                 ("delta", "Kecerahan δ", -max(B, .01), max(B, .01), 0.0), ("k", "Kontras k", 1 - max(B, .01), 1 + max(B, .01), 1.0)]
        for key, lab, lo, hi, init in specs:
            ttk.Label(right, text=lab, style="Card.TLabel").pack(anchor="w", pady=(6, 0))
            var = tk.DoubleVar(value=init)
            row = ttk.Frame(right, style="Plain.TFrame")
            row.pack(fill="x")
            ttk.Scale(row, from_=lo, to=hi, variable=var, length=int(190 * self.scale),
                      command=lambda v: self._aug_update()).pack(side="left")
            vl = ttk.Label(row, text="", width=7, style="Card.TLabel")
            vl.pack(side="left", padx=6)
            self.aug_vars[key] = (var, vl, init, lo, hi)
        ttk.Button(right, text="Acak (sesuai rentang)", style="Accent.TButton", command=self._aug_random).pack(
            fill="x", pady=(14, 4))
        ttk.Button(right, text="Kembalikan ke asli", command=self._aug_reset).pack(fill="x")
        ttk.Label(right, text="Rentang slider = rentang\naugmentasi di atas.", style="CardMuted.TLabel").pack(
            anchor="w", pady=(10, 0))

    def _aug_params(self):
        return {k: float(v[0].get()) for k, v in self.aug_vars.items()}

    def _aug_update(self):
        if self.pp_res is None or not hasattr(self, "aug_vars"):
            return
        p = self._aug_params()
        for k, (var, vl, *_r) in self.aug_vars.items():
            vl.configure(text=(f"{p[k]:+.1f}°" if k == "theta" else f"{p[k]:+.2f}" if k in ("tx", "ty", "delta") else f"{p[k]:.2f}"))
        img = self.pp_res["img"]
        out, mu = core.augment_image(img, p["theta"], p["zoom"], p["tx"], p["ty"], p["delta"], p["k"])
        self.aug_last = dict(p, mu=mu)
        self.ba_aug.set(img, out, "HASIL PREPROCESSING", "SETELAH AUGMENTASI")
        blocks = list(K.AUG_TEXT) + [("h2", "Nilai yang sedang dicoba"),
                                     ("kv", [("Rotasi", f"θ = {fmt_num(p['theta'])}°"), ("Zoom", f"z = {fmt_num(p['zoom'], 2)}"),
                                             ("Geser", f"tx = {fmt_num(p['tx'] * 100)}%, ty = {fmt_num(p['ty'] * 100)}%"),
                                             ("Kecerahan", f"δ = {fmt_num(p['delta'], 2)}"),
                                             ("Kontras", f"k = {fmt_num(p['k'], 2)} (μ = {fmt_num(mu)})")])]
        if self.cur == 3 and self.nb4.index(self.nb4.select()) == 1:
            self.panel_set(blocks)

    def _aug_random(self):
        rng = np.random.default_rng()
        for k, (var, vl, init, lo, hi) in self.aug_vars.items():
            var.set(float(rng.uniform(lo, hi)))
        self._aug_update()

    def _aug_reset(self):
        for k, (var, vl, init, lo, hi) in self.aug_vars.items():
            var.set(init)
        self._aug_update()

    def _overview4(self, fig):
        stages = self._pp_stages()
        st0 = self.pp_res["steps"]
        items = [("Asli", st0["rgb"], True)] + [(K.PP_TEXT[d["key"]]["judul"].split(":")[0], d["after"], d["used"])
                                                for d in stages if d["key"] in K.PP_ORDER]
        for i, (title, a, used) in enumerate(items):
            ax = fig.add_subplot(2, 3, i + 1)
            arr = np.asarray(a)
            if arr.dtype != np.uint8:
                ax.imshow((arr[:, :, 0] + 1) / 2, cmap="gray", vmin=0, vmax=1)
            elif arr.ndim == 3:
                ax.imshow(arr)
            else:
                ax.imshow(arr, cmap="gray", vmin=0, vmax=255)
            if not used:
                ax.images[0].set_alpha(0.3)
            s = core.image_stats(a)
            ax.set_title(f"{title}{'' if used else ' (tidak dipakai)'}", fontsize=self.fs)
            ax.set_xlabel(f"{s['ukuran']} · nilai {s['min']:.3g}…{s['maks']:.3g} · std {s['std']:.3g}", fontsize=self.fs - 2)
            ax.set_xticks([])
            ax.set_yticks([])
        try:
            fig.tight_layout()
        except Exception:
            pass

    def _epochs_total(self):
        e1 = int(self.var_ep1.get()) if hasattr(self, "var_ep1") else 5
        e2 = int(self.var_ep2.get()) if hasattr(self, "var_ep2") else 5
        ft = (self.var_mode.get() == "ft") if hasattr(self, "var_mode") else True
        return e1, (e2 if ft else 0)

    def _count4(self, parent):
        e1, e2 = self._epochs_total()
        rows = []
        for name, d in (("Latih", self.train), ("Validasi", self.val), ("Test", self.test)):
            n0, n1 = int((d.y == 0).sum()), int((d.y == 1).sum())
            var = fmt_int(len(d) * (e1 + e2)) if name == "Latih" else "– (tanpa augmentasi)"
            rows.append((name, fmt_int(n0), fmt_int(n1), fmt_int(len(d)), fmt_int(len(d)), var))
        tot = len(self.train) + len(self.val) + len(self.test)
        rows.append(("TOTAL", "", "", fmt_int(tot), fmt_int(tot), ""))
        self.show_table(["Bagian", "NORMAL", "PNEUMONIA", "Sebelum", "Sesudah preprocessing",
                         f"Variasi dilihat ({e1}+{e2} epoch)"], rows, parent=parent)
        size = int(self.var_size.get())
        n_asli = len(self.df) if self.df is not None else tot
        txt = (f"Setelah preprocessing ada {fmt_int(tot)} foto, masing-masing berukuran {size}×{size}×3 (nilai 0–255; "
               "dinormalisasi ke −1…1 oleh lapisan pertama model)."
               + (f"\n(Dataset asli {fmt_int(n_asli)} foto; berkurang karena opsi 1 foto per pasien.)" if tot != n_asli else "")
               + f"\n\nSaat latihan, {fmt_int(len(self.train))} foto latih × {e1 + e2} epoch = "
                 f"{fmt_int(len(self.train) * (e1 + e2))} variasi berbeda yang dilihat model.")
        tk.Label(parent, text=txt, bg=C["card"], fg=C["ink"], justify="left", anchor="w",
                 font=(ui.FONT, self.fs + 1)).pack(fill="x", pady=10)

    # ================================================================== LANGKAH 5
    def page5(self):
        self.var_bb = getattr(self, "var_bb", tk.StringVar(value="MobileNetV2"))
        self.var_mode = getattr(self, "var_mode", tk.StringVar(value="ft"))
        self.var_ft = getattr(self, "var_ft", tk.IntVar(value=30))
        self.var_drop = getattr(self, "var_drop", tk.DoubleVar(value=0.2))
        r = self._row()
        ttk.Label(r, text="Backbone:").pack(side="left")
        ttk.Combobox(r, textvariable=self.var_bb, values=list(core.BACKBONES), state="readonly", width=15).pack(
            side="left", padx=(4, 14))
        ttk.Radiobutton(r, text="Dibekukan", value="beku", variable=self.var_mode).pack(side="left")
        ttk.Radiobutton(r, text="Fine-tuning", value="ft", variable=self.var_mode).pack(side="left", padx=(8, 4))
        self._spin(r, "lapisan dibuka:", self.var_ft, 5, 150, 5, 5)
        self._spin(r, "Dropout:", self.var_drop, 0.0, 0.6, 0.1, 5)
        ttk.Button(r, text="▶  Jalankan Langkah 5", style="Accent.TButton", command=self.run5).pack(side="left")
        self._build5()

    def _flow_rows(self):
        size = int(self.var_size.get()) if hasattr(self, "var_size") else 224
        clahe = bool(self.var_clahe.get()) if hasattr(self, "var_clahe") else False
        pad = bool(self.var_pad.get()) if hasattr(self, "var_pad") else True
        bb = self.var_bb.get() if hasattr(self, "var_bb") else "MobileNetV2"
        drop = float(self.var_drop.get()) if hasattr(self, "var_drop") else 0.2
        ch = 2048 if bb == "ResNet50" else 1280
        thr = (self.meta or {}).get("threshold", 0.5)
        P, G, Y, R, U, OFF = "#E0F2FE", "#DCFCE7", "#FEF3C7", "#FFE4E6", "#EDE9FE", "#F1F5F9"
        pre = [dict(key="file", text="File JPEG", sub="H×W×3", fill=P), dict(key="gray", text="1 Grayscale", sub="H×W×1", fill=P),
               dict(key="clahe", text="2 CLAHE", sub="dipakai" if clahe else "tidak dipakai", fill=P if clahe else OFF),
               dict(key="pad", text="3 Padding", sub="S×S×1" if pad else "tidak dipakai", fill=P if pad else OFF),
               dict(key="resize", text="4 Resize", sub=f"{size}×{size}×1", fill=P),
               dict(key="rgb", text="5 Tiga kanal", sub=f"ubah bentuk → {size}×{size}×3", fill=P)]
        mod = [dict(key="input", text="Input", sub=f"{size}×{size}×3", fill=G), dict(key="aug", text="Augmentasi", sub="latihan saja", fill=G),
               dict(key="norm", text="Normalisasi", sub="ubah nilai → −1…1", fill=G),
               dict(key="backbone", text=f"{bb}", sub="ekstraksi fitur", fill=Y),
               dict(key="gap", text="GAP", sub=f"{ch} angka", fill=R),
               dict(key="drop", text="Dropout", sub=fmt_num(drop), fill=R), dict(key="dense", text="Dense(1)", sub="logit z", fill=R),
               dict(key="sig", text="Sigmoid", sub="p = 0…1", fill=R), dict(key="thr", text="Threshold", sub=f"p ≥ {fmt_num(thr, 2)}", fill=U)]
        return [("A · DI LUAR MODEL — preprocessing (Langkah 4)", pre), ("B · DI DALAM MODEL — arsitektur (Langkah 5–6)", mod)]

    def _build5(self):
        self.nb5 = ttk.Notebook(self.body)
        self.nb5.pack(fill="both", expand=True)
        t1 = ttk.Frame(self.nb5, style="Plain.TFrame", padding=6)
        self.nb5.add(t1, text="  Alur arsitektur (klik kotak)  ")
        self.flow5 = ui.FlowCanvas(t1, self.fs, self._flow_rows(), self._block_click, height=int(330 * self.scale))
        self.flow5.pack(fill="both", expand=True)
        legend = "Biru = preprocessing · Hijau = lapisan awal · Kuning = MobileNetV2 (pretrained) · Merah = kepala baru (dilatih) · Ungu = keputusan"
        ttk.Label(t1, text=legend, style="CardMuted.TLabel").pack(anchor="w", pady=(6, 0))
        self._block_click("backbone")
        self.flow5.select("backbone")

    def _tab5_changed(self):
        i = self.nb5.index(self.nb5.select())
        if i == 0:
            self._block_click(self.flow5.sel or "backbone")
        else:
            self.panel_set([("h1", "Ringkasan model"),
                            ("p", "Tahap 1 hanya melatih kepala (1.281 parameter). Tahap 2 (fine-tuning) membuka beberapa "
                                  "lapisan terakhir MobileNetV2 dengan learning rate sangat kecil."),
                            ("f", "Dense: z = Σ w_k f_k + b", "dense")])

    def _block_click(self, key):
        b = K.MODEL_BLOCKS[key]
        blocks = [("h1", b["judul"]), ("p", b["ringkas"]), ("h2", "Bagaimana prosesnya bekerja?")]
        blocks += [("b", s) for s in b["kerja"]]
        if b["rumus"]:
            blocks.append(("h2", "Rumus (klik untuk penjelasan lengkap)"))
            blocks += [("f", nama, k) for nama, k in b["rumus"]]
        blocks.append(("btn", "Lihat cara kerjanya (visual)  ›", lambda k=key: self.open_how(k)))
        if key == "backbone":
            blocks += [(t, *rest) if t != "h1" else ("h2", *rest) for t, *rest in K.FEATURE_TEXT]
            blocks.append(("btn", "Animasi 224×224×3 → 7×7×1280 + tabel filter  ›", self._open_jejak))
            blocks.append(("btn", "Animasi konvolusi stride 2  ›", self._open_stride))
            blocks.append(("btn", "Lihat tahap ekstraksi fitur  ›", self._open_feature_tab))
        self.panel_set(blocks)

    def _open_stride(self):
        """Animasi grid: konvolusi klasik vs padding vs stride 2 (tidak butuh model)."""
        import jejak_ui
        if self.pp_res is not None:
            x = np.asarray(self.pp_res["img"])[:, :, 0].astype(np.float32) / 127.5 - 1
        else:
            x = self._sample_img()[:, :, 0].astype(np.float32) / 127.5 - 1
        self.how_win.add("stride", "Animasi stride 2",
                         lambda fr: setattr(self, "stride_tab", jejak_ui.StrideTab(fr, self.fs, x)))

    def _open_feature_tab(self):
        def build(fr):
            top = ttk.Frame(fr, style="Plain.TFrame")
            top.pack(fill="both", expand=True)
            fig, cv = self.embed_fig(top, height=int(250 * self.scale))
            self._draw_feature_stages(fig)
            cv.draw_idle()
            self.show_table(["Tahap", "Masuk", "Keluar", "Yang ditangkap"], K.MBV2_TABLE, height=9, parent=fr)
        self.how_win.add("ekstraksi", "Ekstraksi fitur", build)

    def _draw_feature_stages(self, fig):
        ax = fig.add_axes([0, 0, 1, 1])
        ax.axis("off")
        stages = [("Foto", 224, 3, "#E0F2FE"), ("Awal", 112, 32, "#FEF3C7"), ("", 56, 24, "#FEF3C7"),
                  ("Tengah", 28, 32, "#FDE68A"), ("", 14, 96, "#FCD34D"), ("Akhir", 7, 1280, "#F59E0B")]
        x = 0.03
        for i, (lab, s, c, col) in enumerate(stages):
            h = 0.1 + 0.5 * (s / 224) ** 0.6
            w = 0.03 + 0.1 * (np.log10(c) / np.log10(1280))
            y = 0.5 - h / 2
            for k in range(3):
                ax.add_patch(mpatches.Rectangle((x + k * 0.008, y + k * 0.015), w, h, fc=col, ec="#92400E", lw=0.8))
            ax.text(x + w / 2, y - 0.07, f"{s}×{s}×{c}", ha="center", fontsize=self.fs - 1, weight="bold")
            if lab:
                ax.text(x + w / 2, y - 0.15, lab, ha="center", fontsize=self.fs - 1, color="#475569")
            nx = x + w + 0.07
            if i < len(stages) - 1:
                ax.annotate("", (nx - 0.012, 0.5), (x + w + 0.03, 0.5), arrowprops=dict(arrowstyle="->", color="#94A3B8"))
            x = nx
        ax.annotate("", (0.97, 0.5), (x - 0.03, 0.5), arrowprops=dict(arrowstyle="->", color=C["pri"]))
        ax.text(0.985, 0.70, "GAP → 1.280 angka ciri", ha="right", fontsize=self.fs, color=C["pri"], weight="bold")
        ax.text(0.03, 0.95, "Gambar makin kecil, jumlah ciri makin banyak", fontsize=self.fs + 1, weight="bold", va="top")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)

    def _show_real_fmaps(self):
        if not self.need(self.model is not None and self.pp_res is not None,
                         "Jalankan Langkah 4 (contoh foto) dan Langkah 5 (bangun model) dulu."):
            return
        model, meta, img = self.model, self.meta, self.pp_res["img"]

        def job():
            return core.feature_maps(model, meta, img)

        def done(maps):
            def build(fr):
                fig, cv = self.embed_fig(fr)
                n = len(maps)
                axi = fig.add_subplot(n, 7, 1)
                axi.imshow(img)
                axi.set_title("Foto masuk")
                axi.axis("off")
                for r, (name, stage, a) in enumerate(maps):
                    order = np.argsort(a.reshape(-1, a.shape[-1]).mean(0))[::-1][:6]
                    for j, ch in enumerate(order):
                        ax = fig.add_subplot(n, 7, r * 7 + 2 + j)
                        ax.imshow(a[:, :, ch], cmap="magma")
                        ax.axis("off")
                        if j == 0:
                            ax.set_title(f"Lapisan {stage}\n{a.shape[0]}×{a.shape[1]}×{a.shape[2]}", fontsize=self.fs - 1)
                fig.suptitle("6 peta ciri paling aktif per lapisan (terang = ciri ditemukan kuat)", fontsize=self.fs + 1)
                try:
                    fig.tight_layout()
                except Exception:
                    pass
                cv.draw_idle()
            self.how_win.add("fmap_real", "Peta fitur asli", build)
        self.run_bg(job, done, "Menghitung peta fitur…")

    def _summary5(self):
        for w in self.t5_summary.winfo_children():
            w.destroy()
        if self.model is None:
            tk.Label(self.t5_summary, text="Klik  ▶ Jalankan Langkah 5  untuk membangun model.", bg=C["card"], fg=C["mut"],
                     font=(ui.FONT, self.fs + 1)).pack(expand=True)
            return
        tr, nt = core.count_params(self.model)
        m = self.meta
        conv = self.model.get_layer(m["conv_layer"]).output.shape
        rows = [("Backbone", m["backbone"]), ("Lapisan backbone", len(core.backbone_layers_of(self.model, m))),
                ("Peta fitur", f"{conv[1]}×{conv[2]}×{conv[3]}"), ("Setelah GAP", f"{conv[3]} angka"),
                ("Parameter dilatih (tahap 1)", fmt_int(tr)), ("Parameter dibekukan", fmt_int(nt)),
                ("Total parameter", fmt_int(tr + nt)),
                ("Rencana latihan", "Dibekukan" if m["mode"] == "beku" else f"Tahap 2 buka {m['ft_layers']} lapisan terakhir")]
        self.show_table(["Ringkasan model", "Nilai"], rows, height=8, parent=self.t5_summary)

    def run5(self):
        if not self.need(3 in self.done, "Jalankan Langkah 4 dulu (pengaturan preprocessing)."):
            return
        bb = self.var_bb.get()
        cfg = dict(backbone=bb, fine_tune_layers=0, dropout=float(self.var_drop.get()),
                   rot_deg=float(self.var_rot.get()), zoom_pct=float(self.var_zoom.get()),
                   shift_pct=float(self.var_shift.get()), size=int(self.var_size.get()), bc_pct=float(self.var_bc.get()))
        extra = {"clahe": bool(self.var_clahe.get()), "clip": float(self.var_clip.get()),
                 "pad_square": bool(self.var_pad.get()), "mode": self.var_mode.get(), "ft_layers": int(self.var_ft.get()),
                 "dropout": cfg["dropout"], "augmentasi": [cfg["rot_deg"], cfg["zoom_pct"], cfg["shift_pct"], cfg["bc_pct"]],
                 "threshold": 0.5, "satu_foto_per_pasien": bool(getattr(self, "one_info", None)),
                 "pembagian_data": getattr(self, "split_mode", "pasien"), "kebocoran": getattr(self, "leak", None)}

        def job():
            core.tf_module().keras.backend.clear_session()
            model, meta = core.build_model(**cfg)
            meta.update(extra)
            return model, meta
        self.run_bg(job, self._done5, f"Membangun model {bb}…")

    def _done5(self, res):
        self.model, self.meta = res
        self.history, self.eval = {}, None
        tr, nt = core.count_params(self.model)
        self.log(f"Model {self.meta['backbone']} siap: {fmt_int(tr + nt)} parameter, {fmt_int(tr)} dilatih di tahap 1.")
        self.done.add(4)
        self.mark_nav()
        self.flow5.rows = self._flow_rows()
        self.flow5.redraw()
        self.nb5.select(0)

    # ---- jendela "cara kerja" tiap kotak
    def open_how(self, key):
        b = K.MODEL_BLOCKS[key]

        def build(fr):
            top = ttk.Frame(fr, style="Plain.TFrame")
            top.pack(fill="both", expand=True)
            pre_map = {"gray": "grayscale", "clahe": "clahe", "pad": "padding", "resize": "resize", "rgb": "tigakanal",
                       "norm": "normalisasi", "file": "grayscale"}
            if key in pre_map and self.pp_res is not None:
                d = {s["key"]: s for s in self._pp_stages()}[pre_map[key]]
                ba = ui.BeforeAfter(top, self.fs, height=int(360 * self.scale))
                ba.pack(fill="both", expand=True)
                if key == "file":
                    ba.set(d["before"], None, "FILE ASLI (RGB)")
                else:
                    ba.set(d["before"], d["after"], d["lb"], d["la"], nearest=d.get("nearest", False))
                if key == "norm":
                    fig, cv = self.embed_fig(top, height=int(150 * self.scale))
                    self._how_norm(fig)
                    cv.draw_idle()
            else:
                fig, cv = self.embed_fig(top)
                fig._auto_relayout = True
                getattr(self, "_how_" + key, self._how_text)(fig)
                try:
                    rect = getattr(fig, "_rect", None)
                    fig.tight_layout(rect=rect) if rect else fig.tight_layout()
                except Exception:
                    pass
                cv.draw_idle()
            p = ui.RichPanel(fr, self.fs, on_formula=self.open_formula)
            p.configure(height=int(200 * self.scale))
            p.pack(fill="x")
            blocks = [("h2", b["judul"]), ("p", b["ringkas"])] + [("b", s) for s in b["kerja"]]
            blocks += [("f", nama, k) for nama, k in b["rumus"]]
            p.set(blocks)
        if key == "backbone":
            self._open_feature_tab()
        self.how_win.add(key, b["judul"][:24], build)
        if key == "backbone" and self.pp_res is not None and (
                self.model is not None or os.path.exists(os.path.join(OUT_DIR, "model_pneumonia.keras"))):
            self._open_jejak()

    def _open_jejak(self):
        """Animasi cara kerja filter Conv1 dengan bobot asli model."""
        import jejak_mbv2 as JM
        if not self.need(self.pp_res is not None, "Jalankan Langkah 4 dulu supaya ada foto contoh."):
            return
        path = os.path.join(OUT_DIR, "model_pneumonia.keras")
        if not self.need(self.model is not None or os.path.exists(path),
                         "Belum ada model. Jalankan Langkah 5–6, atau muat model tersimpan di Langkah 7."):
            return
        img = np.asarray(self.pp_res["img"]).astype(np.uint8)
        model = self.model

        def job():
            src = None
            if model is not None:
                try:
                    src = JM.dari_model(model)
                    data = JM.jejak(*src, img)
                except Exception:
                    src = None
            if src is None:
                data = JM.jejak(*JM.dari_file(path), img)
            cek = None
            if model is not None:
                try:
                    cek = float(np.ravel(model.predict(img[None].astype("float32"), verbose=0))[0])
                except Exception:
                    cek = None
            return data, cek

        def done(res):
            data, cek = res
            import jejak_ui
            self.how_win.add("tabel_tahap", "Tabel filter per tahap",
                             lambda fr: setattr(self, "tabel_tahap", jejak_ui.TabelTahap(fr, self.fs, data, img)))
            k1 = data["lapisan"][0]["w"].sum(axis=2)[:, :, 0]
            self.how_win.add("stride", "Animasi stride 2",
                             lambda fr: setattr(self, "stride_tab", jejak_ui.StrideTab(
                                 fr, self.fs, data["masuk"][:, :, 0], k1, "filter ke-1 Conv1 (bobot asli)")))
            self.how_win.add("jejak", "Animasi foto → 7×7×1280",
                             lambda fr: setattr(self, "jejak_tab", jejak_ui.JejakTab(fr, self.fs, data, img, cek)))
            self.log(f"Animasi filter siap. Cek skor hitungan {data['p']:.4f}" + (f", model.predict {cek:.4f}" if cek is not None else ""))
        self.run_bg(job, done, "Menyiapkan animasi filter…")

    def _sample_img(self):
        if self.pp_res is not None:
            return self.pp_res["img"]
        yy, xx = np.mgrid[0:224, 0:224]
        g = (120 + 60 * np.exp(-(((xx - 70) / 40.0) ** 2 + ((yy - 120) / 70.0) ** 2))
             + 60 * np.exp(-(((xx - 155) / 40.0) ** 2 + ((yy - 120) / 70.0) ** 2)))
        g = 255 - np.clip(g, 0, 255)
        return np.repeat(g.astype(np.uint8)[:, :, None], 3, axis=2)

    def _how_text(self, fig):
        ax = fig.add_subplot(111)
        ax.axis("off")
        ax.text(0.5, 0.5, "Jalankan Langkah 4 dulu untuk melihat contoh dengan foto sungguhan.", ha="center",
                fontsize=self.fs + 1)

    _how_file = _how_gray = _how_clahe = _how_pad = _how_resize = _how_rgb = _how_text

    def _how_input(self, fig):
        img = self._sample_img()
        ax = fig.add_subplot(121)
        ax.imshow(img)
        c = img.shape[0] // 2
        ax.add_patch(mpatches.Rectangle((c - 3, c - 3), 6, 6, ec="red", fc="none", lw=2))
        ax.set_title(f"Foto masuk {img.shape[1]}×{img.shape[0]}×3")
        ax.axis("off")
        ax2 = fig.add_subplot(122)
        patch = img[c - 3:c + 3, c - 3:c + 3, 0]
        ax2.imshow(patch, cmap="gray", vmin=0, vmax=255)
        for i in range(6):
            for j in range(6):
                ax2.text(j, i, int(patch[i, j]), ha="center", va="center", fontsize=self.fs - 1,
                         color="white" if patch[i, j] < 128 else "black")
        ax2.set_title("Kotak merah diperbesar: tiap piksel = angka 0–255")
        ax2.axis("off")

    def _how_aug(self, fig):
        img = self._sample_img()
        rng = np.random.default_rng(3)
        ax = fig.add_subplot(1, 5, 1)
        ax.imshow(img)
        ax.set_title("Asli")
        ax.axis("off")
        for i in range(4):
            p = dict(theta=rng.uniform(-10, 10), zoom=rng.uniform(.9, 1.1), tx=rng.uniform(-.05, .05),
                     ty=rng.uniform(-.05, .05), delta=rng.uniform(-.1, .1), k=rng.uniform(.9, 1.1))
            out, _ = core.augment_image(img, p["theta"], p["zoom"], p["tx"], p["ty"], p["delta"], p["k"])
            a = fig.add_subplot(1, 5, i + 2)
            a.imshow(out)
            a.set_title(f"θ {p['theta']:+.0f}°, z {p['zoom']:.2f}", fontsize=self.fs - 1)
            a.axis("off")

    def _how_norm(self, fig):
        ax = fig.add_subplot(111)
        ax.set_xlim(-10, 265)
        ax.set_ylim(-1.6, 1.4)
        ax.axis("off")
        ax.plot([0, 255], [0.6, 0.6], color="#475569", lw=2)
        ax.plot([0, 255], [-0.6, -0.6], color=C["pri"], lw=2)
        for v in (0, 64, 127.5, 191, 255):
            n = v / 127.5 - 1
            ax.annotate("", (v, -0.5), (v, 0.5), arrowprops=dict(arrowstyle="->", color="#94A3B8"))
            ax.text(v, 0.85, f"{v:g}", ha="center", fontsize=self.fs - 1)
            ax.text(v, -1.05, fmt_num(n, 2), ha="center", fontsize=self.fs - 1, color=C["pri"])
        ax.text(-8, 0.6, "x", ha="right", va="center", fontsize=self.fs + 1)
        ax.text(-8, -0.6, "x′", ha="right", va="center", fontsize=self.fs + 1, color=C["pri"])
        ax.set_title("x′ = x / 127,5 − 1")

    def _how_backbone(self, fig):
        raw = self._sample_img()[:, :, 0].astype(float)
        # pilih potongan 6×6 di area tengah yang paling banyak perubahan terang (ada tepi), supaya contohnya jelas
        H, W = raw.shape
        best, by, bx = -1.0, H // 2 - 3, W // 2 - 3
        for y in range(int(H * 0.2), int(H * 0.8) - 6, 2):
            for x in range(int(W * 0.2), int(W * 0.8) - 6, 2):
                w = raw[y:y + 6, x:x + 6]
                g = float(np.abs(np.diff(w, axis=1)).mean())
                if g > best:
                    best, by, bx = g, y, x
        patch = raw[by:by + 6, bx:bx + 6] / 127.5 - 1.0  # sudah dinormalisasi (−1…1), sama seperti input model
        kern = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], float)
        out = np.array([[np.sum(patch[i:i + 3, j:j + 3] * kern) for j in range(4)] for i in range(4)])
        ax = fig.add_subplot(131)
        ax.imshow(patch, cmap="gray", vmin=-1, vmax=1)
        ax.add_patch(mpatches.Rectangle((-0.5, -0.5), 3, 3, ec="red", fc="none", lw=3))
        for i in range(6):
            for j in range(6):
                ax.text(j, i, f"{patch[i, j]:.2f}", ha="center", va="center", fontsize=self.fs - 2,
                        color="white" if patch[i, j] < 0 else "black")
        ax.set_title("Potongan foto 6×6 (nilai −1…1)")
        ax.axis("off")
        ax2 = fig.add_subplot(132)
        ax2.imshow(kern, cmap="coolwarm", vmin=-2, vmax=2)
        for i in range(3):
            for j in range(3):
                ax2.text(j, i, int(kern[i, j]), ha="center", va="center", fontsize=self.fs + 2, weight="bold")
        ax2.set_title("Filter 3×3 (pendeteksi tepi tegak)")
        ax2.axis("off")
        ax3 = fig.add_subplot(133)
        m = max(float(np.abs(out).max()), 1e-6)
        ax3.imshow(out, cmap="magma", vmin=-m, vmax=m)
        ax3.add_patch(mpatches.Rectangle((-0.5, -0.5), 1, 1, ec="red", fc="none", lw=3))
        for i in range(4):
            for j in range(4):
                ax3.text(j, i, f"{out[i, j]:.2f}", ha="center", va="center", fontsize=self.fs - 1,
                         color="white" if out[i, j] < m * 0.3 else "black")
        ax3.set_title("Hasil: kotak merah = Σ(potongan × filter)")
        ax3.axis("off")
        s = float(np.sum(patch[0:3, 0:3] * kern))
        fig.text(0.5, 0.015, f"Contoh: 9 angka di kotak merah kiri dikali 9 angka filter lalu dijumlah = {s:.2f}. "
                             "Nilai foto sudah dinormalisasi (x/127,5 − 1), sama seperti yang masuk ke MobileNetV2.\n"
                             "Filter digeser ke kanan/bawah, diulang. Dekat 0 = rata (tidak ada tepi); jauh dari 0 = ada tepi. "
                             "MobileNetV2 punya ribuan filter seperti ini.",
                 ha="center", va="bottom", fontsize=self.fs - 1)
        fig._rect = (0, 0.13, 1, 0.94)

    def _how_fmap(self, fig):
        rng = np.random.default_rng(1)
        for i in range(12):
            ax = fig.add_subplot(2, 6, i + 1)
            base = rng.random((7, 7))
            base[2:5, 1:3] += rng.random() * 2
            ax.imshow(base, cmap="magma", aspect="equal")
            ax.text(0.5, 0.97, f"peta #{i + 1}", transform=ax.transAxes, ha="center", va="top",
                    color="white", weight="bold", fontsize=self.fs - 2,
                    bbox=dict(boxstyle="round,pad=0.25", fc="#1e293b", ec="none", alpha=0.85))
            ax.axis("off")
        fig.suptitle("Ilustrasi 12 dari 1.280 peta ciri 7×7 (lihat peta asli di tab 'Ekstraksi fitur')", fontsize=self.fs)
        fig._rect = (0, 0, 1, 0.94)

    def _how_gap(self, fig):
        rng = np.random.default_rng(4)
        A = np.round(rng.random((7, 7)) * 3, 1)
        ax = fig.add_subplot(121)
        ax.imshow(A, cmap="YlOrBr")
        for i in range(7):
            for j in range(7):
                ax.text(j, i, f"{A[i, j]:.1f}", ha="center", va="center", fontsize=self.fs - 2)
        ax.set_title("Satu peta ciri 7×7 (49 angka)")
        ax.axis("off")
        ax2 = fig.add_subplot(122)
        ax2.axis("off")
        ax2.text(0.05, 0.6, f"jumlah = {fmt_num(A.sum(), 1)}\n\nrata-rata = {fmt_num(A.sum(), 1)} / 49\n= {fmt_num(A.mean(), 3)}",
                 fontsize=self.fs + 4, va="center")
        ax2.text(0.05, 0.15, "Diulang untuk 1.280 peta → 1.280 angka", fontsize=self.fs, color=C["pri"])

    def _how_drop(self, fig):
        rng = np.random.default_rng(2)
        ax = fig.add_subplot(111)
        ax.axis("off")
        n = 40
        off = rng.random(n) < 0.2
        for i in range(n):
            x, y = i % 10, i // 10
            ax.add_patch(mpatches.Circle((x, -y), 0.35, fc="#E2E8F0" if off[i] else C["pri"], ec="#94A3B8"))
            if off[i]:
                ax.plot([x - .3, x + .3], [-y - .3, -y + .3], color=C["bad"], lw=2)
        ax.set_xlim(-1, 10)
        ax.set_ylim(-4.2, 1)
        ax.set_aspect("equal")
        ax.set_title(f"Contoh 40 ciri: {off.sum()} dimatikan acak (±20%) pada satu langkah latihan")

    def _how_dense(self, fig):
        rng = np.random.default_rng(5)
        f = np.round(rng.random(10) * 2, 2)
        w = np.round(rng.normal(0, 1, 10), 2)
        ax = fig.add_subplot(111)
        contrib = f * w
        ax.barh(range(10), contrib, color=[ORANGE if c > 0 else BLUE for c in contrib])
        ax.set_yticks(range(10), [f"f{i + 1}={f[i]} × w{i + 1}={w[i]}" for i in range(10)])
        ax.axvline(0, color="#94A3B8")
        ax.set_title(f"10 contoh dari 1.280: z = Σ w·f + b ≈ {fmt_num(contrib.sum(), 2)} + b   "
                     "(oranye mendorong ke pneumonia, biru ke normal)")

    def _how_sig(self, fig):
        ax = fig.add_subplot(111)
        z = np.linspace(-6, 6, 200)
        ax.plot(z, 1 / (1 + np.exp(-z)), color=C["pri"], lw=3)
        for zz in (-2, 0, 2):
            p = 1 / (1 + np.exp(-zz))
            ax.plot(zz, p, "o", color=ORANGE, ms=9)
            ax.annotate(f"z = {zz} → p = {fmt_num(p, 2)}", (zz, p), (zz + 0.4, p - 0.12), fontsize=self.fs)
        ax.axhline(0.5, ls="--", color="#94A3B8")
        ax.set_xlabel("z (skor mentah)")
        ax.set_ylabel("p (skor 0–1)")
        ax.set_title("Sigmoid: p = 1 / (1 + e^(−z))")
        ax.grid(alpha=0.4)

    def _how_thr(self, fig):
        if self.eval is not None and hasattr(self, "var_thr"):
            t, asal = float(self.var_thr.get()), "dipakai di Langkah 7"
        elif (self.meta or {}).get("threshold", 0.5) != 0.5:
            t, asal = float(self.meta["threshold"]), "tersimpan di model"
        else:
            t, asal = 0.5, "bawaan; threshold resmi dipilih dari data validasi di Langkah 7"
        ax = fig.add_subplot(111)
        scores = [0.05, 0.18, 0.33, 0.46, 0.55, 0.62, 0.71, 0.84, 0.93, 0.98]
        ax.plot([0, 1], [0, 0], color="#94A3B8", lw=2)
        ax.axvline(t, color=C["bad"], lw=2)
        ax.text(t, 0.5, f" threshold = {fmt_num(t, 2)}\n ({asal})", color=C["bad"], fontsize=self.fs, va="center")
        for s in scores:
            ax.plot(s, 0, "o", ms=14, color=ORANGE if s >= t else BLUE)
            ax.text(s, -0.25, fmt_num(s, 2), ha="center", fontsize=self.fs - 1)
        ax.text(0.02, 0.3, "← NORMAL", color=BLUE, fontsize=self.fs + 1, weight="bold")
        ax.text(0.98, 0.3, "PNEUMONIA →", color=ORANGE, fontsize=self.fs + 1, weight="bold", ha="right")
        ax.set_ylim(-0.6, 0.8)
        ax.set_xlim(-0.02, 1.02)
        ax.set_yticks([])
        ax.set_xlabel("skor model p")
        ax.set_title("Skor di kanan garis merah = PNEUMONIA, di kiri = NORMAL")

    # ================================================================== LANGKAH 6
    def page6(self):
        self.var_ep1 = getattr(self, "var_ep1", tk.IntVar(value=5))
        self.var_lr1 = getattr(self, "var_lr1", tk.StringVar(value="1e-3"))
        self.var_ep2 = getattr(self, "var_ep2", tk.IntVar(value=5))
        self.var_lr2 = getattr(self, "var_lr2", tk.StringVar(value="1e-5"))
        self.var_bs = getattr(self, "var_bs", tk.IntVar(value=32))
        self.var_bal = getattr(self, "var_bal", tk.StringVar(value="Class weight"))
        self.var_ls = getattr(self, "var_ls", tk.DoubleVar(value=0.05))
        self.var_wd = getattr(self, "var_wd", tk.StringVar(value="1e-4"))
        self.var_mon = getattr(self, "var_mon", tk.StringVar(value="val_auc"))
        self.var_pat = getattr(self, "var_pat", tk.IntVar(value=3))
        self.var_cache = getattr(self, "var_cache", tk.BooleanVar(value=True))
        r = self._row()
        self._spin(r, "Epoch tahap 1:", self.var_ep1, 1, 100, 1, 4)
        ttk.Label(r, text="LR 1:").pack(side="left")
        ttk.Entry(r, textvariable=self.var_lr1, width=7).pack(side="left", padx=(4, 14))
        self._spin(r, "Epoch tahap 2:", self.var_ep2, 0, 100, 1, 4)
        ttk.Label(r, text="LR 2:").pack(side="left")
        ttk.Entry(r, textvariable=self.var_lr2, width=7).pack(side="left", padx=(4, 14))
        self._spin(r, "Batch:", self.var_bs, 8, 128, 8, 4)
        self._spin(r, "Patience:", self.var_pat, 1, 20, 1, 4)
        r2 = self._row()
        ttk.Label(r2, text="Penyeimbang:").pack(side="left")
        ttk.Combobox(r2, textvariable=self.var_bal, state="readonly", width=20,
                     values=["Class weight", "Oversampling seimbang", "Tidak ada"]).pack(side="left", padx=(4, 14))
        self._spin(r2, "Label smoothing:", self.var_ls, 0.0, 0.2, 0.05, 5)
        ttk.Label(r2, text="Weight decay:").pack(side="left")
        ttk.Entry(r2, textvariable=self.var_wd, width=7).pack(side="left", padx=(4, 14))
        ttk.Label(r2, text="Pantau:").pack(side="left")
        ttk.Combobox(r2, textvariable=self.var_mon, values=["val_auc", "val_loss"], state="readonly", width=8).pack(
            side="left", padx=(4, 14))
        ttk.Checkbutton(r2, text="Simpan di RAM", variable=self.var_cache).pack(side="left", padx=(0, 14))
        ttk.Button(r2, text="▶  Latih", style="Accent.TButton", command=self.run6).pack(side="left")
        ttk.Button(r2, text="■ Hentikan", command=self._stop).pack(side="left", padx=6)
        if self.history:
            self._plot_history()
        else:
            tk.Label(self.body, text="Klik  ▶ Latih  untuk mulai. Grafik loss, akurasi, sensitivitas, dan AUC\n"
                                     "akan muncul setiap epoch selesai.", bg=C["card"], fg=C["mut"],
                     font=(ui.FONT, self.fs + 1)).pack(expand=True)

    def _stop(self):
        self.stop_flag = True
        self.log("Permintaan berhenti diterima; latihan berhenti di akhir epoch ini.")

    def run6(self):
        if not self.need(self.model is not None, "Jalankan Langkah 5 dulu."):
            return
        try:
            lr1, lr2, wd = float(self.var_lr1.get()), float(self.var_lr2.get()), float(self.var_wd.get())
        except ValueError:
            messagebox.showwarning("Format salah", "Learning rate / weight decay ditulis seperti 1e-3 atau 0.001")
            return
        ep1, ep2 = int(self.var_ep1.get()), int(self.var_ep2.get())
        if self.meta["mode"] != "ft":
            ep2 = 0
        bs, pat, cache = int(self.var_bs.get()), int(self.var_pat.get()), bool(self.var_cache.get())
        bal, ls, mon = self.var_bal.get(), float(self.var_ls.get()), self.var_mon.get()
        mode_mon = "max" if mon == "val_auc" else "min"
        self.meta.update({"penyeimbang": bal, "label_smoothing": ls, "weight_decay": wd, "pantau": mon,
                          "lr": [lr1, lr2], "epoch": [ep1, ep2], "batch": bs})
        self.history = {}
        self.stop_flag = False
        self.ep_total = ep1 + ep2
        self.ep_count = 0
        app = self
        model, meta = self.model, self.meta
        train, val = self.train, self.val

        def job():
            tf = core.tf_module()
            keras = tf.keras
            size, pad = int(meta.get("img_size", core.IMG_SIZE)), bool(meta.get("pad_square", False))
            steps = None
            if bal == "Oversampling seimbang":
                ds_tr, steps = core.make_balanced_dataset(train, meta["clahe"], meta["clip"], bs, cache=cache,
                                                          size=size, pad_square=pad)
                cw = None
                app.q.put(("log", "Oversampling seimbang: tiap batch ±50% NORMAL, ±50% PNEUMONIA"))
            else:
                ds_tr = core.make_dataset(train, meta["clahe"], meta["clip"], bs, shuffle=True, cache=cache,
                                          size=size, pad_square=pad)
                cw = core.class_weights(train.y) if bal == "Class weight" else None
                app.q.put(("log", f"Class weight: {cw}" if cw else "Tanpa penyeimbang data"))
            ds_va = core.make_dataset(val, meta["clahe"], meta["clip"], bs, cache=cache, size=size, pad_square=pad)

            class BestKeeper(keras.callbacks.Callback):
                best, weights, epoch = None, None, 0

                def on_epoch_end(self, epoch, logs=None):
                    BestKeeper.epoch += 1
                    v = (logs or {}).get(mon)
                    if v is None:
                        return
                    better = BestKeeper.best is None or (v > BestKeeper.best if mode_mon == "max" else v < BestKeeper.best)
                    if better:
                        BestKeeper.best, BestKeeper.weights = float(v), self.model.get_weights()
                        BestKeeper.best_epoch = BestKeeper.epoch

            class Live(keras.callbacks.Callback):
                def __init__(self, phase):
                    super().__init__()
                    self.phase = phase

                def on_epoch_end(self, epoch, logs=None):
                    logs = {k: float(v) for k, v in (logs or {}).items()}
                    logs["phase"] = self.phase
                    app.q.put(("epoch", logs))
                    if app.stop_flag:
                        self.model.stop_training = True

                def on_train_batch_end(self, batch, logs=None):
                    if batch % 10 == 0:
                        app.q.put(("progress", f"Tahap {self.phase} | batch {batch + 1}", None))

            def make_optimizer(lr):
                if wd > 0 and hasattr(keras.optimizers, "AdamW"):
                    return keras.optimizers.AdamW(learning_rate=lr, weight_decay=wd)
                return keras.optimizers.Adam(lr)

            def compile_fit(lr, epochs, phase):
                model.compile(optimizer=make_optimizer(lr), loss=keras.losses.BinaryCrossentropy(label_smoothing=ls),
                              metrics=["accuracy", keras.metrics.Recall(name="sensitivitas"), keras.metrics.AUC(name="auc")])
                cbs = [Live(phase), BestKeeper(),
                       keras.callbacks.EarlyStopping(monitor=mon, mode=mode_mon, patience=pat, restore_best_weights=True),
                       keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=max(1, pat - 1), verbose=0)]
                model.fit(ds_tr, validation_data=ds_va, epochs=epochs, steps_per_epoch=steps, class_weight=cw,
                          callbacks=cbs, verbose=0)

            t0 = time.time()
            app.q.put(("log", f"Tahap 1: backbone dibekukan, LR={lr1}, maks {ep1} epoch"))
            compile_fit(lr1, ep1, 1)
            if ep2 > 0 and not app.stop_flag:
                core.set_trainable(core.backbone_layers_of(model, meta), meta["ft_layers"])
                tr, nt = core.count_params(model)
                app.q.put(("log", f"Tahap 2: buka {meta['ft_layers']} lapisan terakhir, LR={lr2}. Dilatih: {tr:,}"))
                compile_fit(lr2, ep2, 2)
            if BestKeeper.weights is not None:
                model.set_weights(BestKeeper.weights)
                app.q.put(("log", f"Bobot terbaik dipulihkan: epoch {getattr(BestKeeper, 'best_epoch', '?')} "
                                  f"({mon} = {BestKeeper.best:.4f})"))
            path = os.path.join(OUT_DIR, "model_pneumonia.keras")
            model.save(path)
            core.save_meta(os.path.join(OUT_DIR, "model_pneumonia.json"), meta)
            return time.time() - t0, path
        self.clear_body()
        self.run_bg(job, self._done6, "Melatih model…")

    def _on_epoch(self, logs):
        for k, v in logs.items():
            self.history.setdefault(k, []).append(v)
        self.ep_count += 1
        self.status(f"Epoch {self.ep_count}/{self.ep_total}", 100 * self.ep_count / max(1, self.ep_total))
        self.log(f"Epoch {self.ep_count} (tahap {logs['phase']}): loss={logs.get('loss', 0):.4f} "
                 f"val_loss={logs.get('val_loss', 0):.4f} val_auc={logs.get('val_auc', 0):.3f}")
        if self.cur == 5:
            self._plot_history()

    def _plot_history(self):
        h = self.history
        if not h.get("loss"):
            return
        ep = np.arange(1, len(h["loss"]) + 1)
        fig = self.new_fig()
        specs = [("loss", "Loss (makin kecil makin baik)"), ("accuracy", "Akurasi"), ("sensitivitas", "Sensitivitas"),
                 ("auc", "AUC")]
        for i, (k, title) in enumerate(specs):
            ax = fig.add_subplot(2, 2, i + 1)
            ax.plot(ep, h.get(k, []), "o-", label="latih", color=BLUE)
            ax.plot(ep, h.get("val_" + k, []), "s-", label="validasi", color=ORANGE)
            ph = h.get("phase", [])
            if 2 in ph:
                ax.axvline(ph.index(2) + 0.5, color="#94A3B8", ls="--")
                ax.text(ph.index(2) + 0.6, ax.get_ylim()[1], " fine-tuning", va="top", fontsize=self.fs - 2, color="#64748B")
            ax.set_title(title)
            ax.set_xlabel("epoch")
            ax.legend(frameon=False, fontsize=self.fs - 2)
            ax.grid(alpha=0.5)
        self.draw()

    def _done6(self, res):
        secs, path = res
        self.log(f"Latihan selesai dalam {secs / 60:.1f} menit. Model disimpan: {path}")
        self.eval = None
        self.done.add(5)
        self.mark_nav()

    # ================================================================== LANGKAH 7
    def page7(self):
        self.var_thr_mode = getattr(self, "var_thr_mode", tk.StringVar(value="Spesifisitas maks, sensitivitas ≥95% (validasi)"))
        self.var_thr = getattr(self, "var_thr", tk.DoubleVar(value=0.5))
        self.var_tta = getattr(self, "var_tta", tk.BooleanVar(value=True))
        r = self._row()
        ttk.Button(r, text="▶  Jalankan evaluasi", style="Accent.TButton", command=self.run7).pack(side="left")
        ttk.Checkbutton(r, text="TTA", variable=self.var_tta).pack(side="left", padx=(10, 0))
        ttk.Button(r, text="Muat model tersimpan…", command=self._load_model).pack(side="left", padx=8)
        ttk.Label(r, text="Threshold:").pack(side="left", padx=(10, 4))
        cb = ttk.Combobox(r, textvariable=self.var_thr_mode, state="readonly", width=40,
                          values=["0.5 (default)", "Youden (dari validasi)",
                                  "Spesifisitas maks, sensitivitas ≥95% (validasi)", "Manual"])
        cb.pack(side="left")
        cb.bind("<<ComboboxSelected>>", lambda e: self._apply_threshold())
        ttk.Scale(r, from_=0.05, to=0.95, variable=self.var_thr, length=int(150 * self.scale),
                  command=lambda v: self._manual_thr()).pack(side="left", padx=6)
        self.lbl_thr = ttk.Label(r, text=fmt_num(self.var_thr.get(), 2), width=5)
        self.lbl_thr.pack(side="left")
        ttk.Button(r, text="Simpan hasil", command=self._save7).pack(side="left", padx=8)
        if self.eval is not None:
            self._build7()
        else:
            tk.Label(self.body, text="Klik  ▶ Jalankan evaluasi  setelah model dilatih (atau muat model tersimpan).",
                     bg=C["card"], fg=C["mut"], font=(ui.FONT, self.fs + 1)).pack(expand=True)
            self.panel_set(K.EVAL_INTRO)

    def _load_model(self):
        p = filedialog.askopenfilename(title="Pilih model .keras", initialdir=OUT_DIR, filetypes=[("Model Keras", "*.keras")])
        if not p:
            return
        mp = os.path.splitext(p)[0] + ".json"
        if not os.path.exists(mp):
            mp = os.path.join(OUT_DIR, "model_pneumonia.json")

        def job():
            tf = core.tf_module()
            return tf.keras.models.load_model(p), core.load_meta(mp)

        def done(res):
            self.model, self.meta = res
            self.eval = None
            self.log(f"Model dimuat: {p} ({self.meta['backbone']})")
            self.done.add(5)
            self.mark_nav()
        self.run_bg(job, done, "Memuat model…")

    def run7(self):
        if not self.need(self.model is not None, "Latih model (Langkah 6) atau muat model tersimpan dulu."):
            return
        if not self.need(self.test is not None, "Jalankan Langkah 1 dan 3 dulu (butuh data validasi & test)."):
            return
        model, meta, val, test = self.model, self.meta, self.val, self.test
        bs = int(getattr(self, "var_bs", tk.IntVar(value=32)).get())
        tta = bool(self.var_tta.get())
        self.meta["tta"] = tta

        def job():
            return core.predict_scores(model, val, meta, bs, tta=tta), core.predict_scores(model, test, meta, bs, tta=tta)
        self.run_bg(job, self._done7, "Memprediksi data validasi dan test…")

    def _done7(self, res):
        pv, pt = res
        self.eval = {"pv": pv, "pt": pt, "yv": self.val.y.values, "yt": self.test.y.values}
        self.gc_cache = {}
        self.done.add(6)
        self.mark_nav()
        self._apply_threshold(rebuild=True)

    def _manual_thr(self):
        self.lbl_thr.configure(text=fmt_num(self.var_thr.get(), 2))
        if self.eval is not None and self.var_thr_mode.get() == "Manual":
            self._refresh7()

    def _apply_threshold(self, rebuild=False):
        if self.eval is None:
            return
        mode, e = self.var_thr_mode.get(), self.eval
        if mode.startswith("0.5"):
            t = 0.5
        elif mode.startswith("Youden"):
            t = core.choose_threshold(e["yv"], e["pv"], "youden")
        elif mode.startswith("Spesifisitas"):
            t = core.choose_threshold(e["yv"], e["pv"], "min_sens", 0.95)
        else:
            t = float(self.var_thr.get())
        self.var_thr.set(t)
        self.lbl_thr.configure(text=fmt_num(t, 2))
        self.log(f"Threshold dipakai: {t:.3f} ({mode})")
        if rebuild or not hasattr(self, "nb7") or not self.nb7.winfo_exists():
            self.clear_body()
            self._build7()
        else:
            self._refresh7()

    def _compute7(self):
        e, t = self.eval, float(self.var_thr.get())
        self.metrics = core.compute_metrics(e["yt"], e["pt"], t)
        self.meta["threshold"] = t
        self.thr_compare = []
        for name, thr in (("0,5 (default)", 0.5), ("Youden", core.choose_threshold(e["yv"], e["pv"], "youden")),
                          ("Spes. maks, sens ≥95%", core.choose_threshold(e["yv"], e["pv"], "min_sens", 0.95))):
            self.thr_compare.append((name, thr, core.compute_metrics(e["yt"], e["pt"], thr)))

    def _build7(self):
        self._compute7()
        self.nb7 = ttk.Notebook(self.body)
        self.nb7.pack(fill="both", expand=True)
        t1, t4 = (ttk.Frame(self.nb7, style="Plain.TFrame", padding=8) for _ in range(2))
        self.nb7.add(t1, text="  Hasil & cara menghitung  ")
        self.nb7.add(t4, text="  Grad-CAM  ")
        # tab 1: confusion matrix interaktif + daftar metrik
        left = ttk.Frame(t1, style="Plain.TFrame")
        left.pack(side="left", fill="both", expand=True)
        right = ttk.Frame(t1, style="Plain.TFrame", padding=(12, 0, 0, 0))
        right.pack(side="left", fill="y")
        self.cm_cv = tk.Canvas(left, bg=C["card"], highlightthickness=0)
        self.cm_cv.pack(fill="both", expand=True)
        self.cm_cv.bind("<Configure>", lambda e: self._draw_cm())
        ttk.Label(right, text="Klik metrik:", style="CardMuted.TLabel").pack(anchor="w", pady=(0, 4))
        self.met_btns = {}
        for k in K.METRIC_ORDER:
            b = ttk.Button(right, text="", style="Seg.TButton", command=lambda k=k: self._metric_click(k))
            b.pack(fill="x", pady=2)
            self.met_btns[k] = b
        self.cm_sel = None
        self.cm_hl = []
        # kurva ROC & sebaran skor tidak ditampilkan, tetapi tetap dibuat untuk file "Simpan hasil"
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        self.fig7 = Figure(figsize=(10, 4))
        self.cv7 = FigureCanvasAgg(self.fig7)
        # tab 4: Grad-CAM
        self._build_gradcam(t4)
        self.nb7.bind("<<NotebookTabChanged>>", lambda e: self._tab7_changed())
        self._refresh7()
        self._metric_click("sensitivitas")

    def _refresh7(self):
        self._compute7()
        m = self.metrics
        for k, b in self.met_btns.items():
            v = m[k]
            b.configure(text=f"{K.METRICS[k]['nama']}:  " + (fmt_num(v, 3) if k in ("F1", "AUC") else fmt_num(100 * v) + "%"))
        self._draw_cm()
        self._draw_roc()
        pct = lambda v: fmt_num(100 * v) + "%"
        if self.cm_sel and self.cm_sel in K.METRICS:
            self._metric_click(self.cm_sel)
        self.log(f"Test: akurasi {pct(m['akurasi'])}, sensitivitas {pct(m['sensitivitas'])}, "
                 f"spesifisitas {pct(m['spesifisitas'])}, AUC {m['AUC']:.3f}")

    def _tab7_changed(self):
        i = self.nb7.index(self.nb7.select())
        if i == 0:
            self._metric_click(self.cm_sel if self.cm_sel in K.METRICS else "sensitivitas")
        else:
            self.panel_set([("h1", "Grad-CAM: bagian mana yang dilihat model?"),
                            ("p", "Pilih kelompok contoh (TP, TN, FP, FN), lalu geser garis putih: kiri = foto, kanan = foto "
                                  "dengan heatmap. Merah = bagian yang paling memengaruhi keputusan."),
                            ("f", "α_k = rata-rata ∂z/∂A^k ;  L = ReLU(Σ α_k A^k)", "gradcam"),
                            ("h2", "Cara menilai"),
                            ("b", "Bagus: merah jatuh di lapangan paru."),
                            ("b", "Waspada: merah di jantung, leher, tulisan, tepi foto, atau kabel (model memakai jalan pintas)."),
                            ("n", "Untuk prediksi NORMAL, heatmap menunjukkan bukti untuk normal (memakai −z).")])

    def _draw_cm(self):
        cv = self.cm_cv
        cv.delete("all")
        W, H = cv.winfo_width(), cv.winfo_height()
        if W < 100 or not getattr(self, "metrics", None):
            return
        m = self.metrics
        size = min((W - 170) / 2, (H - 120) / 2)
        x0, y0 = 150 + (W - 170 - 2 * size) / 2, 70
        cells = {"TN": (0, 0), "FP": (0, 1), "FN": (1, 0), "TP": (1, 1)}
        base = {"TP": "#1D4ED8", "TN": "#1D4ED8", "FP": "#F97316", "FN": "#DC2626"}
        soft = {"TP": "#DBEAFE", "TN": "#DBEAFE", "FP": "#FFEDD5", "FN": "#FEE2E2"}
        hl = set(self.cm_hl)
        cv.create_text(x0 + size, 20, text=f"Confusion matrix (threshold {fmt_num(float(self.var_thr.get()), 2)})",
                       font=(ui.FONT, self.fs + 2, "bold"), fill=C["ink"])
        cv.create_text(x0 + size / 2, 50, text="Ditebak NORMAL", font=(ui.FONT, self.fs, "bold"), fill=C["mut"])
        cv.create_text(x0 + 1.5 * size, 50, text="Ditebak PNEUMONIA", font=(ui.FONT, self.fs, "bold"), fill=C["mut"])
        cv.create_text(x0 - 12, y0 + size / 2, text="Asli\nNORMAL", anchor="e", justify="right",
                       font=(ui.FONT, self.fs, "bold"), fill=C["mut"])
        cv.create_text(x0 - 12, y0 + 1.5 * size, text="Asli\nPNEUMONIA", anchor="e", justify="right",
                       font=(ui.FONT, self.fs, "bold"), fill=C["mut"])
        for k, (i, j) in cells.items():
            xa, ya = x0 + j * size, y0 + i * size
            on = (not hl) or (k in hl)
            fill = base[k] if on else soft[k]
            tag = f"cm_{k}"
            cv.create_rectangle(xa + 4, ya + 4, xa + size - 4, ya + size - 4, fill=fill, outline="white", width=2, tags=tag)
            fg = "white" if on else "#475569"
            cv.create_text(xa + size / 2, ya + size * 0.30, text=k, font=(ui.FONT, self.fs + 3, "bold"), fill=fg, tags=tag)
            cv.create_text(xa + size / 2, ya + size * 0.55, text=str(m[k]), font=(ui.FONT, self.fs + 14, "bold"), fill=fg, tags=tag)
            cv.create_text(xa + size / 2, ya + size * 0.80, text=K.CM_CELLS[k][2], font=(ui.FONT, self.fs - 2), fill=fg,
                           width=size - 16, justify="center", tags=tag)
            cv.tag_bind(tag, "<Button-1>", lambda e, k=k: self._cell_click(k))
            cv.tag_bind(tag, "<Enter>", lambda e: cv.configure(cursor="hand2"))
            cv.tag_bind(tag, "<Leave>", lambda e: cv.configure(cursor=""))
        cv.create_text(x0 + size, y0 + 2 * size + 24, text=f"Total foto test: {m['TP'] + m['TN'] + m['FP'] + m['FN']}",
                       font=(ui.FONT, self.fs), fill=C["mut"])

    def _cell_click(self, k):
        self.cm_sel = k
        self.cm_hl = [k]
        self._draw_cm()
        name, desc, arti = K.CM_CELLS[k]
        m = self.metrics
        used = [K.METRICS[mk]["nama"] for mk in K.METRIC_ORDER if k in K.METRICS[mk]["sel"]]
        self.panel_set([("h1", f"{k} · {name}"), ("big", str(m[k])), ("p", desc), ("p", arti),
                        ("h2", "Kotak ini dipakai untuk menghitung"), *[("b", u) for u in used],
                        ("n", "Klik nama metrik di kanan untuk melihat hitungannya.")])

    def _metric_click(self, key):
        self.cm_sel = key
        spec = K.METRICS[key]
        self.cm_hl = list(spec["sel"]) if spec["sel"] else []
        self._draw_cm()
        for k, b in self.met_btns.items():
            b.configure(style="SegOn.TButton" if k == key else "Seg.TButton")
        m = self.metrics
        v = m[key]
        val = fmt_num(v, 3) if key in ("F1", "AUC") else fmt_num(100 * v) + "%"
        blocks = [("h1", spec["nama"]), ("big", val), ("h2", "Pertanyaan yang dijawab"), ("p", spec["tanya"]),
                  ("h2", "Rumus (klik untuk penjelasan lengkap)"), ("f", K.FORMULAS[spec["rumus"]]["judul"], spec["rumus"]),
                  ("h2", "Hitungan dengan angka kamu"), ("ok", f"{spec['hitung'](m)} = {val}")]
        if spec["sel"]:
            blocks.append(("p", "Kotak yang dipakai: " + ", ".join(spec["sel"]) + " (menyala di confusion matrix)."))
        blocks += [("h2", "Artinya"), ("p", spec["arti"])]
        self.panel_set(blocks)

    def _draw_roc(self):
        from sklearn.metrics import roc_curve
        e, m, t = self.eval, self.metrics, float(self.var_thr.get())
        fig = self.fig7
        fig.clear()
        ax = fig.add_subplot(121)
        fpr, tpr, _ = roc_curve(e["yt"], e["pt"])
        ax.fill_between(fpr, tpr, alpha=0.12, color=C["pri"])
        ax.plot(fpr, tpr, color=C["pri"], lw=2.5, label=f"AUC = {fmt_num(m['AUC'], 3)}")
        ax.plot([0, 1], [0, 1], "--", color="#94A3B8", label="tebak koin (0,5)")
        ax.plot(1 - m["spesifisitas"], m["sensitivitas"], "o", color=C["bad"], ms=10, label="threshold dipakai")
        ax.set_xlabel("1 − spesifisitas (alarm palsu)")
        ax.set_ylabel("Sensitivitas")
        ax.set_title("Kurva ROC")
        ax.legend(loc="lower right", frameon=False)
        ax.grid(alpha=0.4)
        ax2 = fig.add_subplot(122)
        ax2.hist(e["pt"][e["yt"] == 0], bins=30, alpha=0.7, label="aslinya NORMAL", color=BLUE)
        ax2.hist(e["pt"][e["yt"] == 1], bins=30, alpha=0.7, label="aslinya PNEUMONIA", color=ORANGE)
        ax2.axvline(t, color="#0F172A", ls="--", lw=2, label=f"threshold {fmt_num(t, 2)}")
        ax2.set_title("Sebaran skor model")
        ax2.set_xlabel("skor pneumonia (0–1)")
        ax2.set_ylabel("jumlah foto")
        ax2.legend(frameon=False)
        try:
            fig.tight_layout()
        except Exception:
            pass
        self.cv7.draw_idle()

    # ---- Grad-CAM
    def _build_gradcam(self, parent):
        row = ttk.Frame(parent, style="Plain.TFrame")
        row.pack(fill="x", pady=(0, 8))
        self.gc_btns = {}
        for k, lab in (("TP", "TP"), ("TN", "TN"), ("FP", "FP alarm palsu"), ("FN", "FN terlewat")):
            b = ttk.Button(row, text=lab, style="Seg.TButton", command=lambda k=k: self._gc_show(k, 0))
            b.pack(side="left", padx=(0, 6))
            self.gc_btns[k] = b
        ttk.Button(row, text="Berikutnya ›", command=lambda: self._gc_show(self.gc_group, self.gc_idx + 1)).pack(
            side="left", padx=(10, 6))
        row2 = ttk.Frame(parent, style="Plain.TFrame")
        row2.pack(fill="x", pady=(0, 8))
        ttk.Label(row2, text="Lapisan Grad-CAM:", style="Card.TLabel").pack(side="left", padx=(0, 6))
        bb = (self.meta or {}).get("backbone", "MobileNetV2")
        self.gc_layers = core.GRADCAM_LAYERS.get(bb, [((self.meta or {}).get("conv_layer", "out_relu"), "lapisan terakhir")])
        self.var_gc_layer = tk.StringVar(value=f"{self.gc_layers[0][0]} ({self.gc_layers[0][1]})")
        cbl = ttk.Combobox(row2, textvariable=self.var_gc_layer, state="readonly", width=42,
                           values=[f"{n} ({d})" for n, d in self.gc_layers])
        cbl.pack(side="left")
        cbl.bind("<<ComboboxSelected>>", lambda e: (self.gc_cache.clear(), self._gc_show(self.gc_group, self.gc_idx)))
        ttk.Label(row2, text="Lapisan lebih awal = heatmap lebih halus/detail.", style="CardMuted.TLabel").pack(
            side="left", padx=10)
        ttk.Button(row, text="Uji foto sendiri…", style="Accent.TButton", command=self.run_single).pack(side="right")
        self.ba_gc = ui.BeforeAfter(parent, self.fs, height=int(420 * self.scale))
        self.ba_gc.pack(fill="both", expand=True)
        self.lbl_gc = ttk.Label(parent, text="Pilih kelompok contoh di atas.", style="Card.TLabel",
                                font=(ui.FONT, self.fs + 1, "bold"))
        self.lbl_gc.pack(fill="x", pady=(8, 0))
        self.gc_group, self.gc_idx = "TP", 0
        self.gc_cache = getattr(self, "gc_cache", {})

    def _overlay(self, img, cam):
        # skala ulang min–maks (sama seperti tampilan Grad-CAM umum): yang paling berpengaruh = merah,
        # yang paling kecil = biru. Tanpa ini, peta yang nilainya hampir rata akan terlihat merah semua.
        cam = np.asarray(cam, dtype=np.float32)
        lo, hi = float(cam.min()), float(cam.max())
        cam = (cam - lo) / (hi - lo) if hi - lo > 1e-6 else np.zeros_like(cam)
        heat = (matplotlib.colormaps["jet"](cam)[:, :, :3] * 255).astype(np.float32)
        a = (0.15 + 0.45 * cam)[..., None]          # makin penting, makin pekat warnanya
        return np.clip((1 - a) * img.astype(np.float32) + a * heat, 0, 255).astype(np.uint8)

    def _gc_show(self, group, idx):
        if self.eval is None:
            return
        e, t = self.eval, float(self.var_thr.get())
        pred = (e["pt"] >= t).astype(int)
        y = e["yt"]
        sel = {"TP": (pred == 1) & (y == 1), "TN": (pred == 0) & (y == 0), "FP": (pred == 1) & (y == 0),
               "FN": (pred == 0) & (y == 1)}[group]
        idxs = np.where(sel)[0]
        for k, b in self.gc_btns.items():
            b.configure(style="SegOn.TButton" if k == group else "Seg.TButton")
        if len(idxs) == 0:
            self.lbl_gc.configure(text=f"Tidak ada foto di kelompok {group} untuk threshold ini.")
            return
        idx = idx % len(idxs)
        self.gc_group, self.gc_idx = group, idx
        i = int(idxs[idx])
        layer = self.var_gc_layer.get().split(" ")[0] if hasattr(self, "var_gc_layer") else None
        key = (i, group, layer)
        target = "pneumonia" if group in ("TP", "FP") else "normal"
        model, meta, path = self.model, self.meta, self.test.path.iloc[i]
        score = float(e["pt"][i])

        def show(res):
            img, cam, raw = res
            self.gc_cache[key] = res
            self.ba_gc.set(img, self._overlay(img, cam), "FOTO", "GRAD-CAM")
            self.lbl_gc.configure(text=f"{group} #{idx + 1} dari {len(idxs)} · skor {fmt_num(score, 3)} · threshold "
                                       f"{fmt_num(t, 2)} · bukti untuk: {target} · peta asli {raw[0]:.3g}–{raw[1]:.3g} · "
                                       f"{os.path.basename(path)}")
        if key in self.gc_cache:
            show(self.gc_cache[key])
            return

        def job():
            img = core.load_image(path, meta["clahe"], meta["clip"], size=int(meta.get("img_size", core.IMG_SIZE)),
                                  pad_square=meta.get("pad_square", False))
            cam, _, _, _ = core.grad_cam(model, meta, img, target=target, layer=layer)
            return img, cam, getattr(core.grad_cam, "last_raw", (0.0, 0.0))
        self.run_bg(job, show, "Menghitung Grad-CAM…")

    def run_single(self):
        if not self.need(self.model is not None, "Latih atau muat model dulu."):
            return
        p = filedialog.askopenfilename(title="Pilih foto rontgen", filetypes=[("Gambar", "*.jpeg *.jpg *.png"), ("Semua", "*.*")])
        if not p:
            return
        model, meta = self.model, self.meta
        t = float(self.var_thr.get()) if self.eval is not None else float(meta.get("threshold", 0.5))

        def job():
            img = core.load_image(p, meta["clahe"], meta["clip"], size=int(meta.get("img_size", core.IMG_SIZE)),
                                  pad_square=meta.get("pad_square", False))
            cam, prob, tgt, small = core.grad_cam(model, meta, img, thr=t)
            return p, img, cam, prob, t

        def done(res):
            p_, img, cam, prob, t_ = res
            hasil = "PNEUMONIA" if prob >= t_ else "NORMAL"
            if hasattr(self, "ba_gc") and self.ba_gc.winfo_exists():
                self.nb7.select(1)
                self.ba_gc.set(img, self._overlay(img, cam), "FOTO", "GRAD-CAM")
                self.lbl_gc.configure(text=f"Hasil: {hasil} · skor {fmt_num(prob, 3)} · threshold {fmt_num(t_, 2)} · "
                                           f"{os.path.basename(p_)}  (alat bantu belajar, bukan diagnosis)")
            self.log(f"Uji gambar: {os.path.basename(p_)} -> {hasil} (skor {prob:.3f}, threshold {t_:.2f})")
        self.run_bg(job, done, "Memprediksi gambar…")

    def _save7(self):
        if not self.need(self.eval is not None, "Belum ada hasil evaluasi."):
            return
        stamp = time.strftime("%Y%m%d_%H%M%S")
        png = os.path.join(OUT_DIR, f"evaluasi_{stamp}.png")
        m = self.metrics
        fig = Figure(figsize=(14, 4.5))
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        FigureCanvasAgg(fig)
        ax = fig.add_subplot(131)
        cmat = np.array([[m["TN"], m["FP"]], [m["FN"], m["TP"]]])
        ax.imshow(cmat, cmap="Blues")
        for i, row in enumerate([["TN", "FP"], ["FN", "TP"]]):
            for j, lab in enumerate(row):
                ax.text(j, i, f"{lab}\n{cmat[i, j]}", ha="center", va="center",
                        color="white" if cmat[i, j] > cmat.max() / 2 else "black", fontsize=13)
        ax.set_xticks([0, 1], ["NORMAL", "PNEUMONIA"])
        ax.set_yticks([0, 1], ["NORMAL", "PNEUMONIA"])
        ax.set_xlabel("Prediksi")
        ax.set_ylabel("Asli")
        ax.set_title(f"Confusion matrix (threshold {m['threshold']:.2f})")
        for k, axn in ((0, 132), (1, 133)):
            src = self.fig7.axes[k]
            a = fig.add_subplot(axn)
            for line in src.get_lines():
                a.plot(*line.get_data(), ls=line.get_linestyle(), color=line.get_color(), marker=line.get_marker(),
                       label=line.get_label())
            a.set_title(src.get_title())
            a.set_xlabel(src.get_xlabel())
        e = self.eval
        fig.axes[2].hist(e["pt"][e["yt"] == 0], bins=30, alpha=.7, color=BLUE, label="NORMAL")
        fig.axes[2].hist(e["pt"][e["yt"] == 1], bins=30, alpha=.7, color=ORANGE, label="PNEUMONIA")
        fig.axes[2].legend()
        fig.tight_layout()
        fig.savefig(png, dpi=150)
        import csv
        csvp = os.path.join(OUT_DIR, f"metrik_{stamp}.csv")
        with open(csvp, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["backbone", self.meta["backbone"]])
            for k, v in m.items():
                w.writerow([k, v])
            w.writerow([])
            w.writerow(["perbandingan threshold (dari validasi)", "threshold", "sensitivitas", "spesifisitas", "akurasi"])
            for name, thr, mm in getattr(self, "thr_compare", []):
                w.writerow([name, round(thr, 4), mm["sensitivitas"], mm["spesifisitas"], mm["akurasi"]])
            w.writerow([])
            for k in ("img_size", "pad_square", "clahe", "augmentasi", "mode", "ft_layers", "dropout", "penyeimbang",
                      "label_smoothing", "weight_decay", "pantau", "lr", "epoch", "batch", "tta", "pembagian_data",
                      "kebocoran", "satu_foto_per_pasien"):
                w.writerow([k, self.meta.get(k)])
        core.save_meta(os.path.join(OUT_DIR, "model_pneumonia.json"), self.meta)
        self.log(f"Disimpan: {png} dan {csvp}")
        messagebox.showinfo("Tersimpan", f"Hasil disimpan di folder:\n{OUT_DIR}")


def main():
    dataset_dir = sys.argv[1] if len(sys.argv) > 1 else ""
    root = tk.Tk()
    App(root, dataset_dir)
    root.mainloop()


if __name__ == "__main__":
    main()
