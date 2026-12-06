"""
Komponen tampilan (Tkinter) untuk aplikasi deteksi pneumonia:
- tema modern (warna, font, gaya tombol)
- RichPanel  : panel penjelasan berformat (judul, poin, rumus yang bisa diklik)
- BeforeAfter: gambar sebelum–sesudah dengan garis geser
- FlowCanvas : diagram kotak yang bisa diklik
- TabWindow  : jendela terpisah berisi tab (dipakai untuk rumus dan "cara kerja")
"""
import tkinter as tk
from tkinter import ttk

import numpy as np
from PIL import Image, ImageTk

C = dict(bg="#F3F5F9", card="#FFFFFF", line="#E2E8F0", ink="#0F172A", mut="#64748B", pri="#2563EB",
         pri_dark="#1D4ED8", pri_soft="#EFF6FF", side="#0F172A", side_hi="#1E293B", side_txt="#CBD5E1",
         ok="#15803D", ok_soft="#ECFDF5", warn="#B45309", warn_soft="#FFF7ED", bad="#B91C1C", bad_soft="#FEF2F2",
         teal="#0D9488", film="#0B1220")
FONT = "Segoe UI"
MONO = "Consolas"


def setup_style(root, fs):
    st = ttk.Style(root)
    try:
        st.theme_use("clam")
    except tk.TclError:
        pass
    f = (FONT, fs)
    root.configure(bg=C["bg"])
    st.configure(".", font=f, background=C["bg"], foreground=C["ink"], bordercolor=C["line"],
                 lightcolor=C["line"], darkcolor=C["line"], troughcolor=C["line"], focuscolor=C["pri"])
    st.configure("TFrame", background=C["bg"])
    st.configure("Card.TFrame", background=C["card"], relief="solid", borderwidth=1)
    st.configure("Plain.TFrame", background=C["card"])
    st.configure("TLabel", background=C["bg"], foreground=C["ink"])
    st.configure("Card.TLabel", background=C["card"])
    st.configure("Muted.TLabel", background=C["bg"], foreground=C["mut"])
    st.configure("CardMuted.TLabel", background=C["card"], foreground=C["mut"])
    st.configure("Title.TLabel", font=(FONT, fs + 9, "bold"), background=C["bg"])
    st.configure("Kicker.TLabel", font=(FONT, fs - 1, "bold"), background=C["bg"], foreground=C["pri"])
    st.configure("Info.TLabel", font=(FONT, fs), background=C["pri_soft"], foreground="#1E3A8A")
    st.configure("TButton", padding=(12, 6), background=C["card"], foreground=C["ink"], borderwidth=1,
                 relief="solid")
    st.map("TButton", background=[("active", "#F1F5F9"), ("pressed", "#E2E8F0")])
    st.configure("Accent.TButton", font=(FONT, fs, "bold"), padding=(16, 7), background=C["pri"],
                 foreground="white", bordercolor=C["pri"])
    st.map("Accent.TButton", background=[("active", C["pri_dark"]), ("pressed", C["pri_dark"])],
           foreground=[("disabled", "#E2E8F0")])
    st.configure("Seg.TButton", padding=(12, 6), background=C["card"], foreground=C["ink"])
    st.configure("SegOn.TButton", padding=(12, 6), background=C["ink"], foreground="white", bordercolor=C["ink"])
    st.map("SegOn.TButton", background=[("active", "#1E293B")])
    st.configure("Link.TButton", padding=(2, 2), background=C["card"], foreground=C["pri"], borderwidth=0,
                 relief="flat", font=(FONT, fs, "underline"))
    st.map("Link.TButton", background=[("active", C["pri_soft"])])
    for w in ("TCheckbutton", "TRadiobutton"):
        st.configure(w, background=C["bg"], foreground=C["ink"])
        st.configure("Card." + w, background=C["card"], foreground=C["ink"])
        st.map(w, background=[("active", C["bg"])])
        st.map("Card." + w, background=[("active", C["card"])])
    st.configure("TNotebook", background=C["bg"], borderwidth=0, tabmargins=(0, 4, 0, 0))
    st.configure("TNotebook.Tab", padding=(16, 7), background="#E2E8F0", foreground=C["mut"], borderwidth=0)
    st.map("TNotebook.Tab", background=[("selected", C["card"])], foreground=[("selected", C["pri"])],
           expand=[("selected", (0, 2, 0, 0))])
    st.configure("Treeview", background=C["card"], fieldbackground=C["card"], rowheight=int(fs * 2.6),
                 borderwidth=0)
    st.configure("Treeview.Heading", font=(FONT, fs - 1, "bold"), background="#F1F5F9", foreground=C["mut"],
                 relief="flat", padding=(6, 6))
    st.map("Treeview", background=[("selected", C["pri_soft"])], foreground=[("selected", C["ink"])])
    st.configure("TSpinbox", padding=4, arrowsize=12)
    st.configure("TCombobox", padding=4)
    st.configure("TEntry", padding=4)
    st.configure("Horizontal.TProgressbar", background=C["pri"], troughcolor=C["line"], thickness=6)
    st.configure("TPanedwindow", background=C["bg"])
    return st


# =====================================================================================
class RichPanel(ttk.Frame):
    """Teks berformat, hanya-baca. Rumus ("f") bisa diklik -> on_formula(key)."""

    def __init__(self, master, fs, on_formula=None, bg=None):
        super().__init__(master, style="Plain.TFrame")
        self.on_formula = on_formula
        bg = bg or C["card"]
        self.txt = tk.Text(self, wrap="word", bd=0, highlightthickness=0, bg=bg, fg=C["ink"],
                           padx=18, pady=14, cursor="arrow", spacing1=2, spacing3=2, font=(FONT, fs))
        sb = ttk.Scrollbar(self, command=self.txt.yview)
        self.txt.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.txt.pack(side="left", fill="both", expand=True)
        t = self.txt
        t.tag_configure("h1", font=(FONT, fs + 5, "bold"), spacing1=6, spacing3=8, foreground=C["ink"])
        t.tag_configure("h2", font=(FONT, fs + 1, "bold"), spacing1=12, spacing3=4, foreground=C["ink"])
        t.tag_configure("p", spacing3=6, lmargin1=0, lmargin2=0)
        t.tag_configure("b", lmargin1=8, lmargin2=26, spacing3=3)
        t.tag_configure("n", font=(FONT, fs - 1, "italic"), foreground=C["mut"], spacing1=6)
        t.tag_configure("f", font=(MONO, fs), foreground=C["pri"], background=C["pri_soft"], lmargin1=10,
                        lmargin2=10, rmargin=10, spacing1=6, spacing3=6, underline=False)
        t.tag_configure("fhint", font=(FONT, fs - 2), foreground=C["mut"], background=C["pri_soft"])
        t.tag_configure("ok", foreground=C["ok"], background=C["ok_soft"], lmargin1=10, lmargin2=10, spacing1=6,
                        spacing3=6, font=(FONT, fs, "bold"))
        t.tag_configure("warn", foreground=C["warn"], background=C["warn_soft"], lmargin1=10, lmargin2=10,
                        spacing1=6, spacing3=6)
        t.tag_configure("k", font=(FONT, fs, "bold"), lmargin1=8, lmargin2=8)
        t.tag_configure("v", lmargin1=24, lmargin2=24, spacing3=4, foreground="#334155")
        t.tag_configure("big", font=(FONT, fs + 10, "bold"), foreground=C["pri"], spacing3=2)
        self._n = 0
        t.configure(state="disabled")

    def set(self, blocks):
        t = self.txt
        t.configure(state="normal")
        t.delete("1.0", "end")
        for blk in blocks:
            kind = blk[0]
            if kind in ("h1", "h2", "p", "n", "ok", "warn", "big"):
                t.insert("end", blk[1] + "\n", kind)
            elif kind == "b":
                t.insert("end", "•  " + blk[1] + "\n", "b")
            elif kind == "kv":
                for k, v in blk[1]:
                    t.insert("end", f"{k}\n", "k")
                    t.insert("end", f"{v}\n", "v")
            elif kind == "f":
                text, key = blk[1], (blk[2] if len(blk) > 2 else None)
                tag = f"f{self._n}"
                self._n += 1
                t.insert("end", " " + text + "  ", ("f", tag))
                if key and self.on_formula:
                    t.insert("end", "klik untuk penjelasan ›", ("fhint", tag))
                    t.tag_bind(tag, "<Button-1>", lambda e, k=key: self.on_formula(k))
                    t.tag_bind(tag, "<Enter>", lambda e: t.configure(cursor="hand2"))
                    t.tag_bind(tag, "<Leave>", lambda e: t.configure(cursor="arrow"))
                t.insert("end", "\n")
            elif kind == "btn":
                b = ttk.Button(t, text=blk[1], command=blk[2], style="Accent.TButton" if len(blk) < 4 else blk[3])
                t.window_create("end", window=b, padx=2, pady=6)
                t.insert("end", "\n")
        t.configure(state="disabled")
        t.yview_moveto(0)


# =====================================================================================
def to_pil(a):
    """numpy (abu-abu / RGB / float −1..1) -> PIL Image."""
    if isinstance(a, Image.Image):
        return a
    a = np.asarray(a)
    if a.dtype != np.uint8:
        lo = -1.0 if a.min() < 0 else 0.0
        hi = 1.0 if a.max() <= 1.0 else 255.0
        a = np.clip((a - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)
    if a.ndim == 3 and a.shape[2] == 1:
        a = a[:, :, 0]
    return Image.fromarray(a, "L" if a.ndim == 2 else "RGB")


class BeforeAfter(ttk.Frame):
    """Dua gambar ditumpuk; garis putih bisa digeser (klik/seret di gambar atau pakai slider)."""

    def __init__(self, master, fs, height=420):
        super().__init__(master, style="Plain.TFrame")
        self.fs = fs
        self.cv = tk.Canvas(self, bg=C["film"], highlightthickness=0, height=height, cursor="sb_h_double_arrow")
        self.cv.pack(fill="both", expand=True)
        row = ttk.Frame(self, style="Plain.TFrame")
        row.pack(fill="x", pady=(6, 0))
        self.lbl_l = ttk.Label(row, text="SEBELUM", style="CardMuted.TLabel")
        self.lbl_l.pack(side="left")
        self.var = tk.DoubleVar(value=0.5)
        self.scale = ttk.Scale(row, from_=0.0, to=1.0, variable=self.var, command=lambda v: self._redraw())
        self.scale.pack(side="left", fill="x", expand=True, padx=10)
        self.lbl_r = ttk.Label(row, text="SESUDAH", style="CardMuted.TLabel")
        self.lbl_r.pack(side="left")
        self.b = self.a = None
        self.cache = None
        self.nearest = False
        self.cv.bind("<Configure>", lambda e: self._rebuild())
        self.cv.bind("<Button-1>", self._drag)
        self.cv.bind("<B1-Motion>", self._drag)

    def set(self, before, after=None, lab_b="SEBELUM", lab_a="SESUDAH", nearest=False):
        self.b = to_pil(before)
        self.a = to_pil(after) if after is not None else None
        self.lab_b, self.lab_a = lab_b, lab_a
        self.nearest = nearest
        self.lbl_l.configure(text=lab_b if self.a is not None else lab_b)
        self.lbl_r.configure(text=lab_a if self.a is not None else "")
        state = ["!disabled"] if self.a is not None else ["disabled"]
        self.scale.state(state)
        self.cv.configure(cursor="sb_h_double_arrow" if self.a is not None else "arrow")
        self._rebuild()

    def _fit(self, im, W, H):
        r = min((W - 20) / im.width, (H - 20) / im.height)
        r = max(r, 0.01)
        w, h = max(1, int(im.width * r)), max(1, int(im.height * r))
        res = Image.NEAREST if (self.nearest and r > 1) else Image.LANCZOS
        im2 = im.convert("RGB").resize((w, h), res)
        base = Image.new("RGB", (W, H), C["film"])
        base.paste(im2, ((W - w) // 2, (H - h) // 2))
        return base

    def _rebuild(self):
        W, H = self.cv.winfo_width(), self.cv.winfo_height()
        if self.b is None or W < 20 or H < 20:
            return
        self.cache = (self._fit(self.b, W, H), self._fit(self.a, W, H) if self.a is not None else None, W, H)
        self._redraw()

    def _drag(self, e):
        if self.a is None:
            return
        W = max(1, self.cv.winfo_width())
        self.var.set(min(1.0, max(0.0, e.x / W)))
        self._redraw()

    def _redraw(self):
        if not self.cache:
            return
        bimg, aimg, W, H = self.cache
        cv = self.cv
        cv.delete("all")
        if aimg is None:
            comp = bimg
        else:
            d = int(self.var.get() * W)
            comp = bimg.copy()
            if d < W:
                comp.paste(aimg.crop((d, 0, W, H)), (d, 0))
        self._photo = ImageTk.PhotoImage(comp)
        cv.create_image(0, 0, image=self._photo, anchor="nw")
        if aimg is not None:
            d = int(self.var.get() * W)
            cv.create_line(d, 0, d, H, fill="white", width=3)
            cv.create_oval(d - 14, H // 2 - 14, d + 14, H // 2 + 14, fill="white", outline=C["pri"], width=2)
            cv.create_text(d, H // 2, text="⇆", fill=C["pri"], font=(FONT, self.fs, "bold"))
            for x, anchor, txt in ((12, "nw", self.lab_b), (W - 12, "ne", self.lab_a)):
                tid = cv.create_text(x, 12, text=txt, anchor=anchor, fill="white", font=(FONT, self.fs - 1, "bold"))
                bb = cv.bbox(tid)
                rid = cv.create_rectangle(bb[0] - 8, bb[1] - 4, bb[2] + 8, bb[3] + 4, fill="#000000", outline="",
                                          stipple="gray50")
                cv.tag_lower(rid, tid)
        else:
            tid = cv.create_text(12, 12, text=self.lab_b, anchor="nw", fill="white", font=(FONT, self.fs - 1, "bold"))


# =====================================================================================
def rounded(cv, x0, y0, x1, y1, r=12, **kw):
    pts = [x0 + r, y0, x1 - r, y0, x1, y0, x1, y0 + r, x1, y1 - r, x1, y1, x1 - r, y1, x0 + r, y1,
           x0, y1, x0, y1 - r, x0, y0 + r, x0, y0]
    return cv.create_polygon(pts, smooth=True, **kw)


class FlowCanvas(tk.Canvas):
    """rows = [(judul_baris, [dict(key, text, sub, fill), ...]), ...]. Klik kotak -> on_click(key)."""

    def __init__(self, master, fs, rows, on_click, height=360, bg=None):
        super().__init__(master, bg=bg or C["card"], highlightthickness=0, height=height)
        self.fs, self.rows, self.on_click = fs, rows, on_click
        self.sel = None
        self.items = {}
        self.bind("<Configure>", lambda e: self.redraw())

    def select(self, key):
        self.sel = key
        self.redraw()

    def redraw(self):
        self.delete("all")
        W, H = self.winfo_width(), self.winfo_height()
        if W < 50:
            return
        nrow = len(self.rows)
        title_h = int(self.fs * 2.6)
        gap_y = int(self.fs * 3.2)
        box_h = max(50, (H - nrow * title_h - (nrow - 1) * gap_y - 16) // nrow)
        y = 8
        last = None
        for ri, (title, nodes) in enumerate(self.rows):
            if title:
                self.create_text(14, y + title_h // 2, text=title, anchor="w", fill=C["mut"],
                                 font=(FONT, self.fs - 1, "bold"))
            y += title_h
            n = len(nodes)
            gap = max(14, int(W * 0.012))
            bw = (W - 28 - gap * (n - 1)) / n
            centers = []
            for i, nd in enumerate(nodes):
                x0 = 14 + i * (bw + gap)
                x1 = x0 + bw
                selected = nd["key"] == self.sel
                fill = nd.get("fill", C["pri_soft"])
                outline = C["pri"] if selected else nd.get("edge", "#CBD5E1")
                tag = f"n_{nd['key']}"
                rounded(self, x0 + 3, y + 4, x1 + 3, y + box_h + 4, fill="#E5E7EB", outline="", tags=tag)
                rounded(self, x0, y, x1, y + box_h, fill=fill, outline=outline, width=3 if selected else 1.5, tags=tag)
                fsz = self.fs - (1 if bw > 130 else 2 if bw > 100 else 3)
                self.create_text((x0 + x1) / 2, y + box_h * 0.40, text=nd["text"], fill=C["ink"], width=bw - 10,
                                 justify="center", font=(FONT, fsz, "bold"), tags=tag)
                if nd.get("sub"):
                    self.create_text((x0 + x1) / 2, y + box_h * 0.72, text=nd["sub"], fill="#475569", width=bw - 8,
                                     justify="center", font=(FONT, fsz - 1), tags=tag)
                self.tag_bind(tag, "<Button-1>", lambda e, k=nd["key"]: self._click(k))
                self.tag_bind(tag, "<Enter>", lambda e: self.configure(cursor="hand2"))
                self.tag_bind(tag, "<Leave>", lambda e: self.configure(cursor=""))
                centers.append((x0, x1))
                if i > 0:
                    px1 = centers[i - 1][1]
                    self.create_line(px1 + 2, y + box_h / 2, x0 - 2, y + box_h / 2, arrow="last",
                                     fill="#94A3B8", width=2, arrowshape=(9, 11, 4))
            if last is not None:
                lx, ly = last
                fx = (centers[0][0] + centers[0][1]) / 2
                mid = y - title_h - gap_y / 2
                self.create_line(lx, ly, lx, mid, fx, mid, fx, y - 2, arrow="last", fill=C["pri"], width=2,
                                 arrowshape=(9, 11, 4))
            last = ((centers[-1][0] + centers[-1][1]) / 2, y + box_h + 2)
            y += box_h + gap_y

    def _click(self, key):
        self.select(key)
        self.on_click(key)


# =====================================================================================
class TabWindow:
    """Jendela terpisah dengan tab. add(key, judul, build) -> build(frame) mengisi tab; tab yang sama dipilih lagi."""

    def __init__(self, root, title, fs):
        self.root, self.title, self.fs = root, title, fs
        self.win = None
        self.tabs = {}

    def _ensure(self):
        if self.win is not None and self.win.winfo_exists():
            return
        self.win = tk.Toplevel(self.root)
        self.win.title(self.title)
        self.win.configure(bg=C["bg"])
        sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        w, h = int(sw * 0.55), int(sh * 0.72)
        self.win.geometry(f"{w}x{h}+{(sw - w) // 2 + 40}+{(sh - h) // 3}")
        top = ttk.Frame(self.win)
        top.pack(fill="x", padx=14, pady=(10, 0))
        ttk.Label(top, text=self.title, style="Title.TLabel").pack(side="left")
        ttk.Button(top, text="Tutup tab ini", command=self.close_current).pack(side="right")
        self.nb = ttk.Notebook(self.win)
        self.nb.pack(fill="both", expand=True, padx=14, pady=10)
        self.tabs = {}

    def add(self, key, label, build):
        self._ensure()
        if key in self.tabs and str(self.tabs[key]) in self.nb.tabs():
            self.nb.select(self.tabs[key])
        else:
            fr = ttk.Frame(self.nb, style="Plain.TFrame")
            self.nb.add(fr, text=label)
            build(fr)
            self.tabs[key] = fr
            self.nb.select(fr)
        self.win.deiconify()
        self.win.lift()
        self.win.focus_force()

    def close_current(self):
        if self.win is None or not self.nb.tabs():
            return
        cur = self.nb.select()
        for k, fr in list(self.tabs.items()):
            if str(fr) == cur:
                del self.tabs[k]
        self.nb.forget(cur)
        if not self.nb.tabs():
            self.win.destroy()
            self.win = None
