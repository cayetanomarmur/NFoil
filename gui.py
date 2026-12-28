#-------------------------------------------------------------------------------
# NFoil: a Numba-accelerated version of mfoil for subsonic airfoil analysis.
#
# Copyright (C) 2026 Cayetano Martínez-Muriel
#
# Permission is hereby granted, free of charge, to any person
# obtaining a copy of this software and associated documentation files
# (the "Software"), to deal in the Software without restriction,
# including without limitation the rights to use, copy, modify, merge,
# publish, distribute, sublicense, and/or sell copies of the Software,
# and to permit persons to whom the Software is furnished to do so,
# subject to the following conditions:
#
# The above copyright notice and this permission notice shall be
# included in all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
# EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
# MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
# NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS
# BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN
# ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
# CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#-------------------------------------------------------------------------------


import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib import font_manager
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

# import tkinter as tk
from tkinter import filedialog, messagebox
import customtkinter as ctk

import threading
import copy
import os
import sys

from nfoil import nfoil, KLAG, CREDIT, credit, extend_polar, write_aerodyn

try:
    from taichi_fields import TaichiFlowField
    TAICHI_AVAILABLE = True
except ImportError:
    TAICHI_AVAILABLE = False

# Setup appearance
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


FONT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fonts', 'GeistSerif-Regular.ttf')
FONT = 'Geist Serif'

def register_font():
    # makes the bundled font available to this program, without installing it (on Linux, it is
    # copied to ~/.fonts).  If it fails, the system font is used
    try:
        if sys.platform == 'darwin':
            import ctypes, ctypes.util
            cf = ctypes.CDLL(ctypes.util.find_library('CoreFoundation'))
            ct = ctypes.CDLL(ctypes.util.find_library('CoreText'))
            cf.CFURLCreateFromFileSystemRepresentation.restype = ctypes.c_void_p
            cf.CFURLCreateFromFileSystemRepresentation.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_long, ctypes.c_bool]
            ct.CTFontManagerRegisterFontsForURL.restype = ctypes.c_bool
            ct.CTFontManagerRegisterFontsForURL.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p]
            path = os.fsencode(FONT_FILE)
            url = cf.CFURLCreateFromFileSystemRepresentation(None, path, len(path), False)
            return bool(url) and ct.CTFontManagerRegisterFontsForURL(url, 1, None)    # 1: this process
        return ctk.FontManager.load_font(FONT_FILE)
    except Exception:
        return False

register_font()
try: font_manager.fontManager.addfont(FONT_FILE)
except Exception: pass
plt.rcParams.update({'text.usetex': False, 'font.family': [FONT, 'DejaVu Serif'], 'mathtext.fontset': 'cm'})   # formulas as in LaTeX

# Colours of the side panel, matched to the plots
C = dict(bg='#111a2c', card='#1a2539', field='#0f172a', line='#2c3a52', text='#eef2f8', dim='#9fb0c8',
         accent='#38bdf8', accent2='#7dd3fc', ink='#0b1220', warn='#fbbf24', bad='#f87171')
PANEL = 372         # width of the side panel

class PolarStopped(Exception):
    pass

def read_reference(filename):
    # polar from a text file: rows with alpha, cl, cd and optionally cm (also AeroDyn files)
    rows = []
    with open(filename, errors='replace') as f:
        for line in f:
            try: v = [float(x) for x in line.replace(',', ' ').replace(';', ' ').split()]
            except ValueError: continue
            if len(v) >= 3: rows.append(v)
    if not rows: raise ValueError('No rows with alpha, cl and cd were found')
    n = max(set(map(len, rows)), key=list(map(len, rows)).count)
    A = np.array([v for v in rows if len(v) == n])
    if len(A) < 3: raise ValueError('The file has fewer than three points')
    A = A[np.argsort(A[:, 0], kind='stable')]
    return dict(alpha=A[:, 0], cl=A[:, 1], cd=A[:, 2], cm=A[:, 3] if n > 3 else np.full(len(A), np.nan))

def thickness(X):
    # maximum thickness and trailing-edge gap, fractions of the chord
    i = int(np.argmin(X[0])); c = X[0].max()-X[0, i]; x = np.linspace(X[0, i]+.01*c, X[0].max()-.01*c, 200)
    a, b = (S[:, np.argsort(S[0], kind='stable')] for S in (X[:, :i+1], X[:, i:]))
    return np.abs(np.interp(x, *a)-np.interp(x, *b)).max()/c, np.hypot(*(X[:, 0]-X[:, -1]))/c

plt.rcParams.update({'axes.labelsize': 17, 'axes.titlesize': 17, 'xtick.labelsize': 14, 'ytick.labelsize': 14})
emerald   = "#16c172"

plt.close('all')

# Boundary-layer model presets: values shown in the model panel
MODEL_FIELDS = ('klag', 'GA', 'GB', 'dragcorr', 'xctwake', 'lwgap')
def preset_values(upgraded):
    p = nfoil(None, '0012', 20).param
    if upgraded: p.upgrade()
    return {k: str(getattr(p, k)) for k in MODEL_FIELDS}
PRESETS = {'Standard': preset_values(False), 'Upgraded': preset_values(True)}     # see the README
METHODS_360 = {'Flat plate': 'plate', 'Viterna': 'viterna'}

def tex(s):
    # text for plot labels: a dollar sign would start a formula
    return str(s).replace('$', r'\$')

class NFoilApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("NFoil - Advanced Airfoil Solver")
        self.geometry("1400x1200")
        self.minsize(1000, 700)
        
        # State Data for Export
        self.state_data = {
            'cp': None,
            'bl': None,
            'geom': None,
            'polars': None
        }

        # Current nfoil active state to be passed sideways
        self.last_M = None
        self.last_alpha = 0.0
        self.sweep_results = {}
        self.polars_list = []
        self.init_bl_var = None
        
        # Start Numba warmup thread
        threading.Thread(target=self.warmup_numba, daemon=True).start()

        # Grid Layout
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # -- SIDE PANEL: settings scroll; results and the run buttons stay in view --
        self.configure(fg_color=C['bg'])
        self.loaded_coords, self.loaded_name = None, ''   # custom airfoil coordinates
        self.references, self._stop = [], False
        side = ctk.CTkFrame(self, width=PANEL, corner_radius=0, fg_color=C['bg'])
        side.grid(row=0, column=0, sticky="nsew")
        side.grid_propagate(False)
        side.grid_columnconfigure(0, weight=1); side.grid_rowconfigure(1, weight=1)
        head = ctk.CTkFrame(side, fg_color="transparent")
        head.grid(row=0, column=0, sticky="ew", padx=18, pady=(10, 4))
        ctk.CTkLabel(head, text="NFoil", font=self.font(34), text_color=C['text']).pack(side="left")
        self.sidebar_frame = ctk.CTkScrollableFrame(side, corner_radius=0, fg_color=C['bg'],
                                                    scrollbar_button_color=C['line'], scrollbar_button_hover_color=C['dim'])
        self.sidebar_frame.grid(row=1, column=0, sticky="nsew")
        self.sidebar_frame.grid_columnconfigure(0, weight=1)
        self.sections = []

        # Airfoil
        s = self._section("Airfoil", lambda: self.airfoil_name())
        self.naca_var = ctk.StringVar(value="2412")
        self.n_panels_var = ctk.StringVar(value="200")
        self.flap_x_var, self.flap_z_var = ctk.StringVar(value="0.8"), ctk.StringVar(value="0.0")
        self.flap_eta_var = ctk.StringVar(value="0")
        self.xref_var = ctk.StringVar(value="0.25")
        self.naca_entry = self._field(s, "NACA 4 or 5 digits", self.naca_var)
        for ev in ('<Return>', '<FocusOut>'): self.naca_entry.bind(ev, lambda e: self.preview_airfoil(), add='+')
        b = self._line(s)
        self._button(b, "Open file", self._load_airfoil_file).pack(side="left", expand=True, fill="x", padx=(0, 4))
        self.btn_unload = self._button(b, "Use NACA", self._unload_airfoil); self.btn_unload.pack(side="left", expand=True, fill="x", padx=(4, 0))
        self.loaded_label = self._note(s, "")
        self._field(s, "Panels", self.n_panels_var)
        self._field(s, "Moment reference x/c", self.xref_var)
        self._field(s, "Flap hinge x, z", self.flap_x_var, self.flap_z_var)
        self._field(s, "Flap angle (deg)", self.flap_eta_var)

        # Flow
        s = self._section("Flow", lambda: f"Re {self.re_var.get()}")
        self.re_var, self.mach_var = ctk.StringVar(value="1e6"), ctk.StringVar(value="0.0")
        self.alpha_var, self.cltgt_var = ctk.StringVar(value="2.0"), ctk.StringVar(value="0.5")
        self.viscous_var = ctk.BooleanVar(value=True)
        self.givencl_var = ctk.BooleanVar(value=False)
        self._field(s, "Reynolds number", self.re_var)
        self._field(s, "Mach number", self.mach_var)
        self.mode_var = ctk.StringVar(value="Angle")
        self._choice(s, "Single point at", ["Angle", "Lift"], self.mode_var, lambda v: self._set_mode())
        self.alpha_entry = self._field(s, "Angle of attack (deg)", self.alpha_var)
        self.cl_entry = self._field(s, "Target lift coefficient", self.cltgt_var)
        self._switch(s, "Viscous", self.viscous_var)
        self.givencl_var.trace_add('write', lambda *a: self._set_mode(self.givencl_var.get()))

        # Polar
        s = self._section("Polar", lambda: f"{self.sw_min_var.get()} to {self.sw_max_var.get()} deg")
        self.sw_min_var, self.sw_max_var = ctk.StringVar(value="-10"), ctk.StringVar(value="20")
        self.sw_step_var = ctk.StringVar(value="1")
        self._field(s, "From, to (deg)", self.sw_min_var, self.sw_max_var)
        self._field(s, "Step (deg)", self.sw_step_var)
        b = self._line(s)
        self._button(b, "Add reference", self.load_reference).pack(side="left", expand=True, fill="x", padx=(0, 4))
        self._button(b, "Clear polars", self.clear_polars).pack(side="left", expand=True, fill="x", padx=(4, 0))
        self._note(s, "A reference is a text file with angle, lift, drag and, optionally, moment. AeroDyn files work too.")

        # Transition
        s = self._section("Transition", lambda: {'Fixed': f"Fixed {self.xftu_var.get() or 1} / {self.xftl_var.get() or 1}"}.get(
            self.transition_var.get(), self.transition_var.get()), False)
        self.transition_var = ctk.StringVar(value="Free")
        self.xftu_var, self.xftl_var = ctk.StringVar(value="0.05"), ctk.StringVar(value="0.10")
        self.ncrit_var, self.retrip_var = ctk.StringVar(value="9.0"), ctk.StringVar(value="100")
        self._choice(s, None, ["Free", "Fixed", "Turbulent"], self.transition_var, lambda v: self._set_transition())
        self.trip_entries = self._field(s, "Trip x/c, upper and lower", self.xftu_var, self.xftl_var)
        self._field(s, "Critical amplification N", self.ncrit_var)
        self._field(s, "Smallest Re theta at a trip", self.retrip_var)

        # Boundary-layer model
        s = self._section("Boundary-layer model", lambda: self.preset_var.get(), False)
        self.preset_var = ctk.StringVar(value='Standard')
        self.closures_var = ctk.StringVar(value='nfoil')
        self.model_vars = {k: ctk.StringVar(value=v) for k, v in PRESETS['Standard'].items()}
        self._choice(s, None, list(PRESETS), self.preset_var, self._apply_preset)
        self.model_note = self._note(s, "")
        self._menu(s, "Closures", ['nfoil', 'xfoil'], self.closures_var)
        self._menu(s, "Shear lag", list(KLAG), self.model_vars['klag'])
        for k, t in (('GA', 'G-beta constant A'), ('GB', 'G-beta constant B'), ('dragcorr', 'Drag correction g'),
                     ('xctwake', 'Wake shear factor'), ('lwgap', 'Dead-air length / base')):
            self._field(s, t, self.model_vars[k])
        for v in self.model_vars.values(): v.trace_add('write', self._model_edited)

        # Solver
        s = self._section("Solver", lambda: "", False)
        self.max_iter_var, self.tol_var = ctk.StringVar(value="50"), ctk.StringVar(value="1e-10")
        self.verb_var = ctk.StringVar(value="1")
        self.autocont_var, self.reuse_bl_var = ctk.BooleanVar(value=True), ctk.BooleanVar(value=False)
        self._field(s, "Iterations", self.max_iter_var)
        self._field(s, "Tolerance", self.tol_var)
        self._field(s, "Messages in the terminal", self.verb_var)
        self._switch(s, "Retry points that fail", self.autocont_var)
        self._switch(s, "Start from the last solution", self.reuse_bl_var)

        # Flow field
        s = self._section("Flow field", lambda: "" if TAICHI_AVAILABLE else "Needs taichi", False)
        self.streams_var, self.bl_var = ctk.BooleanVar(value=True), ctk.BooleanVar(value=True)
        self.bl_color_var = ctk.StringVar(value="yellow")
        self.tf_bounds_var = ctk.StringVar(value="-0.5, 1.5, -0.5, 0.5")
        self._switch(s, "Streamlines", self.streams_var)
        self._switch(s, "Displacement thickness", self.bl_var)
        self._field(s, "Its colour", self.bl_color_var)
        self._field(s, "Left, right, bottom, top", self.tf_bounds_var, width=150)
        self.btn_taichi = self._button(s, "Draw flow field", self.open_flowfield_window)
        self.btn_taichi.configure(state="normal" if TAICHI_AVAILABLE else "disabled")
        self.btn_taichi.pack(fill="x", pady=(6, 2))

        # Export
        s = self._section("Export", lambda: "", False)
        for row in ((("Pressure", 'cp'), ("Geometry", 'geom')), (("Boundary layer", 'bl'), ("Polar", 'polars'))):
            b = self._line(s)
            for i, (t, k) in enumerate(row):
                self._button(b, t, lambda k=k: self.export_data(k)).pack(side="left", expand=True, fill="x", padx=(0, 4) if i == 0 else (4, 0))
        self._note(s, "The polar to ±180° is saved with the buttons that appear when it is shown.")

        # Results and run buttons
        foot = ctk.CTkFrame(side, corner_radius=0, fg_color=C['card'])
        foot.grid(row=2, column=0, sticky="ew")
        self.result_title = ctk.CTkLabel(foot, text="No results yet", font=self.font(14), text_color=C['dim'], anchor="w")
        self.result_title.pack(fill="x", padx=18, pady=(8, 0))
        box = ctk.CTkFrame(foot, fg_color="transparent"); box.pack(fill="x", padx=18)
        self.result_cells = []
        for i in range(4):
            box.grid_columnconfigure(i, weight=1, uniform='r')
            v = ctk.CTkLabel(box, text="-", font=self.font(17), text_color=C['text'], anchor="w"); v.grid(row=0, column=i, sticky="ew")
            k = ctk.CTkLabel(box, text=("Lift", "Drag", "Moment", "L / D")[i], font=self.font(13), text_color=C['dim'], anchor="w", height=18)
            k.grid(row=1, column=i, sticky="ew"); self.result_cells.append((v, k))
        self.result_note = ctk.CTkLabel(foot, text="", font=self.font(13), text_color=C['dim'], anchor="w", justify="left", wraplength=PANEL-40)
        self.result_note.pack(fill="x", padx=18, pady=(4, 0))
        self.sweep_dropdown = ctk.CTkOptionMenu(foot, values=["---"], command=self.load_sweep_point, font=self.font(14), dropdown_font=self.font(14),
                                                dynamic_resizing=False, fg_color=C['field'], button_color=C['line'], button_hover_color=C['dim'], text_color=C['text'])
        self.sweep_dropdown.set("---")
        self.sweep_dropdown.pack(fill="x", padx=18, pady=(6, 0))
        b = ctk.CTkFrame(foot, fg_color="transparent"); b.pack(fill="x", padx=18, pady=(8, 0))
        self.btn_run = ctk.CTkButton(b, text="Run point", command=self.run_single, height=36, font=self.font(16), fg_color="transparent",
                                     border_width=1, border_color=C['accent'], text_color=C['accent2'], hover_color=C['line'])
        self.btn_run.pack(side="left", expand=True, fill="x", padx=(0, 5))
        self.btn_sweep = ctk.CTkButton(b, text="Run polar", command=self.run_sweep, height=36, font=self.font(16), fg_color=C['accent'],
                                       text_color=C['ink'], hover_color=C['accent2'])
        self.btn_sweep.pack(side="left", expand=True, fill="x", padx=(5, 0))
        self.progress = ctk.CTkProgressBar(foot, height=4, fg_color=C['card'], progress_color=C['card'], corner_radius=2)
        self.progress.set(0); self.progress.pack(fill="x", padx=18, pady=(8, 0))
        self.status_label = ctk.CTkLabel(foot, text="Ready.", font=self.font(13), text_color=C['dim'], anchor="w")
        self.status_label.pack(fill="x", padx=18, pady=(0, 8))
        self._set_mode(); self._set_transition(); self._model_edited()
        for v in (self.naca_var, self.re_var, self.sw_min_var, self.sw_max_var, self.xftu_var, self.xftl_var, self.transition_var, self.preset_var):
            v.trace_add('write', lambda *a: self._update_summaries())
        self._update_summaries()

        # -- RIGHT MAIN CONTENT --
        self.main_frame = ctk.CTkFrame(self, corner_radius=0, fg_color="transparent")
        self.main_frame.grid(row=0, column=1, sticky="nsew", padx=5, pady=5)
        self.main_frame.grid_columnconfigure(0, weight=1)
        self.main_frame.grid_rowconfigure(0, weight=1)

        self.tabview = ctk.CTkTabview(self.main_frame, corner_radius=0, fg_color="#1e293b", segmented_button_selected_color=C['accent'],
                                      segmented_button_fg_color=C['field'], segmented_button_unselected_color=C['field'], 
                                      segmented_button_unselected_hover_color=C['line'], segmented_button_selected_hover_color=C['accent2'])
        self.tabview._segmented_button.configure(font=self.font(16), height=30, command=self._tab_changed)
        self.tabview.grid(row=0, column=0, sticky="nsew")
        
        self.tab_main = self.tabview.add(r"Aerodynamic Analysis")
        self.tab_bl = self.tabview.add("Boundary Layer Properties")
        
        for i, b in enumerate(self.tabview._segmented_button._buttons_dict.values()):      # room for each tab
            b.configure(width=250); b.grid_configure(padx=(0 if i == 0 else 10, 0))

        self.tab_main.configure(fg_color="#1e293b")
        self.tab_bl.configure(fg_color="#1e293b")

        self.tab_main.grid_columnconfigure(0, weight=1)
        self.tab_main.grid_rowconfigure(3, weight=1)
        self.tab_bl.grid_columnconfigure(0, weight=1)
        self.tab_bl.grid_rowconfigure(0, weight=1)

        # Map Matplotlib styling to dark theme
        plt.style.use('dark_background')
        plt.rcParams.update({
            "figure.facecolor": "#1e293b",
            "axes.facecolor": "#0f172a",
            "axes.edgecolor": "#334155",
            "axes.labelcolor": "#f8fafc",
            "xtick.color": "#f8fafc",
            "ytick.color": "#f8fafc",
            "text.color": "#f8fafc",
            "grid.color": "#334155",
            "lines.linewidth": 1.5
        })

        # Tab 1: Main Grid
        self.fig = Figure(figsize=(8, 6), dpi=100, layout="constrained")
        left, self.fig_right = self.fig.subfigures(1, 2)
        self.ax_cp, self.ax_geom = left.subplots(2, 1)
        self.ax_cl_alpha, self.ax_polars = self.fig_right.subplots(2, 1)
        self.axs_360 = self.fig_right.subplots(3, 1)     # polar to +-180 deg, in place of the other two

        self.canvas = FigureCanvasTkAgg(self.fig, master=self.tab_main)
        self.canvas.draw()
        self.canvas.get_tk_widget().grid(row=3, column=0, sticky="nsew", pady=(6, 0))
        
        self.toolbar_frame_main = ctk.CTkFrame(master=self.tab_main, fg_color="transparent")
        self.toolbar_frame_main.grid(row=4, column=0, sticky="ew")
        self.toolbar_main = NavigationToolbar2Tk(self.canvas, self.toolbar_frame_main)
        self.toolbar_main.update()

        # Tab 2: BL Grid with dropdown-selectable quantities
        self.bl_quantities = ['Cf', 'δ*', 'θ', 'Hk', 'ue', 'Amp/Ctau', 'Reθ']
        self.bl_selections = [ctk.StringVar(value=q) for q in ['Cf', 'δ*', 'θ', 'Hk']]

        # Top row: 4 dropdowns for each subplot
        bl_controls_frame = ctk.CTkFrame(self.tab_bl, fg_color="transparent")
        bl_controls_frame.grid(row=0, column=0, sticky="ew", padx=5, pady=(5, 0))
        for i in range(4):
            bl_controls_frame.grid_columnconfigure(i, weight=1)
            menu = ctk.CTkOptionMenu(bl_controls_frame, values=self.bl_quantities,
                                     variable=self.bl_selections[i],
                                     command=lambda v: self._refresh_bl_plots(),
                                     width=120, height=28, font=self.font(16), dropdown_font=self.font(16))
            menu.grid(row=0, column=i, padx=5, pady=2)

        self.fig_bl = Figure(figsize=(10, 8), dpi=100, layout="constrained")
        self.axs_bl = self.fig_bl.subplots(4, 1)

        self.ax_cf = self.axs_bl[0]
        self.ax_ds = self.axs_bl[1]
        self.ax_th = self.axs_bl[2]
        self.ax_hk = self.axs_bl[3]

        self.canvas_bl = FigureCanvasTkAgg(self.fig_bl, master=self.tab_bl)
        self.canvas_bl.draw()
        self.canvas_bl.get_tk_widget().grid(row=1, column=0, sticky="nsew", pady=(5, 0))
        self.tab_bl.grid_rowconfigure(1, weight=1)

        self.toolbar_frame_bl = ctk.CTkFrame(master=self.tab_bl, fg_color="transparent")
        self.toolbar_frame_bl.grid(row=2, column=0, sticky="ew")
        self.toolbar_bl = NavigationToolbar2Tk(self.canvas_bl, self.toolbar_frame_bl)
        self.toolbar_bl.update()

        # Polar extended to +-180 degrees: a button shows it in the first tab, with its options and
        # the buttons to save it
        self.last_polar = None
        self.polar360 = None
        self.show360 = False
        self.method360_var = ctk.StringVar(value='Flat plate')
        self.cdmax_var = ctk.StringVar(value='auto')
        self.margin_var = ctk.StringVar(value='3')
        bar = ctk.CTkFrame(self.tab_main, fg_color="transparent")
        bar.grid(row=0, column=0, sticky="ew", padx=8, pady=(8, 0))
        def button(parent, text, command, width):
            return ctk.CTkButton(parent, fg_color=C['line'], hover_color='#3b4c69', text_color=C['text'], font=self.font(15),
                                 text=text, height=28, width=width, command=command)
        self.btn_360 = button(bar, "Extrapolate to ±180°", self.toggle_360, 180)
        self.btn_360.pack(side="left")
        self.save360 = ctk.CTkFrame(bar, fg_color="transparent")
        button(self.save360, "Save table", lambda: self.export_data('polar360'), 90).pack(side="left", padx=(10, 0))
        button(self.save360, "Save AeroDyn", self.export_aerodyn, 110).pack(side="left", padx=(6, 0))
        self.opt360 = ctk.CTkFrame(self.tab_main, fg_color="transparent")
        def text(t): ctk.CTkLabel(self.opt360, font=self.font(15), text=t, text_color=C['dim']).pack(side="left", padx=(0, 6))
        def entry(var, width):
            e = ctk.CTkEntry(self.opt360, fg_color=C['field'], border_color=C['line'], border_width=1, font=self.font(15), textvariable=var, width=width, height=26)
            e.pack(side="left", padx=(0, 10)); e.bind('<Return>', lambda ev: self.update_360())
        text("Method")
        ctk.CTkOptionMenu(self.opt360, fg_color=C['field'], button_color=C['line'], button_hover_color=C['dim'], dropdown_font=self.font(15),
                          font=self.font(15), values=list(METHODS_360), variable=self.method360_var, width=110, height=26,
                          command=lambda v: self.update_360()).pack(side="left", padx=(0, 10))
        text("Max. drag"); entry(self.cdmax_var, 56)
        text("Kept after stall (deg)"); entry(self.margin_var, 40)
        button(self.opt360, "Update", self.update_360, 70).pack(side="left")
        self.info360 = ctk.CTkLabel(self.tab_main, font=self.font(14), justify="left", anchor="w", text="", height=20)
        self.tab_main.bind('<Configure>', lambda e: self.info360.configure(wraplength=e.width/self._get_window_scaling()-30), add='+')

        self._layout_360()
        self.init_plots()
        self._tab_changed()
        self.preview_airfoil()

    # ---- building blocks of the side panel ----
    def font(self, size): return ctk.CTkFont(family=FONT, size=size)

    def _section(self, title, summary, opened=True):
        # folding section: its header shows the current setting.  Returns the frame for its contents
        card = ctk.CTkFrame(self.sidebar_frame, fg_color=C['card'], corner_radius=8)
        card.grid(row=len(self.sections), column=0, sticky="ew", padx=(12, 6), pady=(0, 8))
        head = ctk.CTkFrame(card, fg_color="transparent", cursor="hand2"); head.pack(fill="x", padx=12, pady=(6, 6))
        name = ctk.CTkLabel(head, text=title, font=self.font(19), text_color=C['text']); name.pack(side="left")
        mark = ctk.CTkLabel(head, text="", width=14, font=self.font(20), text_color=C['dim']); mark.pack(side="right")
        value = ctk.CTkLabel(head, text="", font=self.font(15), text_color=C['accent2']); value.pack(side="right", padx=8)
        body = ctk.CTkFrame(card, fg_color="transparent")
        sec = dict(body=body, mark=mark, value=value, summary=summary, open=not opened, title=title)
        def toggle(event=None):
            sec['open'] = not sec['open']
            mark.configure(text="−" if sec['open'] else "+")
            if sec['open']: body.pack(fill="x", padx=12, pady=(0, 10))
            else: body.pack_forget()
        for w in (head, name, mark, value): w.bind('<Button-1>', toggle)
        sec['toggle'] = toggle; toggle()
        self.sections.append(sec)
        return body

    def _update_summaries(self):
        for sec in self.sections:
            t = str(sec['summary']())
            sec['value'].configure(text=t if len(t) < 22 else t[:20]+'...')

    def _line(self, parent):
        f = ctk.CTkFrame(parent, fg_color="transparent"); f.pack(fill="x", pady=3)
        return f

    def _field(self, parent, label, *variables, width=None):
        # label and one or two entries; Enter runs the current point
        f = self._line(parent)
        ctk.CTkLabel(f, text=label, font=self.font(16), text_color=C['dim'], anchor="w").pack(side="left")
        out = []
        for v in reversed(variables):
            e = ctk.CTkEntry(f, textvariable=v, width=width or (108 if len(variables) == 1 else 52), height=28, font=self.font(16), justify="right",
                             fg_color=C['field'], border_color=C['line'], border_width=1, text_color=C['text'])
            e.pack(side="right", padx=(4, 0)); out.insert(0, e)
            if not (variables and variables[0] is getattr(self, 'naca_var', None)): e.bind('<Return>', lambda ev: self.run_single())
        return out[0] if len(out) == 1 else out

    def _choice(self, parent, label, values, variable, command):
        f = self._line(parent)
        if label: ctk.CTkLabel(f, text=label, font=self.font(16), text_color=C['dim']).pack(side="left")
        w = ctk.CTkSegmentedButton(f, values=values, variable=variable, command=command, font=self.font(16), height=30, fg_color=C['field'],
                                   selected_color=C['accent'], selected_hover_color=C['accent2'], unselected_color=C['field'],
                                   unselected_hover_color=C['line'], text_color=C['text'])
        w.pack(side="right", fill="x", expand=label is None)
        def ink(*a):      # dark text on the selected value
            for k, b in w._buttons_dict.items(): b.configure(text_color=C['ink'] if k == variable.get() else C['text'])
        variable.trace_add('write', ink); ink()
        return w

    def _menu(self, parent, label, values, variable):
        f = self._line(parent)
        ctk.CTkLabel(f, text=label, font=self.font(16), text_color=C['dim']).pack(side="left")
        ctk.CTkOptionMenu(f, values=values, variable=variable, width=128, height=28, font=self.font(16), dropdown_font=self.font(16), fg_color=C['field'],
                          button_color=C['line'], button_hover_color=C['dim'], text_color=C['text']).pack(side="right")

    def _switch(self, parent, label, variable):
        f = self._line(parent)
        ctk.CTkLabel(f, text=label, font=self.font(16), text_color=C['dim']).pack(side="left")
        ctk.CTkSwitch(f, text="", variable=variable, width=40, progress_color=C['accent'], fg_color=C['line']).pack(side="right")

    def _button(self, parent, text, command):
        return ctk.CTkButton(parent, text=text, command=command, height=30, width=60, font=self.font(16), fg_color=C['line'],
                             hover_color="#3b4c69", text_color=C['text'])

    def _note(self, parent, text):
        w = ctk.CTkLabel(parent, text=text, font=self.font(14), text_color=C['dim'], anchor="w", justify="left", wraplength=PANEL-70)
        w.pack(fill="x")
        return w

    def _tab_changed(self, name=None):
        # shows the tab and writes the selected name in dark, as in the side panel
        if name is not None: self.tabview._segmented_button_callback(name)
        for k, b in self.tabview._segmented_button._buttons_dict.items():
            b.configure(text_color=C['ink'] if k == self.tabview.get() else C['text'])

    def _set_mode(self, lift=None):
        if lift is None: lift = self.mode_var.get() == 'Lift'
        if self.givencl_var.get() != lift: self.givencl_var.set(lift); return
        self.mode_var.set('Lift' if lift else 'Angle')
        self._enable(self.cl_entry, lift); self._enable(self.alpha_entry, not lift)

    def _set_transition(self):
        for e in self.trip_entries: self._enable(e, self.transition_var.get() == 'Fixed')

    def _enable(self, entry, on):
        entry.configure(state="normal" if on else "disabled", text_color=C['text'] if on else C['line'])

    def set_results(self, title, cells, note="", warn=False):
        # title, four (value, name) pairs and a line of details
        self.result_title.configure(text=title, text_color=C['text'])
        for (v, k), (value, name) in zip(self.result_cells, cells): v.configure(text=value); k.configure(text=name)
        self.result_note.configure(text=note, text_color=C['warn'] if warn else C['dim'])

    def show_point(self, M):
        P, visc = M.post, M.oper.viscous
        name = f"{M.label}, {M.oper.alpha:.2f} deg"
        note, warn = "Inviscid", False
        if visc:
            note = (f"Transition {M.vsol.Xt[1,1]:.3f} upper, {M.vsol.Xt[0,1]:.3f} lower\n"
                    f"Drag: {P.cdf:.5f} friction, {P.cdp:.5f} pressure")
            if M.glob.retrip > M.param.Retrip: note += f"\nTrip delayed to Re theta {M.glob.retrip:.0f} to converge"
            if M.glob.nlim: note += f"\nShape factor limited at {M.glob.nlim} wake stations"
            if not M.glob.conv: note, warn = "Not converged: these values are not a solution", True
        self.set_results(name, ((f"{P.cl:.4f}", "Lift"), (f"{P.cd:.5f}" if visc else "-", "Drag"), (f"{P.cm:.4f}", "Moment"),
                                (f"{P.cl/P.cd:.1f}" if visc and P.cd > 0 else "-", "L / D")), note, warn)

    def preview_airfoil(self):
        # draws the airfoil as soon as it is chosen, with its thickness
        try: c = self.read_config()
        except ValueError: return
        key = c['geom_key']
        if key == getattr(self, '_previewed', None): return
        try:
            c['reuse_bl'] = False
            X = self.build_model(c).foil.x
        except Exception as e:
            self.loaded_label.configure(text=f"Not a valid airfoil: {e}", text_color=C['bad']); return
        self._previewed = key
        self._enable(self.naca_entry, self.loaded_coords is None)
        self.btn_unload.configure(state="disabled" if self.loaded_coords is None else "normal")
        self.tc, gap = thickness(X)
        self.loaded_label.configure(text=f"{100*self.tc:.1f} % thick, trailing edge {100*gap:.2f} %", text_color=C['dim'])
        self._update_summaries(); self._model_edited()
        self.ax_geom.clear(); self.init_plots()
        self.ax_geom.fill(X[0], X[1], color='#94a3b8', alpha=0.3); self.ax_geom.plot(X[0], X[1], color='#94a3b8')
        self.ax_geom.set_title(tex(c['name']))
        self.canvas.draw_idle()

    def load_reference(self):
        filename = filedialog.askopenfilename(title="Reference polar", filetypes=[("Polars", "*.dat *.txt *.csv"), ("All files", "*.*")])
        if not filename: return
        try: r = read_reference(filename)
        except (ValueError, OSError) as e:
            messagebox.showerror("Reference polar", str(e)); return
        r['name'] = os.path.splitext(os.path.basename(filename))[0]
        self.references.append(r)
        self.draw_polars(); self.plot_360()
        self.print_status(f"Reference added: {r['name']}")

    def stop_sweep(self):
        self._stop = True
        self.btn_sweep.configure(state="disabled", text="Stopping")

    def _sweep_running(self, on):
        self._stop = False
        self.btn_sweep.configure(state="normal", text="Stop" if on else "Run polar", command=self.stop_sweep if on else self.run_sweep)
        self.btn_run.configure(state="disabled" if on else "normal")
        self.progress.configure(progress_color=C['accent'] if on else C['card'], fg_color=C['line'] if on else C['card'])
        self.progress.set(0)

    def init_plots(self):
        self.ax_cp.set_title(r"$C_p$ Distribution")
        self.ax_cp.set_xlabel(r"$x/c$")
        self.ax_cp.set_ylabel(r"$-C_p$")
        # if not self.ax_cp.yaxis_inverted():
            # self.ax_cp.invert_yaxis()
        self.ax_cp.grid(True, linestyle='--', alpha=0.5)

        self.ax_geom.set_title(tex("Geometry & Wake"))
        self.ax_geom.set_xlabel(r"$x/c$")
        self.ax_geom.set_ylabel(r"$z/c$")
        self.ax_geom.set_aspect('equal', 'datalim')
        self.ax_geom.grid(True, linestyle='--', alpha=0.5)

        self.ax_cl_alpha.set_title(r"$C_l$ vs $\alpha$")
        self.ax_cl_alpha.set_xlabel(r"$\alpha$ (deg)")
        self.ax_cl_alpha.set_ylabel(r"$C_l$")
        self.ax_cl_alpha.grid(True, linestyle='--', alpha=0.5)

        self.ax_polars.set_title(r"Aerodynamic polar")
        self.ax_polars.set_xlabel(r"$C_d$")
        self.ax_polars.set_ylabel(r"$C_l$")
        self.ax_polars.grid(True, linestyle='--', alpha=0.5)

        # BL tab: configure labels from dropdown selections
        bl_labels = {
            'Cf':        (r'Skin Friction $C_f$', r'$C_f$', True),
            'δ*':        (r'Displacement Thickness ($\delta^{\mathdefault{*}}$)', r'$\delta^{\mathdefault{*}}$', False),
            'θ':         (r'Momentum Thickness ($\theta$)', r'$\theta$', False),
            'Hk':        (r'Shape Parameter ($H_k$)', r'$H_k$', False),
            'ue':        (r'Edge Velocity ($u_e$)', r'$u_e$', False),
            'Amp/Ctau':  (r'Amplification / $\sqrt{C_\tau}$', r'$n$ or $\sqrt{C_\tau}$', False),
            'Reθ':       (r'Reynolds number $Re_\theta$', r'$Re_\theta$', False),
        }
        for i, ax in enumerate(self.axs_bl):
            sel = self.bl_selections[i].get()
            title, ylabel, logscale = bl_labels.get(sel, (sel, sel, False))
            ax.set_title(title)
            ax.set_xlabel(r'$s$')
            ax.set_ylabel(ylabel)
            if logscale:
                ax.set_yscale('log')
            else:
                ax.set_yscale('linear')
            ax.grid(True, linestyle='--', alpha=0.5)

    def warmup_numba(self):
        try:
            self.print_status("Numba warmup in progress...")
            # Extremely fast dummy run just to compile decorators behind the scenes
            dummy = nfoil(None, '0012', 20)
            dummy.param.doplot = False
            dummy.setoper(alpha=0.0, visc=True)
            dummy.solve()
            self.print_status("Ready.")
        except Exception:
            pass

    def print_status(self, text):
        # may be called from the worker threads: widgets are only touched by the main one
        if threading.current_thread() is threading.main_thread():
            self.status_label.configure(text=str(text)[:60])
            self.update_idletasks()
        else:
            self.after(0, lambda: self.status_label.configure(text=str(text)[:60]))

    # ---- model panel ----
    def _apply_preset(self, name):
        self._setting_preset = True
        for k, v in PRESETS[name].items(): self.model_vars[k].set(v)
        self._setting_preset = False
        self._model_edited()

    def _model_edited(self, *args):
        if getattr(self, '_setting_preset', False): return
        now = {k: v.get().strip() for k, v in self.model_vars.items()}
        name = next((n for n, p in PRESETS.items() if p == now), 'Custom')
        self.preset_var.set(name)
        t = {'Standard': "XFOIL's model. Overpredicts the maximum lift of thick sections.",
             'Upgraded': "Closer to wind-tunnel lift and drag on sections 18 to 30 % thick.",
             'Custom': "Your own values."}[name]
        thick = name == 'Upgraded' and getattr(self, 'tc', 0) > 0.36
        if thick: t = "Over 36 % thick: use Standard. Upgraded was worse on a 40 % section."
        self.model_note.configure(text=t, text_color=C['warn'] if thick else C['dim'])

    # ---- settings ----
    def airfoil_name(self):
        return self.loaded_name if self.loaded_coords is not None else f"NACA {self.naca_var.get().strip()}"

    def _number(self, label, var):
        try: return float(var.get())
        except ValueError: raise ValueError(f"{label}: '{var.get()}' is not a number")

    def read_config(self):
        # reads all the settings; must run in the main thread.  Raises ValueError with the field name
        def num(label, var, cast=float, empty=None):
            try: t = str(var.get()).strip()
            except Exception: raise ValueError(f"{label}: not a number")
            if not t and empty is not None: return empty
            try: v = cast(float(t))
            except ValueError: raise ValueError(f"{label}: '{t}' is not a number")
            if not np.isfinite(v): raise ValueError(f"{label}: '{t}' is not a finite number")
            return v
        c = dict(
            naca=self.naca_var.get().strip(), coords=self.loaded_coords, name=self.airfoil_name(),
            n_panels=num('Panels', self.n_panels_var, int),
            flap=(num('Flap X', self.flap_x_var, empty=0.), num('Flap Z', self.flap_z_var, empty=0.),
                  num('Flap angle', self.flap_eta_var, empty=0.)),
            xref=num('Moment Ref X', self.xref_var, empty=0.25),
            re=num('Reynolds', self.re_var), mach=num('Mach', self.mach_var),
            viscous=self.viscous_var.get(), reuse_bl=self.reuse_bl_var.get())
        if c['n_panels'] < 20: raise ValueError('Panels: at least 20 are needed')
        if c['viscous'] and c['re'] <= 0: raise ValueError('Reynolds: must be positive')
        if not 0 <= c['mach'] < 1: raise ValueError('Mach: must be between 0 and 1')
        mode = self.transition_var.get()
        trip = [1., 1.] if mode == 'Free' else [0., 0.]
        if mode == 'Fixed': trip = [num('Trip x/c (upper)', self.xftu_var, empty=1.), num('Trip x/c (lower)', self.xftl_var, empty=1.)]
        g = self.model_vars['dragcorr'].get().strip()
        c['param'] = dict(
            niglob=num('Max Iters', self.max_iter_var, int), rtol=num('Tol', self.tol_var),
            ncrit=num('Ncrit', self.ncrit_var), verb=num('Verbosity', self.verb_var, int),
            autocont=self.autocont_var.get(), Retrip=num('Trip min Re_theta', self.retrip_var, empty=100.), xftu=trip[0], xftl=trip[1],
            blmodel=self.closures_var.get(), klag=self.model_vars['klag'].get(),
            GA=num('G-beta A', self.model_vars['GA']), GB=num('G-beta B', self.model_vars['GB']),
            dragcorr='auto' if g.lower() == 'auto' else num('Drag corr. g', self.model_vars['dragcorr'], empty=0.),
            xctwake=num('Wake shear', self.model_vars['xctwake']), lwgap=num('Dead air', self.model_vars['lwgap']))
        c['geom_key'] = (c['name'], id(c['coords']), c['n_panels'], c['flap'])
        c['model'] = {'Standard': 'std', 'Custom': 'custom'}.get(self.preset_var.get(), 'upgraded')
        if c['param']['blmodel'] == 'xfoil': c['model'] += ', xfoil closures'
        if mode == 'Turbulent': c['model'] += ', turbulent'
        elif min(trip) < 1.: c['model'] += ', trip %g/%g' % tuple(trip)
        return c

    def build_model(self, c, last=None):
        # NFoil object with the settings c; keeps the solution of `last` if asked and possible
        if c['reuse_bl'] and last is not None and getattr(last, 'geom_key', None) == c['geom_key']:
            M = last
        else:
            M = nfoil(c['coords'], c['naca'], c['n_panels'])
            fx, fz, eta = c['flap']
            if eta != 0.: M.geom_flap(np.array([fx, fz]), eta)
            M.geom_key = c['geom_key']
        M.label, M.param.doplot = c['name'], False
        M.geom.xref = np.array([c['xref'], 0.0])
        for k, v in c['param'].items(): setattr(M.param, k, v)
        return M

    # ---- polar to +-180 degrees ----
    def toggle_360(self):
        # shows or hides the extrapolated polar.  It is only an addition: the computed polar does not change
        if not self.show360 and self.polar360 is None and self.last_polar is None:
            self._info_360("Compute a viscous polar first.", C['warn'], True); return
        self.show360 = not self.show360
        self._layout_360(); self.plot_360()
        if not self.show360: self.canvas.draw()

    def _layout_360(self):
        # two panels on the right side, or the three of the extrapolated polar
        on = self.show360
        for ax in (self.ax_cl_alpha, self.ax_polars): ax.set_visible(not on); ax.set_in_layout(not on)
        for ax in self.axs_360: ax.set_visible(on); ax.set_in_layout(on)
        self.btn_360.configure(text="Hide extrapolation" if on else "Extrapolate to ±180°", fg_color=C['accent'] if on else C['line'],
                               text_color=C['ink'] if on else C['text'], hover_color=C['accent2'] if on else '#3b4c69')
        if on:
            self.save360.pack(side="left", after=self.btn_360)
            self.opt360.grid(row=1, column=0, sticky="ew", padx=8, pady=(6, 0))
        else:
            self.save360.pack_forget(); self.opt360.grid_forget()
        self._info_360()

    def _info_360(self, text=None, color=None, always=False):
        # message below the button.  Unless `always`, only while the extrapolation is shown
        if text is not None: self._msg360 = (text, color)
        t, c = getattr(self, '_msg360', ("", C['dim']))
        self.info360.configure(text=t, text_color=c)
        if t and (self.show360 or always): self.info360.grid(row=2, column=0, sticky="ew", padx=10, pady=(4, 0))
        else: self.info360.grid_forget()

    def update_360(self):
        if self.last_polar is None: return
        p = self.last_polar
        try:
            t = self.cdmax_var.get().strip().lower()
            try:
                cdmax = None if t in ('', 'auto') else float(t)
                margin = float(self.margin_var.get())
            except ValueError: raise ValueError("Cd,max must be 'auto' or a number, and the degrees kept a number")
            if cdmax is not None and not 0.5 < cdmax < 3: raise ValueError('Cd,max should be between 0.5 and 3')
            if not margin >= 0: raise ValueError('Degrees kept after stall cannot be negative')
            E = extend_polar(p['P'], p['coords'], cdmax, METHODS_360[self.method360_var.get()], margin, xref=p['xref'])
        except ValueError as e:
            self.polar360 = None; self.state_data['polar360'] = None
            self._info_360(str(e), C['bad'])
            self.plot_360(); return
        self.polar360 = E
        self.state_data['polar360'] = {
            'title': f"Polar 360 {p['name']} Re={p['re']:.3g}", 'headers': ['Alpha', 'Cl', 'Cd', 'Cm', 'Computed'],
            'data': np.column_stack((E['alpha'], E['cl'], E['cd'], E['cm'], E['computed']))}
        msg = f"Computed {E['join'][0]:.0f} to {E['join'][1]:.0f} deg. Maximum drag {E['cdmax'][0]:.2f} / {E['cdmax'][1]:.2f}"
        no = [n for n, s in zip(('negative', 'positive'), E['stall']) if np.isnan(s)]
        if no: msg += f". No {' or '.join(no)} stall in the polar: compute more angles"
        self._info_360(msg, C['warn'] if no else C['dim'])
        self.plot_360()

    def plot_360(self):
        E = self.polar360
        for ax, k, t in zip(self.axs_360, ('cl', 'cd', 'cm'), (r'$C_l$', r'$C_d$', r'$C_m$')):
            ax.clear(); ax.set_ylabel(t); ax.grid(True, linestyle='--', alpha=0.5)
            ax.set_xlim(-180, 180); ax.set_xticks(np.arange(-180, 181, 90)); ax.tick_params(labelbottom=k == 'cm')
            for i, r in enumerate(self.references):
                ax.plot(r['alpha'], r[k], color='#e2e8f0', linewidth=1, linestyle=('--', ':', '-.')[i % 3], label=tex(r['name']))
            if E is None: continue
            c = E['computed']
            ax.plot(E['alpha'], E[k], '--', color='#fbbf24', label='Extrapolated')
            ax.plot(E['alpha'][c], E[k][c], '-', color='#38bdf8', linewidth=2.5, label='Computed')
        self.axs_360[-1].set_xlabel(r'$\alpha$ (deg)')
        if E is not None:
            self.axs_360[0].set_title(tex(f"{self.last_polar['name']}, ")+f"$Re={self.last_polar['re']/1e6:g}\\cdot10^6$")
        for l in list(self.fig_right.legends): l.remove()
        if self.show360:
            h, l = self.axs_360[0].get_legend_handles_labels()
            l = [q if len(q) < 25 else q[:23]+'...' for q in l]
            if h: self.fig_right.legend(h[::-1], l[::-1], fontsize=12, loc='outside lower center', ncols=2 if self.fig.get_figwidth() > 10 else 1)
            self.canvas.draw()

    def export_aerodyn(self):
        if self.polar360 is None:
            messagebox.showwarning("Export", "Compute a polar first.")
            return
        p = self.last_polar
        filename = filedialog.asksaveasfilename(defaultextension=".dat", title="Save AeroDyn airfoil file",
                                                initialfile=f"{p['name']}_Re{p['re']/1e6:g}M.dat".replace(' ', '_'))
        if filename:
            files = write_aerodyn(filename, self.polar360, p['re'], p['name'])
            self.print_status("Saved " + " and ".join(os.path.basename(f) for f in files))

    def clear_polars(self):
        self.polars_list, self.sweep_results, self.references = [], {}, []
        self.sweep_dropdown.configure(values=["---"]); self.sweep_dropdown.set("---")
        self.state_data['polars'] = self.state_data['polar360'] = None
        self.last_polar = self.polar360 = None
        self._info_360("", C['dim'])
        if self.show360: self.toggle_360()
        self.draw_polars(); self.plot_360()

    def draw_polars(self):
        for ax in (self.ax_polars, self.ax_cl_alpha): ax.clear()
        self.init_plots()
        for p in self.polars_list:
            self.ax_polars.plot(p['cds'], p['cls'], '-o', markersize=4, label=p['label'])
            self.ax_cl_alpha.plot(p['alphas_conv'], p['cls'], '-o', markersize=4, label=p['label'])
        for i, r in enumerate(self.references):
            lo, hi = (min(min(p['alphas_conv']) for p in self.polars_list), max(max(p['alphas_conv']) for p in self.polars_list)) \
                if self.polars_list else (-20, 25)
            k = (r['alpha'] >= lo-1) & (r['alpha'] <= hi+1); st = dict(color='#e2e8f0', linestyle=('--', ':', '-.')[i % 3], label=tex(r['name']))
            self.ax_polars.plot(r['cd'][k], r['cl'][k], **st); self.ax_cl_alpha.plot(r['alpha'][k], r['cl'][k], **st)
        if self.polars_list or self.references:
            self.ax_polars.legend(fontsize=10)
            self.ax_cl_alpha.legend(fontsize=10)
        self.canvas.draw()

    def _load_airfoil_file(self):
        """Load airfoil coordinates from a file (x z columns, starting from TE)."""
        from tkinter import filedialog
        filepath = filedialog.askopenfilename(
            title="Load Airfoil Coordinates",
            filetypes=[("DAT files", "*.dat"), ("Text files", "*.txt"), ("All files", "*.*")]
        )
        if not filepath:
            return
        try:
            # Read coordinates, skipping comment/header lines
            lines = []
            with open(filepath) as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith('#') or line.startswith('%'):
                        continue
                    parts = line.split()
                    if len(parts) >= 2:
                        try:
                            x, z = float(parts[0]), float(parts[1])
                            lines.append([x, z])
                        except ValueError:
                            continue  # skip header lines like "NACA 2412"
            if len(lines) < 5:
                messagebox.showerror("Load Error", f"Only {len(lines)} valid coordinate points found.")
                return
            coords = np.array(lines).T  # shape (2, N)
            self.loaded_coords = coords
            fname = os.path.basename(filepath)
            self.loaded_name = os.path.splitext(fname)[0]
            self.preview_airfoil()
            self.print_status(f"Loaded airfoil: {fname} ({coords.shape[1]} points)")
        except Exception as e:
            messagebox.showerror("Load Error", str(e))

    def _unload_airfoil(self):
        """Clear loaded airfoil coordinates, reverting to NACA generation."""
        self.loaded_coords = None
        self.preview_airfoil()
        self.print_status("Airfoil unloaded. Using NACA generator.")

    def run_single(self):
        try:
            c = self.read_config()
            givencl = self.givencl_var.get()
            alpha = 0. if givencl else self._number('Angle of attack', self.alpha_var)
            cltgt = self._number('Target lift coefficient', self.cltgt_var) if givencl else 0.
        except Exception as e:
            messagebox.showerror("Input Error", str(e))
            return
        try:
            self.print_status("Running solver... (the first run compiles the kernels, about 30 s)")
            self.status_label.update()
            M = self.build_model(c, self.last_M)
            M.setoper(alpha=alpha, cl=cltgt if givencl else None, Re=c['re'], Ma=c['mach'], visc=c['viscous'])
            M.oper.initbl = not c['reuse_bl']
            M.solve()
            self.show_point(M)
            self.last_M, self.last_alpha = M, M.oper.alpha
            self.update_plots(M, M.oper.alpha)
            self.print_status("Ready." if M.glob.conv else "Not converged.")
        except Exception as e:
            self.status_label.configure(text=f"Error: {str(e)}")
            messagebox.showerror("Solver Error", str(e))

    def load_sweep_point(self, choice):
        M = self.sweep_results.get(choice)
        if M is None: return
        self.last_M, self.last_alpha = M, M.oper.alpha
        self.show_point(M)
        self.update_plots(M, M.oper.alpha)

    def update_plots(self, M, alpha):
        # Update Cp
        self.ax_cp.clear()
        self.ax_geom.clear()
        self.ax_cf.clear()
        self.ax_ds.clear()
        self.ax_th.clear()
        self.ax_hk.clear()
        
        self.init_plots()
        
        x_foil = M.foil.x[0, :]
        z_foil = M.foil.x[1, :]
        
        x_cp = x_foil.copy()
        if M.oper.viscous and M.wake.N > 0:
            x_cp = np.concatenate((x_cp, M.wake.x[0, :]))

        cp = M.post.cp if hasattr(M.post, 'cp') else []
        cpi = M.post.cpi if hasattr(M.post, 'cpi') else []
        
        if len(cp) > 0:
            self.ax_cp.plot(x_cp, -cp, '-', color='#38bdf8', label=r'Viscous $C_p$')
        if len(cpi) > 0:
            self.ax_cp.plot(x_cp, -cpi, '--', color='#f472b6', label=r'Inviscid $C_p$')
        if len(cp) > 0 or len(cpi) > 0:
            self.ax_cp.legend(fontsize=12)
            
            if M.oper.viscous and hasattr(M, 'glob') and not getattr(M.glob, 'conv', False):
                self.ax_cp.text(0.5, 0.5, "NOT CONVERGED", color='#ef4444', fontsize=18,
                                horizontalalignment='center', verticalalignment='center', transform=self.ax_cp.transAxes)
            
            self.state_data['cp'] = {
                'title': f'Cp Distribution {M.label} Alpha={alpha}',
                'headers': ['x/c', 'Cp_viscous', 'Cp_inviscid'],
                'data': np.column_stack((x_cp, cp, cpi))
            }

        # Update Geom
        self.ax_geom.fill(x_foil, z_foil, color='#94a3b8', alpha=0.3)
        self.ax_geom.plot(x_foil, z_foil, color='#94a3b8')
        
        if M.oper.viscous and M.wake.N > 0:
            self.ax_geom.plot(M.wake.x[0, :], M.wake.x[1, :], ':', color='#34d399')
            
        self.state_data['geom'] = {
            'title': f'Geometry {M.label}',
            'headers': ['x', 'z'],
            'data': np.column_stack((x_foil, z_foil))
        }

        # Update Cf
        self.state_data['bl'] = None
        if M.oper.viscous and hasattr(M.vsol, 'Is') and len(M.vsol.Is) >= 2:
            Is_l = M.vsol.Is[0]
            Is_u = M.vsol.Is[1]
            if hasattr(M.post, 'ds'):
                s = M.isol.xi
                
                # Plot physical BL thickness (delta* approx) on top of the geometry
                t_u = M.foil.t[:, Is_u]
                n_u = np.array([-t_u[1, :], t_u[0, :]])
                delta_u = M.post.ds[Is_u]
                x_bl_u = x_foil[Is_u] + n_u[0, :] * delta_u
                z_bl_u = z_foil[Is_u] + n_u[1, :] * delta_u
                
                t_l = M.foil.t[:, Is_l]
                n_l = np.array([-t_l[1, :], t_l[0, :]])
                delta_l = M.post.ds[Is_l]
                x_bl_l = x_foil[Is_l] + n_l[0, :] * delta_l
                z_bl_l = z_foil[Is_l] + n_l[1, :] * delta_l
                
                self.ax_geom.plot(x_bl_u, z_bl_u, '-', color='c', alpha=0.8, label="Upper BL")
                self.ax_geom.plot(x_bl_l, z_bl_l, '-', color='m', alpha=0.8, label="Lower BL")
                
                # Don't plot wake BL in the main geom figure as requested
                
                self.ax_geom.legend(fontsize=12, loc="upper right")
            
            if hasattr(M.post, 'cf'):
                s = M.isol.xi
                # Zero padding for mismatched lengths
                max_len = max(len(s[Is_u]), len(s[Is_l]))
                arr = np.zeros((max_len, 4))
                arr[:len(s[Is_u]), 0] = s[Is_u]
                arr[:len(s[Is_u]), 1] = M.post.cf[Is_u]
                arr[:len(s[Is_l]), 2] = s[Is_l]
                arr[:len(s[Is_l]), 3] = M.post.cf[Is_l]
                
                self.state_data['bl'] = self._build_bl_export(M, alpha, Is_u, Is_l)
                
            # BL tab: plot selected quantities via dropdowns
            self._plot_bl_tab(M, Is_u, Is_l)

        self.canvas.draw()
        self.canvas_bl.draw()

    def run_sweep(self):
        # settings are read here because tkinter variables belong to the main thread
        try:
            c = self.read_config()
            lo, hi, da = (self._number(t, v) for t, v in (('Polar from', self.sw_min_var), ('Polar to', self.sw_max_var), ('Step', self.sw_step_var)))
            if hi < lo: lo, hi = hi, lo
            if not (da > 0 and -90 < lo and hi < 90): raise ValueError('Polar: the step must be positive and the angles between -90 and 90')
            if (hi-lo)/da > 2000: raise ValueError('Polar: more than 2000 points; use a larger step')
            c['alphas'] = lo + da*np.arange(int((hi-lo)/da+1e-9)+1)
        except Exception as e:
            messagebox.showerror("Input Error", str(e))
            return
        self._sweep_running(True)
        threading.Thread(target=self._run_sweep_thread, args=(c, self.last_M), daemon=True).start()

    def _run_sweep_thread(self, c, last_M):
        try:
            self.print_status("Running polar... (the first run compiles the kernels, about 30 s)")
            if c['reuse_bl'] and last_M is not None: last_M = copy.deepcopy(last_M)
            M = self.build_model(c, last_M)
            M.setoper(alpha=0., Re=c['re'], Ma=c['mach'], visc=c['viscous'])
            cases, done, n = {}, [], len(c['alphas'])

            def point(M, i):
                ok = M.glob.conv and np.isfinite(M.post.cl) and np.isfinite(M.post.cd)
                if ok: cases[i] = copy.deepcopy(M)
                done.append(i)
                self.print_status(f"{M.oper.alpha:.2f} deg {'converged' if ok else 'did not converge, skipped'}")
                self.after(0, self.progress.set, len(done)/n)
                return self._stop

            P = M.polar(c['alphas'], callback=point)
            self.after(0, self._finish_sweep_ui, c, P, cases, len(done), n)
        except Exception as e:
            self.after(0, self._handle_sweep_error, str(e))

    def _handle_sweep_error(self, err_msg):
        self.status_label.configure(text=f"Error: {err_msg}")
        messagebox.showerror("Sweep Error", err_msg)
        self._sweep_running(False)
            
    def _finish_sweep_ui(self, c, P, cases, done, n):
        self._sweep_running(False)
        if not cases:
            self.print_status("Polar failed: no points converged.")
            return
        idx = sorted(cases, key=lambda i: P['alpha'][i])
        A = {k: np.asarray(P[k], float)[idx] for k in ('alpha', 'cl', 'cd', 'cdp', 'cdf', 'cm')}

        # Accumulate cases with descriptive labels, newest first
        for i in idx:
            M = cases[i]
            self.sweep_results[f"{c['name']} Re={c['re']:.3g} α={M.oper.alpha:.2f}° M={c['mach']:g} [{c['model']}]"] = M
        values = list(reversed(list(self.sweep_results)))
        self.sweep_dropdown.configure(values=values)
        self.sweep_dropdown.set(values[0])

        self.polars_list.append({'label': tex(f"{c['name']}, Re={c['re']:.3g}, {c['model']}"),
                                 'alphas_conv': A['alpha'], 'cds': A['cd'], 'cls': A['cl']})
        self.draw_polars()
        self.state_data['polars'] = {
            'title': f"Polars {c['name']} Re={c['re']:.3g}",
            'headers': ['Alpha', 'Cl', 'Cd', 'Cdp', 'Cdf', 'Cm'],
            'data': np.column_stack([A[k] for k in ('alpha', 'cl', 'cd', 'cdp', 'cdf', 'cm')])
        }
        self.last_M = cases[idx[-1]]
        self.last_alpha = self.last_M.oper.alpha
        self._previewed = None
        self.update_plots(self.last_M, self.last_alpha)

        # extension to +-180 degrees, only for viscous polars
        self.last_polar = self.polar360 = None
        self.state_data['polar360'] = None
        if c['viscous']:
            self.last_polar = dict(P=P, coords=self.last_M.foil.x.copy(), xref=c['xref'], re=c['re'], name=c['name'])
            self.update_360()
        else:
            self._info_360("The extrapolation needs a viscous polar.", C['warn']); self.plot_360()

        k = int(np.argmax(A['cl'])); visc = c['viscous']
        r = A['cl']/A['cd'] if visc else np.zeros(1)
        note = f"{len(idx)} of {done} points converged" + (f"; stopped, {n-done} not computed" if done < n else "")
        self.set_results(f"{c['name']}, polar at Re {c['re']:.3g}",
                         ((f"{A['cl'][k]:.3f}", "Max lift"), (f"{A['alpha'][k]:.1f}", "at (deg)"),
                          (f"{A['cd'].min():.5f}" if visc else "-", "Min drag"), (f"{r.max():.1f}" if visc else "-", "Max L / D")),
                         note, len(idx) < done)
        self.print_status("Ready.")

    def _get_bl_data(self, M, quantity, indices):
        """Return data for a given BL quantity at the specified indices."""
        q = quantity
        if q == 'Cf':
            return M.post.cf[indices] if hasattr(M.post, 'cf') else None
        elif q == 'δ*':
            return M.post.ds[indices] if hasattr(M.post, 'ds') else None
        elif q == 'θ':
            return M.post.th[indices] if hasattr(M.post, 'th') else None
        elif q == 'Hk':
            return M.post.Hk[indices] if hasattr(M.post, 'Hk') else None
        elif q == 'ue':
            return M.post.ue[indices] if hasattr(M.post, 'ue') else None
        elif q == 'Amp/Ctau':
            return M.post.sa[indices] if hasattr(M.post, 'sa') else None
        elif q == 'Reθ':
            return M.post.Ret[indices] if hasattr(M.post, 'Ret') else None
        return None

    def _plot_bl_tab(self, M, Is_u, Is_l):
        """Plot the 4 dropdown-selected BL quantities on the BL tab."""
        s_u = M.isol.xi[Is_u]
        s_l = M.isol.xi[Is_l]
        Is_w = M.vsol.Is[2] if len(M.vsol.Is) >= 3 else []
        s_w = M.isol.xi[Is_w] if len(Is_w) > 0 else []
        s_max = max(s_u.max(), s_l.max(), *s_w)

        for i, ax in enumerate(self.axs_bl):
            sel = self.bl_selections[i].get()
            d_u = self._get_bl_data(M, sel, Is_u)
            d_l = self._get_bl_data(M, sel, Is_l)
            if d_u is not None:
                ax.plot(s_u, d_u, '-', color='c', label='Upper')
            if d_l is not None:
                ax.plot(s_l, d_l, '-', color='m', label='Lower')
            if len(Is_w) > 0 and sel != 'Cf':     # there is no friction in the wake
                d_w = self._get_bl_data(M, sel, Is_w)
                if d_w is not None:
                    ax.plot(s_w, d_w, '-', color=emerald, label='Wake')
            ax.legend(fontsize=12, ncols=3)
            ax.set_xlim(-0.03*s_max, 1.03*s_max)

    def _refresh_bl_plots(self):
        """Re-draw BL tab when a dropdown selection changes."""
        if not self.last_M or not self.viscous_var.get():
            return
        M = self.last_M
        if not hasattr(M.vsol, 'Is') or len(M.vsol.Is) < 2:
            return
        Is_u = M.vsol.Is[1]
        Is_l = M.vsol.Is[0]
        for ax in self.axs_bl:
            ax.clear()
        self.init_plots()
        self._plot_bl_tab(M, Is_u, Is_l)
        self.canvas_bl.draw()

    def _build_bl_export(self, M, alpha, Is_u, Is_l):
        """Build comprehensive BL export data dict."""
        s_u = M.isol.xi[Is_u]
        s_l = M.isol.xi[Is_l]
        naca = M.label

        # Collect all quantities for upper and lower
        fields_u = {'s': s_u}
        fields_l = {'s': s_l}
        for name, attr in [('cf', 'cf'), ('ds', 'ds'), ('th', 'th'), ('Hk', 'Hk'),
                           ('ue', 'ue'), ('sa', 'sa'), ('Ret', 'Ret')]:
            if hasattr(M.post, attr):
                fields_u[name] = getattr(M.post, attr)[Is_u]
                fields_l[name] = getattr(M.post, attr)[Is_l]

        # Stagnation point
        sstag = getattr(M.isol, 'sstag', 0.0)
        xstag = getattr(M.isol, 'xstag', np.array([0.0, 0.0]))

        # Transition locations
        xt_u = M.vsol.Xt[1, 1] if hasattr(M.vsol, 'Xt') else 0.0
        xt_l = M.vsol.Xt[0, 1] if hasattr(M.vsol, 'Xt') else 0.0

        return {
            'title': f'BL Properties {naca} Alpha={alpha}',
            'fields_u': fields_u,
            'fields_l': fields_l,
            'sstag': sstag,
            'xstag': xstag,
            'xt_u': xt_u,
            'xt_l': xt_l,
            'naca': naca,
            'alpha': alpha,
        }

    def export_data(self, key):
        data = self.state_data.get(key)
        if not data:
            messagebox.showwarning("Export", "No data available. Run the solver first.")
            return

        if key == 'bl':
            self._export_bl_comprehensive(data)
            return

        filename = filedialog.asksaveasfilename(
            defaultextension=".txt",
            initialfile=f"{data['title'].replace(' ', '_').lower()}.txt",
            title=f"Save {key} Data"
        )
        
        if filename:
            with open(filename, 'w', encoding='utf-8') as f:
                f.write(credit())
                f.write(f"# {data['title']}\n")
                f.write("# " + "\t".join(data['headers']) + "\n")
                np.savetxt(f, data['data'], fmt="%.6e", delimiter="\t")
            self.print_status(f"Saved {os.path.basename(filename)}")

    def _export_bl_comprehensive(self, data):
        """Export all BL data into a folder with upper.txt, lower.txt, info.txt, and plot_bl.py."""
        import os
        folder = filedialog.askdirectory(title="Select folder for BL export")
        if not folder:
            return

        naca = data['naca']
        alpha = data['alpha']
        prefix = f"bl_{naca.replace(chr(32), chr(95))}_alpha{alpha:.1f}"

        # Write upper surface
        fu = data['fields_u']
        cols_u = list(fu.keys())
        arr_u = np.column_stack([fu[c] for c in cols_u])
        upper_file = os.path.join(folder, f"{prefix}_upper.txt")
        with open(upper_file, 'w', encoding='utf-8') as f:
            f.write(credit())
            f.write(f"# Upper surface BL - {naca}, alpha={alpha}\n")
            f.write("# " + "\t".join(cols_u) + "\n")
            np.savetxt(f, arr_u, fmt="%.6e", delimiter="\t")

        # Write lower surface
        fl = data['fields_l']
        cols_l = list(fl.keys())
        arr_l = np.column_stack([fl[c] for c in cols_l])
        lower_file = os.path.join(folder, f"{prefix}_lower.txt")
        with open(lower_file, 'w', encoding='utf-8') as f:
            f.write(credit())
            f.write(f"# Lower surface BL - {naca}, alpha={alpha}\n")
            f.write("# " + "\t".join(cols_l) + "\n")
            np.savetxt(f, arr_l, fmt="%.6e", delimiter="\t")

        # Write info file
        info_file = os.path.join(folder, f"{prefix}_info.txt")
        with open(info_file, 'w', encoding='utf-8') as f:
            f.write(credit())
            f.write(f"Airfoil: {naca}\n")
            f.write(f"Alpha: {alpha}\n")
            f.write(f"Stagnation s: {data['sstag']:.6e}\n")
            xstag = data['xstag']
            if hasattr(xstag, '__len__') and len(xstag) >= 2:
                f.write(f"Stagnation x: {xstag[0]:.6e}\n")
                f.write(f"Stagnation z: {xstag[1]:.6e}\n")
            f.write(f"Transition x/c upper: {data['xt_u']:.6f}\n")
            f.write(f"Transition x/c lower: {data['xt_l']:.6f}\n")

        # Write Python loader script
        script_file = os.path.join(folder, f"plot_{prefix}.py")
        with open(script_file, 'w', encoding='utf-8') as f:
            f.write(f'''#!/usr/bin/env python3
"""Auto-generated script to load and plot BL data for {naca}, alpha={alpha}.

{chr(10).join(CREDIT)}
"""
import numpy as np
import matplotlib.pyplot as plt

# Load data
upper = np.loadtxt("{prefix}_upper.txt")
lower = np.loadtxt("{prefix}_lower.txt")
cols = {cols_u}

# Column mapping
idx = {{c: i for i, c in enumerate(cols)}}

fig, axes = plt.subplots(3, 2, figsize=(12, 10))
fig.suptitle("BL Properties {naca}, $\\\\alpha$={alpha}°", fontsize=14)

quantities = [
    ('cf',  '$C_f$',                   True),
    ('ds',  '$\\\\delta^*$',           False),
    ('th',  '$\\\\theta$',             False),
    ('Hk',  '$H_k$',                   False),
    ('ue',  '$u_e$',                    False),
    ('Ret', '$Re_\\\\theta$',          False),
]

for ax, (col, label, logscale) in zip(axes.flat, quantities):
    if col in idx:
        ax.plot(upper[:, idx['s']], upper[:, idx[col]], '-', color='c', label='Upper')
        ax.plot(lower[:, idx['s']], lower[:, idx[col]], '-', color='m', label='Lower')
        ax.set_ylabel(label)
        ax.set_xlabel('$s$')
        if logscale:
            ax.set_yscale('log')
        ax.legend()
        ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("{prefix}_plots.png", dpi=150)
plt.show()
print("Saved {prefix}_plots.png")
''')

        self.print_status(f"BL exported to {folder}/ ({len(cols_u)} quantities per surface)")


    def open_flowfield_window(self):
        if not self.last_M:
            messagebox.showwarning("Flow Field", "Please run a single point flow solution first.")
            return
            
        top = ctk.CTkToplevel(self)
        top.title(f"Flow field - {self.last_M.label}, {self.last_alpha:.2f} deg")
        top.geometry("1400x460")
        
        lbl = ctk.CTkLabel(top, text="Computing massive flow-field array dynamically using GPU...", font=self.font(16))
        lbl.pack(pady=1)
        top.update()
        
        try:
            bounds = [float(x.strip()) for x in self.tf_bounds_var.get().split(',')]
            if len(bounds) != 4: raise ValueError("Bounds must be 4 comma-separated numbers")
            
            solver = TaichiFlowField(res_x=700, res_z=700)
            X, Z, u, w = solver.solve(self.last_M, self.last_alpha, grid_bounds=tuple(bounds))
            mag = np.sqrt(u**2 + w**2)
            cp_f = 1.0 - mag**2
            
            self.fig_field = tf_fig = Figure(figsize=(12, 5), dpi=100, layout="constrained")
            ax1 = tf_fig.add_subplot(121)
            ax2 = tf_fig.add_subplot(122)
            
            vmax_val = np.max(mag)
            cpmin_val = np.min(cp_f)
            
            c1 = ax1.contourf(X, Z, mag, levels=np.linspace(0, vmax_val, 50), cmap='viridis')
            cb1 = tf_fig.colorbar(c1, cax=ax1.inset_axes([1.03, 0, 0.03, 1]))
            cb1.locator = ticker.MaxNLocator(nbins=10, steps=[1, 2.5, 5, 10])
            cb1.formatter = ticker.FormatStrFormatter('%.2f')
            cb1.update_ticks()
            
            c2 = ax2.contourf(X, Z, -cp_f, levels=np.linspace(-1.0, -cpmin_val, 50), cmap='inferno')
            cb2 = tf_fig.colorbar(c2, cax=ax2.inset_axes([1.03, 0, 0.03, 1]))
            cb2.locator = ticker.MaxNLocator(nbins=10, steps=[1, 2.5, 5, 10])
            cb2.formatter = ticker.FormatStrFormatter('%.2f')
            cb2.update_ticks()
            
            import matplotlib.path as mpath
            
            # Draw airfoil
            xf = self.last_M.foil.x[0,:]
            zf = self.last_M.foil.x[1,:]
            
            x_mask = np.copy(xf)
            z_mask = np.copy(zf)
            has_bl = False
            
            if self.bl_var.get() and self.last_M.oper.viscous and hasattr(self.last_M.vsol, 'Is') and len(self.last_M.vsol.Is) >= 2:
                if hasattr(self.last_M.post, 'ds'):
                    has_bl = True
                    Is_l = self.last_M.vsol.Is[0]
                    Is_u = self.last_M.vsol.Is[1]
                    
                    t_u = self.last_M.foil.t[:, Is_u]
                    n_u = np.array([-t_u[1, :], t_u[0, :]])
                    delta_u = self.last_M.post.ds[Is_u]
                    x_bl_u = xf[Is_u] + n_u[0, :] * delta_u
                    z_bl_u = zf[Is_u] + n_u[1, :] * delta_u
                    
                    t_l = self.last_M.foil.t[:, Is_l]
                    n_l = np.array([-t_l[1, :], t_l[0, :]])
                    delta_l = self.last_M.post.ds[Is_l]
                    x_bl_l = xf[Is_l] + n_l[0, :] * delta_l
                    z_bl_l = zf[Is_l] + n_l[1, :] * delta_l
                    
                    t_foil = self.last_M.foil.t
                    n_foil = np.array([-t_foil[1, :], t_foil[0, :]])
                    delta_foil = self.last_M.post.ds[:len(xf)]
                    x_mask = xf + n_foil[0, :] * delta_foil
                    z_mask = zf + n_foil[1, :] * delta_foil
            
            if self.streams_var.get():
                # Streamlines masking interior of effective aerodynamic body
                airfoil_path = mpath.Path(np.column_stack([x_mask, z_mask]))
                points = np.column_stack([X.flatten(), Z.flatten()])
                mask = airfoil_path.contains_points(points).reshape(X.shape)
                
                u_masked = np.ma.array(u, mask=mask)
                w_masked = np.ma.array(w, mask=mask)
                
                ax1.streamplot(X, Z, u_masked, w_masked, color='white', linewidth=0.6, density=1, arrowsize=1.0)
                ax2.streamplot(X, Z, u_masked, w_masked, color='white', linewidth=0.6, density=1, arrowsize=1.0)
                
            if has_bl:
                bl_color = self.bl_color_var.get().strip() or "yellow"
                for ax in [ax1, ax2]:
                    ax.plot(x_bl_u, z_bl_u, '-', color=bl_color, linewidth=1.5)
                    ax.plot(x_bl_l, z_bl_l, '-', color=bl_color, linewidth=1.5)
            
            for ax in [ax1, ax2]:
                ax.fill(xf, zf, color='black', alpha=1.0)
                ax.plot(xf, zf, color='white', linewidth=0.5)
                ax.set_aspect('equal', 'box')
                ax.set_xlim([bounds[0], bounds[1]])
                ax.set_ylim([bounds[2], bounds[3]])
                ax.set_xlabel(r"$x/c$")
                ax.set_ylabel(r"$z/c$")
                
            ax1.set_title(r"Velocity Magnitude, $|U|/U_\infty$")
            ax2.set_title(r"Pressure Coefficient, $-C_p$")
            
            canvas = FigureCanvasTkAgg(tf_fig, master=top)
            canvas.draw()
            
            toolbar = NavigationToolbar2Tk(canvas, top)
            toolbar.update()
            
            canvas.get_tk_widget().pack(fill="both", expand=True)
            lbl.destroy()
        except Exception as e:
            lbl.configure(text=f"Error evaluating field: {e}", text_color="red")

if __name__ == "__main__":
    app = NFoilApp()
    app.mainloop()
