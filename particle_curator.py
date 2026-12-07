"""Particle Curator desktop application. Run: python particle_curator.py"""
from collections import OrderedDict, Counter
from dataclasses import replace
from pathlib import Path
import argparse
import math
import tkinter as tk
from tkinter import colorchooser, filedialog, font, messagebox, simpledialog, ttk

import numpy as np
from PIL import Image, ImageTk
from model import StarProject, Transform, Volume, VOLUME_EXTENSIONS, match_volumes, stem, manual_volume_names
from sampling import StarSampling
from origins import OriginShifts, valid_voxel
from batch import lasso_ids, screen_lasso_ids
from detail_views import DetailViews
from particle_gallery import ParticleGallery
from review import ReviewPanel, ReviewQueue, NO_SCORE
from session import load_session, read_session_paths, save_session

BG = "#10151e"
PANEL = "#171f2b"
SURFACE = "#202c3b"
EDGE = "#304054"
PLOT = "#0b1017"
TEXT = "#eef3fa"
DIM = "#a8b7ca"
TEAL = "#63dfc9"
PINK = "#fca5c3"
GOLD = "#ffcf73"
CACHE_BYTES = 32 * 1024 * 1024
# Saturated overlay colors, independent of the application's UI theme.
SPECIES_COLORS = ("#ff9100","#66ff33","#b38cff","#408cff","#ff4b45","#00ffc0","#ffffff")
PICK_EXISTING = "#00e5ff"
PICK_ADDED = "#ff46c7"
PICK_SELECTED = "#ffea00"
PICK_HALO = "#101010"
PICK_LINE_WIDTH = 2
PICK_HALO_WIDTH = 4
DEFAULT_RING_DIAMETER_A = 200.0
MAX_RING_DIAMETER_A = 100000.0
PLANES = {"XY": (0,1,2), "XZ": (0,2,1), "YZ": (1,2,0)}


def format_xyz(values, empty="unavailable"):
    if values is None:
        return empty
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all():
        return empty
    if np.allclose(values,values[0]):
        return f"{values[0]:.7g}"
    return ", ".join(f"{v:.7g}" for v in values)


def valid_ring_diameter(value):
    """Return a finite physical diameter or reject the edit."""
    try:
        diameter = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return diameter if math.isfinite(diameter) and 0 < diameter <= MAX_RING_DIAMETER_A else None


def particle_ring_radii(diameter_A, voxel, ax, bx, scale):
    """Screen-space radii of a physical circle in the displayed plane.

    Anisotropic sampling correctly produces an ellipse on the voxel grid.
    Unknown sampling falls back to the old 12-screen-pixel marker.
    """
    if voxel is not None:
        v = np.asarray(voxel,dtype=float)
        if v.shape == (3,) and np.all(np.isfinite(v[[ax,bx]])) and np.all(v[[ax,bx]] > 0):
            return diameter_A * scale / (2 * v[[ax,bx]]), True
    return np.array([6.,6.]), False


def sphere_section_factors(diameter_A, voxel, normal_axis, distances_vox):
    """Fraction of the equatorial radius at each slice centre.

    Zero denotes no nonzero intersection (including an exact tangent).
    None denotes unavailable calibration. Use physical distances along the
    slice normal, independent of the two in-plane voxel sizes.
    """
    if voxel is None:
        return None
    v = np.asarray(voxel,dtype=float)
    if v.shape != (3,) or not np.all(np.isfinite(v)) or np.any(v <= 0):
        return None
    u = np.abs(np.asarray(distances_vox,dtype=float)) * v[normal_axis] / (diameter_A/2)
    return np.sqrt(np.maximum(0.,1.-np.minimum(u,1.)**2))


def default_manual_pixel_size(volume):
    """Only default to a known, isotropic MRC sampling."""
    if volume is None:
        return None
    v = np.asarray(volume.voxel, dtype=float)
    if v.shape == (3,) and np.all(np.isfinite(v)) and np.all(v > 0) and np.allclose(v,v[0],rtol=1e-5,atol=1e-6):
        return float(v[0])
    return None


class NewStarDialog(simpledialog.Dialog):
    """Choose format and physical sampling without requiring an input STAR."""
    def __init__(self,parent,volume=None,**kwargs):
        self.volume = volume
        self.default_pixel_size = default_manual_pixel_size(volume)
        super().__init__(parent,**kwargs)

    def body(self, master):
        master.configure(bg=BG,padx=12,pady=8)
        self.configure(bg=BG)
        self.format = tk.StringVar(value="relion4")
        # Preserve the MRC value to floating-point precision, not a rounded bin.
        self.pixel_size = tk.StringVar(value="" if self.default_pixel_size is None else f"{self.default_pixel_size:.15g}")
        ttk.Label(master,text="Coordinate format",style="Title.TLabel").pack(anchor="w",pady=(0,8))
        ttk.Radiobutton(master,text="RELION 4 — XYZ pixels (default)",
                        variable=self.format,value="relion4").pack(anchor="w")
        ttk.Radiobutton(master,text="RELION 5 — centered Å",
                        variable=self.format,value="relion5").pack(anchor="w",pady=(4,8))
        self.pixel_label = ttk.Label(master,text="STAR coordinate pixel size (Å)")
        self.pixel_label.pack(anchor="w")
        entry = ttk.Entry(master,textvariable=self.pixel_size,width=16)
        entry.pack(anchor="w",pady=(3,4))
        source = (f"MRC header: {self.volume.path.name} — {format_xyz(self.volume.voxel)} Å/voxel"
                  if self.volume is not None else "No readable tomogram header.")
        ttk.Label(master,text=source,style="Dim.TLabel",wraplength=460).pack(anchor="w")
        if self.default_pixel_size is None:
            ttk.Label(master,text="Missing or anisotropic sampling: enter the desired scalar pixel size.",
                      foreground=GOLD,wraplength=460).pack(anchor="w",pady=(3,0))
        note = ttk.Label(master,justify="left",wraplength=460)
        note.pack(anchor="w",pady=(6,8))
        def toggle(*_):
            centered = self.format.get()=="relion5"
            self.pixel_label.configure(text="Reference pixel size (Å)" if centered else "STAR coordinate pixel size (Å)")
            note.configure(text=("Centered coordinates use each tomogram's calibrated voxel size. "
                                 "The entered reference sampling is recorded as metadata only." if centered else
                                 "Default: displayed tomogram sampling. For RELION 4 extraction, enter the actual "
                                 "tilt-series coordinate-grid sampling if different. Coordinates are zero-based."))
        self.format.trace_add("write",toggle)
        toggle()
        return entry

    def validate(self):
        try:
            apix = float(self.pixel_size.get())
            if not math.isfinite(apix) or apix<=0:
                raise ValueError
        except ValueError:
            messagebox.showerror("Invalid pixel size","Enter a positive finite pixel size in Å.",parent=self)
            return False
        self.result = (self.format.get()=="relion5",apix)
        return True


class SamplingDialog(simpledialog.Dialog):
    def __init__(self,parent,settings,result,centered,legacy_origins=False,fixed_grid=False):
        self.settings,self.sampling,self.centered = settings,result,centered
        self.fixed_grid = fixed_grid
        self.legacy_origins = legacy_origins
        super().__init__(parent,title="Pixel size and coordinates")

    def body(self,master):
        master.configure(bg=BG,padx=12,pady=8)
        self.configure(bg=BG)
        d,s = self.settings,self.sampling
        rows = [("Volume voxel size (Å)",s.volume,s.volume_source,"volume_override")]
        if not self.centered and not self.fixed_grid:
            rows.append(("STAR coordinate pixel size (Å)",s.coordinate,s.coordinate_source,"coordinate_override"))
            ratio = d.get("factor_override")
            rows.append(("STAR pixels per volume voxel (optional)",s.factor if ratio is None else ratio,
                         "Computed from pixel sizes" if ratio is None else "Manual override","factor_override"))
        if self.legacy_origins:
            rows.append(("Legacy origin pixel size (Å)",d.get("legacy_origin_override"),
                         "Particle image sampling in STAR when available","legacy_origin_override"))
        entries = {}
        for i,(label,val,source,key) in enumerate(rows):
            ttk.Label(master,text=label).grid(row=3*i,column=0,sticky="w",pady=(4,0))
            ttk.Label(master,text=f"Current: {format_xyz(val)}  |  {source or 'No reliable metadata'}",
                      style="Dim.TLabel",wraplength=460).grid(row=3*i+1,column=0,columnspan=3,sticky="w")
            v = tk.StringVar(value=format_xyz(d.get(key),empty=""))
            field = ttk.Entry(master,textvariable=v,width=27)
            field.grid(row=3*i+2,column=0,sticky="w",pady=(2,6))
            ttk.Label(master,text="Blank = auto").grid(row=3*i+2,column=1,sticky="w",padx=8)
            entries[key] = v
            if i == 0:
                first = field
        y = 3*len(rows)
        if self.fixed_grid:
            ttk.Label(master,text=f"STAR coordinate grid: {format_xyz(s.coordinate)} Å/px (fixed, zero-based)",
                      style="Dim.TLabel").grid(row=y,column=0,columnspan=3,sticky="w")
        elif not self.centered:
            ttk.Label(master,text="STAR index base").grid(row=y,column=0,sticky="w")
            self.base = tk.StringVar(value=str(d.get("base",0)))
            ttk.Combobox(master,textvariable=self.base,state="readonly",
                         values=("0","1"),width=4).grid(row=y,column=1,sticky="w",padx=8)
        self.vars = entries
        ttk.Label(master,text="Enter a single number for isotropic sampling, or X, Y, Z.",
                  style="Dim.TLabel").grid(row=y+1,column=0,columnspan=3,sticky="w",pady=(8,0))
        warnings = tuple(w for w in s.warnings if not (
            (self.centered or d.get("factor_override") is not None) and "assumes 1:1" in w))
        if warnings:
            ttk.Label(master,text="\n".join(warnings),foreground=GOLD,wraplength=470).grid(
                row=y+2,column=0,columnspan=3,sticky="w",pady=(8,0))
        return first

    def buttonbox(self):
        box=ttk.Frame(self,padding=(10,0,10,9))
        ttk.Button(box,text="Apply",command=self.ok,style="Accent.TButton").pack(side="right",padx=4)
        ttk.Button(box,text="Cancel",command=self.cancel).pack(side="right",padx=4)
        self.bind("<Return>",self.ok)
        self.bind("<Escape>",self.cancel)
        box.pack(fill="x")

    def validate(self):
        result = {}
        try:
            for key,entry in self.vars.items():
                text = entry.get().strip()
                if not text:
                    result[key] = None
                    continue
                xyz = [float(x) for x in text.replace(","," ").split()]
                if len(xyz)==1:
                    xyz *= 3
                if len(xyz)!=3 or not all(math.isfinite(x) and x>0 for x in xyz):
                    raise ValueError()
                result[key] = np.array(xyz)
            if not self.centered and not self.fixed_grid:
                result["base"] = int(self.base.get())
        except ValueError:
            messagebox.showerror("Invalid sampling","Enter a positive number or three positive numbers.",parent=self)
            return False
        self.result = result
        return True


LASSO_SCOPES = (
    ("visible", "Visible particles"),
    ("slice", "Current slice centres"),
    ("slab", "Centre slab"),
    ("tomogram", "Whole tomogram"),
)
LASSO_SPECIES = (("all","All species"),("active","Active species"))
LASSO_ACTIONS = (("remove","Remove"),("assign","Assign"))
LASSO_NO_TARGET = "Choose species…"

class App:
    def __init__(self, root):
        self.root = root
        root.title("Particle Curator")
        root.geometry("1320x840")
        root.minsize(980, 670)
        root.configure(bg=BG)
        self.project = self.folder = self.active = self.volume = self.transform = None
        self.review_queue = None
        self.session_path = None
        self.session_saved_mark = None
        self.session_dirty = False
        self.reviewed_tomos = set()
        self.tomo_reviewed = tk.BooleanVar(value=False)
        self.detail_enabled = tk.BooleanVar(value=True)
        self.review_enabled = tk.BooleanVar(value=False)
        self.batch_config = self.lasso = self.pending_focus = None
        self.batch_preview = set()
        self.batch_preview_scene = None
        self.ring_items = {}
        self.lasso_scope = tk.StringVar(value=dict(LASSO_SCOPES)['visible'])
        self.lasso_species = tk.StringVar(value=dict(LASSO_SPECIES)['all'])
        self.lasso_action = tk.StringVar(value=dict(LASSO_ACTIONS)['remove'])
        self.lasso_target = tk.StringVar(value=LASSO_NO_TARGET)
        self.lasso_target_id = None
        self.lasso_target_labels = {}
        self.star_sampling = self.sampling = self.origin_model = None
        self.apply_origins = tk.BooleanVar(value=True)
        self.origin_warning = tk.StringVar(value="")
        self.species_id = 0
        self.species_choice = tk.StringVar(value="Unassigned")
        self.only_species = tk.BooleanVar(value=False)
        self.hidden_species = set()
        self.species_colors = {}
        self.species_counts_key = None
        self.species_totals = Counter()
        self.species_local = Counter()
        self.species_icons = {}
        self.active_species_text = tk.StringVar(value="Unassigned")
        self.sampling_note = tk.StringVar(value="")
        self.entries = {}
        self.overrides = {}
        self.views = {}
        self.selected = self.drag = self.last_output = None
        self.scale = 1.
        self.offset = (0.,0.)
        self.zoom = 1.
        self.pan = (0.,0.)
        self.cross = np.zeros(3)
        self.pending = self.point_cache = self.viewport_key = None
        self.gray_cache = OrderedDict()
        self.gray_cache_bytes = 0
        self.photo = None
        self.dataset_count = tk.StringVar(value="0 volumes")
        self.save_state = tk.StringVar(value="NO PROJECT")
        self.transform_error = ""
        self.show_marks = tk.BooleanVar(value=True)
        self.invert = tk.BooleanVar(value=False)
        self.mode = tk.StringVar(value="Inspect")
        self.plane = tk.StringVar(value="XY")
        self.slice_var = tk.DoubleVar(value=0)
        self.depth = tk.StringVar(value="1")
        self.image_slab = tk.StringVar(value="0")
        self.image_slab_note = tk.StringVar(value="1 slice")
        self.sphere_rings = tk.BooleanVar(value=True)
        self.default_species_diameter_A = DEFAULT_RING_DIAMETER_A
        self.species_diameters = {}
        self.diameter_species = 0
        self.diameter_syncing = False
        self.ring_diameter_A = DEFAULT_RING_DIAMETER_A
        self.gallery = None
        self.gallery_calibration_revision = 0
        self.ring_diameter_text = tk.StringVar(value=f"{DEFAULT_RING_DIAMETER_A:g}")
        self.ring_note = tk.StringVar(value="")
        self.window = tk.DoubleVar(value=2.8)
        self.query = tk.StringVar()
        self.head = tk.StringVar(value="Load a particle STAR and a tomogram folder")
        self.info = tk.StringVar(value="No STAR loaded")
        self.status = tk.StringVar(value="Input files are read-only.")
        self.cursor = tk.StringVar(value="")
        self.slice_text = tk.StringVar(value="")
        self.coord = tk.StringVar(value="")
        native = font.nametofont("TkDefaultFont",root=root).actual("family")
        families = {f.casefold() for f in font.families(root)}
        self.family = next((f for f in ("Segoe UI","DejaVu Sans","Helvetica Neue")
                            if f.casefold() in families), native)
        self.init_style()
        self.build()
        self.mode.trace_add("write",self.tool_mode_changed)
        self.ring_diameter_text.trace_add("write",self.ring_diameter_changed)
        self.sphere_rings.trace_add("write",self.ring_mode_changed)
        for state_var in (self.mode,self.window,self.invert,self.depth,self.image_slab,self.show_marks):
            state_var.trace_add("write",lambda *a:self.session_change())
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.bind("<Destroy>",self.on_destroy,add="+")
        for key, action in {"<Control-n>": self.new_star, "<Control-s>": self.save, "<Control-Shift-S>": lambda:self.save(True),
                            "<Control-z>":self.undo, "<Control-y>":self.redo,
                            "<Control-Shift-Z>": self.redo}.items():
            root.bind(key, lambda e,a=action: a())
        root.bind("<KeyPress>", self.keys, add="+")

    def init_style(self):
        s = ttk.Style(self.root)
        s.theme_use("clam")
        s.configure(".",background=BG,foreground=TEXT,fieldbackground=SURFACE,
                    bordercolor=EDGE, lightcolor=PANEL,darkcolor=PANEL,
                    focuscolor=TEAL,font=(self.family,10))
        s.configure("Card.TFrame",background=PANEL)
        s.configure("Card.TLabel",background=PANEL,foreground=TEXT)
        s.configure("Dim.TLabel",foreground=DIM)
        s.configure("CardDim.TLabel",background=PANEL,foreground=DIM)
        s.configure("Title.TLabel",font=(self.family,18,"bold"),foreground=TEXT)
        s.configure("ViewTitle.TLabel",font=(self.family,15,"bold"),foreground=TEXT)
        s.configure("Eyebrow.TLabel",font=(self.family,8,"bold"),foreground=DIM)
        s.configure("CardEyebrow.TLabel",background=PANEL,font=(self.family,8,"bold"),foreground=DIM)
        s.configure("State.TLabel",background=SURFACE,font=(self.family,8,"bold"),foreground=TEAL,
                    padding=(8,4))
        s.configure("TButton",background=SURFACE,padding=(10,6),borderwidth=1)
        s.map("TButton",background=[("pressed","#33465c"),("active","#2a3a50"),
                                     ("disabled",PANEL)],foreground=[("disabled","#71829a")])
        s.configure("Small.TButton",padding=(7,4),width=0)
        s.configure("Accent.TButton",background=TEAL,foreground="#0c2420",font=(self.family,10,"bold"))
        s.map("Accent.TButton",background=[("pressed","#46bda8"),("active","#91f0df"),
                                            ("disabled",SURFACE)],
              foreground=[("disabled","#71829a"),("!disabled","#0c2420")])
        s.configure("TEntry",insertcolor=TEXT,padding=(7,5))
        s.configure("TCombobox",arrowcolor=TEXT,padding=(4,3))
        s.map("TCombobox",fieldbackground=[("readonly",SURFACE)],foreground=[("readonly",TEXT)])
        s.configure("Treeview",rowheight=31,background=PANEL,fieldbackground=PANEL)
        s.configure("Treeview.Heading",background=SURFACE,foreground=DIM,font=(self.family,9,"bold"),padding=(8,6))
        s.map("Treeview",background=[("selected","#214b4a")],foreground=[("selected","#bafff2")])
        s.configure("Vertical.TScrollbar",background=SURFACE,troughcolor=PANEL,
                    arrowcolor=DIM,bordercolor=PANEL)
        s.configure("Horizontal.TScale",background="#4fa99b",troughcolor=SURFACE,bordercolor=SURFACE)
        s.configure("TCheckbutton",background=PANEL,indicatorcolor=SURFACE,indicatormargin=(1,1,6,1))
        s.map("TCheckbutton",indicatorcolor=[("selected","#49af9e")],background=[("active",PANEL)])
        # Use the button layout for native radio controls: it retains focus and keyboard
        # semantics without the old radio indicator next to each editing tool.
        s.layout("Tool.TRadiobutton",s.layout("TButton"))
        s.configure("Tool.TRadiobutton",background=SURFACE,padding=(8,4),width=0,borderwidth=1)
        s.map("Tool.TRadiobutton",
              background=[("selected","#234e4b"),("active","#2a3a50"),("!selected",SURFACE)],
              foreground=[("selected","#a9faeb"),("!selected",TEXT)],
              bordercolor=[("selected","#41998d"),("!selected",EDGE)])
        self.root.option_add("*TCombobox*Listbox.background",SURFACE)
        self.root.option_add("*TCombobox*Listbox.foreground",TEXT)
        self.root.option_add("*TCombobox*Listbox.selectBackground","#214b4a")
        self.root.option_add("*TCombobox*Listbox.selectForeground",TEXT)

    def build(self):
        header = ttk.Frame(self.root,padding=(16,12))
        header.pack(fill="x")
        brand = tk.Canvas(header,width=37,height=37,bg=BG,highlightthickness=0)
        brand.pack(side="left",padx=(0,10))
        brand.create_polygon(18,1,32,8,36,19,30,32,18,36,6,30,1,18,7,6,fill="#183d39")
        brand.create_oval(9,9,27,27,outline=TEAL,width=2)
        brand.create_oval(15,15,21,21,fill=TEAL,outline="")
        brand.create_line(18,5,18,11,fill=TEAL,width=1)
        brand.create_line(18,25,18,31,fill=TEAL,width=1)
        brand.create_line(5,18,11,18,fill=TEAL,width=1)
        brand.create_line(25,18,31,18,fill=TEAL,width=1)
        identity = ttk.Frame(header)
        identity.pack(side="left",padx=(0,18))
        ttk.Label(identity,text="Particle Curator",style="Title.TLabel").pack(anchor="w")
        ttk.Label(identity,text="CRYO-ET  /  CURATION",style="Eyebrow.TLabel").pack(anchor="w")
        ttk.Button(header,text="New STAR...",command=self.new_star).pack(side="left",padx=3)
        ttk.Button(header,text="Open STAR...",command=self.open_star).pack(side="left",padx=3)
        ttk.Button(header,text="Tomogram folder...",command=self.open_folder).pack(side="left",padx=3)
        session_menu = tk.Menu(self.root,tearoff=False,bg=SURFACE,fg=TEXT,
                               activebackground="#214b4a",activeforeground=TEXT)
        session_menu.add_command(label="Open curation session...",command=self.open_session)
        session_menu.add_command(label="Save curation session",command=self.save_session)
        session_menu.add_command(label="Save curation session as...",command=lambda:self.save_session(True))
        ttk.Menubutton(header,text="Session",menu=session_menu,padding=(7,5)).pack(side="left",padx=3)
        self.save_btn = ttk.Button(header,text="Save STAR",style="Accent.TButton",command=self.save)
        self.save_btn.pack(side="right",padx=(5,0))
        self.export_menu = tk.Menu(self.root,tearoff=False,bg=SURFACE,fg=TEXT,
                                   activebackground="#214b4a",activeforeground=TEXT)
        self.export_menu.add_command(label="Save combined STAR as...",command=lambda:self.save(True))
        self.export_menu.add_command(label="Export one STAR per species...",command=self.export_species)
        more = ttk.Menubutton(header,text="Export",menu=self.export_menu,padding=(8,6))
        more.pack(side="right",padx=3)
        ttk.Separator(self.root).pack(fill="x")

        body = ttk.Panedwindow(self.root,orient="horizontal")
        body.pack(fill="both",expand=True,padx=14,pady=(12,9))
        side = ttk.Frame(body,width=278,padding=(12,11),style="Card.TFrame")
        side.pack_propagate(False)
        body.add(side,weight=0)
        view = ttk.Frame(body,padding=(10,0,0,0))
        body.add(view,weight=1)
        side_head = ttk.Frame(side,style="Card.TFrame")
        side_head.pack(fill="x",pady=(0,8))
        ttk.Label(side_head,text="TOMOGRAMS",style="CardEyebrow.TLabel").pack(side="left")
        ttk.Label(side_head,textvariable=self.dataset_count,style="CardDim.TLabel").pack(side="right")
        searchbar = ttk.Frame(side,style="Card.TFrame")
        searchbar.pack(fill="x",pady=(0,4))
        self.search = ttk.Entry(searchbar,textvariable=self.query)
        self.search.pack(side="left",fill="x",expand=True)
        ttk.Button(searchbar,text="Clear",style="Small.TButton",command=lambda:self.query.set("")).pack(side="right",padx=(4,0))
        ttk.Label(side,text="Filter by name or file",style="CardDim.TLabel").pack(anchor="w",pady=(0,8))
        self.query.trace_add("write",lambda *a:self.refresh_list())
        listbox = ttk.Frame(side,style="Card.TFrame")
        listbox.pack(fill="both",expand=True)
        self.tree = ttk.Treeview(listbox,columns=("count",),selectmode="browse")
        self.tree.heading("#0",text="Name / file",anchor="w")
        self.tree.heading("count",text="Picks")
        self.tree.column("#0",width=169,minwidth=100,stretch=True)
        self.tree.column("count",width=52,minwidth=47,anchor="e",stretch=False)
        sy = ttk.Scrollbar(listbox,orient="vertical",command=self.tree.yview)
        self.tree.configure(yscrollcommand=sy.set)
        sy.pack(side="right",fill="y")
        self.tree.pack(side="left",fill="both",expand=True)
        self.tree.bind("<<TreeviewSelect>>",self.select_entry)
        self.tree.tag_configure("missing",foreground=GOLD)
        self.tree.tag_configure("new",foreground=DIM)
        # Native species browser, separate from the tomogram selection.
        species_panel = ttk.Frame(side,style="Card.TFrame")
        species_panel.pack(fill="x",before=listbox,side="bottom",pady=(5,0))
        ttk.Separator(species_panel).pack(fill="x",pady=(5,6))
        species_head = ttk.Frame(species_panel,style="Card.TFrame")
        species_head.pack(fill="x")
        ttk.Label(species_head,text="SPECIES",style="CardEyebrow.TLabel").pack(side="left")
        ttk.Button(species_head,text="+ New",style="Small.TButton",command=self.new_species).pack(side="right")
        species_list = ttk.Frame(species_panel,style="Card.TFrame")
        species_list.pack(fill="x",pady=(5,3))
        self.species_tree = ttk.Treeview(species_list,columns=("show","here","total"),selectmode="browse",height=4)
        self.species_tree.heading("#0",text="Name",anchor="w")
        self.species_tree.heading("show",text="Show")
        self.species_tree.heading("here",text="Here")
        self.species_tree.heading("total",text="All")
        self.species_tree.column("#0",width=102,minwidth=60,stretch=True)
        for col,width in (("show",39),("here",43),("total",49)):
            self.species_tree.column(col,width=width,minwidth=width,anchor="e" if col!="show" else "center",stretch=False)
        species_scroll = ttk.Scrollbar(species_list,orient="vertical",command=self.species_tree.yview)
        self.species_tree.configure(yscrollcommand=species_scroll.set)
        species_scroll.pack(side="right",fill="y")
        self.species_tree.pack(side="left",fill="x",expand=True)
        self.species_tree.bind("<<TreeviewSelect>>",self.select_species_row)
        self.species_tree.bind("<Button-1>",self.species_row_click,add="+")
        self.species_tree.bind("<space>",self.species_row_space)
        self.species_tree.bind("<Double-1>",self.species_row_double)
        actions = ttk.Frame(species_panel,style="Card.TFrame")
        actions.pack(fill="x",pady=(1,3))
        self.species_rename_btn = ttk.Button(actions,text="Rename",style="Small.TButton",command=lambda:self.new_species(True))
        self.species_rename_btn.pack(side="left")
        self.species_color_btn = ttk.Button(actions,text="Colour",style="Small.TButton",command=self.choose_species_color)
        self.species_color_btn.pack(side="left",padx=3)
        ttk.Button(actions,text="Show all",style="Small.TButton",command=self.show_all_species).pack(side="right")
        ttk.Checkbutton(species_panel,text="Show only active",variable=self.only_species,
                        command=self.filter_species).pack(anchor="w",pady=(0,3))
        size_row = ttk.Frame(species_panel,style="Card.TFrame")
        size_row.pack(fill="x")
        ttk.Label(size_row,text="Diameter (Å)",style="CardDim.TLabel").pack(side="left")
        self.ring_entry = ttk.Spinbox(size_row,from_=1,to=MAX_RING_DIAMETER_A,increment=10,
                                     width=8,textvariable=self.ring_diameter_text)
        self.ring_entry.pack(side="right")
        project_panel = ttk.Frame(side,style="Card.TFrame")
        # Give the search and matching controls priority when the window is short.
        project_panel.pack(fill="x",before=listbox,side="bottom")
        ttk.Separator(project_panel).pack(fill="x",pady=(8,7))
        ttk.Label(project_panel,text="PROJECT",style="CardEyebrow.TLabel").pack(anchor="w")
        self.reviewed_box = ttk.Checkbutton(project_panel,text="Mark tomogram reviewed",
                            variable=self.tomo_reviewed,command=self.set_tomo_reviewed)
        self.reviewed_box.pack(anchor="w",pady=(2,0))
        ttk.Label(project_panel,textvariable=self.info,style="CardDim.TLabel",wraplength=240).pack(anchor="w",pady=(3,8))
        ttk.Button(project_panel,text="Match volume / set STAR name...",command=self.map_volume).pack(fill="x")
        title = ttk.Frame(view)
        title.pack(fill="x")
        ttk.Label(title,textvariable=self.save_state,style="State.TLabel").pack(side="right",padx=(4,1))
        ttk.Label(title,textvariable=self.head,style="ViewTitle.TLabel").pack(side="left",fill="x",expand=True)
        ttk.Label(view,textvariable=self.coord,style="Dim.TLabel").pack(anchor="w",pady=(3,0))
        self.sampling_label = ttk.Label(view,textvariable=self.sampling_note,style="Dim.TLabel")
        self.sampling_label.pack(anchor="w",fill="x",pady=(1,6))
        self.sampling_label.bind("<Configure>",lambda e:self.sampling_label.configure(wraplength=max(e.width,320)))
        self.origin_label = ttk.Label(view,textvariable=self.origin_warning,foreground=GOLD)
        self.origin_label.bind("<Configure>",lambda e:self.origin_label.configure(wraplength=max(e.width,320)))
        tools = ttk.Frame(view,style="Card.TFrame",padding=(7,5))
        tools.pack(fill="x",pady=(0,1))
        for mode,txt in (("Inspect","Inspect  I"),("Add","Add  A"),("Remove","Remove  D"),("Assign","Assign  C")):
            ttk.Radiobutton(tools,text=txt,style="Tool.TRadiobutton",variable=self.mode,value=mode).pack(side="left",padx=(0,3))
        self.undo_btn = ttk.Button(tools,text="Undo",style="Small.TButton",command=self.undo)
        self.undo_btn.pack(side="left",padx=(6,3))
        self.redo_btn = ttk.Button(tools,text="Redo",style="Small.TButton",command=self.redo)
        self.redo_btn.pack(side="left")
        ttk.Button(tools,text="Pixel size...",style="Small.TButton",command=self.coordinates).pack(side="right",padx=(4,0))
        ttk.Button(tools,text="Fit",style="Small.TButton",command=self.fit).pack(side="right")

        species_bar = ttk.Frame(view,style="Card.TFrame",padding=(8,4))
        species_bar.pack(fill="x",pady=(0,6))
        self.species_icon = tk.Canvas(species_bar,width=18,height=20,bg=PANEL,highlightthickness=0)
        self.species_icon.pack(side="left",padx=(0,3))
        self.species_dot = self.species_icon.create_oval(5,6,13,14,outline="",fill=PICK_EXISTING)
        ttk.Label(species_bar,text="Active species",style="Card.TLabel").pack(side="left")
        self.species_box = ttk.Combobox(species_bar,textvariable=self.species_choice,
                                       values=("Unassigned",),width=16,state="readonly")
        self.species_box.pack(side="left",padx=5)
        self.species_box.bind("<<ComboboxSelected>>",self.select_species)
        ttk.Button(species_bar,text="Gallery",style="Small.TButton",command=self.open_gallery).pack(side="left",padx=2)
        ttk.Label(species_bar,textvariable=self.active_species_text,style="CardDim.TLabel").pack(side="left",padx=(6,0))
        self.origin_toggle = ttk.Checkbutton(species_bar,text="Apply shifts",variable=self.apply_origins,
                                             command=self.toggle_origins)
        self.origin_toggle.pack(side="right",padx=(4,0))
        self.origin_toggle.state(["disabled"])
        workflow = ttk.Frame(view,style="Card.TFrame",padding=(8,4))
        workflow.pack(fill="x",pady=(0,5))
        ttk.Label(workflow,text="WORKFLOW",style="CardEyebrow.TLabel").pack(side="left",padx=(0,7))
        ttk.Checkbutton(workflow,text="Linked views",variable=self.detail_enabled,
                        command=self.toggle_details).pack(side="left",padx=(0,7))
        ttk.Checkbutton(workflow,text="Review queue",variable=self.review_enabled,
                        command=self.toggle_review_panel).pack(side="left",padx=(0,7))
        self.lasso_btn = ttk.Button(workflow,text="Lasso  L",style="Small.TButton",command=self.start_batch)
        self.lasso_btn.pack(side="left")
        # No modal window: pack the controls only while the lasso is active.
        self.lasso_bar = ttk.Frame(view,style="Card.TFrame",padding=(8,5))
        options = ttk.Frame(self.lasso_bar,style="Card.TFrame")
        options.pack(fill="x")
        self.lasso_combos = []
        for column,(label,var,choices,width) in enumerate((
            ("Scope",self.lasso_scope,LASSO_SCOPES,20),
            ("Source",self.lasso_species,LASSO_SPECIES,13),
            ("Action",self.lasso_action,LASSO_ACTIONS,9),
        )):
            ttk.Label(options,text=label,style="CardDim.TLabel").grid(row=0,column=column,sticky="w",padx=(0,5))
            combo = ttk.Combobox(options,textvariable=var,values=[v for _,v in choices],width=width,state="readonly")
            combo.grid(row=1,column=column,sticky="ew",padx=(0,5))
            combo.bind("<<ComboboxSelected>>",self.lasso_options_changed)
            options.columnconfigure(column,weight=1)
            self.lasso_combos.append(combo)
        ttk.Label(options,text="Assign to",style="CardDim.TLabel").grid(row=0,column=3,sticky="w")
        self.lasso_target_box = ttk.Combobox(options,textvariable=self.lasso_target,
                                             values=(LASSO_NO_TARGET,),width=17,state="disabled")
        self.lasso_target_box.grid(row=1,column=3,sticky="ew")
        options.columnconfigure(3,weight=1)
        self.lasso_target_box.bind("<<ComboboxSelected>>",self.lasso_target_changed)
        controls = ttk.Frame(self.lasso_bar,style="Card.TFrame")
        controls.pack(fill="x",pady=(5,0))
        self.batch_text = tk.StringVar(value="")
        ttk.Label(controls,textvariable=self.batch_text,style="CardDim.TLabel").pack(side="left",fill="x",expand=True)
        self.lasso_apply_btn = ttk.Button(controls,text="Apply  ↵",style="Accent.TButton",command=self.apply_batch)
        self.lasso_apply_btn.pack(side="right",padx=(5,0))
        self.lasso_apply_btn.state(["disabled"])
        self.lasso_clear_btn = ttk.Button(controls,text="Clear",style="Small.TButton",command=self.cancel_batch_preview)
        self.lasso_clear_btn.pack(side="right")
        self.lasso_clear_btn.state(["disabled"])
        self.review_panel = ReviewPanel(view,on_step=self.review_step,on_mark=self.review_mark,
                                        on_remove_rejected=self.remove_rejected,on_change=self.review_settings_changed)
        self.viewport = ttk.Frame(view)
        self.viewport.pack(fill="both",expand=True)
        self.canvas = tk.Canvas(self.viewport,bg=PLOT,highlightthickness=0,cursor="crosshair",takefocus=True)
        self.canvas.pack(side="left",fill="both",expand=True)
        self.base_image = self.canvas.create_image(0,0,anchor="nw")
        self.canvas.bind("<Configure>",lambda e:self.schedule())
        self.canvas.bind("<Button-1>",self.left_click)
        self.canvas.bind("<B1-Motion>",self.lasso_move)
        self.canvas.bind("<ButtonRelease-1>",self.lasso_finish)
        self.canvas.bind("<Button-3>",self.right_click)
        for button in (2,):
            self.canvas.bind(f"<Button-{button}>",self.pan_start)
            self.canvas.bind(f"<B{button}-Motion>",self.pan_move)
        self.canvas.bind("<Shift-Button-1>",self.pan_start)
        self.canvas.bind("<Shift-B1-Motion>",self.pan_move)
        self.canvas.bind("<Motion>",self.hover)
        for sequence in ("<MouseWheel>","<Button-4>","<Button-5>"):
            self.canvas.bind(sequence,self.wheel)
        self.details = DetailViews(self.viewport,stacked=True)
        self.details.thickness.trace_add("write",lambda *a:self.session_change())
        nav = ttk.Frame(view,style="Card.TFrame",padding=(8,5))
        nav.pack(fill="x",side="bottom",before=self.viewport,pady=(2,1))
        ttk.Label(nav,text="PLANE",style="CardEyebrow.TLabel").pack(side="left",padx=(0,6))
        for plane in PLANES:
            ttk.Radiobutton(nav,text=plane,variable=self.plane,value=plane,style="Tool.TRadiobutton",
                            command=self.change_plane).pack(side="left",padx=(0,3))
        self.slider = ttk.Scale(nav,from_=0,to=1,variable=self.slice_var,command=self.slide)
        self.slider.pack(side="left",fill="x",expand=True,padx=(12,5))
        self.slice_label = ttk.Label(nav,textvariable=self.slice_text,width=12,anchor="e",style="Card.TLabel")
        self.slice_label.pack(side="right")
        settings = ttk.Frame(view,style="Card.TFrame",padding=(8,5))
        settings.pack(fill="x",side="bottom",before=nav)
        ring_controls = ttk.Frame(settings,style="Card.TFrame")
        ring_controls.pack(fill="x",pady=(0,4))
        ttk.Checkbutton(ring_controls,text="Sphere sections",variable=self.sphere_rings).pack(side="left")
        ttk.Label(ring_controls,textvariable=self.ring_note,style="CardDim.TLabel").pack(side="left",padx=(8,0))
        settings_row = ttk.Frame(settings,style="Card.TFrame")
        settings_row.pack(fill="x")
        ttk.Checkbutton(settings_row,text="Particles",variable=self.show_marks,command=self.schedule).pack(side="left")
        ttk.Label(settings_row,text="Pick depth ±",style="CardDim.TLabel").pack(side="left",padx=(10,2))
        depth = ttk.Spinbox(settings_row,from_=0,to=100,width=3,textvariable=self.depth,command=self.schedule)
        depth.pack(side="left")
        self.depth.trace_add("write",lambda *a:self.schedule())
        ttk.Label(settings_row,text="voxels",style="CardDim.TLabel").pack(side="left",padx=(3,10))
        ttk.Label(settings_row,text="Contrast",style="CardDim.TLabel").pack(side="left")
        ttk.Scale(settings_row,from_=.55,to=6,variable=self.window,length=95,
                  command=lambda v:self.schedule()).pack(side="left",padx=6)
        ttk.Checkbutton(settings_row,text="Invert",variable=self.invert,command=self.schedule).pack(side="left")
        ttk.Label(settings_row,textvariable=self.cursor,style="CardDim.TLabel").pack(side="right")
        image_row = ttk.Frame(settings,style="Card.TFrame")
        image_row.pack(fill="x",pady=(4,0))
        ttk.Label(image_row,text="Slab average ±",style="CardDim.TLabel").pack(side="left",padx=(0,5))
        self.image_slab_entry = ttk.Spinbox(image_row,from_=0,to=100,width=4,textvariable=self.image_slab)
        self.image_slab_entry.pack(side="left")
        ttk.Label(image_row,textvariable=self.image_slab_note,style="CardDim.TLabel").pack(side="left",padx=8)
        self.image_slab.trace_add("write",lambda *a:self.schedule())
        foot = ttk.Frame(self.root,padding=(16,0,16,10))
        foot.pack(fill="x",side="bottom",before=body)
        ttk.Label(foot,text="Scroll: slice  /  Ctrl+scroll: zoom  /  Shift+drag: pan",
                  style="Dim.TLabel").pack(side="right",padx=(10,0))
        ttk.Label(foot,textvariable=self.status,style="Dim.TLabel").pack(side="left",fill="x",expand=True)
        self.refresh_species()
        self.summary()

    def confirm_discard(self):
        if not self.project:
            return True
        star_pending = self.project.dirty and self.project.mark != self.session_saved_mark
        if not (star_pending or self.session_dirty):
            return True
        if self.session_path or self.session_dirty:
            ans = messagebox.askyesnocancel("Unsaved work",
                "Save a curation session before continuing? This preserves picks and review progress without exporting a STAR.",
                parent=self.root)
            return self.save_session() if ans else ans is False
        ans = messagebox.askyesnocancel("Unsaved particle edits","Save your edits before continuing?",parent=self.root)
        return self.save() if ans else ans is False

    def init_project(self,project,sampling):
        self.finish_batch_mode()
        if self.gallery is not None:
            self.gallery.close()
        self.default_species_diameter_A = DEFAULT_RING_DIAMETER_A
        self.species_diameters.clear()
        self.hidden_species.clear()
        self.species_colors.clear()
        self.lasso_target_id = None
        self.species_counts_key = None
        self.diameter_species = None
        self.project,self.star_sampling = project,sampling
        self.origin_model = OriginShifts(project,sampling)
        self.apply_origins.set(True)
        self.origin_toggle.state(["!disabled"] if self.origin_model.has_origins else ["disabled"])
        self.review_queue = ReviewQueue(project)
        self.review_panel.set_score_columns(self.review_queue.score_columns)
        self.review_panel.restore({})
        self.review_panel.set_summary("")
        self.reviewed_tomos = set()
        self.session_path = self.session_saved_mark = None
        self.session_dirty = False
        self.species_id = 0
        self.only_species.set(False)
        self.refresh_species()
        self.last_output = None
        self.overrides,self.views = {},{}
        self.active = None

    def on_destroy(self,event):
        if event.widget is self.root and self.pending is not None:
            self.root.after_cancel(self.pending)
            self.pending = None

    def close(self):
        if self.confirm_discard():
            self.root.destroy()

    def new_star(self, path=None, *, folder=None, centered=None, pixel_size=None):
        """Start manual picking; do not mutate the active project on cancellation."""
        folder = folder or self.folder or filedialog.askdirectory(
            parent=self.root,title="Select tomogram folder for manual picking")
        if not folder:
            return False
        folder = Path(folder).resolve()
        try:
            if not folder.is_dir():
                raise ValueError("Choose a tomogram folder.")
            files = sorted(p for p in folder.rglob("*")
                           if p.is_file() and p.suffix.lower() in VOLUME_EXTENSIONS)
            if not files:
                raise ValueError("No supported MRC volumes found in this folder.")
            mappings = manual_volume_names(folder,files)
        except (OSError,ValueError) as e:
            messagebox.showerror("Could not start manual picking",str(e),parent=self.root)
            return False
        # Preserve the current tomogram if it belongs to the selected folder.
        # Otherwise choose the first readable volume in deterministic name order.
        seed_volume = self.volume if self.volume is not None and self.volume.path in files else None
        if seed_volume is None:
            for name in sorted(mappings,key=lambda n:n.casefold()):
                try:
                    seed_volume = Volume(mappings[name])
                    break
                except (OSError,ValueError):
                    continue
        prefer = next((("star",n) for n,v in mappings.items()
                       if seed_volume is not None and v == seed_volume.path),None)
        if centered is None:
            dialog = NewStarDialog(self.root,volume=seed_volume,title="New particle STAR")
            if dialog.result is None:
                return False
            centered,pixel_size = dialog.result
        elif pixel_size is None:
            pixel_size = default_manual_pixel_size(seed_volume)
        if pixel_size is None:
            messagebox.showerror("Pixel size required","Enter the coordinate pixel size in Å.",parent=self.root)
            return False
        path = path or filedialog.asksaveasfilename(
            parent=self.root,title="Create new particle STAR",initialdir=str(folder),
            initialfile="manual_particles.star",defaultextension=".star",
            filetypes=[("STAR files","*.star")])
        if not path or not self.confirm_discard():
            return False
        try:
            project = StarProject.create_manual(path,centered=centered,pixel_size=pixel_size)
            sampling = StarSampling(project.text)
        except (OSError,ValueError) as e:
            messagebox.showerror("Could not create STAR",str(e),parent=self.root)
            return False
        self.init_project(project,sampling)
        self.folder = folder
        self.overrides.update(mappings)
        project.names.update(mappings)
        self.entries = {}
        self.query.set("")
        self.last_output = Path(path).absolute()
        self.rebuild(prefer=prefer)
        self.mode.set("Add")
        self.session_dirty = False
        self.summary()
        self.status.set(f"Created {self.last_output.name}. Click to add picks; Ctrl+S saves to this STAR.")
        return True

    def open_star(self, path=None):
        path = path or filedialog.askopenfilename(parent=self.root,title="Open particle STAR",
                                    filetypes=[("STAR files","*.star"),("All files","*")])
        if not path or not self.confirm_discard():
            return
        try:
            project = StarProject(path)
            sampling = StarSampling(project.text)
        except (OSError,ValueError) as e:
            messagebox.showerror("Could not open STAR",str(e),parent=self.root)
            return
        self.init_project(project,sampling)
        self.rebuild()
        self.status.set(f"Loaded {self.project.path.name} | {len(self.project.rows):,} particles")

    def open_folder(self, path=None):
        path = path or filedialog.askdirectory(parent=self.root,title="Select tomogram folder")
        if not path:
            return
        self.remember()
        self.folder = Path(path).resolve()
        self.session_change()
        self.active = None
        self.rebuild()

    def rebuild(self, prefer=None):
        self.gallery_calibration_revision += 1
        if self.folder:
            self.files = sorted(f for f in self.folder.rglob("*")
                                if f.is_file() and f.suffix.lower() in VOLUME_EXTENSIONS)
        else:
            self.files = []
        names = self.project.names if self.project else set()
        auto = match_volumes(self.folder,names,self.files) if self.folder else {}
        assigned = {}
        for n in names:
            if n in self.overrides:
                p = self.overrides[n]
                if p in self.files:
                    assigned[n] = p
            elif n in auto and auto[n] not in self.overrides.values():
                assigned[n] = auto[n]
        self.entries = {("star",n):(n,assigned.get(n)) for n in names}
        used = set(assigned.values())
        self.entries.update({("file",p):(None,p) for p in self.files if p not in used})
        self.refresh_list()
        key = prefer if prefer in self.entries else self.active if self.active in self.entries else None
        if key is None:
            options = sorted(self.entries,key=lambda k:(self.entries[k][1] is None,k[0]!="star",str(k[1]).casefold()))
            key = options[0] if options else None
        self.activate(key)

    def refresh_list(self, redraw=True):
        if redraw:
            self.tree.delete(*self.tree.get_children())
            self.item_to_key = {}
            self.key_to_item = {}
            q = self.query.get().strip().casefold()
            keys = sorted(self.entries, key=lambda k:(k[0]!="star",str(k[1]).casefold()))
            for k in keys:
                n,p = self.entries[k]
                label = n or p.relative_to(self.folder).as_posix()
                if q and q not in label.casefold() and (not p or q not in p.name.casefold()):
                    continue
                tag = "missing" if not p else "new" if not n else ""
                count = len(self.project.groups[n]) if n and self.project else 0
                suffix = "  [no volume]" if not p else "  [no STAR name]" if not n and self.project else ""
                if n in self.reviewed_tomos:
                    label = "✓ " + label
                item = self.tree.insert("", "end",text=label+suffix,values=(f"{count:,}",),tags=(tag,))
                self.item_to_key[item] = k
                self.key_to_item[k] = item
        else:
            for k,item in self.key_to_item.items():
                n,p = self.entries[k]
                if n and self.project:
                    self.tree.set(item,"count",f"{len(self.project.groups[n]):,}")
        if self.active in self.key_to_item:
            item = self.key_to_item[self.active]
            if self.tree.selection() != (item,):
                self.tree.selection_set(item)
        self.summary()

    def summary(self):
        count = len(getattr(self,"files",[]))
        self.dataset_count.set(f"{count:,} volume" + ("" if count==1 else "s"))
        p = self.project
        self.save_btn.state(["!disabled"] if p else ["disabled"])
        self.undo_btn.state(["!disabled"] if p and p.undo_stack else ["disabled"])
        self.redo_btn.state(["!disabled"] if p and p.redo_stack else ["disabled"])
        self.lasso_btn.state(["!disabled"] if p and self.volume and self.transform else ["disabled"])
        name = self.entries.get(self.active,(None,None))[0]
        self.reviewed_box.state(["!disabled"] if p and name else ["disabled"])
        self.tomo_reviewed.set(name in self.reviewed_tomos)
        self.save_state.set(("UNSAVED" if p.dirty else "STAR LOADED") if p else "NO PROJECT")
        if not self.project:
            self.info.set(f"No STAR loaded  |  {len(self.files):,} volumes" if hasattr(self,"files") else "No STAR loaded")
            return
        p = self.project
        missing = sum(not bool(path) for name,path in self.entries.values() if name)
        self.info.set(f"{p.display_name}\n{len(p.rows):,} picks  |  {len(p.add_ids):,} added  |  "
                      f"{p.initial_n + len(p.add_ids)-len(p.rows):,} removed"
                      + (f"\n{missing} STAR name(s) without a matched volume" if missing else "")
                      + ("\nUnsaved changes" if p.dirty else ""))
        self.root.title("Particle Curator" + ("  |  Unsaved edits" if p.dirty else ""))
        if not p.dirty and self.last_output:
            self.save_state.set("SAVED")

    def select_entry(self,event=None):
        selected = self.tree.selection()
        if selected and selected[0] in self.item_to_key:
            key = self.item_to_key[selected[0]]
            if key != self.active:
                self.remember()
                self.session_change()
                self.activate(key)

    def remember(self):
        if self.active not in self.entries or self.volume is None:
            return
        n,p = self.entries[self.active]
        d = self.views.setdefault(p,{})
        d.update(cross=self.cross.copy(),plane=self.plane.get(),zoom=self.zoom,pan=self.pan)

    def activate(self,key):
        self.finish_batch_mode()
        self.pending_focus = None
        self.active = key
        self.selected = None
        self.volume = None
        self.gray_cache.clear()
        self.gray_cache_bytes = 0
        self.point_cache = self.viewport_key = None
        self.transform = None
        self.coord.set("")
        self.sampling_note.set("")
        self.show_origin_warning("")
        self.sampling = None
        if key is None:
            self.head.set("Load a particle STAR and a tomogram folder")
        else:
            if key in self.key_to_item:
                self.tree.selection_set(self.key_to_item[key])
                self.tree.see(self.key_to_item[key])
            name,path = self.entries[key]
            self.head.set(name or path.name)
            if path:
                try:
                    self.volume = Volume(path)
                except (OSError,ValueError) as e:
                    self.coord.set(str(e))
                if self.volume:
                    d = self.views.setdefault(path,{})
                    self.cross = np.clip(d.get("cross",self.volume.dims//2),0,self.volume.dims-1).copy()
                    self.plane.set(d.get("plane","XY"))
                    self.pan = d.get("pan",(0.,0.))
                    self.zoom = d.get("zoom",1.)
                    self.set_slider()
                    self.set_transform()
            else:
                self.coord.set("No matched volume. Choose Match volume to link the correct reconstruction.")
        self.refresh_species()
        self.summary()
        self.refresh_review_summary()
        self.schedule()

    def volume_transform(self,name,v):
        """One sampling/coordinate policy for the viewer and gallery."""
        d = self.views.get(v.path,{})
        fixed_grid = self.project.has_manual_sampling and not self.project.centered
        result = self.star_sampling.resolve(
            name, v.voxel, self.project.optics_for(name) if name else (),
            volume_override=d.get("volume_override"),coordinate_override=None if fixed_grid else d.get("coordinate_override"))
        manual_ratio = None if fixed_grid else d.get("factor_override")
        factor = result.factor if manual_ratio is None else manual_ratio
        if (not self.project.centered and self.project.manual_binning is not None
                and manual_ratio is None and d.get("coordinate_override") is None):
            factor = np.repeat(self.project.manual_binning, 3)
            if np.isfinite(result.volume).all():
                result = replace(result,coordinate=result.volume/factor,
                    coordinate_source="Manual project coordinate-grid ratio",
                    warnings=tuple(w for w in result.warnings if "assumes 1:1" not in w))
        error = ""
        transform = None
        try:
            if fixed_grid and (result.coordinate is None or not np.isfinite(result.volume).all()):
                raise ValueError("Set the volume voxel size in Å before picking; the STAR grid is fixed.")
            transform = Transform(self.project.centered,v.dims,result.volume,factor,0 if fixed_grid else d.get("base",0))
        except ValueError as exc:
            error = str(exc)
        return result,transform,manual_ratio,factor,error

    def set_transform(self):
        if self.volume is None or self.project is None:
            return
        d = self.views[self.volume.path]
        self.point_cache = None
        v = self.volume
        xy = " × ".join(str(int(x)) for x in v.dims)
        name,_ = self.entries[self.active]
        fixed_grid = self.project.has_manual_sampling and not self.project.centered
        result,self.transform,manual_ratio,factor,self.transform_error = self.volume_transform(name,v)
        self.sampling = result
        if self.project.centered:
            mode = "RELION centered Å"
        else:
            mode = f"RELION XYZ px  |  {format_xyz(factor)} STAR px/voxel"
            if manual_ratio is not None:
                mode += " (manual)"
            elif self.project.manual_binning is not None and d.get("coordinate_override") is None:
                mode += " (new STAR grid)"
            mode += f"  |  index base {0 if fixed_grid else d.get('base',0)}"
        self.coord.set(f"{xy} voxels  |  {mode}")
        detail = f"Volume: {format_xyz(result.volume)} Å/voxel ({result.volume_source})"
        if result.coordinate is not None:
            detail += f"  |  STAR: {format_xyz(result.coordinate)} Å/px ({result.coordinate_source})"
        warnings = result.warnings
        if self.project.centered or manual_ratio is not None or self.project.manual_binning is not None:
            warnings = tuple(w for w in warnings if "assumes 1:1" not in w)
        self.sampling_label.configure(foreground=GOLD if (self.transform_error or warnings) else DIM)
        issue = self.transform_error or (warnings[0] if warnings else "")
        self.sampling_note.set(f"{detail}  |  {issue}" if issue else detail)

    def map_volume(self):
        if not self.project or self.active is None or not self.folder:
            self.status.set("Open a STAR and a tomogram folder first.")
            return
        name,p = self.entries[self.active]
        if name:
            path = filedialog.askopenfilename(parent=self.root,initialdir=self.folder,
                   title=f"Match {name} to a volume in this folder",filetypes=[("MRC volumes","*.mrc *.rec *.map *.mrcs"),("All files","*")])
            if not path:
                return
            path = Path(path).resolve()
            if path not in self.files:
                messagebox.showerror("Outside this folder","Choose a supported volume inside the selected folder.",parent=self.root)
                return
        else:
            path = p
            name = simpledialog.askstring("STAR tomogram name",
                       "Enter the exact STAR tomogram name.\nUse a new name only for a tomogram with no existing picks.",
                       initialvalue=stem(path.name),parent=self.root)
            if not name or not name.strip():
                return
            name = name.strip()
        for other, linked in self.entries.values():
            if linked == path and other and other != name:
                messagebox.showerror("Volume already matched",f"Already linked to {other}.",parent=self.root)
                return
        self.remember()
        self.overrides[name] = path
        self.project.names.add(name)
        self.session_change()
        self.rebuild(prefer=("star",name))
        self.status.set(f"Matched {name} to {path.name}")

    def coordinates(self):
        if not (self.volume and self.project and self.sampling):
            return
        d = self.views[self.volume.path]
        dialog = SamplingDialog(self.root,d,self.sampling,self.project.centered,
                                self.origin_model.has_legacy,
                                fixed_grid=self.project.has_manual_sampling and not self.project.centered)
        if dialog.result is None:
            return
        d.update(dialog.result)
        self.gallery_calibration_revision += 1
        self.session_change()
        self.set_transform()
        self.summary()
        self.schedule()

    def toggle_origins(self):
        self.session_change()
        self.point_cache = None
        self.selected = None
        self.visible = []
        self.show_origin_warning("")
        self.schedule()

    def show_origin_warning(self, warning):
        if self.origin_warning.get() == warning:
            return
        self.origin_warning.set(warning)
        if warning:
            self.origin_label.pack(after=self.sampling_label,fill="x",pady=(0,4))
        else:
            self.origin_label.pack_forget()

    def species_color(self,c):
        return self.species_colors.get(c,SPECIES_COLORS[(c-1)%len(SPECIES_COLORS)] if c else PICK_EXISTING)

    def species_visible(self,c):
        return c not in self.hidden_species and (not self.only_species.get() or c==self.species_id)

    def refresh_species(self):
        species = self.project.species if self.project else {}
        self.species_menu = [0,*sorted(species)]
        labels = ["Unassigned",*(f"{species[c]}  [class {c}]" for c in sorted(species))]
        if self.species_id not in self.species_menu:
            self.species_id = 0
        self.species_box.configure(values=labels)
        self.species_box.current(self.species_menu.index(self.species_id))
        self.refresh_lasso_targets()
        self.update_species_dot()
        self.sync_species_diameter()
        self.refresh_species_panel()

    def refresh_species_panel(self):
        p=self.project
        name=self.entries.get(self.active,(None,None))[0]
        key=(id(p),p.mark if p else None,name)
        if key!=self.species_counts_key:
            # Cache global and local counts across scrolling, visibility and
            # active-species switches; recompute only after edits/volume change.
            self.species_totals=Counter(p.classes.values()) if p else Counter()
            self.species_local=Counter(p.classes[i] for i in p.groups.get(name,())) if p else Counter()
            self.species_counts_key=key
        tree=self.species_tree
        ids=[str(c) for c in self.species_menu] if p else []
        if list(tree.get_children())!=ids:
            tree.delete(*tree.get_children())
            for iid in ids:tree.insert("","end",iid=iid)
        for iid in ids:
            c=int(iid);color=self.species_color(c)
            if color not in self.species_icons:
                icon=tk.PhotoImage(master=self.root,width=12,height=12)
                icon.put(color,to=(2,2,10,10))
                self.species_icons[color]=icon
            tree.item(iid,text=p.species_label(c),image=self.species_icons[color],
                      values=("On" if self.species_visible(c) else "Off",
                              f"{self.species_local[c]:,}",f"{self.species_totals[c]:,}"))
        if p:
            iid=str(self.species_id)
            if tree.selection()!=(iid,):
                tree.selection_set(iid)
                tree.see(iid)
            self.active_species_text.set(f"{self.species_local[self.species_id]:,} here · {self.species_totals[self.species_id]:,} total")
        else:self.active_species_text.set("No project")
        state=["!disabled"] if p and self.species_id else ["disabled"]
        self.species_rename_btn.state(state)
        self.species_color_btn.state(state)

    def update_species_dot(self):
        self.species_icon.itemconfigure(self.species_dot,fill=self.species_color(self.species_id))

    def activate_species(self,c):
        if not self.project or c not in self.species_menu:
            return
        self.species_id=c
        # Selecting a layer makes it the visible target for future picks.
        self.hidden_species.discard(c)
        self.refresh_species()
        self.filter_species()
        self.canvas.focus_set()

    def select_species(self,event=None):
        index = self.species_box.current()
        if index>=0:self.activate_species(self.species_menu[index])

    def select_species_row(self,event=None):
        selected=self.species_tree.selection()
        if selected and int(selected[0])!=self.species_id:
            self.activate_species(int(selected[0]))

    def species_row_click(self,event):
        tree=self.species_tree
        iid=tree.identify_row(event.y)
        if iid and tree.identify_column(event.x)=="#1":
            self.toggle_species_visibility(int(iid))
            return "break"

    def species_row_space(self,event):
        selected=self.species_tree.selection()
        if selected:self.toggle_species_visibility(int(selected[0]))
        return "break"

    def species_row_double(self,event):
        if self.species_tree.identify_column(event.x)=="#0":
            iid=self.species_tree.identify_row(event.y)
            if iid and int(iid)!=0:
                self.activate_species(int(iid))
                self.new_species(True)
                return "break"

    def toggle_species_visibility(self,c):
        if not self.project or c not in self.species_menu:
            return
        # An explicit layer toggle exits solo mode and changes only that layer.
        was_visible=self.species_visible(c)
        self.only_species.set(False)
        if was_visible:self.hidden_species.add(c)
        else:self.hidden_species.discard(c)
        self.filter_species()

    def show_all_species(self):
        self.hidden_species.clear()
        self.only_species.set(False)
        self.filter_species()

    def choose_species_color(self):
        if not self.project or not self.species_id:return
        c=self.species_id
        _,color=colorchooser.askcolor(color=self.species_color(c),parent=self.root,title="Species colour")
        if color:
            self.species_colors[c]=color.lower()
            self.refresh_species()
            self.session_change()
            self.schedule()

    def filter_species(self):
        if self.batch_config is not None:
            self.lasso_options_changed()
        self.session_change()
        if self.selected is not None and self.project and not self.species_visible(self.project.classes.get(self.selected,0)):
            self.selected = None
        self.refresh_species_panel()
        self.schedule()

    def new_species(self,rename=False):
        if not self.project:
            self.status.set("Open a particle STAR before defining species.")
            return
        old = self.species_id if rename else None
        if rename and not old:
            self.status.set("Select a named species to rename.")
            return
        name = simpledialog.askstring("Rename species" if rename else "New species",
                        "Species name:",initialvalue=self.project.species_label(old) if rename else "",
                        parent=self.root)
        if name is None:
            return
        try:
            self.species_id = self.project.define_species(name,existing=old)
        except ValueError as exc:
            messagebox.showerror("Invalid species",str(exc),parent=self.root)
            return
        if not rename:
            self.species_diameters.pop(self.species_id,None)
            self.species_colors.pop(self.species_id,None)
            self.hidden_species.discard(self.species_id)
        self.changed()
        self.status.set(f"Active species: {self.project.species_label(self.species_id)}")

    def export_species(self,folder=None):
        if not self.project:
            self.status.set("Open a particle STAR before exporting.")
            return []
        folder = folder or filedialog.askdirectory(parent=self.root,
                       title="Export one STAR per species",initialdir=str(self.project.path.parent))
        if not folder:
            return []
        try:
            outputs = self.project.export_species(folder)
        except (ValueError,OSError) as exc:
            messagebox.showerror("Could not export species",str(exc),parent=self.root)
            return []
        self.status.set(f"Exported {len(outputs)} STAR file(s). Save STAR for a combined, reopenable project.")
        return outputs

    def set_slider(self):
        if self.volume is None:
            return
        axis = PLANES[self.plane.get()][2]
        self.slider.configure(to=max(0,int(self.volume.dims[axis])-1))
        self.slice_var.set(self.cross[axis])

    def change_plane(self,event=None):
        self.session_change()
        self.zoom, self.pan = 1.,(0.,0.)
        self.set_slider()
        self.schedule()

    def slide(self,v):
        self.set_slice(round(float(v)))

    def set_slice(self,v):
        if self.volume is None:
            return
        axis = PLANES[self.plane.get()][2]
        k = min(max(int(v),0),int(self.volume.dims[axis])-1)
        if self.cross[axis] != k:
            self.session_change()
        self.cross[axis] = k
        self.slice_var.set(k)
        self.schedule()

    def fit(self):
        self.session_change()
        self.zoom, self.pan = 1.,(0.,0.)
        self.schedule()

    def draw_now(self):
        if self.pending is not None:
            self.root.after_cancel(self.pending)
            self.draw()

    def schedule(self):
        if self.pending is None:
            self.pending = self.root.after(16,self.draw)

    def get_points(self):
        if self.point_cache is not None:
            return self.point_cache
        ids = np.array([],dtype=int)
        xyz = np.empty((0,3))
        if self.project and self.active and self.transform:
            name,_ = self.entries[self.active]
            if name:
                ids = np.array(sorted(self.project.groups[name]),dtype=int)
                if len(ids):
                    xyz = self.transform.display(np.array([self.project.xyz[i] for i in ids]))
                    if self.apply_origins.get() and self.origin_model.has_origins:
                        voxel = valid_voxel(self.transform.voxel,self.sampling.coordinate,
                                            self.transform.factor,self.project.centered)
                        xyz,legacy,missing_volume = self.origin_model.corrected(
                            ids,xyz,name,voxel,legacy_override=self.views[self.volume.path].get("legacy_origin_override"))
                        if legacy:
                            note = f"{legacy:,} picks use raw positions: set Legacy origin pixel size under Pixel size."
                        else:
                            note = ""
                        if missing_volume:
                            note += (" " if note else "") + (
                                f"{missing_volume:,} picks use raw positions: volume voxel size unknown.")
                        self.show_origin_warning(note)
                else:
                    self.show_origin_warning("")
        self.point_cache = (ids,xyz)
        return self.point_cache

    def image_slab_radius(self):
        try:
            radius = int(self.image_slab.get())
            if not 0 <= radius <= 100:
                raise ValueError
        except ValueError:
            self.image_slab_entry.state(["invalid"])
            return 0
        self.image_slab_entry.state(["!invalid"])
        return radius

    def draw(self):
        self.pending = None
        canvas = self.canvas
        canvas.delete("overlay")
        self.visible = []
        self.ring_items = {}
        if self.gallery is not None:
            self.gallery.sync()
        self.sync_details()
        w,h = canvas.winfo_width(),canvas.winfo_height()
        if w < 5 or h < 5:
            return
        if self.volume is None:
            self.slice_text.set("")
            self.image_slab_note.set("Load a tomogram")
            self.ring_note.set("Load a calibrated tomogram")
            self.viewport_key = self.photo = None
            canvas.itemconfigure(self.base_image,image="")
            msg = "No tomogram loaded" if not self.active else "No readable volume"
            tip = "Open a STAR and choose a tomogram folder to start." if not self.active else "Choose another volume or check the match in the sidebar."
            x,y = w/2,h/2
            canvas.create_oval(x-16,y-56,x+16,y-24,outline=TEAL,width=1,tags="overlay")
            canvas.create_line(x-22,y-40,x+22,y-40,fill=TEAL,tags="overlay")
            canvas.create_line(x,y-62,x,y-18,fill=TEAL,tags="overlay")
            canvas.create_text(x,y+5,text=msg,fill=TEXT,font=(self.family,15,"bold"),tags="overlay")
            canvas.create_text(x,y+34,text=tip,fill=DIM,font=(self.family,10),tags="overlay")
            return
        ax,bx,cx = PLANES[self.plane.get()]
        vol = self.volume
        dims = vol.dims
        k = int(self.cross[cx])
        self.slice_text.set(f"{'XYZ'[cx]}  {k} / {int(dims[cx])-1}")
        sw = max(.001,min(w/dims[ax],h/dims[bx]) * self.zoom)
        if self.pending_focus is not None:
            focus = self.pending_focus
            self.pan = ((dims[ax]/2-focus[ax]-.5)*sw,(dims[bx]/2-focus[bx]-.5)*sw)
            self.pending_focus = None
        ox = (w-dims[ax]*sw)/2 + self.pan[0]
        oy = (h-dims[bx]*sw)/2 + self.pan[1]
        self.scale,self.offset = sw,(ox,oy)
        if self.batch_preview_scene is not None and self.batch_preview_scene != self.scene_key():
            self.clear_batch_preview(repaint=False)
            self.status.set("Lasso preview cleared because the view changed.")
        radius = self.image_slab_radius()
        lo,hi = max(0,k-radius),min(int(dims[cx])-1,k+radius)
        self.image_slab_note.set(f"{hi-lo+1} {'XYZ'[cx]} slice(s) averaged ({lo}–{hi})" if radius else f"Single {'XYZ'[cx]} slice")
        params = (cx,k,self.invert.get(),self.window.get(),radius)
        viewport_key = (params,w,h,sw,ox,oy)
        if viewport_key != self.viewport_key:
            self.draw_image(vol,params,viewport_key)
        self.draw_picks(ax,bx,cx,k,dims,w,h,ox,oy,sw)

    def draw_image(self,vol,params,viewport_key):
        im = self.gray_cache.get(params)
        if im is None:
            cx,k,invert,contrast,radius = params
            src = vol.mean_slab(cx,k,radius)
            step = max(1,int(math.sqrt(src.size/18000)))
            sample = src[::step,::step]
            finite = sample[np.isfinite(sample)].astype(np.float32)
            med = float(np.median(finite)) if finite.size else 0.
            sig = float(np.median(np.abs(finite-med))*1.4826) if finite.size else 1.
            if sig < 1e-10:
                sig = float(finite.std()) if finite.size else 1.
            half = max(sig*contrast,1e-8)
            gray = np.array(src,dtype=np.float32)
            gray -= (med-half)
            gray *= 255/(2*half)
            np.clip(gray,0,255,out=gray)
            np.nan_to_num(gray,copy=False,nan=0)
            pix = gray.astype(np.uint8)
            if invert: pix = 255-pix
            im = Image.fromarray(pix)
            weight = im.width * im.height
            while self.gray_cache and (len(self.gray_cache) >= 5 or self.gray_cache_bytes+weight > CACHE_BYTES):
                _,evicted = self.gray_cache.popitem(last=False)
                self.gray_cache_bytes -= evicted.width * evicted.height
            if weight <= CACHE_BYTES:
                self.gray_cache[params] = im
                self.gray_cache_bytes += weight
        else:
            self.gray_cache.move_to_end(params)
        # Reuse the background for overlay-only operations (assignment, filter,
        # selection); zoom still renders only the visible viewport.
        _,w,h,sw,ox,oy = viewport_key
        viewport = im.transform((w,h),Image.Transform.AFFINE,
                   (1/sw,0,-ox/sw,0,1/sw,-oy/sw),
                   resample=Image.Resampling.BILINEAR,fillcolor=11)
        self.photo = ImageTk.PhotoImage(viewport,master=self.canvas)
        self.canvas.itemconfigure(self.base_image,image=self.photo)
        self.viewport_key = viewport_key

    def ring_mode_changed(self,*_):
        self.session_change()
        self.schedule()

    def species_diameter(self,species):
        return self.species_diameters.get(species,self.default_species_diameter_A)

    def sync_species_diameter(self,force=False):
        if not force and self.diameter_species == self.species_id:
            return
        self.diameter_species = self.species_id
        self.ring_diameter_A = self.species_diameter(self.species_id)
        self.diameter_syncing = True
        try:
            self.ring_diameter_text.set(f"{self.ring_diameter_A:.15g}")
            self.ring_entry.state(["!invalid"])
        finally:
            self.diameter_syncing = False

    def ring_diameter_changed(self,*_):
        if self.diameter_syncing:
            return
        value = valid_ring_diameter(self.ring_diameter_text.get())
        self.ring_entry.state(["invalid"] if value is None else ["!invalid"])
        if value is not None and value != self.species_diameter(self.species_id):
            self.species_diameters[self.species_id] = value
            self.ring_diameter_A = value
            self.session_change()
        self.schedule()

    def open_gallery(self):
        if not self.project:
            self.status.set("Open a particle STAR before opening the gallery.")
            return
        if self.gallery is None:
            self.gallery = ParticleGallery(self)
        self.gallery.window.deiconify()
        self.gallery.window.lift()
        self.gallery.sync()

    def gallery_context(self,name):
        """Read a matched volume without switching the main viewer."""
        _,path = self.entries.get(("star",name),(None,None))
        if path is None:
            raise ValueError("No matched volume")
        v = self.volume if self.volume is not None and self.volume.path==path else Volume(path)
        result,transform,_,_,error = self.volume_transform(name,v)
        if transform is None:
            raise ValueError(error)
        origin = OriginShifts(self.project,self.star_sampling)
        return v,result,transform,origin

    def gallery_center(self,i,context):
        v,result,transform,origin = context
        name = self.project.by_id[i]
        xyz = transform.display(np.array([self.project.xyz[i]],dtype=float))
        if self.apply_origins.get() and origin.has_origins:
            voxel = valid_voxel(transform.voxel,result.coordinate,transform.factor,self.project.centered)
            xyz,_,_ = origin.corrected([i],xyz,name,voxel,
                    legacy_override=self.views.get(v.path,{}).get("legacy_origin_override"))
        return xyz[0]

    def draw_picks(self,ax,bx,cx,k,dims,w,h,ox,oy,sw):
        canvas = self.canvas
        ids,xyz = self.get_points()
        voxel = self.sampling.volume if self.sampling is not None else self.volume.voxel
        diameters = np.fromiter((self.species_diameter(self.project.classes[int(i)]) for i in ids),
                                dtype=float,count=len(ids))
        (_, _),calibrated = particle_ring_radii(self.ring_diameter_A,voxel,ax,bx,sw)
        distances = np.abs(xyz[:,cx]-k)
        sections = sphere_section_factors(diameters,voxel,cx,distances) if self.sphere_rings.get() else None
        if valid_ring_diameter(self.ring_diameter_text.get()) is None:
            self.ring_note.set(f"Invalid value — using {self.ring_diameter_A:g} Å")
        elif not calibrated or (self.sphere_rings.get() and sections is None):
            self.ring_note.set("Unknown sampling — slab preview; use Pixel size…")
        elif sections is not None:
            self.ring_note.set("3D sphere · follows slice and zoom")
        else:
            self.ring_note.set("Fixed rings · slab depth")
        try:
            depth = max(0,int(self.depth.get()))+0.50001
        except ValueError:
            depth = 1.50001
        if self.show_marks.get() and xyz.size:
            sel = (sections > 0 if sections is not None else distances <= depth) & np.all((xyz>=-.5)&(xyz<dims-.5),axis=1)
            indices = np.flatnonzero(sel)
            px = ox+(xyz[indices,ax]+.5)*sw
            py = oy+(xyz[indices,bx]+.5)*sw
            factors = sections[indices] if sections is not None else np.ones(len(indices))
            if calibrated:
                rxs = diameters[indices]*sw/(2*voxel[ax])*factors
                rys = diameters[indices]*sw/(2*voxel[bx])*factors
            else:
                rxs,rys = 6*factors,6*factors
            onscreen = (px>-rxs-4)&(px<w+rxs+4)&(py>-rys-4)&(py<h+rys+4)
            for i,x,y,dz,prx,pry in zip(ids[indices[onscreen]],px[onscreen],py[onscreen],
                                  distances[indices[onscreen]],rxs[onscreen],rys[onscreen]):
                i = int(i)
                c = self.project.classes[i]
                if not self.species_visible(c):
                    continue
                self.visible.append((i,x,y,dz))
                active = i == self.selected or i in self.batch_preview
                color = self.particle_color(i,active)
                # Both strokes use precisely the same bounding box for every
                # state. Selection changes color, never diameter.
                bbox = (x-prx,y-pry,x+prx,y+pry)
                dash = (4,3) if sections is None and dz>.5 else ()
                tags = ("overlay",f"particle:{i}") + (("selected-ring",) if active else ())
                halo_item = canvas.create_oval(*bbox,outline=PICK_HALO,width=PICK_HALO_WIDTH,
                                   dash=dash,tags=tags+("particle-halo",))
                ring_item = canvas.create_oval(*bbox,outline=color,width=PICK_LINE_WIDTH,
                                   dash=dash,tags=tags+("particle-ring",))
                self.ring_items[i] = (halo_item,ring_item)
                if self.review_enabled.get() and self.review_queue:
                    mark = self.review_queue.marks.get(i)
                    if mark:
                        dot_color = {"keep":TEAL,"reject":"#ff7688","unsure":GOLD}[mark]
                        canvas.create_oval(x+prx-2,y-pry-2,x+prx+3,y-pry+3,fill=dot_color,outline=PLOT,tags="overlay")
        canvas.tag_raise("selected-ring")
        # A low-profile viewer readout stays legible over either image contrast.
        label = f"{self.plane.get()}   /   {len(self.visible):,} visible   /   {self.zoom:.2g}× fit"
        hud = canvas.create_text(16,12,anchor="nw",fill=TEXT,text=label,font=(self.family,9,"bold"),tags="overlay")
        x1,y1,x2,y2 = canvas.bbox(hud)
        plate = canvas.create_rectangle(x1-7,y1-4,x2+7,y2+4,fill="#131d29",outline="#26374b",tags="overlay")
        canvas.tag_lower(plate,hud)
        canvas.tag_raise("lasso")

    def picked_xyz(self,event):
        if self.volume is None or self.scale <= 0:
            return None
        a,b,c = PLANES[self.plane.get()]
        x,y = self.offset
        pt = self.cross.copy()
        pt[a] = (event.x-x)/self.scale-.5
        pt[b] = (event.y-y)/self.scale-.5
        return pt if np.all((pt>=-.5)&(pt<self.volume.dims-.5)) else None

    def hover(self,event):
        xyz = self.picked_xyz(event)
        self.cursor.set("   ".join(f"{a} {v:.1f}" for a,v in zip("XYZ",xyz)) if xyz is not None else "")

    def pan_start(self,event):
        self.drag = (event.x,event.y,self.pan)
        return "break"

    def pan_move(self,event):
        if self.drag is not None:
            x,y,(px,py) = self.drag
            self.pan = (px+event.x-x,py+event.y-y)
            self.session_change()
            self.schedule()
        return "break"

    def wheel(self,event):
        if self.volume is None:
            return "break"
        direction = 1 if (getattr(event,"num",0)==4 or event.delta>0) else -1
        if event.state & 4:
            next_zoom = min(40,max(.25,self.zoom*1.25**direction))
            r = next_zoom/self.zoom
            x = event.x - self.canvas.winfo_width()/2
            y = event.y - self.canvas.winfo_height()/2
            self.pan = (x-(x-self.pan[0])*r,y-(y-self.pan[1])*r)
            self.zoom = next_zoom
            self.session_change()
            self.schedule()
        else:
            self.set_slice(int(self.slice_var.get())+direction*(5 if event.state & 1 else 1))
        return "break"

    def nearest(self,event):
        near = [(math.hypot(x-event.x,y-event.y),d,i)
                for i,x,y,d in getattr(self,"visible",[]) if math.hypot(x-event.x,y-event.y)<=12]
        return min(near)[2] if near else None

    def left_click(self,event):
        self.canvas.focus_set()
        self.draw_now()
        if event.state & 1:
            return self.pan_start(event)
        if self.batch_config is not None:
            return self.lasso_start(event)
        xyz = self.picked_xyz(event)
        if xyz is None:
            return
        if self.mode.get() == "Remove":
            self.remove(self.nearest(event))
            return
        if self.mode.get() == "Assign":
            self.assign(self.nearest(event))
            return
        if self.mode.get() == "Inspect":
            self.cross = xyz
            self.selected = self.nearest(event)
            if self.selected is not None and self.project:
                ids, centres = self.get_points()
                pt = centres[np.searchsorted(ids,self.selected)]
                self.cross = np.clip(pt,0,self.volume.dims-1)
                self.cross[PLANES[self.plane.get()][2]] = int(self.slice_var.get())
                label = self.project.species_label(self.project.classes[self.selected])
                self.status.set(f"{label} at " + ", ".join(f"{x:.1f}" for x in pt) + " voxels")
                if self.review_queue:
                    self.review_queue.current = self.selected
            self.refresh_review_summary()
            self.schedule()
            return
        if not self.project:
            self.status.set("Load a particle STAR before adding picks.")
            return
        if not self.species_visible(self.species_id):
            self.status.set("Active species is hidden. Show it before adding picks.")
            return
        if not self.transform:
            self.status.set(self.transform_error or "Check coordinate settings first.")
            return
        name,_ = self.entries[self.active]
        if not name:
            self.status.set("Use Match volume / set STAR name before adding to this volume.")
            return
        if self.project.has_refs and not getattr(self.project,"warned_refs",False):
            if not messagebox.askokcancel("Extracted particle table",
                "New picks have no extracted image, CTF or visibility data. Existing references will be preserved; new picks need extraction before refinement. Continue?",parent=self.root):
                return
            self.project.warned_refs = True
        xyz = np.clip(xyz,0,self.volume.dims-1)
        options = self.project.optics_for(name)
        optics = None
        if "rlnOpticsGroup" in self.project.ind and len(options)!=1:
            options_label = ", ".join(sorted(options)) or "not provided by this STAR"
            optics = simpledialog.askstring("Optics group",f"Enter the optics-group number for this pick.\nKnown groups: {options_label}",parent=self.root)
            if optics is None:
                return
            optics = optics.strip()
            if not optics.isdecimal() or int(optics)<1:
                messagebox.showerror("Invalid optics group","Enter a positive group number.",parent=self.root)
                return
        try:
            self.selected = self.project.add(name,self.transform.stored(xyz),optics,self.species_id)
        except ValueError as e:
            messagebox.showerror("Could not add pick",str(e),parent=self.root)
            return
        self.cross = xyz
        self.status.set(f"Added {self.project.species_label(self.species_id)} at "
                        + ", ".join(f"{x:.1f}" for x in xyz) + " voxels")
        self.changed()

    def right_click(self,event):
        if self.batch_config is not None:
            self.finish_batch_mode()
            self.status.set("Lasso canceled.")
            return
        self.draw_now()
        self.remove(self.nearest(event))

    def remove(self,i):
        if i is None or not self.project or self.active is None or not self.transform:
            return
        if self.project.by_id.get(i) != self.entries[self.active][0]:
            return
        if not self.species_visible(self.project.classes[i]):
            return
        self.project.remove(i)
        self.selected = None
        self.status.set("Removed pick. Ctrl+Z to undo.")
        self.changed()

    def assign(self,i):
        if i is None or not self.project or self.active is None or not self.transform:
            return
        if self.project.by_id.get(i) != self.entries[self.active][0]:
            return
        if not self.species_visible(self.project.classes[i]) or not self.species_visible(self.species_id):
            self.status.set("Show the source and target species before assigning.")
            return
        self.project.assign(i,self.species_id)
        self.selected = i
        self.status.set(f"Assigned pick to {self.project.species_label(self.species_id)}.")
        self.changed()

    def changed(self):
        if self.batch_config is not None and self.batch_preview:
            self.clear_batch_preview(repaint=False)
        self.refresh_species()
        self.point_cache = None
        self.visible = []
        self.refresh_list(redraw=False)
        self.refresh_review_summary()
        self.schedule()

    def undo(self):
        if self.project and self.project.undo_stack:
            self.project.undo()
            self.selected = None
            self.status.set("Undid last edit (across all tomograms).")
            self.changed()

    def redo(self):
        if self.project and self.project.redo_stack:
            self.project.redo()
            self.selected = None
            self.status.set("Redid last edit (across all tomograms).")
            self.changed()

    def session_change(self, force=False):
        if self.project and (force or self.session_path):
            self.session_dirty = True

    def toggle_details(self):
        self.session_change()
        self.schedule()

    def selected_centre(self):
        if self.selected is None or not self.volume or not self.transform:
            return None
        ids, centres = self.get_points()
        j = int(np.searchsorted(ids,self.selected))
        return centres[j] if j < len(ids) and ids[j] == self.selected else None

    def sync_details(self):
        centre = self.selected_centre() if self.detail_enabled.get() and self.mode.get()=="Inspect" else None
        if centre is not None:
            if not self.details.winfo_manager():
                self.details.pack(fill="y",side="right",before=self.canvas,padx=(5,0))
            self.details.update_view(self.volume,centre,invert=self.invert.get(),contrast=self.window.get())
        elif self.details.winfo_manager():
            self.details.pack_forget()
            self.details.update_view(None,None)

    def toggle_review_panel(self):
        if self.review_enabled.get():
            self.review_panel.pack(fill="x",before=self.viewport,pady=(0,5))
        else:
            self.review_panel.pack_forget()
        self.session_change()
        self.refresh_review_summary()
        self.schedule()

    def review_settings_changed(self):
        if hasattr(self,"review_panel"):
            self.session_change(force=bool(self.review_queue and self.review_queue.marks))
            self.refresh_review_summary()

    def review_scope(self):
        if self.review_panel.scope.get() == "All tomograms":
            return None
        return self.entries.get(self.active,(None,None))[0]

    def refresh_review_summary(self):
        if not self.review_queue or not self.review_enabled.get():
            return
        scope = self.review_scope()
        if scope is None and self.review_panel.scope.get() != "All tomograms":
            self.review_panel.set_summary("Choose a matched tomogram to begin review.")
            return
        q = self.review_queue
        c = q.counts(scope)
        text = f"{c['pending']:,} pending  /  {c['keep']:,} keep  /  {c['reject']:,} reject  /  {c['unsure']:,} unsure"
        if self.selected is not None and self.selected in self.project.rows:
            score = q.score_value(self.selected,self.review_panel.score.get())
            label = q.marks.get(self.selected,"pending").title()
            text += f"  |  Selected: {label}"
            if score is not None:
                text += f"  ({score:.6g})"
        self.review_panel.set_summary(text)

    def review_step(self,direction):
        if not self.review_queue or not self.volume and self.review_panel.scope.get() != "All tomograms":
            self.status.set("Open a STAR and tomogram folder to review picks.")
            return None
        scope = self.review_scope()
        if scope is None and self.review_panel.scope.get() != "All tomograms":
            self.status.set("Choose a matched tomogram to start review.")
            return None
        q = self.review_queue
        settings = self.review_panel.settings()
        eligible = {n for (n,p) in self.entries.values() if n and p}
        opted_cutoff = settings["cutoff"].strip() if settings["score"] != NO_SCORE else ""
        if self.batch_config is not None:
            self.finish_batch_mode()
        skipped = set()
        try:
            while True:
                i = q.step(direction,tomo=scope,score=settings["score"],cutoff=opted_cutoff or None,
                           pending_only=settings["pending_only"],eligible_tomos=eligible)
                if i is None or i in skipped or len(skipped)>=100:
                    message = "No reviewable picks remain for these settings."
                    if skipped:
                        message += " Some picks are outside or lack a readable reconstruction."
                    self.status.set(message)
                    return None
                if self.jump_to_particle(i):
                    self.refresh_review_summary()
                    return i
                skipped.add(i)
        except ValueError as exc:
            self.status.set(str(exc))
            return None

    def jump_to_particle(self,i):
        if not self.project or i not in self.project.rows:
            return False
        key = ("star",self.project.by_id[i])
        if key not in self.entries or not self.entries[key][1]:
            return False
        if key != self.active:
            self.remember()
            self.activate(key)
        if not self.volume or not self.transform:
            return False
        ids,centres = self.get_points()
        j = int(np.searchsorted(ids,i))
        if j >= len(ids) or ids[j] != i:
            return False
        pt = centres[j]
        if not np.all((pt>=-.5)&(pt<self.volume.dims-.5)):
            return False
        self.mode.set("Inspect")
        self.selected = i
        self.review_queue.current = i
        if self.only_species.get() and self.project.classes[i] != self.species_id:
            self.only_species.set(False)
        self.hidden_species.discard(self.project.classes[i])
        self.refresh_species_panel()
        self.show_marks.set(True)
        self.cross = np.clip(pt,0,self.volume.dims-1).copy()
        normal = PLANES[self.plane.get()][2]
        self.set_slice(round(float(self.cross[normal])))
        if self.zoom>1 or self.pan!=(0.,0.):
            self.pending_focus = self.cross.copy()
        self.session_change()
        self.status.set("Reviewing " + self.project.by_id[i] + "  |  " +
                        ", ".join(f"{n:.1f}" for n in pt) + " voxels")
        self.schedule()
        return True

    def review_mark(self,label):
        if not self.review_queue or self.selected is None or self.selected not in self.project.rows:
            self.status.set("Select a pick or use Next in the review queue first.")
            return False
        updated = self.review_queue.mark(self.selected,label)
        if updated:
            self.session_change(force=True)
            self.status.set(("Marked " + label) if label else "Review mark cleared.")
            self.refresh_review_summary()
            self.schedule()
        if updated and label and self.review_panel.advance.get():
            self.review_step(1)
        return updated

    def remove_rejected(self):
        if not self.review_queue:
            return
        scope = self.review_scope()
        if scope is None and self.review_panel.scope.get() != "All tomograms":
            self.status.set("Choose a matched tomogram or switch the review scope to All tomograms.")
            return
        ids = self.review_queue.rejected(scope)
        if not ids:
            self.status.set("No rejected picks in the selected review scope.")
            return
        scope_text = scope if scope else "all tomograms"
        if not messagebox.askyesno("Remove rejected picks",
                f"Remove {len(ids):,} rejected picks from {scope_text}? One Undo reverses this batch.",parent=self.root):
            return
        count = self.project.remove_many(ids)
        if self.selected not in self.project.rows:
            self.selected = None
        self.status.set(f"Removed {count:,} rejected picks. Ctrl+Z to undo.")
        self.changed()

    def set_tomo_reviewed(self):
        name = self.entries.get(self.active,(None,None))[0]
        if not self.project or not name:
            return
        if self.tomo_reviewed.get():
            self.reviewed_tomos.add(name)
        else:
            self.reviewed_tomos.discard(name)
        self.session_change(force=True)
        self.refresh_list()

    def particle_color(self,i,active=False):
        c = self.project.classes[i]
        return (PICK_SELECTED if active else self.species_color(c) if c
                else PICK_ADDED if i in self.project.add_ids else PICK_EXISTING)

    def tool_mode_changed(self,*_):
        if self.batch_config is not None:
            self.finish_batch_mode()
        self.schedule()

    def refresh_lasso_targets(self):
        # Store class IDs, not names: a rename preserves the destination,
        # whereas deletion of the class invalidates it.
        self.lasso_target_labels = {c:("Unassigned" if c==0 else
                                     f"{self.project.species_label(c)} [class {c}]")
                                    for c in self.species_menu} if self.project else {}
        if self.lasso_target_id not in self.lasso_target_labels:
            self.lasso_target_id=None
        self.lasso_target_box.configure(values=[LASSO_NO_TARGET,*self.lasso_target_labels.values()])
        self.lasso_target.set(self.lasso_target_labels.get(self.lasso_target_id,LASSO_NO_TARGET))
        self.update_lasso_target_state()

    def update_lasso_target_state(self):
        self.lasso_target_box.configure(state="readonly" if self.lasso_action.get()=="Assign" and self.project else "disabled")

    def lasso_target_changed(self,event=None):
        self.lasso_target_id=next((c for c,label in self.lasso_target_labels.items()
                                   if label==self.lasso_target.get()),None)
        self.lasso_options_changed()

    def current_lasso_config(self):
        def key(choices,var,default):
            return next((k for k,label in choices if label==var.get()),default)
        action=key(LASSO_ACTIONS,self.lasso_action,"remove")
        target=self.lasso_target_id if action=="assign" and self.lasso_target_id in self.lasso_target_labels else None
        return (key(LASSO_SCOPES,self.lasso_scope,"visible"),action,target,
                key(LASSO_SPECIES,self.lasso_species,"all"),self.species_id)

    def start_batch(self):
        if self.batch_config is not None:
            self.finish_batch_mode()
            self.status.set("Lasso closed.")
            return
        if not self.project or not self.volume or not self.transform or not self.entries.get(self.active,(None,None))[0]:
            self.status.set("Choose a matched tomogram before using the lasso.")
            return
        self.show_marks.set(True)
        self.update_lasso_target_state()
        self.batch_config = self.current_lasso_config()
        self.lasso_bar.pack(fill="x",before=self.viewport,pady=(0,5))
        self.lasso_btn.configure(text="Exit lasso",style="Accent.TButton")
        self.batch_hint()
        self.canvas.focus_set()
        self.status.set("Draw around ring centres. Enter applies the preview; Esc cancels.")
        self.schedule()

    def batch_hint(self):
        if self.batch_config is None:
            self.batch_text.set("")
            return
        _,action,target,species_scope,source = self.batch_config
        if action=="assign" and target is None:
            self.batch_text.set("Choose a destination species before drawing.")
        elif action=="assign" and (species_scope=="active" or self.only_species.get()) and target==source:
            self.batch_text.set("Source and destination are the same. Choose another destination.")
        elif action=="assign":
            label=self.project.species_label(target)
            self.batch_text.set(f"Assign to {label} · draw lasso" + (" · target hidden" if not self.species_visible(target) else ""))
        elif self.only_species.get() or self.hidden_species:
            self.batch_text.set("Draw lasso · hidden species protected")
        else:
            self.batch_text.set("Draw lasso · Enter applies · Esc cancels")

    def lasso_options_changed(self,event=None):
        self.update_lasso_target_state()
        self.session_change()
        if self.batch_config is not None:
            self.clear_batch_preview()
            self.batch_config = self.current_lasso_config()
            self.batch_hint()
            self.canvas.focus_set()

    def highlight_batch(self,ids):
        new = set(map(int,ids))
        changed = self.batch_preview.symmetric_difference(new)
        self.batch_preview = new
        # Recolor only changed ring items; never reload the image or rebuild all
        # overlays just to show a lasso preview.
        for i in changed:
            if i not in self.ring_items or i not in self.project.rows:
                continue
            halo,ring = self.ring_items[i]
            active = i==self.selected or i in new
            self.canvas.itemconfigure(ring,outline=self.particle_color(i,active))
            for item in (halo,ring):
                if active:
                    self.canvas.addtag_withtag("selected-ring",item)
                    self.canvas.tag_raise(item)
                else:
                    self.canvas.dtag(item,"selected-ring")
        self.canvas.tag_raise("lasso")

    def clear_batch_preview(self,repaint=True):
        self.lasso = None
        self.batch_preview_scene = None
        self.canvas.delete("lasso")
        if repaint:
            self.highlight_batch(())
        else:
            self.batch_preview.clear()
        self.lasso_apply_btn.state(["disabled"])
        self.lasso_clear_btn.state(["disabled"])
        self.batch_hint()

    def cancel_batch_preview(self):
        self.clear_batch_preview()
        self.canvas.focus_set()
        self.status.set("Lasso preview cleared; no picks changed.")

    def finish_batch_mode(self):
        if self.batch_config is None:
            return
        self.clear_batch_preview()
        self.batch_config = None
        self.lasso_bar.pack_forget()
        self.lasso_btn.configure(text="Lasso  L",style="Small.TButton")
        self.batch_text.set("")
        self.schedule()

    def scene_key(self):
        return (id(self.project),self.active,self.plane.get(),int(self.slice_var.get()),self.zoom,self.pan,
                self.offset,self.scale,self.canvas.winfo_width(),self.canvas.winfo_height(),
                self.only_species.get(),self.species_id,tuple(sorted(self.hidden_species)),self.apply_origins.get(),id(self.transform),
                self.depth.get(),self.show_marks.get(),self.sphere_rings.get(),self.default_species_diameter_A,
                tuple(sorted(self.species_diameters.items())),
                self.batch_config,self.project.mark if self.project else 0)

    def lasso_start(self,event):
        self.clear_batch_preview()
        self.batch_config = self.current_lasso_config()
        self.batch_hint()
        if self.batch_config[1]=="assign" and self.batch_config[2] is None:
            self.status.set("Choose a destination species before drawing.")
            return "break"
        self.lasso = (self.scene_key(),[(event.x,event.y)])
        return "break"

    def lasso_move(self,event):
        if self.lasso is None:
            return
        _,points = self.lasso
        if math.hypot(event.x-points[-1][0],event.y-points[-1][1]) < 3 or len(points)>=4000:
            return "break"
        pair = event.x,event.y
        self.canvas.create_line(*points[-1],*pair,fill=TEAL,width=2,tags="lasso")
        points.append(pair)
        return "break"

    def lasso_finish(self,event):
        if self.lasso is None or self.batch_config is None:
            return
        scene,polygon = self.lasso
        self.lasso = None
        if (event.x,event.y)!=polygon[-1]:
            polygon.append((event.x,event.y))
        self.draw_now()
        if scene != self.scene_key() or len(polygon)<3:
            self.clear_batch_preview()
            self.status.set("Lasso not applied. Keep the view still and draw a closed area.")
            return "break"
        scope,action,target,species_scope,source = self.batch_config
        if self.batch_config!=self.current_lasso_config() or (action=="assign" and target is None):
            self.clear_batch_preview()
            self.status.set("Lasso settings changed; draw again.")
            return "break"
        def eligible(i):
            c = self.project.classes[int(i)]
            return ((species_scope!="active" or c==source)
                    and self.species_visible(c)
                    and (action!="assign" or c!=target))
        viewport=(self.canvas.winfo_width(),self.canvas.winfo_height())
        if scope=="visible":
            # Use already rendered screen coordinates, not every particle in
            # the volume. This is exactly the same polygon inclusion rule.
            candidates=[(i,x,y) for i,x,y,_ in self.visible if eligible(i)]
            selected=screen_lasso_ids([c[0] for c in candidates],
                                      [(c[1],c[2]) for c in candidates],polygon,viewport)
        else:
            ids,xyz = self.get_points()
            mask = np.fromiter((eligible(i) for i in ids),dtype=bool,count=len(ids))
            ids,xyz = ids[mask],xyz[mask]
            try:
                depth = max(0,int(self.depth.get()))
            except ValueError:
                depth = 1
            selected = lasso_ids(ids,xyz,polygon,axes=PLANES[self.plane.get()],slice_index=int(self.slice_var.get()),
                                scope=scope,depth=depth,dims=self.volume.dims,offset=self.offset,scale=self.scale,
                                viewport=viewport)
        self.canvas.delete("lasso")
        if not len(selected):
            self.clear_batch_preview()
            self.batch_text.set("No matching picks · draw again")
            self.status.set("No picks would change inside the lasso.")
            return "break"
        self.canvas.create_line(*(v for pair in polygon+[polygon[0]] for v in pair),fill=TEAL,width=2,tags="lasso")
        self.highlight_batch(selected)
        self.batch_preview_scene = scene
        verb = "Remove" if action=="remove" else "Assign"
        self.lasso_apply_btn.configure(text=f"{verb} {len(selected):,}  ↵")
        self.lasso_apply_btn.state(["!disabled"])
        self.lasso_clear_btn.state(["!disabled"])
        hidden = len(self.batch_preview.difference(self.ring_items))
        destination = f" → {self.project.species_label(target)}" if action=="assign" else ""
        self.batch_text.set(f"{len(selected):,} selected{destination}" + (f" · {hidden:,} not rendered" if hidden else " · preview")
                            + (" · target hidden" if action=="assign" and not self.species_visible(target) else ""))
        self.status.set(f"{verb} preview only. Apply with Enter or click the button; Clear cancels.")
        self.canvas.focus_set()
        return "break"

    def apply_batch(self):
        if self.batch_config is None or not self.batch_preview:
            return
        self.draw_now()
        if not self.batch_preview or self.batch_preview_scene != self.scene_key() or self.batch_config!=self.current_lasso_config():
            self.clear_batch_preview()
            self.status.set("Lasso preview expired; draw again.")
            return
        _,action,target,_,_ = self.batch_config
        if action=="assign" and target not in self.lasso_target_labels:
            self.clear_batch_preview()
            self.status.set("Choose a valid destination species.")
            return
        selected = sorted(self.batch_preview)
        self.clear_batch_preview(repaint=False)
        count = (self.project.remove_many(selected) if action=="remove"
                 else self.project.assign_many(selected,target))
        if self.selected not in self.project.rows or not self.species_visible(self.project.classes[self.selected]):
            self.selected = None
        verb = "Removed" if action=="remove" else "Reassigned"
        destination = f" to {self.project.species_label(target)}" if action=="assign" else ""
        self.status.set(f"{verb} {count:,} picks{destination}. Ctrl+Z to undo; draw another lasso.")
        self.changed()
        self.batch_text.set(f"{verb} {count:,}{destination} · draw again")
        self.canvas.focus_set()
        return "break"

    def session_state(self):
        self.remember()
        views, mappings = {},{}
        def relative(path):
            if self.folder and path:
                try:
                    return path.relative_to(self.folder).as_posix()
                except ValueError:
                    pass
            return None
        for p,d in self.views.items():
            n = relative(p)
            if n:
                views[n] = d
        for name,path in self.overrides.items():
            n = relative(path)
            if n:
                mappings[name] = n
        active = None
        if self.active:
            active = list(self.active) if self.active[0]=="star" else ["file",relative(self.active[1])]
        return {"views":views,"mappings":mappings,"active":active,"selected":self.selected,
                "species":self.species_id,"only_species":self.only_species.get(),
                "hidden_species":sorted(c for c in self.hidden_species if c==0 or c in self.project.species),
                "species_colors":{str(c):v for c,v in self.species_colors.items() if c in self.project.species},
                "review_ui":self.review_panel.settings(),"review_panel":self.review_enabled.get(),
                "reviewed_tomograms":sorted(self.reviewed_tomos),"linked_views":self.detail_enabled.get(),
                "linked_thickness":self.details.thickness.get(),"apply_origins":self.apply_origins.get(),
                "contrast":self.window.get(),"invert":self.invert.get(),"markers":self.show_marks.get(),
                "depth":self.depth.get(),"image_slab":self.image_slab_radius(),"mode":self.mode.get(),
                "ring_diameter_A":self.default_species_diameter_A,"sphere_rings":self.sphere_rings.get(),
                "species_diameters_A":{str(k):v for k,v in self.species_diameters.items() if k==0 or k in self.project.species},
                "lasso_scope":self.lasso_scope.get(),"lasso_species":self.lasso_species.get(),"lasso_action":self.lasso_action.get(),
                "lasso_target_id":self.lasso_target_id}

    def save_session(self,ask=False):
        if not self.project:
            self.status.set("Open a STAR before saving a curation session.")
            return False
        path = self.session_path
        if ask or not path:
            path = filedialog.asksaveasfilename(parent=self.root,title="Save curation session",
                initialdir=str(self.project.path.parent),initialfile=Path(self.project.display_name).stem+".curation.json",
                defaultextension=".curation.json",filetypes=[("Curation sessions","*.json")])
        if not path:
            return False
        try:
            save_session(path,self.project,self.folder,reviews=self.review_queue.marks,state=self.session_state())
        except (OSError,ValueError) as exc:
            messagebox.showerror("Could not save session",str(exc),parent=self.root)
            return False
        self.session_path = Path(path)
        self.session_saved_mark = self.project.mark
        self.session_dirty = False
        self.status.set(f"Saved curation session {self.session_path.name}. No STAR was overwritten.")
        return True

    def open_session(self,path=None,*,source_override=None,folder_override=None):
        path = path or filedialog.askopenfilename(parent=self.root,title="Open curation session",
                              filetypes=[("Curation sessions","*.json")])
        if not path or not self.confirm_discard():
            return False
        try:
            source,folder = read_session_paths(path)
            if not source_override and not source.is_file():
                source_override = filedialog.askopenfilename(parent=self.root,title="Locate the original STAR",
                                                              filetypes=[("STAR files","*.star")])
                if not source_override:
                    return False
            if not folder_override and folder and not folder.is_dir():
                folder_override = filedialog.askdirectory(parent=self.root,title="Locate the tomogram folder")
                if not folder_override:
                    return False
            result = load_session(path,source_override=source_override,folder_override=folder_override)
            sampling = StarSampling(result.project.text)
        except (OSError,ValueError) as exc:
            messagebox.showerror("Could not open session",str(exc),parent=self.root)
            return False
        self.init_project(result.project,sampling)
        self.folder = result.folder
        self.review_queue.restore(result.reviews)
        d = result.state

        def mapping(key):
            value = d.get(key)
            return value if isinstance(value,dict) else {}

        def vector(value,n):
            if not isinstance(value,(list,tuple)) or len(value)!=n:
                return None
            try:
                a = np.array(value,dtype=float)
                return a if a.shape==(n,) and np.isfinite(a).all() else None
            except (TypeError,ValueError):
                return None

        def local_file(name):
            if not isinstance(name,str) or not name or not self.folder:
                return None
            p = (self.folder/name).resolve()
            return p if p.is_relative_to(self.folder) and p.is_file() and p.suffix.lower() in VOLUME_EXTENSIONS else None

        for filename,view in mapping("views").items():
            f = local_file(filename)
            if f is None or not isinstance(view,dict):
                continue
            dst = self.views.setdefault(f,{})
            for k,n in (("cross",3),("pan",2),("volume_override",3),("coordinate_override",3),
                        ("factor_override",3),("legacy_origin_override",3)):
                value = vector(view.get(k),n)
                if value is not None and (not k.endswith("_override") or np.all(value>0)):
                    dst[k] = tuple(value) if k=="pan" else value
            if isinstance(view.get("plane"),str) and view["plane"] in PLANES:
                dst["plane"] = view["plane"]
            zoom = view.get("zoom",1)
            if isinstance(zoom,(int,float)) and .25<=zoom<=40:
                dst["zoom"] = float(zoom)
            dst["base"] = 1 if view.get("base")==1 else 0
        used = set()
        for name,filename in mapping("mappings").items():
            f = local_file(filename)
            if f and f not in used and name.strip():
                self.project.names.add(name)
                self.overrides[name] = f
                used.add(f)
        marked = d.get("reviewed_tomograms",[])
        if isinstance(marked,list):
            self.reviewed_tomos = {x for x in marked if isinstance(x,str) and x in self.project.names}
        species = d.get("species",0)
        self.species_id = species if type(species) is int and species in self.project.species else 0
        self.refresh_species()
        self.only_species.set(d.get("only_species") is True)
        hidden=d.get("hidden_species",[])
        self.hidden_species={c for c in hidden if type(c) is int and c in self.species_menu} if isinstance(hidden,list) else set()
        self.species_colors={c:color for c in self.project.species
                             if isinstance((color:=mapping("species_colors").get(str(c))),str)
                             and len(color)==7 and color[0]=="#" and all(ch in "0123456789abcdefABCDEF" for ch in color[1:] )}
        self.refresh_species()
        self.review_panel.restore(mapping("review_ui"))
        self.review_enabled.set(d.get("review_panel") is True)
        self.toggle_review_panel()
        self.detail_enabled.set(d.get("linked_views") is not False)
        thickness = d.get("linked_thickness")
        if thickness in ("1","3","5","7",1,3,5,7):
            self.details.set_thickness(int(thickness))
        self.apply_origins.set(d.get("apply_origins") is not False)
        contrast = d.get("contrast")
        self.window.set(float(contrast) if isinstance(contrast,(int,float)) and .55<=contrast<=6 else 2.8)
        self.invert.set(d.get("invert") is True)
        self.show_marks.set(d.get("markers") is not False)
        depth = str(d.get("depth","1"))
        self.depth.set(depth if depth.isdecimal() and len(depth)<=3 and int(depth)<=100 else "1")
        radius = d.get("image_slab",0)
        self.image_slab.set(str(radius) if type(radius) is int and 0<=radius<=100 else "0")
        self.default_species_diameter_A = valid_ring_diameter(d.get("ring_diameter_A")) or DEFAULT_RING_DIAMETER_A
        self.species_diameters = {k:value for k in [0,*self.project.species]
                                  if (value:=valid_ring_diameter(mapping("species_diameters_A").get(str(k)))) is not None}
        self.sync_species_diameter(force=True)
        self.sphere_rings.set(d.get("sphere_rings") is not False)
        for var,choices,key in ((self.lasso_scope,LASSO_SCOPES,"lasso_scope"),
                                (self.lasso_species,LASSO_SPECIES,"lasso_species"),
                                (self.lasso_action,LASSO_ACTIONS,"lasso_action")):
            value = d.get(key)
            if key=="lasso_action" and value=="Assign to active":value="Assign"
            var.set(value if value in dict(choices).values() else choices[0][1])
        target=d.get("lasso_target_id",self.species_id if d.get("lasso_action")=="Assign to active" else None)
        self.lasso_target_id=target if type(target) is int and target in self.lasso_target_labels else None
        self.refresh_lasso_targets()
        mode = d.get("mode")
        self.mode.set(mode if mode in ("Inspect","Add","Remove","Assign") else "Inspect")
        entry = d.get("active")
        prefer = None
        if isinstance(entry,list) and len(entry)==2 and isinstance(entry[1],str):
            if entry[0]=="star":
                prefer = ("star",entry[1])
            elif entry[0]=="file" and (f := local_file(entry[1])):
                prefer = ("file",f)
        self.rebuild(prefer=prefer)
        i = d.get("selected")
        if type(i) is int and i in self.project.rows and self.project.by_id[i]==self.entries.get(self.active,(None,None))[0]:
            self.selected = self.review_queue.current = i
            self.refresh_review_summary()
        self.session_path = Path(path)
        self.session_saved_mark = self.project.mark
        self.session_dirty = False
        self.status.set(f"Resumed curation session {self.session_path.name}.")
        self.schedule()
        return True

    def save(self,ask=False):
        if not self.project:
            self.status.set("No STAR loaded.")
            return False
        path = self.last_output
        if ask or path is None:
            p = self.project.path
            path = filedialog.asksaveasfilename(parent=self.root,title="Save curated STAR as",
                   initialdir=p.parent,initialfile=Path(self.project.display_name).stem+"_curated.star",defaultextension=".star",
                   filetypes=[("STAR files","*.star")])
        if not path:
            return False
        try:
            self.project.save(path)
        except (OSError,ValueError) as e:
            messagebox.showerror("Could not save STAR",str(e),parent=self.root)
            return False
        self.last_output = path
        self.session_change()
        self.status.set(f"Saved {Path(path).name} | {len(self.project.rows):,} particles across all tomograms")
        self.summary()
        return True

    def keys(self,event):
        if (isinstance(event.widget,(ttk.Entry,ttk.Spinbox,ttk.Combobox,ttk.Treeview))
                or event.state & 4):
            return
        k = event.keysym.lower()
        if k in {"f1","f2","f3","f4","f5","f6","f7","f8","f9"}:
            index=int(k[1:])-1
            if index<len(self.species_menu):self.activate_species(self.species_menu[index])
            return "break"
        if self.batch_config is not None:
            if k=="escape":
                if self.batch_preview or self.lasso is not None:
                    self.cancel_batch_preview()
                else:
                    self.finish_batch_mode()
                    self.status.set("Lasso closed.")
                return "break"
            if k in {"return","kp_enter"}:
                self.apply_batch()
                return "break"
            if k not in {"l","i","a","d","c","up","down","prior","next","1","2","3","f"}:
                return "break"
        if k in {"bracketleft","bracketright","k","r","u"} and self.review_enabled.get():
            if k in {"bracketleft","bracketright"}:
                self.review_step(-1 if k=="bracketleft" else 1)
            else:
                self.review_mark({"k":"keep","r":"reject","u":"unsure"}[k])
            return "break"
        if k=="l":
            self.start_batch()
            return "break"
        modes = {"i":"Inspect","a":"Add","d":"Remove","c":"Assign"}
        if k in modes:
            self.mode.set(modes[k])
        elif k in {"delete","backspace"}:
            self.remove(self.selected)
        elif k in {"up","down","prior","next"}:
            self.set_slice(int(self.slice_var.get()) + {"up":1,"down":-1,"prior":10,"next":-10}[k])
        elif k in {"1","2","3"}:
            self.plane.set(list(PLANES)[int(k)-1])
            self.change_plane()
        elif k == "f":
            self.fit()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--star",type=Path,help="Initial STAR file")
    parser.add_argument("--tomograms",type=Path,help="Initial folder with MRC volumes")
    args = parser.parse_args()
    root = tk.Tk()
    app = App(root)
    if args.star:
        app.open_star(args.star)
    if args.tomograms:
        app.open_folder(args.tomograms)
    root.mainloop()


if __name__ == "__main__":
    main()
