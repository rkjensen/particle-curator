"""Particle Curator desktop application. Run: python particle_curator.py"""
from collections import OrderedDict
from pathlib import Path
import argparse
import math
import tkinter as tk
from tkinter import filedialog, font, messagebox, simpledialog, ttk

import numpy as np
from PIL import Image, ImageTk
from model import StarProject, Transform, Volume, VOLUME_EXTENSIONS, match_volumes, stem
from sampling import StarSampling
from origins import OriginShifts, valid_voxel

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
SPECIES_COLORS = ("#81caff","#ffd36c","#f690ef","#a5ec79","#ffa176","#b5a8ff","#77e5d7","#ff87a3")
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


class SamplingDialog(simpledialog.Dialog):
    def __init__(self,parent,settings,result,centered,legacy_origins=False):
        self.settings,self.sampling,self.centered = settings,result,centered
        self.legacy_origins = legacy_origins
        super().__init__(parent,title="Pixel size and coordinates")

    def body(self,master):
        master.configure(bg=BG,padx=12,pady=8)
        self.configure(bg=BG)
        d,s = self.settings,self.sampling
        rows = [("Volume voxel size (Å)",s.volume,s.volume_source,"volume_override")]
        if not self.centered:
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
        if not self.centered:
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
            if not self.centered:
                result["base"] = int(self.base.get())
        except ValueError:
            messagebox.showerror("Invalid sampling","Enter a positive number or three positive numbers.",parent=self)
            return False
        self.result = result
        return True


class App:
    def __init__(self, root):
        self.root = root
        root.title("Particle Curator")
        root.geometry("1320x840")
        root.minsize(980, 670)
        root.configure(bg=BG)
        self.project = self.folder = self.active = self.volume = self.transform = None
        self.star_sampling = self.sampling = self.origin_model = None
        self.apply_origins = tk.BooleanVar(value=True)
        self.origin_warning = tk.StringVar(value="")
        self.species_id = 0
        self.species_choice = tk.StringVar(value="Unassigned")
        self.only_species = tk.BooleanVar(value=False)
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
        root.protocol("WM_DELETE_WINDOW", self.close)
        for key, action in {"<Control-s>": self.save, "<Control-Shift-S>": lambda:self.save(True),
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
        ttk.Button(header,text="Open STAR...",command=self.open_star).pack(side="left",padx=3)
        ttk.Button(header,text="Tomogram folder...",command=self.open_folder).pack(side="left",padx=3)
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
        project_panel = ttk.Frame(side,style="Card.TFrame")
        # Give the search and matching controls priority when the window is short.
        project_panel.pack(fill="x",before=listbox,side="bottom")
        ttk.Separator(project_panel).pack(fill="x",pady=(8,7))
        ttk.Label(project_panel,text="PROJECT",style="CardEyebrow.TLabel").pack(anchor="w")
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
        self.species_dot = self.species_icon.create_oval(5,6,13,14,outline="",fill=TEAL)
        ttk.Label(species_bar,text="Active species",style="Card.TLabel").pack(side="left")
        self.species_box = ttk.Combobox(species_bar,textvariable=self.species_choice,
                                       values=("Unassigned",),width=16,state="readonly")
        self.species_box.pack(side="left",padx=5)
        self.species_box.bind("<<ComboboxSelected>>",self.select_species)
        ttk.Button(species_bar,text="New...",style="Small.TButton",command=self.new_species).pack(side="left",padx=2)
        ttk.Button(species_bar,text="Rename...",style="Small.TButton",command=lambda:self.new_species(True)).pack(side="left",padx=2)
        ttk.Checkbutton(species_bar,text="Show only active",variable=self.only_species,
                        command=self.filter_species).pack(side="left",padx=(8,0))
        self.origin_toggle = ttk.Checkbutton(species_bar,text="Apply shifts",variable=self.apply_origins,
                                             command=self.toggle_origins)
        self.origin_toggle.pack(side="right",padx=(4,0))
        self.origin_toggle.state(["disabled"])
        self.canvas = tk.Canvas(view,bg=PLOT,highlightthickness=0,cursor="crosshair",takefocus=True)
        self.canvas.pack(fill="both",expand=True)
        self.base_image = self.canvas.create_image(0,0,anchor="nw")
        self.canvas.bind("<Configure>",lambda e:self.schedule())
        self.canvas.bind("<Button-1>",self.left_click)
        self.canvas.bind("<Button-3>",self.right_click)
        for button in (2,):
            self.canvas.bind(f"<Button-{button}>",self.pan_start)
            self.canvas.bind(f"<B{button}-Motion>",self.pan_move)
        self.canvas.bind("<Shift-Button-1>",self.pan_start)
        self.canvas.bind("<Shift-B1-Motion>",self.pan_move)
        self.canvas.bind("<Motion>",self.hover)
        for sequence in ("<MouseWheel>","<Button-4>","<Button-5>"):
            self.canvas.bind(sequence,self.wheel)
        nav = ttk.Frame(view,style="Card.TFrame",padding=(8,5))
        nav.pack(fill="x",pady=(2,1))
        ttk.Label(nav,text="PLANE",style="CardEyebrow.TLabel").pack(side="left",padx=(0,6))
        for plane in PLANES:
            ttk.Radiobutton(nav,text=plane,variable=self.plane,value=plane,style="Tool.TRadiobutton",
                            command=self.change_plane).pack(side="left",padx=(0,3))
        self.slider = ttk.Scale(nav,from_=0,to=1,variable=self.slice_var,command=self.slide)
        self.slider.pack(side="left",fill="x",expand=True,padx=(12,5))
        self.slice_label = ttk.Label(nav,textvariable=self.slice_text,width=12,anchor="e",style="Card.TLabel")
        self.slice_label.pack(side="right")
        settings = ttk.Frame(view,style="Card.TFrame",padding=(8,5))
        settings.pack(fill="x")
        ttk.Checkbutton(settings,text="Particles",variable=self.show_marks,command=self.schedule).pack(side="left")
        ttk.Label(settings,text="Depth ±",style="CardDim.TLabel").pack(side="left",padx=(10,2))
        depth = ttk.Spinbox(settings,from_=0,to=100,width=3,textvariable=self.depth,command=self.schedule)
        depth.pack(side="left")
        self.depth.trace_add("write",lambda *a:self.schedule())
        ttk.Label(settings,text="voxels",style="CardDim.TLabel").pack(side="left",padx=(3,10))
        ttk.Label(settings,text="Contrast",style="CardDim.TLabel").pack(side="left")
        ttk.Scale(settings,from_=.55,to=6,variable=self.window,length=95,
                  command=lambda v:self.schedule()).pack(side="left",padx=6)
        ttk.Checkbutton(settings,text="Invert",variable=self.invert,command=self.schedule).pack(side="left")
        ttk.Label(settings,textvariable=self.cursor,style="CardDim.TLabel").pack(side="right")
        foot = ttk.Frame(self.root,padding=(16,0,16,10))
        foot.pack(fill="x",side="bottom",before=body)
        ttk.Label(foot,text="Scroll: slice  /  Ctrl+scroll: zoom  /  Shift+drag: pan",
                  style="Dim.TLabel").pack(side="right",padx=(10,0))
        ttk.Label(foot,textvariable=self.status,style="Dim.TLabel").pack(side="left",fill="x",expand=True)
        self.summary()

    def confirm_discard(self):
        if not self.project or not self.project.dirty:
            return True
        ans = messagebox.askyesnocancel("Unsaved particle edits","Save your edits before continuing?",parent=self.root)
        if ans:
            return self.save()
        return ans is False

    def close(self):
        if self.confirm_discard():
            self.root.destroy()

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
        self.project,self.star_sampling = project,sampling
        self.origin_model = OriginShifts(project,sampling)
        self.apply_origins.set(True)
        self.origin_toggle.state(["!disabled"] if self.origin_model.has_origins else ["disabled"])
        self.species_id = 0
        self.only_species.set(False)
        self.refresh_species()
        self.last_output = None
        self.overrides, self.views = {}, {}
        self.active = None
        self.rebuild()
        self.status.set(f"Loaded {self.project.path.name} | {len(self.project.rows):,} particles")

    def open_folder(self, path=None):
        path = path or filedialog.askdirectory(parent=self.root,title="Select tomogram folder")
        if not path:
            return
        self.remember()
        self.folder = Path(path).resolve()
        self.active = None
        self.rebuild()

    def rebuild(self, prefer=None):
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
        self.save_state.set(("UNSAVED" if p.dirty else "STAR LOADED") if p else "NO PROJECT")
        if not self.project:
            self.info.set(f"No STAR loaded  |  {len(self.files):,} volumes" if hasattr(self,"files") else "No STAR loaded")
            return
        p = self.project
        missing = sum(not bool(path) for name,path in self.entries.values() if name)
        self.info.set(f"{p.path.name}\n{len(p.rows):,} picks  |  {len(p.add_ids):,} added  |  "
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
                self.activate(key)

    def remember(self):
        if self.active not in self.entries or self.volume is None:
            return
        n,p = self.entries[self.active]
        d = self.views.setdefault(p,{})
        d.update(cross=self.cross.copy(),plane=self.plane.get(),zoom=self.zoom,pan=self.pan)

    def activate(self,key):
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
                    self.cross = d.get("cross",self.volume.dims//2).copy()
                    self.plane.set(d.get("plane","XY"))
                    self.pan = d.get("pan",(0.,0.))
                    self.zoom = d.get("zoom",1.)
                    self.set_slider()
                    self.set_transform()
            else:
                self.coord.set("No matched volume. Choose Match volume to link the correct reconstruction.")
        self.schedule()

    def set_transform(self):
        if self.volume is None or self.project is None:
            return
        d = self.views[self.volume.path]
        self.point_cache = None
        v = self.volume
        xy = " × ".join(str(int(x)) for x in v.dims)
        name,_ = self.entries[self.active]
        self.sampling = result = self.star_sampling.resolve(
            name, v.voxel, self.project.optics_for(name) if name else (),
            volume_override=d.get("volume_override"),coordinate_override=d.get("coordinate_override"))
        self.transform_error = ""
        self.transform = None
        try:
            manual_ratio = d.get("factor_override")
            factor = result.factor if manual_ratio is None else manual_ratio
            self.transform = Transform(self.project.centered,v.dims,result.volume,factor,d.get("base",0))
        except ValueError as e:
            self.transform_error = str(e)
        if self.project.centered:
            mode = "RELION centered Å"
        else:
            mode = f"RELION XYZ px  |  {format_xyz(factor)} STAR px/voxel"
            if manual_ratio is not None:
                mode += " (manual)"
            mode += f"  |  index base {d.get('base',0)}"
        self.coord.set(f"{xy} voxels  |  {mode}")
        detail = f"Volume: {format_xyz(result.volume)} Å/voxel ({result.volume_source})"
        if result.coordinate is not None:
            detail += f"  |  STAR: {format_xyz(result.coordinate)} Å/px ({result.coordinate_source})"
        warnings = result.warnings
        if self.project.centered or manual_ratio is not None:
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
        self.rebuild(prefer=("star",name))
        self.status.set(f"Matched {name} to {path.name}")

    def coordinates(self):
        if not (self.volume and self.project and self.sampling):
            return
        d = self.views[self.volume.path]
        dialog = SamplingDialog(self.root,d,self.sampling,self.project.centered,
                                self.origin_model.has_legacy)
        if dialog.result is None:
            return
        d.update(dialog.result)
        self.set_transform()
        self.schedule()

    def toggle_origins(self):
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

    def refresh_species(self):
        species = self.project.species if self.project else {}
        self.species_menu = [0,*sorted(species)]
        labels = ["Unassigned",*(f"{species[c]}  [class {c}]" for c in sorted(species))]
        if self.species_id not in self.species_menu:
            self.species_id = 0
        self.species_box.configure(values=labels)
        self.species_box.current(self.species_menu.index(self.species_id))
        self.update_species_dot()

    def update_species_dot(self):
        c = self.species_id
        self.species_icon.itemconfigure(self.species_dot,fill=SPECIES_COLORS[(c-1)%len(SPECIES_COLORS)] if c else TEAL)

    def select_species(self,event=None):
        index = self.species_box.current()
        if index >= 0:
            self.species_id = self.species_menu[index]
            self.update_species_dot()
            self.filter_species()

    def filter_species(self):
        if self.only_species.get():
            self.selected = None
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
        self.cross[axis] = k
        self.slice_var.set(k)
        self.schedule()

    def fit(self):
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

    def draw(self):
        self.pending = None
        canvas = self.canvas
        canvas.delete("overlay")
        self.visible = []
        w,h = canvas.winfo_width(),canvas.winfo_height()
        if w < 5 or h < 5:
            return
        if self.volume is None:
            self.slice_text.set("")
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
        ox = (w-dims[ax]*sw)/2 + self.pan[0]
        oy = (h-dims[bx]*sw)/2 + self.pan[1]
        self.scale,self.offset = sw,(ox,oy)
        params = (cx,k,self.invert.get(),self.window.get())
        viewport_key = (params,w,h,sw,ox,oy)
        if viewport_key != self.viewport_key:
            self.draw_image(vol,params,viewport_key)
        self.draw_picks(ax,bx,cx,k,dims,w,h,ox,oy,sw)

    def draw_image(self,vol,params,viewport_key):
        im = self.gray_cache.get(params)
        if im is None:
            cx,k,invert,contrast = params
            src = vol.plane(cx,k)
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

    def draw_picks(self,ax,bx,cx,k,dims,w,h,ox,oy,sw):
        canvas = self.canvas
        ids,xyz = self.get_points()
        try:
            depth = max(0,int(self.depth.get()))+0.50001
        except ValueError:
            depth = 1.50001
        if self.show_marks.get() and xyz.size:
            sel = (np.abs(xyz[:,cx]-k) <= depth) & np.all((xyz>=-.5)&(xyz<dims-.5),axis=1)
            indices = np.flatnonzero(sel)
            px = ox+(xyz[indices,ax]+.5)*sw
            py = oy+(xyz[indices,bx]+.5)*sw
            onscreen = (px>-14)&(px<w+14)&(py>-14)&(py<h+14)
            selected_species = self.species_id if self.only_species.get() else None
            for i,x,y,dz in zip(ids[indices[onscreen]],px[onscreen],py[onscreen],
                                  np.abs(xyz[indices[onscreen],cx]-k)):
                i = int(i)
                c = self.project.classes[i]
                if selected_species is not None and c != selected_species:
                    continue
                self.visible.append((i,x,y,dz))
                active = i == self.selected
                added = i in self.project.add_ids
                r = 9 if active else 6
                color = GOLD if active else SPECIES_COLORS[(c-1)%len(SPECIES_COLORS)] if c else PINK if added else TEAL
                canvas.create_oval(x-r,y-r,x+r,y+r,outline=color,width=2 if active else 1,
                                   dash=(2,2) if dz>.5 else (),tags="overlay")
        # A low-profile viewer readout stays legible over either image contrast.
        label = f"{self.plane.get()}   /   {len(self.visible):,} visible   /   {self.zoom:.2g}× fit"
        hud = canvas.create_text(16,12,anchor="nw",fill=TEXT,text=label,font=(self.family,9,"bold"),tags="overlay")
        x1,y1,x2,y2 = canvas.bbox(hud)
        plate = canvas.create_rectangle(x1-7,y1-4,x2+7,y2+4,fill="#131d29",outline="#26374b",tags="overlay")
        canvas.tag_lower(plate,hud)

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
            self.schedule()
            return
        if not self.project:
            self.status.set("Load a particle STAR before adding picks.")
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
        self.draw_now()
        self.remove(self.nearest(event))

    def remove(self,i):
        if i is None or not self.project or self.active is None or not self.transform:
            return
        if self.project.by_id.get(i) != self.entries[self.active][0]:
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
        self.project.assign(i,self.species_id)
        self.selected = i
        self.status.set(f"Assigned pick to {self.project.species_label(self.species_id)}.")
        self.changed()

    def changed(self):
        self.refresh_species()
        self.point_cache = None
        self.visible = []
        self.refresh_list(redraw=False)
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

    def save(self,ask=False):
        if not self.project:
            self.status.set("No STAR loaded.")
            return False
        path = self.last_output
        if ask or path is None:
            p = self.project.path
            path = filedialog.asksaveasfilename(parent=self.root,title="Save curated STAR as",
                   initialdir=p.parent,initialfile=p.stem+"_curated.star",defaultextension=".star",
                   filetypes=[("STAR files","*.star")])
        if not path:
            return False
        try:
            self.project.save(path)
        except (OSError,ValueError) as e:
            messagebox.showerror("Could not save STAR",str(e),parent=self.root)
            return False
        self.last_output = path
        self.status.set(f"Saved {Path(path).name} | {len(self.project.rows):,} particles across all tomograms")
        self.summary()
        return True

    def keys(self,event):
        if (isinstance(event.widget,(ttk.Entry,ttk.Spinbox,ttk.Combobox,ttk.Treeview))
                or event.state & 4):
            return
        k = event.keysym.lower()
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
