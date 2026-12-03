"""Small, linked orthogonal inspection crops for the selected particle."""

from dataclasses import dataclass
import math
import tkinter as tk
from tkinter import ttk

import numpy as np
from PIL import Image, ImageTk


DETAIL_PLANES = {"XY": (0, 1, 2), "XZ": (0, 2, 1), "YZ": (1, 2, 0)}
THICKNESSES = (1, 3, 5, 7)
PLOT = "#0b1017"
DIM = "#a8b7ca"
TEAL = "#63dfc9"
EDGE = "#304054"
CROP_SIDE = 49
PREVIEW_SIDE = 120


@dataclass(frozen=True)
class Slab:
    values: np.ndarray
    cross: tuple[float, float]
    index: int
    count: int


def crop_slab(data, xyz, plane, thickness=1, side=CROP_SIDE):
    """Return one square mean slab from ZYX data, with NaN outside its bounds.

    The normal to the slice uses the nearest voxel to the selected coordinate.
    In-plane the fractional position is preserved in `cross`, in crop pixels.
    Only the intersecting cropped block is read, including for strided memmaps.
    """
    if thickness not in THICKNESSES:
        raise ValueError("Thickness must be 1, 3, 5, or 7.")
    if side < 3 or side % 2 == 0:
        raise ValueError("Crop side must be odd and at least 3.")
    point = np.asarray(xyz, dtype=float)
    dims = np.asarray(data.shape[::-1], dtype=int)
    if point.shape != (3,) or not np.isfinite(point).all():
        raise ValueError("An inspection centre must have three finite coordinates.")
    if np.any(point < -.5) or np.any(point >= dims - .5):
        raise ValueError("Inspection centre is outside the volume.")
    a, b, normal = DETAIL_PLANES[plane]
    centres = np.floor(point + .5).astype(int)
    start_a, start_b = centres[a] - side // 2, centres[b] - side // 2
    normal_start = max(0, centres[normal] - thickness // 2)
    normal_end = min(dims[normal], centres[normal] + thickness // 2 + 1)
    a0, a1 = max(0, start_a), min(dims[a], start_a + side)
    b0, b1 = max(0, start_b), min(dims[b], start_b + side)
    ranges = [None] * 3
    ranges[2-a], ranges[2-b], ranges[2-normal] = (
        slice(a0, a1), slice(b0, b1), slice(normal_start, normal_end))
    block = np.asarray(data[tuple(ranges)], dtype=np.float32)
    axis = 2 - normal
    finite = np.isfinite(block)
    n = np.count_nonzero(finite, axis=axis)
    total = np.sum(block, axis=axis, where=finite, dtype=np.float32)
    mean = np.divide(total, n, out=np.full(total.shape, np.nan, np.float32), where=n != 0)
    padded = np.full((side, side), np.nan, dtype=np.float32)
    padded[b0-start_b:b1-start_b, a0-start_a:a1-start_a] = mean
    return Slab(padded, (float(point[a]-start_a), float(point[b]-start_b)),
                int(centres[normal]), int(normal_end - normal_start))


def slab_image(slab, invert=False, contrast=2.8, size=PREVIEW_SIDE):
    """Convert a slab to an image centred on the fractional in-plane position."""
    values = slab.values
    valid = np.isfinite(values)
    sample = values[valid]
    if sample.size:
        centre = float(np.median(sample))
        spread = float(np.median(np.abs(sample-centre))) * 1.4826
        if spread < 1e-10:
            spread = float(np.std(sample))
        spread = max(spread * max(float(contrast), .01), 1e-8)
        out = np.clip((sample-centre+spread) * (127.5/spread), 0, 255).astype(np.uint8)
        if invert:
            out = 255 - out
    else:
        out = np.empty(0, dtype=np.uint8)
    gray = np.full(values.shape, 12, dtype=np.uint8)
    gray[valid] = out
    ratio = values.shape[0] / size
    x, y = slab.cross
    # Pixel centres in the Pillow transform are offset by half a pixel.
    return Image.fromarray(gray).transform(
        (size,size), Image.Transform.AFFINE,
        (ratio, 0, x+.5-size*ratio/2, 0, ratio, y+.5-size*ratio/2),
        resample=Image.Resampling.BILINEAR, fillcolor=12)


class DetailViews(ttk.Frame):
    """Three linked previews. Updating an unchanged selection is a no-op."""

    def __init__(self, parent, *, stacked=False):
        super().__init__(parent, style="Card.TFrame", padding=(8, 4))
        self.stacked = stacked
        self._rasters = {}
        self._thumbs = {}
        if stacked:
            self.configure(width=175)
            self.pack_propagate(False)
        self.thickness = tk.StringVar(self, value="1")
        self.thickness.trace_add("write", self._redraw)
        self.coordinates = tk.StringVar(self, value="Select a pick or a point in Inspect mode")
        self._selection = (None, None)
        self._display = (False, 2.8)
        self._slab_key = self._image_key = None
        self._slabs = {}
        self._photos = {}
        self._panes = {}

        header = ttk.Frame(self, style="Card.TFrame")
        header.pack(fill="x", pady=(0, 3))
        ttk.Label(header, text="LINKED VIEWS", style="CardEyebrow.TLabel").pack(
            side="top" if stacked else "left",anchor="w")
        ttk.Label(header, textvariable=self.coordinates, style="CardDim.TLabel").pack(
            side="top" if stacked else "left",padx=(0 if stacked else 8),anchor="w")
        controls = ttk.Frame(header,style="Card.TFrame") if stacked else header
        if stacked:
            controls.pack(fill="x")
        ttk.Label(controls,text="slices",style="CardDim.TLabel").pack(side="right")
        ttk.Combobox(controls,textvariable=self.thickness,width=3,state="readonly",
                     values=THICKNESSES).pack(side="right",padx=(3,4))
        ttk.Label(controls,text="Average",style="Card.TLabel").pack(side="right")

        rows = ttk.Frame(self,style="Card.TFrame")
        rows.pack(fill="both" if stacked else "x",expand=stacked)
        for col,plane in enumerate(DETAIL_PLANES):
            pane = tk.Canvas(rows,width=1 if stacked else PREVIEW_SIDE+38,height=1 if stacked else PREVIEW_SIDE,
                             bg=PLOT,highlightbackground=EDGE,highlightthickness=1)
            if stacked:
                rows.columnconfigure(0,weight=1)
                rows.rowconfigure(col,weight=1,uniform="detail")
                pane.grid(row=col,column=0,pady=(0 if col==0 else 3,0),sticky="nsew")
            else:
                rows.columnconfigure(col,weight=1,uniform="detail")
                pane.grid(row=0,column=col,padx=(0 if col==0 else 4,0),sticky="ew")
            pane.bind("<Configure>",lambda _,name=plane:self._paint(name))
            self._panes[plane] = pane

    def set_thickness(self, value):
        try:
            n = int(value)
            if n not in THICKNESSES:
                raise ValueError
        except (ValueError, TypeError, OverflowError):
            n = 1
        self.thickness.set(str(n))

    def update_view(self, volume, xyz, *, invert=False, contrast=2.8):
        if volume is None or xyz is None:
            selection = None, None
        else:
            point = np.asarray(xyz, dtype=float)
            dims = np.asarray(volume.data.shape[::-1])
            inside = (point.shape == (3,) and np.isfinite(point).all() and
                      np.all(point >= -.5) and np.all(point < dims - .5))
            selection = (volume, tuple(float(a) for a in point)) if inside else (volume, None)
        self._selection = selection
        self._display = bool(invert), float(contrast)
        self._redraw()

    def _redraw(self, *_):
        volume, point = self._selection
        value = self.thickness.get()
        n = int(value) if value in ("1", "3", "5", "7") else 1
        key = (id(volume), point, n)
        image_key = (key,self._display)
        if image_key == self._image_key:
            return
        if key != self._slab_key:
            if point is None:
                self._slabs = {}
                prompt = "Select a pick or a point in Inspect mode"
            else:
                self._slabs = {plane: crop_slab(volume.data, point, plane, n)
                               for plane in DETAIL_PLANES}
                prompt = (" " if self.stacked else "  ").join(f"{axis} {i:.1f}" for axis,i in zip("XYZ",point))
            self.coordinates.set(prompt)
            self._slab_key = key
        self._thumbs.clear()
        self._rasters = {plane:slab_image(slab,*self._display) for plane,slab in self._slabs.items()}
        self._photos = {plane:ImageTk.PhotoImage(image,master=self._panes[plane])
                        for plane,image in self._rasters.items()}
        self._image_key = image_key
        for plane in self._panes:
            self._paint(plane)

    def _paint(self, name):
        pane = self._panes[name]
        pane.delete("all")
        width, height = pane.winfo_width(), pane.winfo_height()
        if width < 3 or height < 3:
            return
        x, y = width/2, height/2
        if name in self._photos:
            photo = self._photos[name]
            size = max(1,min(PREVIEW_SIDE,width-4,height-4))
            if self.stacked and size < PREVIEW_SIDE:
                cached = self._thumbs.get(name)
                if cached is None or cached[0]!=size:
                    photo = ImageTk.PhotoImage(self._rasters[name].resize((size,size),Image.Resampling.BILINEAR),
                                               master=pane)
                    self._thumbs[name] = (size,photo)
                else:
                    photo = cached[1]
            pane.create_image(x,y,image=photo)
            for dx,dy in ((1,0),(-1,0),(0,1),(0,-1)):
                pane.create_line(x+dx*4,y+dy*4,x+dx*12,y+dy*12,fill=TEAL)
            slab = self._slabs[name]
            normal = "XYZ"[DETAIL_PLANES[name][2]]
            suffix = f"  ({slab.count} used)" if slab.count < self._slab_key[2] else ""
            note = f"{name}  |  {normal} {slab.index}{suffix}"
        else:
            pane.create_text(x,y,text="No point selected",fill=DIM)
            note = name
        badge = pane.create_text(7,6,text=note,fill=DIM,anchor="nw")
        x0,y0,x1,y1 = pane.bbox(badge)
        plate = pane.create_rectangle(x0-3,y0-2,x1+3,y1+2,outline=EDGE,fill=PLOT)
        pane.tag_lower(plate,badge)
