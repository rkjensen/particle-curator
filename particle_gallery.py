"""Optional paginated particle gallery. Reads only thumbnail-sized samples."""
import math
import tkinter as tk
from tkinter import ttk
from collections import OrderedDict
import numpy as np
from PIL import Image, ImageTk

PLANES={"XY":(0,1,2),"XZ":(0,2,1),"YZ":(1,2,0)}
TILE=112
PAGE=16
BOX_FACTOR=1.5

def crop_thumbnail(data,xyz,voxel,diameter,plane="XY",thickness=1,size=TILE):
    """Sample a physical square centred on fractional XYZ in a nearest-plane slab.

    Box side is 1.5 times diameter. Bilinear in-plane interpolation; pad
    unsupported samples with NaN, do not wrap or load an entire slice.
    Reads at most 4 * size^2 * thickness scalar values from a ZYX memmap.
    """
    xyz=np.asarray(xyz,float);v=np.asarray(voxel,float);dims=np.asarray(data.shape[::-1])
    if (v.shape!=(3,) or not np.isfinite(v).all() or np.any(v<=0)):
        raise ValueError("Unknown voxel size")
    if (xyz.shape!=(3,) or not np.isfinite(xyz).all() or np.any(xyz<-.5) or np.any(xyz>=dims-.5)):
        raise ValueError("Centre outside volume")
    if not math.isfinite(diameter) or diameter<=0 or thickness not in (1,3,5) or size<2:
        raise ValueError("Invalid thumbnail settings")
    a,b,c=PLANES[plane]
    coord=((np.arange(size)+.5)/size-.5)*diameter*BOX_FACTOR
    u=xyz[a]+coord/v[a];w=xyz[b]+coord/v[b]
    x,y=np.meshgrid(u,w)
    x0=np.floor(x).astype(int);y0=np.floor(y).astype(int)
    xf=x-x0;yf=y-y0
    z=int(np.floor(xyz[c]+.5))
    total=np.zeros((size,size),np.float32);weight=np.zeros_like(total)
    for k in range(max(0,z-thickness//2),min(dims[c],z+thickness//2+1)):
        for dx,dy in ((0,0),(1,0),(0,1),(1,1)):
            xx=x0+dx;yy=y0+dy
            valid=(xx>=0)&(xx<dims[a])&(yy>=0)&(yy<dims[b])
            if not valid.any():continue
            ind=[None]*3
            ind[2-a]=xx[valid];ind[2-b]=yy[valid];ind[2-c]=k
            values=np.asarray(data[tuple(ind)],np.float32)
            weights=((xf if dx else 1-xf)*(yf if dy else 1-yf))[valid]
            finite=np.isfinite(values)
            total[valid]+=np.where(finite,values,0)*weights
            weight[valid]+=finite*weights
    # Treat fractional samples outside the physical voxel footprint as padding.
    inside=(x>=-.5)&(x<dims[a]-.5)&(y>=-.5)&(y<dims[b]-.5)
    return np.divide(total,weight,out=np.full_like(total,np.nan),where=(weight>0)&inside)

def thumbnail_image(values,invert=False,contrast=2.8):
    good=np.isfinite(values);out=np.full(values.shape,35,dtype=np.uint8)
    if good.any():
        x=values[good];mid=float(np.median(x));std=float(np.std(x))
        scale=max(std*max(float(contrast),.1),1e-8)
        gray=np.clip((x-mid)/scale*.5+.5,0,1)
        if invert:gray=1-gray
        out[good]=np.rint(gray*255).astype(np.uint8)
    return Image.fromarray(out)

class ParticleGallery:
    """One bounded page of cutouts, scheduled incrementally on Tk's event loop."""
    def __init__(self,app):
        self.app=app
        self.window=tk.Toplevel(app.root)
        self.window.title("Particle gallery")
        self.window.geometry("620x690")
        self.window.minsize(540,600)
        self.window.configure(bg="#10151e")
        self.window.protocol("WM_DELETE_WINDOW",self.close)
        self.window.bind("<Destroy>",self.destroyed,add="+")
        self.scope=tk.StringVar(self.window,value="Current tomogram")
        self.plane=tk.StringVar(self.window,value="XY")
        self.thickness=tk.StringVar(self.window,value="1")
        self.title=tk.StringVar(self.window,value="")
        self.info=tk.StringVar(self.window,value="")
        self.page_text=tk.StringVar(self.window,value="")
        self.page=0
        self.ids=[]
        self.signature=None
        self.pending=None
        self.contexts=OrderedDict()
        self.photos={}
        self.cards=[]
        top=ttk.Frame(self.window,padding=10)
        top.pack(fill="x")
        ttk.Label(top,textvariable=self.title,style="Title.TLabel").pack(anchor="w")
        ttk.Label(top,textvariable=self.info,wraplength=570).pack(anchor="w",pady=(3,6))
        row=ttk.Frame(top)
        row.pack(fill="x")
        for label,var,values,width in (("Scope",self.scope,("Current tomogram","All tomograms"),20),
                                      ("Plane",self.plane,tuple(PLANES),5),
                                      ("Average slices",self.thickness,("1","3","5"),4)):
            ttk.Label(row,text=label).pack(side="left",padx=(0,4))
            box=ttk.Combobox(row,textvariable=var,values=values,state="readonly",width=width)
            box.pack(side="left",padx=(0,8))
            box.bind("<<ComboboxSelected>>",lambda e:self.refresh())
        nav=ttk.Frame(top)
        nav.pack(fill="x",pady=(8,0))
        self.prev=ttk.Button(nav,text="‹ Previous",command=lambda:self.turn(-1))
        self.prev.pack(side="left")
        ttk.Label(nav,textvariable=self.page_text).pack(side="left",expand=True)
        self.next=ttk.Button(nav,text="Next ›",command=lambda:self.turn(1))
        self.next.pack(side="right")
        body=ttk.Frame(self.window,padding=(8,0,8,8))
        body.pack(fill="both",expand=True)
        for i in range(PAGE):
            col=i%4;row=i//4
            body.columnconfigure(col,weight=1)
            body.rowconfigure(row,weight=1)
            canvas=tk.Canvas(body,width=TILE,height=TILE+23,bg="#0b1017",highlightthickness=2,
                             highlightbackground="#304054",cursor="hand2")
            canvas.grid(row=row,column=col,padx=3,pady=3,sticky="nsew")
            canvas.bind("<Button-1>",lambda e,j=i:self.jump(j))
            self.cards.append(canvas)
        ttk.Label(self.window,text="Click a cutout to locate the particle. Unavailable volumes are labelled.",
                  wraplength=570,padding=(8,0,8,7)).pack(anchor="w")

    def destroyed(self,event):
        if event.widget is self.window:
            self.cancel()
            self.contexts.clear()
            self.photos.clear()
            if self.app.gallery is self:self.app.gallery=None

    def close(self):
        self.cancel()
        self.contexts.clear()
        self.photos.clear()
        if self.app.gallery is self:self.app.gallery=None
        self.window.destroy()

    def cancel(self):
        if self.pending is not None:
            self.window.after_cancel(self.pending)
            self.pending=None

    def refresh(self):
        self.signature=None
        self.page=0
        self.sync()

    def sync(self):
        a=self.app;p=a.project
        if p is None:return
        species=a.species_id
        scope=self.scope.get()
        current=a.entries.get(a.active,(None,None))[0] if scope=="Current tomogram" else None
        identity=(id(p),species,scope,current)
        sig=(identity,p.mark,p.revision,a.species_diameter(species),
             a.apply_origins.get(),a.gallery_calibration_revision,
             self.plane.get(),self.thickness.get(),a.invert.get(),a.window.get())
        if sig!=self.signature:
            old_identity=self.signature[0] if self.signature else None
            self.signature=sig
            if identity!=old_identity:self.page=0
            if scope=="Current tomogram":
                source=p.groups.get(current,()) if current is not None else ()
            else:source=p.rows
            self.ids=sorted((i for i in source if p.classes[i]==species),
                            key=lambda i:(p.by_id[i],i))
            self.page=min(self.page,max(0,(len(self.ids)-1)//PAGE))
            self.title.set(p.species_label(species)+" — particle gallery")
            d=a.species_diameter(species)
            self.info.set(f"{len(self.ids):,} particles · diameter {d:g} Å · cutout {d*BOX_FACTOR:g} Å")
            self.render_page()
        else:self.update_selection()

    def turn(self,delta):
        page=min(max(0,self.page+delta),max(0,(len(self.ids)-1)//PAGE))
        if page!=self.page:
            self.page=page
            self.render_page()

    def render_page(self):
        self.cancel();self.contexts.clear();self.photos.clear()
        self.page_ids=self.ids[self.page*PAGE:(self.page+1)*PAGE]
        pages=max(1,(len(self.ids)+PAGE-1)//PAGE)
        self.page_text.set(f"Page {self.page+1:,} / {pages:,}")
        self.prev.state(["!disabled"] if self.page else ["disabled"])
        self.next.state(["!disabled"] if self.page+1<pages else ["disabled"])
        for j,c in enumerate(self.cards):
            c.delete("all")
            c.configure(cursor="hand2" if j<len(self.page_ids) else "arrow")
            if j<len(self.page_ids):
                c.create_text(TILE/2,TILE/2,text="Loading…",fill="#a8b7ca",tags="loading")
            else:c.configure(highlightbackground="#304054")
        self.update_selection()
        if self.page_ids:self.pending=self.window.after(1,self.load_one,0)

    def update_selection(self):
        for j,i in enumerate(getattr(self,"page_ids",())):
            self.cards[j].configure(highlightbackground="#ffea00" if i==self.app.selected else "#304054")

    def load_one(self,j):
        self.pending=None
        if j>=len(self.page_ids):return
        a=self.app;i=self.page_ids[j];c=self.cards[j]
        if i not in a.project.rows:
            self.refresh();return
        name=a.project.by_id[i]
        c.delete("all")
        try:
            if name not in self.contexts:
                self.contexts[name]=a.gallery_context(name)
                if len(self.contexts)>2:self.contexts.popitem(last=False)
            self.contexts.move_to_end(name)
            context=self.contexts[name]
            v,result,_,_=context
            xyz=a.gallery_center(i,context)
            values=crop_thumbnail(v.data,xyz,result.volume,a.species_diameter(a.project.classes[i]),
                                  self.plane.get(),int(self.thickness.get()))
            photo=ImageTk.PhotoImage(thumbnail_image(values,a.invert.get(),a.window.get()),master=self.window)
            self.photos[j]=photo
            c.create_image(0,0,image=photo,anchor="nw")
        except (OSError,ValueError,IndexError) as exc:
            c.create_text(TILE/2,TILE/2,text=str(exc),width=TILE-10,fill="#a8b7ca",justify="center")
        c.create_text(TILE/2,TILE+11,text=f"#{i} · {name[-13:]}",width=TILE,fill="#eef3fa",font=("TkDefaultFont",8))
        self.update_selection()
        if j+1<len(self.page_ids):self.pending=self.window.after(1,self.load_one,j+1)

    def jump(self,j):
        if j>=len(getattr(self,"page_ids",())):return
        i=self.page_ids[j]
        if not self.app.jump_to_particle(i):
            self.app.status.set("Particle cannot be located in a calibrated matched volume.")
        self.app.draw_now()
        self.update_selection()
