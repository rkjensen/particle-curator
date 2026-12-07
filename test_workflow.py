"""Integration test driving the Tk entry point rather than just the services."""
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np


@unittest.skipUnless(os.environ.get("TEST_CURATOR_GUI"),"set TEST_CURATOR_GUI=1 with a display")
class WorkflowTests(unittest.TestCase):
    def test_create_manual_star_pick_save_and_resume(self):
        import tkinter as tk
        from demo import generate
        from model import StarProject, PIXELS
        from particle_curator import App
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            generate(folder)
            root = tk.Tk()
            app = App(root)
            output = folder/"manual.star"
            try:
                with patch("particle_curator.NewStarDialog",return_value=SimpleNamespace(result=(False,1.875))) as dialog:
                    self.assertTrue(app.new_star(output,folder=folder))
                    from particle_curator import default_manual_pixel_size
                    self.assertEqual(default_manual_pixel_size(dialog.call_args.kwargs['volume']),7.5)
                root.update()
                app.draw_now()
                self.assertEqual(app.project.coord_cols,PIXELS)
                self.assertEqual(app.mode.get(),"Add")
                self.assertEqual(set(app.project.names),{"tomo_A","tomo_B"})
                self.assertEqual(app.active,("star","tomo_A"))
                self.assertFalse(app.project.rows)
                for name in ("tomo_A","tomo_B"):
                    app.activate(("star",name))
                    app.set_slice(20)
                    root.update()
                    app.draw_now()
                    x,y = app.offset
                    event = SimpleNamespace(x=x+30.5*app.scale,y=y+40.5*app.scale,state=0)
                    app.left_click(event)
                self.assertEqual(len(app.project.rows),2)
                np.testing.assert_allclose(list(app.project.xyz.values()),[[120,160,80]]*2)
                app.undo()
                self.assertEqual(len(app.project.rows),1)
                app.redo()
                self.assertTrue(app.save())
                saved = StarProject(output)
                self.assertEqual(len(saved.rows),2)
                from sampling import StarSampling
                np.testing.assert_allclose(StarSampling(saved.text).resolve('tomo_A',[7.5]*3,saved.optics_for('tomo_A')).coordinate,[1.875]*3)
                source = app.project.path
                self.assertFalse(StarProject(source).rows)
                state = folder/"manual.curation.json"
                with patch("particle_curator.filedialog.asksaveasfilename",return_value=str(state)):
                    self.assertTrue(app.save_session())
                self.assertTrue(app.open_session(state))
                root.update()
                self.assertEqual(len(app.project.rows),2)
                np.testing.assert_allclose(app.transform.factor,[4]*3)
                current = app.project
                with patch("particle_curator.NewStarDialog",return_value=SimpleNamespace(result=None)):
                    self.assertFalse(app.new_star(folder/"cancel.star",folder=folder))
                self.assertIs(app.project,current)
                self.assertFalse((folder/"cancel.star").exists())
                with patch("particle_curator.messagebox.showerror"), patch.object(app,"confirm_discard",return_value=True):
                    self.assertFalse(app.new_star(output,folder=folder,centered=False))
                self.assertIs(app.project,current)
                self.assertEqual(len(StarProject(output).rows),2)
            finally:
                root.destroy()

    def test_manual_sampling_uses_active_header_and_mixed_volume_grids(self):
        import tkinter as tk
        from demo import write_mrc
        from model import StarProject
        from particle_curator import App, default_manual_pixel_size
        from sampling import StarSampling
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            write_mrc(folder/"A.mrc",np.zeros((16,24,32)),voxel=(8,8,8))
            write_mrc(folder/"B.mrc",np.zeros((16,24,32)),voxel=(4,4,4))
            root = tk.Tk()
            app = App(root)
            try:
                app.open_folder(folder)
                app.activate(("file",folder/"B.mrc"))
                self.assertEqual(default_manual_pixel_size(app.volume),4)
                def choose(parent,volume=None,**kwargs):
                    self.assertEqual(volume.path,folder/"B.mrc")
                    self.assertEqual(default_manual_pixel_size(volume),4)
                    return SimpleNamespace(result=(False,default_manual_pixel_size(volume)))
                output = folder/"mixed.star"
                with patch("particle_curator.NewStarDialog",side_effect=choose):
                    self.assertTrue(app.new_star(output))
                root.update()
                self.assertEqual(app.active,("star","B"))
                np.testing.assert_allclose(app.transform.factor,[1]*3)
                for name,factor in (("A",2),("B",1)):
                    app.activate(("star",name))
                    np.testing.assert_allclose(app.transform.factor,[factor]*3)
                    app.project.add(name,app.transform.stored([3,5,7]))
                self.assertTrue(app.save())
                p = StarProject(output)
                np.testing.assert_allclose(list(p.xyz.values()),[[6,10,14],[3,5,7]])
                for name,voxel in (("A",8),("B",4)):
                    result = StarSampling(p.text).resolve(name,[voxel]*3,p.optics_for(name))
                    np.testing.assert_allclose(result.coordinate,[4]*3)
                    np.testing.assert_allclose(result.factor,[voxel/4]*3)
                self.assertEqual(default_manual_pixel_size(SimpleNamespace(voxel=[8,8,9])),None)
                self.assertEqual(default_manual_pixel_size(SimpleNamespace(voxel=[np.nan]*3)),None)
                with patch.object(app,"confirm_discard",return_value=True):
                    app.open_star(output)
                self.assertEqual(app.project.path,output)
                app.activate(("star","A"))
                np.testing.assert_allclose(app.transform.factor,[2]*3)
                np.testing.assert_allclose(app.transform.display(p.xyz[0]),[3,5,7])
            finally:
                root.destroy()

    def test_particle_rings_physical_size_selection_and_session(self):
        import tkinter as tk
        from demo import generate
        from particle_curator import App,PICK_LINE_WIDTH,PICK_SELECTED,PICK_EXISTING,PICK_ADDED
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            star = generate(folder)
            root = tk.Tk()
            app = App(root)
            try:
                app.open_star(star)
                app.open_folder(folder)
                root.update()
                app.ring_diameter_text.set("150")
                app.draw_now()
                def ring(i):
                    return next(j for j in app.canvas.find_withtag(f"particle:{i}")
                                if "particle-ring" in app.canvas.gettags(j))
                i = app.visible[0][0]
                r = ring(i)
                bounds = app.canvas.coords(r)
                self.assertEqual(app.canvas.itemcget(r,"outline"),PICK_EXISTING)
                self.assertEqual(float(app.canvas.itemcget(r,"width")),PICK_LINE_WIDTH)
                np.testing.assert_allclose([bounds[2]-bounds[0],bounds[3]-bounds[1]],
                                           150*app.scale/app.sampling.volume[:2])
                photo = app.photo
                app.selected = i
                app.schedule()
                app.draw_now()
                r = ring(i)
                self.assertEqual(app.canvas.itemcget(r,"outline"),PICK_SELECTED)
                np.testing.assert_allclose(app.canvas.coords(r),bounds)
                self.assertEqual(float(app.canvas.itemcget(r,"width")),PICK_LINE_WIDTH)
                self.assertIs(app.photo,photo)
                app.mode.set("Add")
                ox,oy = app.offset
                app.left_click(SimpleNamespace(x=ox+247.5*app.scale,y=oy+148.5*app.scale,state=0))
                app.draw_now()
                added = app.selected
                self.assertIn(added,app.project.add_ids)
                a = app.canvas.coords(ring(added))
                np.testing.assert_allclose([a[2]-a[0],a[3]-a[1]],[bounds[2]-bounds[0],bounds[3]-bounds[1]])
                app.selected = None
                app.schedule()
                app.draw_now()
                self.assertEqual(app.canvas.itemcget(ring(added),"outline"),PICK_ADDED)
                np.testing.assert_allclose(app.canvas.coords(ring(added)),a)
                app.ring_diameter_text.set("300")
                app.draw_now()
                b = app.canvas.coords(ring(added))
                np.testing.assert_allclose([b[2]-b[0],b[3]-b[1]],2*np.array([a[2]-a[0],a[3]-a[1]]))
                app.ring_diameter_text.set("nan")
                app.draw_now()
                self.assertEqual(app.ring_diameter_A,300)
                np.testing.assert_allclose(app.canvas.coords(ring(added)),b)
                self.assertIn("Invalid",app.ring_note.get())
                app.ring_diameter_text.set("300")
                app.zoom *= 1.25
                app.schedule()
                app.draw_now()
                r = ring(i)
                c = app.canvas.coords(r)
                np.testing.assert_allclose([c[2]-c[0],c[3]-c[1]],300*app.scale/app.sampling.volume[:2])
                state = folder/"rings.curation.json"
                with patch("particle_curator.filedialog.asksaveasfilename",return_value=str(state)):
                    self.assertTrue(app.save_session())
                app.ring_diameter_text.set("500")
                with patch.object(app,"confirm_discard",return_value=True):
                    self.assertTrue(app.open_session(state))
                root.update()
                self.assertEqual(app.ring_diameter_A,300)
                self.assertEqual(app.ring_diameter_text.get(),"300")
            finally:
                root.destroy()

    def test_spherical_sections_all_planes_and_legacy_toggle(self):
        import tkinter as tk
        from demo import write_mrc
        from particle_curator import App, PLANES
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            voxel = np.array([8.,10.,20.])
            write_mrc(folder/"A.mrc",np.zeros((64,64,64)),voxel=voxel)
            root = tk.Tk()
            app = App(root)
            try:
                self.assertTrue(app.new_star(folder/"sphere.star",folder=folder,centered=False,pixel_size=8))
                i = app.project.add("A",app.transform.stored([32,32,32]))
                app.changed()
                root.update()
                app.ring_diameter_text.set("500")
                app.depth.set("0")
                self.assertTrue(app.sphere_rings.get())
                def ring():
                    return [j for j in app.canvas.find_withtag(f"particle:{i}")
                            if "particle-ring" in app.canvas.gettags(j)]
                for plane,(ax,bx,cx) in PLANES.items():
                    app.plane.set(plane)
                    app.change_plane()
                    # Test several signed distances, including beyond the sphere.
                    for k in (32,33,27,42,63,0):
                        app.set_slice(k)
                        app.draw_now()
                        dist = abs(k-32)*voxel[cx]
                        if dist >= 250:
                            self.assertFalse(ring(),(plane,k))
                            continue
                        self.assertEqual(len(ring()),1)
                        coords = app.canvas.coords(ring()[0])
                        diameter = 2*np.sqrt(250**2-dist**2)
                        np.testing.assert_allclose([coords[2]-coords[0],coords[3]-coords[1]],
                                                   diameter*app.scale/voxel[[ax,bx]])
                        app.selected = i
                        app.schedule()
                        app.draw_now()
                        np.testing.assert_allclose(app.canvas.coords(ring()[0]),coords)
                app.plane.set("XY")
                app.change_plane()
                app.set_slice(37)
                app.draw_now()
                self.assertTrue(ring()) # visible outside the zero-depth slab
                app.sphere_rings.set(False)
                app.draw_now()
                self.assertFalse(ring())
                app.depth.set("5")
                app.draw_now()
                coords = app.canvas.coords(ring()[0])
                np.testing.assert_allclose([coords[2]-coords[0],coords[3]-coords[1]],500*app.scale/voxel[:2])
                state=folder/"sphere.curation.json"
                with patch("particle_curator.filedialog.asksaveasfilename",return_value=str(state)):
                    self.assertTrue(app.save_session())
                app.sphere_rings.set(True)
                with patch.object(app,"confirm_discard",return_value=True):
                    self.assertTrue(app.open_session(state))
                root.update()
                self.assertFalse(app.sphere_rings.get())
                self.assertEqual(app.ring_diameter_A,500)
            finally:
                root.destroy()

    def test_lasso_visible_spheres_and_species_filters(self):
        import tkinter as tk
        from demo import write_mrc
        from particle_curator import App
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            write_mrc(folder/"A.mrc",np.zeros((64,64,64)),voxel=(10,10,10))
            root = tk.Tk()
            app = App(root)
            try:
                self.assertTrue(app.new_star(folder/"lasso.star",folder=folder,centered=False,pixel_size=10))
                a,b = app.project.define_species("Ribosome"),app.project.define_species("Complex")
                app.species_id = a
                app.refresh_species()
                # All XY centres are inside the lasso. Two are off-slice
                # but have sphere intersections. The last sphere is invisible.
                ids = [app.project.add("A",[x,y,z],species=c)
                       for x,y,z,c in [(15,15,32,a),(25,15,40,a),(15,25,43,b),
                                       (25,25,32,0),(20,20,60,b)]]
                app.changed()
                # Explicit equal diameters preserve the original mixed-species lasso fixture.
                for species in (0,b,a):
                    app.species_id=species
                    app.refresh_species()
                    app.ring_diameter_text.set("500")
                app.depth.set("0")
                app.set_slice(32)
                root.update()
                app.draw_now()
                self.assertEqual({i for i,*_ in app.visible},set(ids[:4]))
                def lasso(species_scope,action="remove",accept=True):
                    from particle_curator import LASSO_SPECIES,LASSO_ACTIONS
                    app.lasso_species.set(dict(LASSO_SPECIES)[species_scope])
                    app.lasso_action.set(dict(LASSO_ACTIONS)[action])
                    if action=="assign":
                        app.lasso_target.set(app.lasso_target_labels[a])
                        app.lasso_target_changed()
                    if app.batch_config is None:
                        app.start_batch()
                    app.lasso_options_changed()
                    root.update()
                    app.draw_now()
                    xy=[(10,10),(30,10),(30,30),(10,30)]
                    pts=[SimpleNamespace(x=app.offset[0]+(x+.5)*app.scale,
                                         y=app.offset[1]+(y+.5)*app.scale) for x,y in xy]
                    app.lasso_start(pts[0])
                    for e in pts[1:]:
                        app.lasso_move(e)
                    photo=app.photo
                    before=dict(app.project.rows)
                    # No modal prompt, no full-coordinate scan for visible
                    # scope, and no new tomogram image on preview.
                    with patch("particle_curator.messagebox.askyesno",side_effect=AssertionError("modal prompt")), \
                         patch("particle_curator.lasso_ids",side_effect=AssertionError("full-volume lasso")), \
                         patch.object(app,"draw_image",side_effect=AssertionError("image reload")):
                        app.lasso_finish(pts[0])
                    preview=set(app.batch_preview)
                    self.assertEqual(app.project.rows,before)
                    self.assertIs(app.photo,photo)
                    self.assertFalse(app.lasso_apply_btn.instate(["disabled"]))
                    if accept:
                        app.apply_batch()
                    else:
                        app.cancel_batch_preview()
                    root.update()
                    app.draw_now()
                    self.assertIsNotNone(app.batch_config) # repeated use
                    self.assertFalse(app.batch_preview)
                    return preview
                self.assertEqual(lasso("active"),set(ids[:2]))
                self.assertEqual(set(app.project.rows),set(ids[2:]))
                app.undo()
                self.assertEqual(set(app.project.rows),set(ids))
                self.assertEqual(lasso("all",accept=False),set(ids[:4]))
                self.assertEqual(set(app.project.rows),set(ids))
                self.assertEqual(lasso("all","assign"),set(ids[2:4]))
                self.assertEqual([app.project.classes[i] for i in ids],[a,a,a,a,b])
                app.undo()
                app.only_species.set(True)
                app.filter_species()
                self.assertEqual(lasso("all"),set(ids[:2]))
                app.undo()
                app.only_species.set(False)
                app.filter_species()
                self.assertEqual(lasso("all"),set(ids[:4]))
                self.assertEqual(set(app.project.rows),{ids[4]})
                app.undo()
                self.assertEqual(set(app.project.rows),set(ids))
                # Legacy markers at depth zero select only the central picks.
                app.sphere_rings.set(False)
                self.assertEqual(lasso("all"),{ids[0],ids[3]})
            finally:
                root.destroy()

    def test_inline_lasso_stale_preview_and_shortcuts(self):
        import tkinter as tk
        from demo import write_mrc
        from particle_curator import App,PICK_SELECTED
        with tempfile.TemporaryDirectory() as td:
            folder=Path(td)
            write_mrc(folder/"A.mrc",np.zeros((48,48,48)),voxel=(10,10,10))
            root=tk.Tk()
            app=App(root)
            try:
                self.assertTrue(app.new_star(folder/"inline.star",folder=folder,centered=False,pixel_size=10))
                i=app.project.add("A",[24,24,24])
                app.changed()
                app.set_slice(24)
                root.update()
                app.start_batch()
                root.update()
                app.draw_now()
                self.assertTrue(app.lasso_bar.winfo_ismapped())
                def preview():
                    pts=[SimpleNamespace(x=app.offset[0]+(x+.5)*app.scale,y=app.offset[1]+(y+.5)*app.scale)
                         for x,y in [(19,19),(29,19),(29,29),(19,29)]]
                    app.lasso_start(pts[0])
                    for p in pts[1:]:app.lasso_move(p)
                    app.lasso_finish(pts[0])
                    self.assertEqual(app.batch_preview,{i})
                    self.assertEqual(app.canvas.itemcget(app.ring_items[i][1],"outline"),PICK_SELECTED)
                preview()
                app.set_slice(25)
                app.draw_now()
                self.assertFalse(app.batch_preview)
                app.apply_batch()
                self.assertIn(i,app.project.rows)
                preview()
                app.lasso_action.set("Assign")
                app.lasso_options_changed()
                self.assertFalse(app.batch_preview)
                app.apply_batch()
                self.assertIn(i,app.project.rows)
                app.lasso_action.set("Remove")
                app.lasso_options_changed()
                preview()
                app.keys(SimpleNamespace(widget=app.canvas,state=0,keysym="Escape"))
                self.assertFalse(app.batch_preview)
                self.assertIsNotNone(app.batch_config)
                preview()
                app.keys(SimpleNamespace(widget=app.canvas,state=0,keysym="Return"))
                self.assertNotIn(i,app.project.rows)
                self.assertIsNotNone(app.batch_config)
                app.undo()
                app.draw_now()
                self.assertIn(i,app.project.rows)
                app.keys(SimpleNamespace(widget=app.canvas,state=0,keysym="Escape"))
                self.assertIsNone(app.batch_config)
                self.assertFalse(app.lasso_bar.winfo_ismapped())
            finally:root.destroy()

    def test_image_slab_changes_rendered_pixels_and_preserves_pick_depth(self):
        import tkinter as tk
        from demo import write_mrc
        from particle_curator import App
        with tempfile.TemporaryDirectory() as td:
            folder=Path(td)
            rng=np.random.default_rng(42)
            data=rng.normal(size=(24,32,40)).astype(np.float32)
            # Distinct spatial features in adjacent slices, not just offsets
            # that disappear when contrast normalization is applied.
            data[10,5:14,8:20]+=30
            data[12,17:25,20:30]+=30
            write_mrc(folder/"A.mrc",data,voxel=(10,10,10))
            root=tk.Tk();app=App(root)
            try:
                self.assertTrue(app.new_star(folder/"slab.star",folder=folder,centered=False,pixel_size=10))
                i=app.project.add("A",[20,15,11])
                app.changed();app.set_slice(11);root.update();app.draw_now()
                app.depth.set("0")
                app.draw_now()
                visible=set(app.ring_items)
                self.assertIn(i,visible)
                self.assertEqual(app.image_slab.get(),"0")
                single=np.array(app.gray_cache[app.viewport_key[0]])
                with patch.object(app.volume,"mean_slab",wraps=app.volume.mean_slab) as mean:
                    app.image_slab.set("1");app.draw_now()
                    mean.assert_called_once_with(2,11,1)
                    average=np.array(app.gray_cache[app.viewport_key[0]])
                    self.assertFalse(np.array_equal(single,average))
                    self.assertEqual(app.image_slab_note.get(),"3 Z slice(s) averaged (10–12)")
                    self.assertEqual(set(app.ring_items),visible)
                    self.assertEqual(app.depth.get(),"0")
                    app.image_slab.set("0");app.draw_now()
                    self.assertEqual(mean.call_count,1) # cached single slice
                    np.testing.assert_array_equal(np.array(app.gray_cache[app.viewport_key[0]]),single)
                app.image_slab.set("2")
                app.set_slice(0);app.draw_now()
                self.assertEqual(app.image_slab_note.get(),"3 Z slice(s) averaged (0–2)")
                state=folder/"slab.curation.json"
                with patch("particle_curator.filedialog.asksaveasfilename",return_value=str(state)):
                    self.assertTrue(app.save_session())
                app.image_slab.set("0")
                with patch.object(app,"confirm_discard",return_value=True):
                    self.assertTrue(app.open_session(state))
                root.update()
                self.assertEqual(app.image_slab.get(),"2")
                self.assertEqual(app.depth.get(),"0")
                # Gallery selector must regenerate actual averaged cutouts.
                app.open_gallery();g=app.gallery
                deadline=time.monotonic()+3
                while g.pending is not None and time.monotonic()<deadline:
                    root.update();time.sleep(.005)
                self.assertIn(0,g.photos)
                from particle_gallery import crop_thumbnail
                with patch("particle_gallery.crop_thumbnail",wraps=crop_thumbnail) as crop:
                    g.thickness.set("5");g.refresh()
                    deadline=time.monotonic()+3
                    while g.pending is not None and time.monotonic()<deadline:
                        root.update();time.sleep(.005)
                    self.assertIn(0,g.photos)
                    self.assertEqual(crop.call_args.args[5],5)
            finally:root.destroy()

    def test_lasso_explicit_destination_active_source_and_whole_tomogram(self):
        import tkinter as tk
        from demo import write_mrc
        from particle_curator import App
        with tempfile.TemporaryDirectory() as td:
            folder=Path(td)
            write_mrc(folder/"A.mrc",np.zeros((64,64,64)),voxel=(10,10,10))
            root=tk.Tk();app=App(root)
            try:
                self.assertTrue(app.new_star(folder/"assign.star",folder=folder,centered=False,pixel_size=10))
                a,b,c=[app.project.define_species(n) for n in ("Source","Destination","Other")]
                ia=app.project.add("A",[15,15,32],species=a)
                deep=app.project.add("A",[20,15,2],species=a)
                ib=app.project.add("A",[25,20,32],species=b)
                ic=app.project.add("A",[15,25,32],species=c)
                app.changed();app.activate_species(a)
                app.only_species.set(True);app.filter_species()
                app.set_slice(32);root.update();app.draw_now()
                app.lasso_action.set("Assign")
                app.lasso_species.set("Active species")
                app.lasso_scope.set("Whole tomogram")
                app.start_batch();root.update();app.draw_now()
                self.assertEqual(str(app.lasso_target_box.cget("state")),"readonly")
                def select_target(target):
                    app.lasso_target.set(app.lasso_target_labels[target])
                    app.lasso_target_changed()
                def draw():
                    pts=[SimpleNamespace(x=app.offset[0]+(x+.5)*app.scale,y=app.offset[1]+(y+.5)*app.scale)
                         for x,y in [(10,10),(30,10),(30,30),(10,30)]]
                    app.lasso_start(pts[0])
                    for e in pts[1:]:app.lasso_move(e)
                    app.lasso_finish(pts[0])
                draw()
                self.assertFalse(app.batch_preview) # no implicit target
                select_target(b);draw()
                self.assertEqual(app.batch_preview,{ia,deep})
                self.assertIn("Destination",app.batch_text.get())
                self.assertIn("target hidden",app.batch_text.get())
                app.apply_batch();app.draw_now()
                self.assertEqual([app.project.classes[i] for i in (ia,deep,ib,ic)],[b,b,b,c])
                self.assertEqual(app.species_id,a)
                self.assertTrue(app.only_species.get())
                app.undo();app.draw_now()
                self.assertEqual([app.project.classes[i] for i in (ia,deep,ib,ic)],[a,a,b,c])
                app.show_all_species();app.draw_now()
                app.toggle_species_visibility(c);app.draw_now()
                app.lasso_species.set("All species");app.lasso_options_changed()
                app.lasso_scope.set("Visible particles");app.lasso_options_changed()
                draw();self.assertEqual(app.batch_preview,{ia}) # deep outside sphere, target unchanged
                select_target(0)
                self.assertFalse(app.batch_preview)
                app.apply_batch();self.assertEqual(app.project.classes[ia],a)
                draw();self.assertEqual(app.batch_preview,{ia,ib})
                app.apply_batch();app.draw_now()
                self.assertEqual([app.project.classes[i] for i in (ia,deep,ib,ic)],[0,a,0,c])
                app.undo();app.draw_now()
                select_target(b)
                app.project.define_species("Renamed",existing=b)
                app.changed();app.draw_now()
                self.assertEqual(app.lasso_target_id,b)
                self.assertIn("Renamed",app.lasso_target.get())
                state=folder/"assign.curation.json"
                with patch("particle_curator.filedialog.asksaveasfilename",return_value=str(state)):
                    self.assertTrue(app.save_session())
                with patch.object(app,"confirm_discard",return_value=True):
                    self.assertTrue(app.open_session(state))
                root.update()
                self.assertEqual(app.lasso_target_id,b)
                self.assertEqual(app.lasso_action.get(),"Assign")
                self.assertIn("Renamed",app.lasso_target.get())
            finally:root.destroy()

    def test_native_species_panel_counts_visibility_and_session(self):
        import tkinter as tk
        from demo import write_mrc
        from particle_curator import App
        with tempfile.TemporaryDirectory() as td:
            folder=Path(td)
            for name in ("A","B"):
                write_mrc(folder/(name+".mrc"),np.zeros((48,48,48)),voxel=(10,10,10))
            root=tk.Tk();app=App(root)
            try:
                self.assertTrue(app.new_star(folder/"species.star",folder=folder,centered=False,pixel_size=10))
                a,b=app.project.define_species("Ribosome"),app.project.define_species("Complex")
                ia=app.project.add("A",[10,10,24],species=a)
                ib=app.project.add("A",[20,20,24],species=b)
                iu=app.project.add("A",[30,30,24])
                app.project.add("B",[10,10,24],species=a)
                app.changed();app.set_slice(24);root.update();app.draw_now()
                app.activate_species(a)
                self.assertEqual(app.species_tree.selection(),(str(a),))
                self.assertEqual(tuple(app.species_tree.item(str(a),"values")),("On","1","2"))
                app.ring_diameter_text.set("350")
                with patch("particle_curator.colorchooser.askcolor",return_value=((170,34,204),"#aa22cc")):
                    app.choose_species_color()
                app.draw_now()
                self.assertEqual(app.canvas.itemcget(app.ring_items[ia][1],"outline"),"#aa22cc")
                app.toggle_species_visibility(b);app.draw_now()
                self.assertEqual(set(app.ring_items),{ia,iu})
                self.assertEqual(app.species_tree.item(str(b),"values")[0],"Off")
                app.remove(ib);self.assertIn(ib,app.project.rows)
                app.only_species.set(True);app.filter_species();app.draw_now()
                self.assertEqual(set(app.ring_items),{ia})
                app.show_all_species();app.draw_now()
                self.assertEqual(set(app.ring_items),{ia,ib,iu})
                app.keys(SimpleNamespace(widget=app.canvas,state=0,keysym="F3"))
                self.assertEqual(app.species_id,b)
                self.assertEqual(app.ring_diameter_A,200)
                app.activate_species(a)
                self.assertEqual(app.ring_diameter_A,350)
                # Whole-volume lasso must not edit hidden species either.
                app.toggle_species_visibility(b)
                app.lasso_scope.set("Whole tomogram");app.start_batch()
                root.update();app.draw_now()
                pts=[SimpleNamespace(x=app.offset[0]+(x+.5)*app.scale,y=app.offset[1]+(y+.5)*app.scale)
                     for x,y in [(5,5),(36,5),(36,36),(5,36)]]
                app.lasso_start(pts[0])
                for e in pts[1:]:app.lasso_move(e)
                app.lasso_finish(pts[0])
                self.assertEqual(app.batch_preview,{ia,iu})
                app.toggle_species_visibility(b)
                self.assertFalse(app.batch_preview)
                app.finish_batch_mode()
                app.toggle_species_visibility(b)
                state=folder/"species.curation.json"
                with patch("particle_curator.filedialog.asksaveasfilename",return_value=str(state)):
                    self.assertTrue(app.save_session())
                app.show_all_species()
                with patch.object(app,"confirm_discard",return_value=True):
                    self.assertTrue(app.open_session(state))
                root.update();app.draw_now()
                self.assertEqual(app.hidden_species,{b})
                self.assertEqual(app.species_color(a),"#aa22cc")
                self.assertEqual(app.species_diameter(a),350)
                self.assertEqual(app.species_id,a)
                self.assertNotIn(ib,app.ring_items)
                app.activate(("star","B"));app.draw_now()
                self.assertEqual(tuple(app.species_tree.item(str(a),"values")),("On","1","2"))
                self.assertEqual(tuple(app.species_tree.item(str(b),"values")),("Off","0","1"))
            finally:root.destroy()

    def test_species_diameters_and_gallery(self):
        import tkinter as tk
        from demo import write_mrc
        from particle_curator import App
        from particle_gallery import PAGE
        with tempfile.TemporaryDirectory() as td:
            folder=Path(td)
            z,y,x=np.indices((64,64,64),dtype=np.float32)
            write_mrc(folder/"A.mrc",x+2*y+3*z,voxel=(10,10,10))
            write_mrc(folder/"B.mrc",x+2*y+3*z,voxel=(5,5,5))
            root=tk.Tk();app=App(root)
            try:
                self.assertTrue(app.new_star(folder/"gallery.star",folder=folder,centered=False,pixel_size=10))
                a,b=app.project.define_species("Ribosome"),app.project.define_species("Small complex")
                app.species_id=a;app.refresh_species()
                app.ring_diameter_text.set("500")
                ia=app.project.add("A",[20,20,32],species=a)
                for j in range(PAGE):
                    app.project.add("A",[30+j%4,40+j//4,32],species=a)
                ib=app.project.add("A",[40,20,32],species=b)
                remote=app.project.add("B",[10,10,16],species=a)
                app.species_id=b;app.refresh_species()
                self.assertEqual(app.ring_diameter_A,200)
                app.ring_diameter_text.set("100")
                app.changed();app.set_slice(32);root.update();app.draw_now()
                def width(i):
                    bb=app.canvas.coords(app.ring_items[i][1]);return bb[2]-bb[0]
                self.assertAlmostEqual(width(ia),5*width(ib))
                app.set_slice(38);app.draw_now()
                self.assertIn(ia,app.ring_items);self.assertNotIn(ib,app.ring_items)
                app.species_id=a;app.refresh_species();app.schedule()
                self.assertEqual(app.ring_diameter_A,500)
                app.open_gallery();g=app.gallery
                root.update()
                self.assertEqual(len(g.ids),PAGE+1)
                self.assertEqual(len(g.page_ids),PAGE)
                g.turn(1);self.assertEqual(len(g.page_ids),1)
                g.scope.set("All tomograms");g.refresh()
                self.assertEqual(len(g.ids),PAGE+2)
                g.turn(1)
                self.assertIn(remote,g.page_ids)
                deadline=time.monotonic()+3
                while g.pending is not None and time.monotonic()<deadline:
                    root.update();time.sleep(.005)
                self.assertIsNone(g.pending)
                self.assertEqual(len(g.photos),2)
                g.jump(g.page_ids.index(remote))
                self.assertEqual(app.selected,remote)
                self.assertEqual(app.active,("star","B"))
                np.testing.assert_allclose(app.selected_centre(),[20,20,32])
                app.project.assign(remote,b);app.changed();app.draw_now()
                self.assertNotIn(remote,g.ids)
                app.species_id=b;app.refresh_species();app.schedule();app.draw_now()
                self.assertIn(remote,g.ids);self.assertEqual(app.ring_diameter_A,100)
                state=folder/"gallery.curation.json"
                with patch("particle_curator.filedialog.asksaveasfilename",return_value=str(state)):
                    self.assertTrue(app.save_session())
                with patch.object(app,"confirm_discard",return_value=True):
                    self.assertTrue(app.open_session(state))
                root.update()
                self.assertIsNone(app.gallery)
                self.assertEqual(app.species_diameter(a),500)
                self.assertEqual(app.species_diameter(b),100)
                self.assertEqual(app.ring_diameter_A,100)
            finally:root.destroy()

    def test_scored_review_linked_lasso_session_and_export(self):
        import tkinter as tk
        from demo import generate
        from model import StarProject
        from particle_curator import App

        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            star = generate(folder)
            text = star.read_text()
            lines = text.splitlines()
            start = next(i for i,line in enumerate(lines) if line.startswith("tomo_A "))
            lines.insert(start, "_rlnScore #10")
            scores = (.19,.25,.31,.40,.48,.54,.81,.9)
            for i, score in enumerate(scores):
                lines[start+1+i] += f" {score}"
            star.write_text("\n".join(lines)+"\n")
            original = star.read_bytes()
            root = tk.Tk()
            root.geometry("1050x720")
            errors = []
            root.report_callback_exception = lambda *exc: errors.append(exc)
            app = App(root)

            def settle():
                for _ in range(3):
                    root.update()
                    app.draw_now()
                    root.update_idletasks()
                    time.sleep(.018)
                self.assertFalse(errors, errors)

            try:
                app.open_star(star)
                app.open_folder(folder)
                app.review_enabled.set(True)
                app.toggle_review_panel()
                app.review_panel.scope.set("All tomograms")
                app.review_panel.score.set("rlnScore")
                app.review_panel.cutoff.set(".53")
                app.review_panel.advance.set(False)
                settle()
                target = app.review_step(1)
                self.assertEqual(target,5)
                self.assertEqual(app.active,("star","tomo_B"))
                settle()
                self.assertEqual(app.selected,target)
                self.assertTrue(app.details.winfo_ismapped())
                self.assertTrue(app.slider.winfo_ismapped())
                self.assertGreater(app.details.winfo_height(),100)
                self.assertGreater(app.canvas.winfo_width(),280)
                self.assertGreater(app.canvas.winfo_height(),100)
                app.details.set_thickness(5)
                self.assertTrue(app.review_mark("reject"))
                self.assertIn(target,app.project.rows)
                app.tomo_reviewed.set(True)
                app.set_tomo_reviewed()

                app.tree.selection_set(app.key_to_item[("star","tomo_A")])
                settle()
                self.assertEqual(app.active,("star","tomo_A"))
                self.assertFalse(app.details.winfo_ismapped())
                # The two points at z=28 and z=29 are enclosed in projection.
                app.lasso_scope.set("Whole tomogram")
                app.start_batch()
                settle()
                xy = [(85,72),(190,72),(190,140),(85,140)]
                screen = [(round(app.offset[0]+(x+.5)*app.scale),round(app.offset[1]+(y+.5)*app.scale)) for x,y in xy]

                def drag():
                    canvas = app.canvas
                    canvas.event_generate("<ButtonPress-1>",x=screen[0][0],y=screen[0][1])
                    for x,y in screen[1:]:
                        canvas.event_generate("<Motion>",x=x,y=y,state=256)
                    canvas.event_generate("<ButtonRelease-1>",x=screen[0][0],y=screen[0][1])
                    settle()

                drag()
                self.assertEqual(app.batch_preview,{0,1})
                self.assertEqual(set(app.project.groups["tomo_A"]),{0,1,2,3})
                self.assertEqual(app.lasso_scope.get(),"Whole tomogram")
                app.canvas.focus_set()
                root.update()
                app.canvas.event_generate("<KeyPress-Return>")
                settle()
                self.assertEqual(set(app.project.groups["tomo_A"]),{2,3})
                self.assertEqual(len(app.project.undo_stack),1)
                app.undo()
                self.assertEqual(set(app.project.groups["tomo_A"]),{0,1,2,3})
                app.redo()
                self.assertEqual(set(app.project.groups["tomo_A"]),{2,3})
                app.tree.selection_set(app.key_to_item[("star","tomo_B")])
                settle()

                app.set_slice(32)
                app.zoom,app.pan = 1.6,(24.,-12.)
                app.views[app.volume.path]["volume_override"] = np.array([9.,10.,11.])
                app.set_transform()
                state = folder/"review.curation.json"
                with patch("particle_curator.filedialog.asksaveasfilename",return_value=str(state)):
                    self.assertTrue(app.save_session())
                self.assertTrue(app.open_session(state))
                settle()
                self.assertEqual(app.active,("star","tomo_B"))
                self.assertEqual(app.slice_var.get(),32)
                self.assertAlmostEqual(app.zoom,1.6)
                np.testing.assert_equal(app.pan,(24.,-12.))
                self.assertEqual(app.details.thickness.get(),"5")
                np.testing.assert_array_equal(app.sampling.volume,[9,10,11])
                self.assertEqual(app.review_queue.marks,{target:"reject"})
                self.assertEqual(app.lasso_scope.get(),"Whole tomogram")
                self.assertIsNone(app.batch_config)
                self.assertEqual(app.review_panel.cutoff.get(),".53")
                self.assertTrue(app.tomo_reviewed.get())
                self.assertTrue(app.project.dirty)
                self.assertFalse(app.project.undo_stack)
                self.assertEqual(set(app.project.groups["tomo_A"]),{2,3})
                self.assertEqual(star.read_bytes(),original)
                app.last_output = folder/"curated.star"
                self.assertTrue(app.save())
                out = StarProject(app.last_output)
                self.assertEqual(len(out.groups["tomo_A"]),2)
                self.assertEqual(len(out.groups["tomo_B"]),4)  # Review tags alone never drop a row.
            finally:
                root.destroy()
