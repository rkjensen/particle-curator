import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
from demo import generate, write_mrc
from model import StarProject, Transform, Volume, match_volumes


class VolumeSlabTests(unittest.TestCase):
    def test_mean_slab_all_axes_edges_and_nonfinite(self):
        z,y,x=np.indices((7,8,9),dtype=np.float32)
        data=z*z+2*y*y+3*x*x+z*y*x
        data[2,3,4]=np.nan
        data[3,3,4]=np.inf
        data[:,0,0]=np.nan
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"slab.mrc"
            write_mrc(p,data)
            v=Volume(p)
            for axis in (0,1,2):
                normal=2-axis
                for k,r in ((3,0),(3,1),(3,2),(0,2),(int(v.dims[axis])-1,2),(3,100)):
                    lo,hi=max(0,k-r),min(int(v.dims[axis]),k+r+1)
                    key=[slice(None)]*3
                    key[normal]=slice(lo,hi)
                    block=data[tuple(key)]
                    if r==0:
                        expected=np.take(data,k,axis=normal)
                    else:
                        good=np.isfinite(block)
                        n=good.sum(axis=normal)
                        expected=np.divide(np.sum(block,where=good,axis=normal),n,
                                           out=np.full(n.shape,np.nan),where=n>0)
                    np.testing.assert_allclose(v.mean_slab(axis,k,r),expected,rtol=1e-6,equal_nan=True)
            with self.assertRaises(ValueError):v.mean_slab(2,3,-1)
            with self.assertRaises(ValueError):v.mean_slab(2,3,101)


class RingGeometryTests(unittest.TestCase):
    def test_physical_ring_geometry(self):
        from particle_curator import particle_ring_radii,valid_ring_diameter
        radii,calibrated = particle_ring_radii(200,[8,8,8],0,1,2)
        self.assertTrue(calibrated)
        np.testing.assert_allclose(radii,[25,25])
        radii,calibrated = particle_ring_radii(200,[4,8,10],0,2,2)
        self.assertTrue(calibrated)
        np.testing.assert_allclose(radii,[50,20])
        radii,calibrated = particle_ring_radii(200,[np.nan]*3,0,1,2)
        self.assertFalse(calibrated)
        np.testing.assert_allclose(radii,[6,6])
        for bad in ("",0,-1,"nan","inf","oops",1e100):
            self.assertIsNone(valid_ring_diameter(bad))
        self.assertEqual(valid_ring_diameter("180.5"),180.5)


    def test_sphere_sections(self):
        from particle_curator import sphere_section_factors
        # 500 A diameter; 10 A slices along Z, tangent at 25 voxels.
        np.testing.assert_allclose(sphere_section_factors(500,[8,5,10],2,[0,15,20,25,26,-15]),
                                   [1,.8,.6,0,0,.8])
        # Each plane uses its own physical normal-axis sampling.
        for axis,v in enumerate([8,5,10]):
            np.testing.assert_allclose(sphere_section_factors(500,[8,5,10],axis,[150/v,250/v]),[.8,0])
        np.testing.assert_allclose(sphere_section_factors(500,[8,5,10],2,[.5]),
                                   [np.sqrt(1-(5/250)**2)])
        self.assertIsNone(sphere_section_factors(500,[8,5,np.nan],2,[0]))


class ProjectTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_new_manual_star_default_relion4(self):
        from model import PIXELS, CENTERED, manual_volume_names
        output = self.root/"manual.star"
        p = StarProject.create_manual(output,pixel_size=2)
        self.assertEqual(p.coord_cols,PIXELS)
        self.assertTrue(p.has_manual_sampling)
        self.assertIn('_rlnTomoTiltSeriesPixelSize #3',p.text)
        from sampling import StarSampling
        s = StarSampling(p.text).resolve('tomo_A',[8]*3,p.optics_for('tomo_A'))
        np.testing.assert_allclose(s.coordinate,[2]*3)
        self.assertEqual(p.display_name,"manual.star")
        self.assertFalse(p.rows)
        original = p.path.read_bytes()
        t = Transform(False,[40]*3,[8]*3,s.factor)
        i = p.add("tomo_A",t.stored([3,5,7]))
        p.undo()
        self.assertFalse(p.rows)
        p.redo()
        p.save(output)
        q = StarProject(output)
        self.assertEqual(q.xyz[0],(12.,20.,28.))
        self.assertTrue(q.has_manual_sampling)
        np.testing.assert_allclose(StarSampling(q.text).resolve('tomo_A',[8]*3,q.optics_for('tomo_A')).factor,[4]*3)
        self.assertEqual(q.optics_for('tomo_A'),{'1'})
        self.assertEqual(p.path.read_bytes(),original)
        before = output.read_bytes()
        with self.assertRaises(FileExistsError):
            StarProject.create_manual(output,pixel_size=2)
        self.assertEqual(output.read_bytes(),before)
        q = StarProject.create_manual(self.root/"centered.star",centered=True,pixel_size=7.5)
        self.assertEqual(q.coord_cols,CENTERED)
        self.assertIn('_rlnCoordinatePixelSize #3',q.text)
        self.assertNotIn('_rlnTomoTiltSeriesPixelSize',q.text)
        paths = [self.root/"a"/"same.mrc",self.root/"b"/"same.rec",self.root/"unique.mrc"]
        mapping = manual_volume_names(self.root,paths)
        self.assertEqual(set(mapping),{"a/same.mrc","b/same.rec","unique"})
        occupied = self.root/"occupied.star"
        occupied.write_text("unchanged")
        with self.assertRaises(FileExistsError):
            StarProject.create_manual(occupied,pixel_size=2)
        self.assertEqual(occupied.read_text(),"unchanged")
        self.assertFalse((self.root/".occupied.star.manual-source.star").exists())

    def test_legacy_manual_binning_and_sampling_validation(self):
        from sampling import StarSampling
        legacy = self.root/"legacy.star"
        legacy.write_text("# ParticleCurator manual-picking v1 binning=4\n\ndata_particles\nloop_\n_rlnTomoName #1\n_rlnCoordinateX #2\n_rlnCoordinateY #3\n_rlnCoordinateZ #4\n")
        p = StarProject(legacy)
        self.assertEqual(p.manual_binning,4)
        self.assertFalse(p.has_manual_sampling)
        for value in (0,-1,float("nan"),float("inf")):
            dest = self.root/"invalid.star"
            with self.assertRaises(ValueError):
                StarProject.create_manual(dest,pixel_size=value)
            self.assertFalse(dest.exists())
        p = StarProject.create_manual(self.root/"species.star",pixel_size=2.3456789)
        p.add("A",[2,3,4])
        target = self.root/"species"
        target.mkdir()
        saved = StarProject(p.export_species(target)[0])
        result = StarSampling(saved.text).resolve("A",[8]*3,saved.optics_for("A"))
        np.testing.assert_allclose(result.coordinate,[2.3456789]*3,rtol=1e-12)

    def test_round_trip_across_tomograms(self):
        path = generate(self.root)
        p = StarProject(path)
        unchanged = dict(p.rows)
        original = path.read_bytes()
        v = Volume(self.root/"tomo_A.mrc")
        t = Transform(True,v.dims,v.voxel)
        new = p.add("tomo_A",t.stored([247,148,28]))
        other = min(p.groups["tomo_B"])
        p.remove(other)
        self.assertIn(new,p.groups["tomo_A"])
        self.assertNotIn(other,p.groups["tomo_B"])
        p.undo()
        self.assertIn(other,p.groups["tomo_B"])
        p.undo()
        self.assertNotIn(new,p.rows)
        self.assertFalse(p.dirty)
        p.redo()
        p.redo()
        out = self.root/"curated.star"
        p.save(out)
        self.assertFalse(p.dirty)
        self.assertEqual(original,path.read_bytes())
        q = StarProject(out)
        self.assertTrue(p.text.split("data_particles")[0] == q.text.split("data_particles")[0])
        self.assertEqual(q.cols,p.cols)
        self.assertEqual(sorted(q.rows.values()),sorted(p.rows.values()))
        self.assertEqual(set(unchanged.values()) - set(q.rows.values()),{unchanged[other]})
        np.testing.assert_array_equal(t.display(q.xyz[max(q.rows)]),[247,148,28])
        with self.assertRaises(ValueError):
            p.save(path)

    def test_pixel_coords_wrapped_quoted_rows_and_unmatched(self):
        s = self.root/"test.star"
        s.write_text("""data_general
_rlnDescription
;test
multiline
;

data_particles
loop_
_rlnMicrographName #1
_rlnCoordinateX #2
_rlnCoordinateY #3
_rlnCoordinateZ #4
_rlnImageName #5
_rlnCustom #6
'tomo odd.mrc' 9 13
17 000001@existing.mrcs 0042
other 1 2 3 ? 'unchanged string'
data_aux
loop_
_rlnSomething #1
'x y'
""")
        p = StarProject(s)
        t = Transform(False,[40,40,40],[np.nan]*3,4,1)
        np.testing.assert_equal(t.display(p.xyz[0]),[2,3,4])
        p.add("tomo odd.mrc",t.stored([5,6,7]))
        out = self.root/"out.star"
        p.save(out)
        q = StarProject(out)
        self.assertEqual(q.rows[0],p.rows[0])
        self.assertEqual(q.rows[1],p.rows[1])
        self.assertEqual(q.rows[2][4:],("?", "?"))
        self.assertEqual(q.text[q.text.index("data_aux"):],p.text[p.text.index("data_aux"):])

    def test_empty_and_reexport(self):
        s = self.root/"test.star"
        s.write_text("""data_particles
loop_
_rlnTomoName #1
_rlnCoordinateX #2
_rlnCoordinateY #3
_rlnCoordinateZ #4

data_more
_x 1
""")
        p = StarProject(s)
        self.assertEqual(len(p.rows),0)
        i = p.add("new", [1,2,3])
        out = self.root/"out.star"
        p.save(out)
        self.assertEqual(len(StarProject(out).rows),1)
        p.remove(i)
        p.save(out)
        self.assertEqual(len(StarProject(out).rows),0)
        self.assertIn("_rlnCoordinateZ #4",out.read_text())

    def test_species_reopen_combined_and_split_with_undo(self):
        path = self.root/"particles.star"
        path.write_text("""data_optics
loop_
_rlnOpticsGroup #1
_rlnOpticsGroupName #2
1 original

data_particles
loop_
_rlnTomoName #1
_rlnCoordinateX #2
_rlnCoordinateY #3
_rlnCoordinateZ #4
_rlnOpticsGroup #5
a 7 11 13 1
b 10 11 14 1
b 12 13 15 1

data_other
_rlnKeepThis 456
""")
        project = StarProject(path)
        a = project.define_species("Ribosome")
        b = project.define_species("Membrane complex")
        project.assign(0,a)
        added = project.add("b",[20,21,22],species=b)
        project.assign(1,b)
        project.undo()
        self.assertEqual(project.classes[1],0)
        project.redo()
        self.assertEqual(project.classes[1],b)
        project.define_species("Complex / B",existing=b)
        combined = self.root/"combined.star"
        project.save(combined)
        out = StarProject(combined)
        self.assertEqual(out.classes,{0:a,1:b,2:0,3:b})
        self.assertEqual(out.species,{a:"Ribosome",b:"Complex / B"})
        self.assertEqual(out.rows[0][:-1],project.rows[0])
        self.assertEqual(out.rows[3][:-1],project.rows[added])
        self.assertIn("_rlnClassNumber #6",out.text)
        self.assertIn("1 original",out.text)
        self.assertIn("_rlnKeepThis 456",out.text)
        export = self.root/"split"
        export.mkdir()
        files = project.export_species(export)
        self.assertEqual(len(files),3)
        for c,file in zip((0,a,b),files):
            split = StarProject(file)
            self.assertTrue(split.rows)
            self.assertTrue(all(x==c for x in split.classes.values()))
            self.assertIn("_rlnKeepThis 456",split.text)
        with self.assertRaises(FileExistsError):
            project.export_species(export)

    def test_import_classes_and_user_label_undo(self):
        path = self.root/"legacy.star"
        path.write_text("""data_particles
loop_
_rlnTomoName #1
_rlnCoordinateX #2
_rlnCoordinateY #3
_rlnCoordinateZ #4
_rlnClassNumber #5
a 7 11 13 4
b 10 11 14 2
""")
        project = StarProject(path)
        self.assertEqual(project.species,{2:"Class 2",4:"Class 4"})
        project.define_species("First species",existing=2)
        project.undo()
        self.assertEqual(project.species[2],"Class 2")
        project.redo()
        self.assertEqual(project.species[2],"First species")
        project.assign(0,2)
        path_out = self.root/"out.star"
        project.save(path_out)
        out = StarProject(path_out)
        self.assertEqual(out.classes,{0:2,1:2})
        self.assertEqual(out.text.count("_rlnClassNumber"),1)

    def test_match_ambiguity_and_folders(self):
        a,b = [self.root / f for f in ("a","b")]
        a.mkdir()
        b.mkdir()
        paths = [a/"same.mrc",b/"same.mrc",b/"unique.rec"]
        self.assertNotIn("same",match_volumes(self.root,["same"],paths))
        self.assertEqual(match_volumes(self.root,["b/same","unique"],paths),
                         {"b/same":paths[1],"unique":paths[2]})

    def test_ext_header_axis_order_and_big_endian(self):
        a = np.arange(60).reshape(3,4,5)
        path = self.root/"a.rec"
        write_mrc(path,a,voxel=(1.25,2.5,5.),endian=">",axes=(2,1,3),extended=128)
        v = Volume(path)
        np.testing.assert_array_equal(v.data,a.transpose(0,2,1))
        np.testing.assert_array_equal(v.voxel,[1.25,2.5,5])
        np.testing.assert_array_equal(v.plane(0,0), a[:,0,:])


@unittest.skipUnless(os.environ.get("TEST_CURATOR_GUI"),"set TEST_CURATOR_GUI=1 with a display")
class GuiTests(unittest.TestCase):
    def test_actual_canvas_add_switch_remove_save(self):
        import time
        import tkinter as tk
        from particle_curator import App
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            star = generate(directory)
            root = tk.Tk()
            errors = []
            root.report_callback_exception = lambda *exc: errors.append(exc)
            app = App(root)
            try:
                app.open_star(star)
                app.open_folder(directory)
                def settle():
                    root.update()
                    time.sleep(.025)
                    root.update()
                    self.assertFalse(errors, errors)
                settle()
                self.assertEqual(app.active,("star","tomo_A"))
                self.assertEqual(len(app.project.groups["tomo_A"]),4)
                self.assertTrue(app.visible)
                photo = app.photo
                app.show_marks.set(False)
                app.schedule()
                settle()
                self.assertIs(app.photo,photo)
                self.assertFalse(app.visible)
                app.show_marks.set(True)
                app.schedule()
                settle()
                self.assertTrue(app.visible)
                self.assertEqual(app.sampling.volume_source,"MRC header")
                from unittest.mock import patch
                with patch("particle_curator.simpledialog.askstring",return_value="Ribosome"):
                    app.new_species()
                rib = app.species_id
                app.mode.set("Add")
                ox,oy = app.offset
                sx,sy = int(ox+247.5*app.scale+.5), int(oy+148.5*app.scale+.5)
                app.canvas.event_generate("<Button-1>",x=sx,y=sy)
                settle()
                self.assertEqual(len(app.project.groups["tomo_A"]),5)
                self.assertEqual(app.project.classes[app.selected],rib)
                app.tree.selection_set(app.key_to_item[("star","tomo_B")])
                settle()
                self.assertEqual(app.active,("star","tomo_B"))
                with patch("particle_curator.simpledialog.askstring",return_value="Complex"):
                    app.new_species()
                comp = app.species_id
                settle()
                target,x,y,_ = app.visible[-1]
                app.mode.set("Assign")
                app.canvas.event_generate("<Button-1>",x=round(x),y=round(y))
                settle()
                self.assertEqual(app.project.classes[target],comp)
                removed,x,y,_ = app.visible[0]
                app.mode.set("Remove")
                app.canvas.event_generate("<Button-1>",x=round(x),y=round(y))
                settle()
                self.assertNotIn(removed,app.project.rows)
                app.undo()
                self.assertIn(removed,app.project.rows)
                app.redo()
                self.assertNotIn(removed,app.project.rows)
                app.tree.selection_set(app.key_to_item[("star","tomo_A")])
                settle()
                self.assertEqual(app.active,("star","tomo_A"))
                self.assertEqual(len(app.project.groups["tomo_A"]),5)
                app.plane.set("XZ")
                app.change_plane()
                settle()
                app.last_output = directory/"curated.star"
                self.assertTrue(app.save())
                exported = StarProject(app.last_output)
                self.assertEqual(len(exported.groups["tomo_A"]),5)
                self.assertEqual(len(exported.groups["tomo_B"]),3)
                self.assertEqual(exported.species,{rib:"Ribosome",comp:"Complex"})
                out_folder = directory/"split"
                out_folder.mkdir()
                self.assertEqual(len(app.export_species(out_folder)),3)

                # Drive the actual sampling dialog through Tk; set a manual override.
                def submit_override():
                    from particle_curator import SamplingDialog
                    box = next(w for w in root.winfo_children() if isinstance(w,SamplingDialog))
                    box.vars["volume_override"].set("9 10 11")
                    box.ok()
                root.after(100,submit_override)
                app.coordinates()
                settle()
                self.assertIn("Manual override",app.sampling.volume_source)
                np.testing.assert_array_equal(app.sampling.volume,[9,10,11])
            finally:
                root.destroy()


if __name__ == "__main__":
    unittest.main()
