"""Regression tests for raw/refined coordinates and non-destructive STAR export."""
import math
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from model import StarProject, Transform
from origins import OriginShifts, to_tomogram_frame, valid_voxel
from sampling import StarSampling


def particle_star(path, labels, rows, optics=""):
    fields = ("rlnTomoName","rlnCoordinateX","rlnCoordinateY","rlnCoordinateZ",*labels)
    text = optics+"\ndata_particles\nloop_\n"
    text += "".join(f"_{c} #{i+1}\n" for i,c in enumerate(fields))
    path.write_text(text+"\n".join(rows)+"\n",encoding="utf-8")
    return path


class OriginTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_pixel_coordinates_with_angstrom_offsets_and_rotation(self):
        source = particle_star(self.root/"src.star",
            ["rlnOriginXAngst","rlnOriginYAngst","rlnOriginZAngst","rlnTomoSubtomogramRot",
             "rlnTomoSubtomogramTilt","rlnTomoSubtomogramPsi","rlnAngleRot"],
            ["t 80 96 24 8 -4 12 0 0 0 90","t 80 96 24 8 0 0 90 90 0 77"])
        project = StarProject(source)
        origins = OriginShifts(project,StarSampling(project.text))
        trans = Transform(False,[100,100,100],[4,2,8],[4,4,4],0)
        raw = trans.display([project.xyz[0],project.xyz[1]])
        xyz, legacy, missing = origins.corrected([0,1],raw,"t",trans.voxel)
        self.assertEqual((legacy,missing),(0,0))
        # Nonzero particle Euler angle does not rotate the origin; only subtomogram does.
        np.testing.assert_allclose(xyz[0],[18,26,4.5])
        np.testing.assert_allclose(xyz[1],[20,28,6])

    def test_centered_angstrom_coordinates_with_anisotropic_reconstruction(self):
        filepath = particle_star(self.root/"centered.star",
            ["rlnOriginXAngst","rlnOriginYAngst","rlnOriginZAngst"],
            ["t 20 24 30 4 10 -12"])
        text = filepath.read_text()
        for axis in "XYZ":
            text = text.replace(f"rlnCoordinate{axis}",f"rlnCenteredCoordinate{axis}Angst")
        filepath.write_text(text)
        p = StarProject(filepath)
        trans = Transform(p.centered,[100,80,40],[2,4,6])
        raw = trans.display([p.xyz[0]])
        result, unscaled, no_voxel = OriginShifts(p,StarSampling(text)).corrected(
            [0],raw,"t",trans.voxel)
        self.assertEqual((unscaled,no_voxel),(0,0))
        np.testing.assert_allclose(result,[[58,43.5,27]])

    def test_general_relion_rotation_matrix(self):
        phi,theta,psi = map(math.radians,(22,46,-71))
        # Numeric rows independently from RELION's anglesToMatrix3 convention.
        cp,ct,cs = map(math.cos,(phi,theta,psi))
        sp,st,ss = map(math.sin,(phi,theta,psi))
        expected = np.array([[cs*ct*cp-ss*sp,cs*ct*sp+ss*cp,-cs*st],
                             [-ss*ct*cp-cs*sp,-ss*ct*sp+cs*cp,ss*st],
                             [st*cp,st*sp,ct]]) @ [2,3,-4]
        np.testing.assert_allclose(to_tomogram_frame([2,3,-4],(22,46,-71)),expected)

    def test_legacy_units_are_per_optics_and_angstrom_precedes_pixels(self):
        optics = """data_optics
loop_
_rlnOpticsGroup #1
_rlnOpticsGroupName #2
_rlnImagePixelSize #3
1 fine 2
2 coarse 4
"""
        source = particle_star(self.root/"src.star",
            ["rlnOpticsGroup","rlnOriginX","rlnOriginY","rlnOriginZ","rlnOriginZAngstrom"],
            ["t 20 24 28 1 4 0 1 ?", "t 20 24 28 2 4 0 1 ?", "t 20 24 28 2 4 0 1 6"],optics)
        project = StarProject(source)
        origins = OriginShifts(project,StarSampling(project.text))
        coords = np.array(list(project.xyz.values()))
        xyz, legacy, missing = origins.corrected([0,1,2],coords,"t",[4.,4.,4.])
        self.assertEqual((legacy,missing),(0,0))
        np.testing.assert_allclose(xyz,[[18,24,27.5],[16,24,27],[20,24,26.5]])
        np.testing.assert_allclose(origins.corrected([0],coords[:1],"t",[4.,4.,4.],legacy_override=8)[0],
                                   [[12,24,26]])

    def test_legacy_no_scale_warns_and_manual_override_does_not_change_raw_stars(self):
        source = particle_star(self.root/"src.star",["rlnOriginX","rlnOriginZAngstrom"],
                               ["t 20 24 28 2 ."])
        project = StarProject(source)
        before = project.rows[0]
        origins = OriginShifts(project,StarSampling(project.text))
        raw = np.array([project.xyz[0]])
        p, legacy, missing = origins.corrected([0],raw,"t",[8.,8.,8.])
        np.testing.assert_array_equal(p,raw)
        self.assertEqual((legacy,missing),(1,0))
        v = valid_voxel([np.nan]*3, [2,2,2],[4,4,4],False)
        p, legacy, missing = origins.corrected([0],raw,"t",v,legacy_override=[8,8,8])
        np.testing.assert_allclose(p,[[18,24,28]])
        self.assertEqual((legacy,missing),(0,0))
        self.assertFalse(project.dirty)
        project.add("t",[26,27,28])
        out = self.root/"out.star"
        project.save(out)
        reopened = StarProject(out)
        self.assertEqual(reopened.rows[0],before)
        self.assertEqual(reopened.rows[1][-2:],("0","0"))

    def test_missing_display_sampling_preserves_raw_position(self):
        source = particle_star(self.root/"src.star",["rlnOriginXAngst"],["t 4 5 6 8"])
        project = StarProject(source)
        raw = np.array([project.xyz[0]])
        voxel = valid_voxel([np.nan]*3,None,[1,1,1],False)
        p, legacy, missing = OriginShifts(project,StarSampling(project.text)).corrected([0],raw,"t",voxel)
        np.testing.assert_array_equal(p,raw)
        self.assertEqual((legacy,missing),(0,1))


@unittest.skipUnless(os.environ.get("TEST_CURATOR_GUI"),"set TEST_CURATOR_GUI=1 with a display")
class OriginGuiTests(unittest.TestCase):
    def test_refined_positions_default_for_render_inspect_and_remove(self):
        import tkinter as tk
        from demo import write_mrc
        from particle_curator import App
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            write_mrc(folder/"t.mrc",np.zeros((16,64,80)),voxel=(5,5,5))
            star = particle_star(folder/"in.star",["rlnOriginXAngst","rlnOriginZAngst"],
                                 ["t 48 32 12 100 20","t 61 24 12 5 0"])
            root = tk.Tk()
            errors = []
            root.report_callback_exception=lambda *e: errors.append(e)
            app = App(root)
            try:
                app.open_star(star)
                app.open_folder(folder)
                root.update()
                app.depth.set("0")
                # A 30 Å sphere intersects at most 2 neighbouring 5 Å slices;
                # raw centres four slices away must remain invisible.
                app.ring_diameter_text.set("30")
                self.assertTrue(app.sphere_rings.get())
                app.set_slice(8)
                app.draw_now()
                self.assertTrue(app.apply_origins.get())
                self.assertEqual([x[0] for x in app.visible],[0])
                ids, coords = app.get_points()
                np.testing.assert_allclose(coords[0],[28,32,8])
                x,y = app.visible[0][1:3]
                app.canvas.event_generate("<Button-1>",x=round(x),y=round(y))
                root.update()
                self.assertEqual(app.selected,0)
                self.assertIn("28.0, 32.0, 8.0",app.status.get())
                app.origin_toggle.invoke()
                app.draw_now()
                self.assertFalse(app.visible)
                app.origin_toggle.invoke()
                app.draw_now()
                self.assertEqual(len(app.visible),1)
                app.canvas.event_generate("<Button-3>",x=round(x),y=round(y))
                root.update()
                self.assertNotIn(0,app.project.rows)
                app.undo()
                self.assertEqual(app.project.xyz[0],(48,32,12))
                self.assertFalse(app.project.dirty)
                self.assertFalse(errors, errors)
            finally:
                root.destroy()
