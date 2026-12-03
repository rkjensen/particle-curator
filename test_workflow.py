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
                with patch("particle_curator.BatchDialog",return_value=SimpleNamespace(result=("tomogram","remove"))):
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

                with patch("particle_curator.messagebox.askyesno",return_value=True) as confirm:
                    drag()
                self.assertEqual(set(app.project.groups["tomo_A"]),{2,3})
                self.assertEqual(len(app.project.undo_stack),1)
                self.assertIn("Whole tomogram",confirm.call_args.args[1])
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
