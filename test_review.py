"""Review queue order, status persistence and undo compatibility."""
import os
from pathlib import Path
import tempfile
import unittest

from model import StarProject
from review import ReviewQueue


class ReviewTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        src = Path(tmp.name)/"p.star"
        src.write_text("""data_particles
loop_
_rlnTomoName #1
_rlnCoordinateX #2
_rlnCoordinateY #3
_rlnCoordinateZ #4
_rlnAutopickFigureOfMerit #5
_rlnImageName #6
_rlnCustomScore #7
B 1 1 1 0.9 imgs.mrcs 3
A 1 1 1 ? imgs.mrcs ?
B 1 1 2 0.2 imgs.mrcs 8
A 1 1 2 0.65 imgs.mrcs 9
A 1 1 3 0.52 imgs.mrcs ?
""",encoding="utf-8")
        self.project = StarProject(src)
        self.review = ReviewQueue(self.project)

    def test_file_order_stable_across_tomograms(self):
        self.assertEqual([self.review.step(1) for _ in range(5)],[1,3,4,0,2])
        self.assertEqual(self.review.step(1),1)
        self.assertEqual(self.review.step(-1),2)
        self.review.current = None
        self.assertEqual(self.review.step(-1,tomo="A"),4)
        self.assertIsNone(self.review.step(1,tomo="A",eligible_tomos={"B"}))
        self.assertEqual(self.review.step(1,eligible_tomos={"B"}),0)

    def test_score_sorting_and_missing(self):
        score = self.review.score_columns[0]
        self.assertEqual(score,"rlnAutopickFigureOfMerit")
        self.assertIn("rlnCustomScore",self.review.score_columns)
        self.assertNotIn("rlnImageName",self.review.score_columns)
        self.assertEqual([self.review.step(1,score=score) for _ in range(5)],[0,3,4,2,1])
        self.review.current = None
        self.assertEqual([self.review.step(1,score=score,cutoff=.5) for _ in range(5)],[4,3,2,0,1])
        with self.assertRaises(ValueError):
            self.review.step(1,score=score,cutoff=float("nan"))

    def test_marks_are_non_destructive_and_reversible_across_STAR_changes(self):
        self.assertTrue(self.review.mark(1,"keep"))
        self.assertTrue(self.review.mark(3,"reject"))
        self.assertTrue(self.review.mark(4,"unsure"))
        self.assertEqual(self.review.rejected("A"),[3])
        self.assertEqual(self.review.counts("A"),{"keep":1,"reject":1,"unsure":1,"pending":0,"total":3})
        self.assertIsNone(self.review.step(1,tomo="A",pending_only=True))
        self.assertEqual(self.review.step(1,tomo="A"),1)
        self.assertFalse(self.project.dirty)
        self.project.remove(3)
        self.assertEqual(self.review.rejected("A"),[])
        self.assertNotIn("3",self.review.export())
        self.project.undo()
        self.assertEqual(self.review.rejected("A"),[3])

    def test_settings_marks_and_cache_roundtrip(self):
        self.assertEqual(self.review.step(1),1)
        old = self.review._order
        self.review.mark(1,"reject")
        self.assertEqual(self.review.step(1,pending_only=True),3)
        self.assertIs(self.review._order,old)
        self.review.mark(3,"keep")
        marks = self.review.export()
        self.assertEqual(marks,{"1":"reject","3":"keep"})
        other = ReviewQueue(self.project)
        other.restore(marks)
        self.assertEqual(other.export(),marks)
        self.assertTrue(other.mark(1,None))
        self.assertEqual(other.export(),{"3":"keep"})
        with self.assertRaises(ValueError):
            other.restore({"1":"invalid"})
        self.assertEqual(other.export(),{"3":"keep"})


@unittest.skipUnless(os.environ.get("TEST_CURATOR_GUI"),"set TEST_CURATOR_GUI=1 with a display")
class ReviewPanelTests(unittest.TestCase):
    def test_controls_fit_and_dispatch_at_compact_width(self):
        import tkinter as tk
        from tkinter import ttk
        from review import ALL_TOMOS, ReviewPanel
        root = tk.Tk()
        try:
            root.geometry("650x170")
            got = []
            panel = ReviewPanel(root,on_step=lambda d:got.append(d),
                                on_mark=lambda label:got.append(label),
                                on_remove_rejected=lambda:got.append("remove"))
            panel.pack(fill="x")
            panel.set_score_columns(["rlnAutopickFigureOfMerit"])
            panel.restore({"scope":ALL_TOMOS,"score":"rlnAutopickFigureOfMerit","cutoff":.5,
                           "pending_only":False,"advance":False})
            root.update()
            self.assertEqual(panel.settings(),{"scope":ALL_TOMOS,
                "score":"rlnAutopickFigureOfMerit","cutoff":"0.5","pending_only":False,"advance":False})
            children = [w for row in panel.winfo_children() for w in row.winfo_children()]
            for action in ("Next","Keep","Reject","Unsure","Clear mark","Remove rejected..."):
                button = next(w for w in children if isinstance(w,ttk.Button) and w.cget("text")==action)
                self.assertTrue(button.winfo_ismapped(),action)
                button.invoke()
            self.assertEqual(got,[1,"keep","reject","unsure",None,"remove"])
        finally:
            root.destroy()
