"""Batch-edits and lasso regression tests."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from batch import lasso_ids, screen_lasso_ids
from model import StarProject


class LassoTests(unittest.TestCase):
    def setUp(self):
        self.pts = np.array([
            (2, 2, 2), (3, 2, 2.45), (3, 3, 3), (2, 3, 4.1),
            (7, 7, 2), (1, 1, 2), (2, 2, 11), (float("nan"), 2, 2),
        ])
        self.ids = np.arange(len(self.pts))*5 + 2
        self.area = [(2, 2), (4.5, 2), (4.5, 4.5), (2, 4.5)]
        self.defaults = dict(axes=(0, 1, 2), slice_index=2, scope="slice",
                             depth=1, dims=(10, 10, 10), offset=(0, 0),
                             scale=1, viewport=(15, 15))

    def select(self, area=None, **settings):
        return lasso_ids(self.ids, self.pts, self.area if area is None else area,
                         **(self.defaults | settings)).tolist()

    def test_scopes_and_bounds(self):
        self.assertEqual(self.select(), [2, 7])
        self.assertEqual(self.select(scope="slab"), [2, 7, 12])
        self.assertEqual(self.select(scope="tomogram"), [2, 7, 12, 17])
        self.assertEqual(self.select(scope="tomogram", viewport=(3, 15)), [2, 17])
        self.assertEqual(self.select(scope="slab", depth=0), [2, 7])

    def test_visible_scope_uses_rendered_ids_not_center_depth(self):
        # IDs 12 and 17 have centers outside the current slice; only 12
        # intersects the rendered sphere in this example. 22 is outside polygon.
        self.assertEqual(self.select(scope="visible",visible_ids={2,12,22}),[2,12])
        self.assertEqual(self.select(scope="visible",visible_ids=set()),[])
        self.assertEqual(self.select(scope="visible",visible_ids={2,32,37}),[2])
        with self.assertRaises(ValueError):
            self.select(scope="visible")

    def test_screen_path_matches_visible_scope_and_benchmark(self):
        from time import perf_counter
        rng=np.random.default_rng(42)
        n=100000
        xyz=rng.uniform(0,999,(n,3))
        ids=np.arange(n)
        visible=(abs(xyz[:,2]-500)<10)
        chosen=ids[visible]
        xy=xyz[visible,:2]+.5
        polygon=[(100,100),(800,100),(850,750),(100,800)]
        kw=dict(axes=(0,1,2),slice_index=500,scope="visible",depth=1,
                dims=(1000,1000,1000),offset=(0,0),scale=1,viewport=(1000,1000),
                visible_ids=set(chosen))
        t=perf_counter()
        for _ in range(5):full=lasso_ids(ids,xyz,polygon,**kw)
        full_ms=(perf_counter()-t)*200
        t=perf_counter()
        for _ in range(5):fast=screen_lasso_ids(chosen,xy,polygon,(1000,1000))
        fast_ms=(perf_counter()-t)*200
        np.testing.assert_array_equal(full,fast)
        print(f"LASSO BENCHMARK n={n} visible={len(chosen)} selected={len(fast)} full_ms={full_ms:.3f} screen_ms={fast_ms:.3f}",flush=True)

    def test_canvas_transform_and_other_plane(self):
        # XZ at Y==2 : XZ(2,2) and XZ(3,2.45). Canvas X uses a different origin.
        self.assertEqual(self.select(area=[(3, 5), (5, 5), (8, 8), (3, 8)],
                                     axes=(0, 2, 1), offset=(-2, 0), scale=2), [2, 7])

    def test_self_intersection_boundary_and_degenerate(self):
        points = np.array([(1, 0, 0), (1, 2, 0), (0, 1, 0), (1, 1, 0), (0, 0, 0)])
        # Canvas corners (0.5,0.5) and (2.5,2.5) match particle centers.
        crossed = [(0.5, 0.5), (2.5, 2.5), (0.5, 2.5), (2.5, 0.5)]
        got = lasso_ids(list(range(5)), points, crossed, **(self.defaults | {"slice_index":0}))
        self.assertEqual(got.tolist(), [0, 1, 3, 4])
        self.assertEqual(self.select(area=[(0, 0), (1, 1), (2, 2)]), [])
        self.assertEqual(self.select(area=[]), [])
        self.assertEqual(self.select(area=[(0, 0), (1, 1)]), [])

    def test_invalid_scope(self):
        with self.assertRaises(ValueError):
            self.select(scope="project")


class BatchModelTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.star = Path(self.temp.name) / "in.star"
        self.star.write_text("""data_particles
loop_
_rlnTomoName #1
_rlnCoordinateX #2
_rlnCoordinateY #3
_rlnCoordinateZ #4
tomoA 1 1 1
tomoA 2 2 2
tomoB 3 3 3
""")
        self.p = StarProject(self.star)

    def test_remove_single_undo_with_added_particle_and_duplicate_ids(self):
        p = self.p
        fresh = p.add("tomoA", (4, 5, 6))
        before = p.revision
        before_history_length = len(p.undo_stack)
        snapshot = p.rows.copy()
        p.saved_mark = p.mark
        self.assertEqual(p.remove_many([np.int64(0), fresh, 0, 999]), 2)
        self.assertEqual(set(p.rows), {1, 2})
        self.assertTrue(p.dirty)
        self.assertEqual(p.revision, before+1)
        self.assertEqual(len(p.undo_stack), before_history_length+1)
        self.assertEqual(len(p.add_ids), 0)
        p.undo()
        self.assertEqual(p.rows, snapshot)
        self.assertEqual(p.groups["tomoA"], {0, 1, fresh})
        self.assertEqual(p.add_ids, {fresh})
        self.assertFalse(p.dirty)
        p.redo()
        self.assertEqual(set(p.rows), {1, 2})
        self.assertEqual(p.groups["tomoA"], {1})
        self.assertTrue(p.dirty)

    def test_reassign_one_undo_redo_and_preserve_noop_history(self):
        p = self.p
        a, b = p.define_species("Ribosome"), p.define_species("Complex")
        p.assign(0, a)
        p.assign(2, a)
        self.assertEqual(p.assign_many([0, 1, 1, 2, 999], b), 3)
        self.assertEqual(p.classes, {0:b, 1:b, 2:b})
        p.undo()
        self.assertEqual(p.classes, {0:a, 1:0, 2:a})
        rev = p.revision
        self.assertEqual(p.assign_many([1, 909], 0), 0)
        self.assertEqual(p.remove_many([]), 0)
        self.assertEqual(p.revision, rev)
        p.redo()
        self.assertEqual(p.classes, {0:b, 1:b, 2:b})
        self.assertEqual(p.assign_many([0, 2], 0), 2)
        self.assertEqual(p.classes, {0:0, 1:b, 2:0})
        dest = self.star.with_name("out.star")
        p.save(dest)
        self.assertEqual(StarProject(dest).classes, {0:0, 1:b, 2:0})

    def test_validation_cannot_partially_apply_batch(self):
        p = self.p
        snapshot = p.rows.copy()
        for bad in [True, np.bool_(False), 1.0, "1", -1, None]:
            with self.assertRaises(ValueError):
                p.remove_many([0, bad])
        with self.assertRaises(ValueError):
            p.assign_many([0, 1], 999)
        with self.assertRaises(ValueError):
            p.assign_many([0, 1], -1)
        self.assertEqual(p.rows, snapshot)
        self.assertFalse(p.dirty)
        self.assertFalse(p.undo_stack)


if __name__ == "__main__":
    unittest.main()
