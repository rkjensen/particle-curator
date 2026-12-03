import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from detail_views import CROP_SIDE, DetailViews, crop_slab, slab_image


class RecordingVolume:
    """Expose the array's slicing: reject any read other than a single 3D crop."""
    def __init__(self, data):
        self.data = data
        self.shape = data.shape
        self.keys = []

    def __getitem__(self, key):
        self.keys.append(key)
        assert len(key) == 3 and all(isinstance(s, slice) for s in key)
        return self.data[key]


class CropTests(unittest.TestCase):
    def setUp(self):
        z, y, x = np.indices((7,8,9), dtype=float)
        self.data = z*100 + y*10 + x

    def test_xyz_alignment_for_each_plane(self):
        for plane, normal, origin, step in (
                ("XY", 3, 343, (1,10)),
                ("XZ", 4, 343, (1,100)),
                ("YZ", 3, 343, (10,100))):
            with self.subTest(plane=plane):
                slab = crop_slab(self.data, (3,4,3), plane, side=3)
                expected = origin + np.array(
                    [[-step[1]-step[0], -step[1], -step[1]+step[0]],
                     [-step[0],0,step[0]],
                     [step[1]-step[0],step[1],step[1]+step[0]]])
                np.testing.assert_array_equal(slab.values, expected)
                self.assertEqual(slab.index,normal)
                self.assertEqual(slab.cross,(1,1))

    def test_slab_averages_adjacent_samples_and_ignores_nonfinite(self):
        z, y, x = np.indices((7,8,9), dtype=float)
        data = z**2 + y*10 + x
        data[4,4,3]=float("nan")
        slab = crop_slab(data, (3,4,3), "XY", thickness=3, side=3)
        self.assertEqual(slab.count,3)
        self.assertAlmostEqual(slab.values[1,1],(4+9)/2+43)
        self.assertAlmostEqual(slab.values[1,2],(4+9+16)/3+44,places=5)

    def test_edge_preserves_position_without_darkening_valid_data(self):
        slab = crop_slab(self.data, (.25,-.25,0), "XY", thickness=7, side=3)
        self.assertEqual(slab.count,4)
        self.assertEqual(slab.cross,(1.25,.75))
        self.assertTrue(np.isnan(slab.values[0,:]).all())
        self.assertTrue(np.isnan(slab.values[:,0]).all())
        np.testing.assert_array_equal(slab.values[1:,1:],[[150,151],[160,161]])

    def test_cropped_reads_are_bounded(self):
        source = RecordingVolume(np.empty((90,100,150), dtype=np.float32))
        for plane in ("XY","XZ","YZ"):
            slab = crop_slab(source, (50,50,45), plane, thickness=7)
            self.assertEqual(slab.values.shape,(CROP_SIDE,CROP_SIDE))
        self.assertEqual(len(source.keys),3)
        for key in source.keys:
            self.assertEqual(sorted(s.stop-s.start for s in key),[7,CROP_SIDE,CROP_SIDE])

    def test_image_remains_centred_to_subpixel_accuracy(self):
        # Apply normalized contrast to an impulse just to the left of the
        # half-voxel centre. The image peak should remain left of the crosshair.
        data = np.zeros((3,7,7), dtype=float)
        data[1,3,3] = 100
        slab = crop_slab(data,(3.4,3,1),"XY",side=5)
        image = np.asarray(slab_image(slab,size=101))
        peak = int(np.argmax(image.max(0)))
        self.assertLess(peak,50)
        self.assertAlmostEqual(peak,42,delta=2)
        self.assertGreaterEqual(image[50,peak],240)

    def test_invalid_point_fails_without_reading(self):
        source = RecordingVolume(self.data)
        for point in ((-1,4,3),(np.nan,4,3),(3,4)):
            with self.assertRaises(ValueError):
                crop_slab(source,point,"XY")
        self.assertEqual(source.keys,[])


@unittest.skipUnless(os.environ.get("TEST_CURATOR_GUI"),"set TEST_CURATOR_GUI=1 with a display")
class DetailGuiTests(unittest.TestCase):
    def test_linked_panel_cache_and_thickness(self):
        import tkinter as tk

        root = tk.Tk()
        try:
            panel = DetailViews(root)
            panel.pack(fill="x")
            root.update()
            volume = SimpleNamespace(data=np.ones((10,20,20)))
            with patch("detail_views.crop_slab", wraps=crop_slab) as cropped:
                panel.update_view(volume,(10.2,10,5.1))
                self.assertEqual(cropped.call_count,3)
                self.assertTrue(all(k in panel._photos for k in ("XY","XZ","YZ")))
                panel.update_view(volume, (10.2,10,5.1))
                panel.update_view(volume, (10.2,10,5.1), invert=True)
                self.assertEqual(cropped.call_count,3)
                panel.set_thickness(5)
                self.assertEqual(cropped.call_count,6)
                self.assertEqual(panel._slabs["XY"].count,5)
                panel.update_view(volume,(-100,10,5))
                self.assertEqual(panel._photos,{})
                panel.update_view(None,None)
                self.assertEqual(panel._photos,{})
        finally:
            root.destroy()
