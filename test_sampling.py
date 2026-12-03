"""Regression tests for MRC/STAR coordinate-grid sampling inference."""
import unittest

import numpy as np

from sampling import StarSampling


STAR = """data_optics

loop_
_rlnOpticsGroup #1
_rlnOpticsGroupName #2
_rlnTomoTiltSeriesPixelSize #3
_rlnImagePixelSize #4
1 opticsA 1.5 6
2 opticsB 2.0 8

data_tomograms

loop_
_rlnTomoName #1
_rlnTomoTomogramBinning #2
'tomo A' 4
tomo_B 3

data_particles

loop_
_rlnTomoName #1
_rlnCoordinateX #2
_rlnCoordinateY #3
_rlnCoordinateZ #4
_rlnOpticsGroup #5
'tomo A' 10 10 10 1
tomo_B 20 20 20 2
tomo_B 30 30 30 02
"""


class SamplingTests(unittest.TestCase):
    def setUp(self):
        self.p = StarSampling(STAR)

    def test_scoped_optics_and_reconstruction_binning(self):
        a = self.p.resolve("tomo A", [0, 0, 0])
        b = self.p.resolve("tomo_B", [0, 0, 0])
        np.testing.assert_array_equal(a.volume, [6, 6, 6])
        np.testing.assert_array_equal(a.coordinate, [1.5, 1.5, 1.5])
        np.testing.assert_array_equal(a.factor, [4, 4, 4])
        np.testing.assert_array_equal(b.volume, [6, 6, 6])
        np.testing.assert_array_equal(b.coordinate, [2, 2, 2])
        np.testing.assert_array_equal(b.factor, [3, 3, 3])
        self.assertIn("reconstruction binning", a.volume_source)
        self.assertFalse(a.warnings)
        self.assertFalse(b.warnings)

    def test_prefer_header_and_report_disagreement(self):
        r = self.p.resolve("tomo A", [5, 5, 7])
        np.testing.assert_array_equal(r.volume, [5, 5, 7])
        self.assertEqual(r.volume_source, "MRC header")
        self.assertTrue(any("disagrees" in s for s in r.warnings))

    def test_manual_both_axes_then_recover_auto(self):
        r = self.p.resolve("tomo A", [5, 5, 7], volume_override=[4, 6, 8], coordinate_override=2)
        np.testing.assert_array_equal(r.factor, [2, 3, 4])
        self.assertEqual(r.coordinate_source, "Manual override")
        self.assertEqual(r.volume_source, "Manual override")
        self.assertFalse(r.warnings)
        np.testing.assert_allclose(self.p.resolve("tomo A", [5, 5, 7]).factor, [5/1.5, 5/1.5, 7/1.5])
        with self.assertRaises(ValueError):
            self.p.resolve("tomo A", None, coordinate_override=0)

    def test_no_assumption_of_same_group_or_reconstruction_pixel_size(self):
        r = self.p.resolve("unknown", None)
        self.assertIsNone(r.coordinate)
        self.assertTrue(np.isnan(r.volume).all())
        self.assertTrue(any("Conflicting" in s for s in r.warnings))
        self.assertTrue(any("assumes 1:1" in s for s in r.warnings))
        r = self.p.resolve("unknown", None, optics_groups=("2",))
        self.assertTrue(np.isnan(r.volume).all())
        np.testing.assert_array_equal(r.coordinate, [2, 2, 2])

    def test_partial_header_uses_reconstruction_sampling(self):
        r = self.p.resolve("tomo A", [6, 0, -1])
        np.testing.assert_array_equal(r.volume, [6, 6, 6])
        self.assertIn("MRC header + STAR", r.volume_source)

    def test_ignore_extracted_particle_sampling_and_subtomogram_binning(self):
        p = StarSampling("""data_optics
_rlnImagePixelSize 6
_rlnTomoSubtomogramBinning 3
""")
        r = p.resolve("tomo_A", [8, 8, 8])
        self.assertIsNone(r.coordinate)
        np.testing.assert_array_equal(r.volume, [8, 8, 8])
        np.testing.assert_array_equal(r.factor, [1, 1, 1])

    def test_scalar_single_dataset_and_crlf(self):
        p = StarSampling(("data_global\n_rlnTomoTomogramBinning 5\n"
                          "_rlnTomoTiltSeriesPixelSize 2.1\n").replace("\n", "\r\n"))
        r = p.resolve("tomo_A", [0, 0, 0])
        np.testing.assert_allclose(r.factor, [5, 5, 5])
        np.testing.assert_allclose(r.volume, [10.5, 10.5, 10.5])
