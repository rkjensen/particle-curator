import unittest
import numpy as np
from particle_gallery import crop_thumbnail,thumbnail_image,BOX_FACTOR

class GalleryCropTests(unittest.TestCase):
    def test_physical_fractional_centres_and_planes(self):
        z,y,x=np.indices((40,48,64),dtype=np.float32)
        data=x+2*y+3*z
        xyz=np.array([25.25,22.5,18.75]);v=np.array([4.,8.,12.])
        for plane,(a,b,c) in {"XY":(0,1,2),"XZ":(0,2,1),"YZ":(1,2,0)}.items():
            img=crop_thumbnail(data,xyz,v,48,plane,size=9)
            expected=xyz.copy();expected[c]=np.floor(xyz[c]+.5)
            self.assertAlmostEqual(float(img[4,4]),float(expected@[1,2,3]),places=4)
            self.assertAlmostEqual(float(img[4,5]-img[4,4]),48*BOX_FACTOR/9/v[a]*[1,2,3][a],places=4)
            self.assertAlmostEqual(float(img[5,4]-img[4,4]),48*BOX_FACTOR/9/v[b]*[1,2,3][b],places=4)
    def test_slab_averages_distinct_slices_in_all_planes(self):
        z,y,x=np.indices((21,21,21),dtype=np.float32)
        data=x*x+2*y*y+3*z*z+x*y*z
        xyz=[10,10,10]
        # At size 9 and box 9 voxels, the central sample and each
        # neighboring pixel coincide with integer voxels.
        for plane,(a,b,c) in {"XY":(0,1,2),"XZ":(0,2,1),"YZ":(1,2,0)}.items():
            for n in (1,3,5):
                actual=crop_thumbnail(data,xyz,[1]*3,6,plane,thickness=n,size=9)
                key=[slice(6,15)]*3
                key[2-c]=slice(10-n//2,11+n//2)
                expected=data[tuple(key)].mean(axis=2-c)
                np.testing.assert_allclose(actual,expected,rtol=1e-6)
                if n>1:self.assertFalse(np.allclose(actual,crop_thumbnail(data,xyz,[1]*3,6,plane,size=9)))
        edge=crop_thumbnail(data,[10,10,0],[1]*3,6,"XY",thickness=5,size=9)
        np.testing.assert_allclose(edge,data[:3,6:15,6:15].mean(axis=0),rtol=1e-6)

    def test_edges_and_missing_voxel(self):
        data=np.ones((20,20,20),np.float32)
        a=crop_thumbnail(data,[0,0,0],[5]*3,100,size=21)
        self.assertTrue(np.isnan(a[0,0]))
        self.assertEqual(a[10,10],1)
        self.assertEqual(np.asarray(thumbnail_image(a))[0,0],35)
        with self.assertRaises(ValueError):crop_thumbnail(data,[1,1,1],[np.nan]*3,100)
    def test_large_physical_box_bounded_output(self):
        a=crop_thumbnail(np.ones((8,8,8)),[3,3,3],[1]*3,100000,size=21)
        self.assertEqual(a.shape,(21,21))
        self.assertEqual(a[10,10],1)
