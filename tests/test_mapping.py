import unittest
import numpy as np

from skfem.mesh import MeshHex, MeshQuad
from skfem.element import ElementHex1, ElementQuad1
from skfem.assembly import FacetBasis


class TestInverseMapping(unittest.TestCase):
    """Test that inverse mapping works for non-rectangular elements."""

    element = ElementQuad1

    def initialize_meshes(self):
        m0 = MeshQuad()
        m = MeshQuad([[0, 1, 1, 0],
                      [0, .9, 1, 1]],
                     m0.t)
        return m

    def within_refelem(self, y):
        return ((np.abs(y) < 1. + 1e-12).all()
                and (np.abs(y) > 0. - 1e-12).all())

    def runTest(self):
        m = self.initialize_meshes()
        e = self.element()
        fb = FacetBasis(m, e)

        x = fb.mapping.G(fb.X, find=fb.find)
        Y0 = fb.mapping.invF(x, tind=fb.mesh.f2t[0, fb.find])

        assert self.within_refelem(Y0)


class TestInverseMappingHex(TestInverseMapping):

    element = ElementHex1

    def initialize_meshes(self):
        m0 = MeshHex()
        m = MeshHex(np.array([[0., 0., 0.],
                              [0., 0., 1.],
                              [0., 1., 0.],
                              [1., 0.7, 0.7],
                              [0., 1., 1.],
                              [1., 0., 1.],
                              [1., 1., 0.],
                              [1., 1., 1.]]).T, m0.t)
        return m


class TestInverseMappingLargeOffset(unittest.TestCase):
    """Test inverse mapping when coordinates are much larger than cells."""

    def test_large_offset(self):
        x = np.linspace(0, 100, 101)
        m = MeshQuad.init_tensor(x, x)
        p = m.p + .15 * np.random.default_rng(0).uniform(-1, 1, m.p.shape)
        # The default tolerance must account for floating-point cancellation
        # in x - F when the mesh is translated far from the origin.
        FacetBasis(MeshQuad(p + 1e5, m.t), ElementQuad1())

