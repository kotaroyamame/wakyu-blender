"""Blenderを起動せず、2種類のプロファイルを検査する。"""

import unittest

import numpy as np
from numpy.linalg import norm

from wakyu import Wakyu, gauge
from wakyu.profile import pins


class TestWakyu(unittest.TestCase):
    def test_marks_and_lengths(self):
        model = Wakyu()
        previous = None
        for d in np.arange(194.0, 988.0, 1.0):
            p = model.evaluate(d)
            self.assertTrue(np.isfinite(p.mesh).all())
            self.assertEqual(p.mesh.shape, (17676, 3))
            q = pins(p.mesh)
            np.testing.assert_allclose(
                q[[0, 15, 30]], [p.top, p.nock, p.bottom], atol=0.00001
            )
            np.testing.assert_allclose(p.arc[[1, 719]], q[[0, 30]], atol=0.00001)
            np.testing.assert_allclose(p.arc[460], np.zeros(3), atol=0.00001)
            np.testing.assert_allclose(np.diff(q[:16], n=2, axis=0), 0.0, atol=0.00001)
            np.testing.assert_allclose(np.diff(q[15:], n=2, axis=0), 0.0, atol=0.00001)
            np.testing.assert_allclose(
                norm(np.diff(p.arc, axis=0), axis=1), model.ds, rtol=0, atol=0.00001
            )
            np.testing.assert_allclose(p.cords, model.lengths, rtol=0, atol=0.00001)
            self.assertAlmostEqual(model.ds.sum(), 2330.0, places=5)
            self.assertAlmostEqual(-p.nock[0], d, places=5)
            if d >= 224.0:
                if previous is not None:
                    self.assertLess(p.top[0], previous.top[0])
                    self.assertLess(p.bottom[0], previous.bottom[0])
                    self.assertGreater(gauge(p.arc)[0], gauge(previous.arc)[0])
                previous = p

    def test_control(self):
        b = Wakyu()
        start = b.pull(0.0)
        np.testing.assert_allclose(
            [start.top[0], start.bottom[0]], -194.0, atol=0.00001
        )
        p = b.pull(30.0)
        np.testing.assert_allclose(p.mesh, b.start, rtol=0, atol=0.00001)
        np.testing.assert_allclose(p.top[:2], p.bottom[:2], atol=0.00001)
        self.assertAlmostEqual(p.top[0] - p.nock[0], 30.0, places=5)
        self.assertAlmostEqual(gauge(b.evaluate(530.0).arc)[0], 53.47, places=2)
        for x in (193.9, 987.1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                b.evaluate(x)

    def test_illustration(self):
        b = Wakyu("v22")
        for i, d in enumerate((143.0, 565.0, 987.0)):
            np.testing.assert_array_equal(b.evaluate(d).mesh, b.src[i])
        np.testing.assert_allclose(
            b.evaluate(354.0).mesh, (b.src[0] + b.src[1]) / 2.0, atol=0.000001
        )
        with self.assertRaises(ValueError):
            Wakyu("other")


if __name__ == "__main__":
    unittest.main()
