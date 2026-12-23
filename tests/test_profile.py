"""Blenderを起動せず、3種類の弓の寸法と引いたときの形、見本の矢を検査する。"""

import unittest
from collections import Counter

import numpy as np
from numpy.linalg import norm

from wakyu import Wakyu, arrow, gauge
from wakyu.profile import pins, rays

# 弓の長さ、張り顔、フルドロー。計算に使う値とは別に、ここにも書いて照合する。
SPEC = {
    "namisun": (2210.0, 150.0, 850.0),
    "nisun_nobi": (2270.0, 155.0, 900.0),
    "yonsun_nobi": (2330.0, 160.0, 950.0),
}


def tape(line):
    """曲線にメジャーを沿わせた長さ。"""
    return norm(np.diff(line, axis=0), axis=1).sum()


class TestWakyu(unittest.TestCase):
    def test_dimensions(self):
        for kind, (length, brace, full) in SPEC.items():
            with self.subTest(kind):
                bow = Wakyu(kind)
                self.assertEqual((bow.minimum, bow.maximum), (brace, full))
                strung, drawn = bow.evaluate(brace), bow.evaluate(full)
                for p in (strung, drawn):
                    self.assertAlmostEqual(tape(p.arc), length, places=5)
                # 張り顔では弦がまっすぐで、矢に直角。
                q = pins(strung.mesh)
                np.testing.assert_allclose(q[:, 0], q[15, 0], atol=0.00001)
                np.testing.assert_allclose(strung.cords.sum(), tape(q), atol=0.00001)
                # 握りの中央の断面で、弦側の面から弦まで。
                face = strung.mesh.reshape(-1, 3)[460 * 24 : 461 * 24, 0].min()
                self.assertAlmostEqual(face - q[15, 0], brace, delta=0.1)
                # フルドローも同じ面の位置から測る。
                self.assertAlmostEqual(face - drawn.nock[0], full, delta=0.1)

    def test_shape_over_the_draw(self):
        for kind, (length, brace, full) in SPEC.items():
            with self.subTest(kind):
                bow = Wakyu(kind)
                previous = None
                for d in np.append(np.arange(brace, full), full):
                    p = bow.evaluate(d)
                    self.assertTrue(np.isfinite(p.mesh).all())
                    self.assertEqual(p.mesh.shape, (17676, 3))
                    q = pins(p.mesh)
                    np.testing.assert_allclose(
                        q[[0, 15, 30]], [p.top, p.nock, p.bottom], atol=0.00001
                    )
                    np.testing.assert_allclose(
                        p.arc[[1, 719]], q[[0, 30]], atol=0.00001
                    )
                    np.testing.assert_allclose(p.arc[460], np.zeros(3), atol=0.00001)
                    for side in (q[:16], q[15:]):
                        np.testing.assert_allclose(
                            np.diff(side, n=2, axis=0), 0.0, atol=0.00001
                        )
                    # 弓身の各区間と、上下それぞれの弦は伸び縮みしない。
                    np.testing.assert_allclose(
                        norm(np.diff(p.arc, axis=0), axis=1), bow.ds, atol=0.00001
                    )
                    np.testing.assert_allclose(p.cords, bow.lengths, atol=0.00001)
                    self.assertAlmostEqual(tape(p.arc), length, places=5)
                    self.assertAlmostEqual(-p.nock[0], d + bow.face, places=5)
                    if previous is not None:
                        # 引くほど弭が弦側へ寄り、弓が前へ張り出す。途中で飛ばない。
                        self.assertLess(p.top[0], previous.top[0])
                        self.assertLess(p.bottom[0], previous.bottom[0])
                        self.assertGreater(gauge(p.arc)[0], gauge(previous.arc)[0])
                        step = norm(p.mesh - previous.mesh, axis=1).max()
                        self.assertLess(step, 1.001)
                    previous = p

    def test_nari(self):
        # 和弓に共通の成り。弦からいちばん離れるのは握りより上の鳥打ちで、弭は弦に沿う。
        for kind, (length, brace, _) in SPEC.items():
            with self.subTest(kind):
                p = Wakyu(kind).evaluate(brace)
                depth = p.arc[:, 0] - p.nock[0]
                peak = depth.argmax()
                self.assertTrue(0.35 < peak / 720 < 0.5, peak)
                self.assertTrue(1.15 < depth[peak] / depth[460] < 1.3)
                self.assertLess(abs(depth[[1, 719]]).max(), 0.001)
                # 張り顔に波打ちがない。傾きの増減が入れ替わるのは4か所だけ。
                step = np.diff(rays(p.arc))
                self.assertEqual(np.count_nonzero(np.diff(np.sign(step))), 4)

    def test_control(self):
        for kind, (_, brace, full) in SPEC.items():
            with self.subTest(kind):
                bow = Wakyu(kind)
                np.testing.assert_array_equal(
                    bow.pull(30.0).mesh, bow.evaluate(brace + 30.0).mesh
                )
                for x in (brace - 0.1, full + 0.1, np.nan, np.inf):
                    with self.assertRaises(ValueError):
                        bow.evaluate(x)
        for kind in ("v22", "kyudo233", "other"):
            with self.assertRaises(ValueError):
                Wakyu(kind)


class TestArrow(unittest.TestCase):
    def test_sample(self):
        a = arrow.sample()
        v = a.vertices
        # 筈の端が原点、先が +X、いちばん高い羽が +Z。
        self.assertAlmostEqual(v[:, 0].min(), 0.0)
        self.assertAlmostEqual(v[:, 0].max(), arrow.LENGTH)
        self.assertAlmostEqual(v[v[:, 2].argmax(), 1], 0.0, delta=0.5)
        self.assertEqual(len(a.faces), len(a.paint))
        self.assertEqual(len(a.faces), len(a.smooth))
        self.assertEqual(set(a.paint), set(range(len(arrow.PAINTS))))
        # どの部品も閉じていて、面は外を向く。
        edges = Counter(e for f in a.faces for e in zip(f, f[1:] + f[:1]))
        for (p, q), n in edges.items():
            self.assertEqual((n, edges[q, p]), (1, 1))
        volume = sum(
            np.linalg.det(v[[f[0], f[i], f[i + 1]]])
            for f in a.faces
            for i in range(1, len(f) - 1)
        )
        self.assertGreater(volume, 0.0)

    def test_vane(self):
        # 羽山は箆の表面から測る。筈側の端は筈のほうへとがり、先のほうは箆に収まる。
        root, edge, high = arrow.vane()
        self.assertAlmostEqual(high.max() - arrow.RADIUS, arrow.RIDGE, delta=0.01)
        self.assertLess(edge[0], root[0] - 10.0)
        self.assertLess(high[-1] - arrow.RADIUS, 1.0)

    def test_fit(self):
        for kind, (_, brace, _) in SPEC.items():
            with self.subTest(kind):
                # 弦は筈の溝に収まる。
                p = Wakyu(kind).evaluate(brace)
                string = p.mesh[17304:].reshape(31, 12, 3)[15]
                self.assertLess(abs(string[:, 1] - p.nock[1]).max(), arrow.GROOVE / 2)


if __name__ == "__main__":
    unittest.main()
