"""Blenderを起動せず、4種類の弓の寸法と引いたときの形、見本の矢を検査する。"""

import unittest
from collections import Counter
from itertools import pairwise

import numpy as np
from numpy.linalg import norm

from wakyu import SIZES, Wakyu, arrow, gauge
from wakyu.gara import GARA, HOLD, SHAKU, YAZURI, rattan
from wakyu.profile import TIPS, pins, rays

# 弓の長さ、張り顔、フルドロー。計算に使う値とは別に、ここにも書いて照合する。
SPEC = {
    "namisun": (2210.0, 150.0, 850.0),
    "nisun_nobi": (2270.0, 155.0, 900.0),
    "yonsun_nobi": (2330.0, 160.0, 950.0),
    "konari_issun_zume": (2180.0, 150.0, 825.0),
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
                    # 弦の端は、弭の厚みの中心から決まった距離にある。
                    np.testing.assert_allclose(
                        norm(p.arc[TIPS] - q[[0, 30]], axis=1),
                        bow.seat,
                        atol=0.00001,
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
                # 古成は握りの下がまっすぐなので、鳥打ちの張り出しが小さい。弦は弭の面に掛かる。
                old = kind == "konari_issun_zume"
                self.assertTrue((1.1 if old else 1.15) < depth[peak] / depth[460] < 1.3)
                self.assertLess(abs(depth[TIPS]).max(), 20.0)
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

    def test_section(self):
        # 断面は、弦側が的側より狭い。矢摺り節の厚みは7分。弦は弓身に当たらない。
        for kind, (_, brace, full) in SPEC.items():
            with self.subTest(kind):
                bow = Wakyu(kind)
                a = np.r_[bow.a0[0], (bow.a0[:-1] + bow.a0[1:]) / 2, bow.a0[-1]]
                for i in (100, 200, 300, 400, 460, 550, 650):
                    depth = bow.cross[i] @ [np.cos(a[i]), 0.0, -np.sin(a[i])]
                    side = abs(bow.cross[i][:, 1])
                    t = np.ptp(depth) / 4
                    self.assertLess(
                        side[depth < -t].max(), 0.85 * side[depth > t].max()
                    )
                depth = bow.cross[432] @ [np.cos(a[432]), 0.0, -np.sin(a[432])]
                self.assertAlmostEqual(np.ptp(depth), 7 * 100 / 33, delta=0.1)
                for d in (brace, brace + 50.0, 400.0, full):
                    p = bow.evaluate(d)
                    ring = p.mesh[:17304].reshape(721, 24, 3)
                    ring = ring[TIPS[0] + 3 : TIPS[1] - 2]
                    q = pins(p.mesh)
                    back = np.interp(ring[:, :, 2], q[::-1, 2], q[::-1, 0])
                    self.assertGreater((ring[:, :, 0] - back).min(), 2.0)

    def test_gara(self):
        # 数の決まった籐。矢摺籐と弭のきわの籐は数に入れない。
        for size in SIZES.values():
            for gara in GARA:
                with self.subTest((size.label, gara)):
                    up, low, plain = rattan(gara, size.length)
                    n = {"重籐": (36, 28), "相位弓": (22, 15)}.get(gara, (0, 0))
                    self.assertEqual((len(up), len(low)), n)
                    self.assertTrue(all(b < YAZURI[0] for _, b in up))
                    self.assertTrue(all(a >= HOLD[1] for a, _ in low))
                    every = sorted(up + low + plain)
                    self.assertGreaterEqual(every[0][0], 0)
                    self.assertLessEqual(every[-1][1], 720)
                    for (_, end), (start, _) in pairwise(every):
                        self.assertLessEqual(end, start)
        # 相位弓の寄せ方。握りから数える。
        up, low, _ = rattan("相位弓", 2210.0)
        for rings, expected in ((up[::-1], [7, 3, 5, 7]), (low, [3, 5, 7])):
            gaps = np.array([b[0] - a[1] for a, b in pairwise(rings)])
            cut = np.flatnonzero(gaps > 10) + 1
            self.assertEqual(np.diff(np.r_[0, cut, len(rings)]).tolist(), expected)
        # 尺籐は、握りのすぐ上から一尺。
        for size in SIZES.values():
            a, b = max(rattan("尺籐", size.length)[2], key=lambda r: r[1] - r[0])
            self.assertEqual(b, HOLD[0])
            self.assertAlmostEqual((b - a) * size.length / 720, SHAKU, delta=2.0)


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
