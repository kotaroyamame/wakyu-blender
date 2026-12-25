"""Blenderを起動せず、7種類の弓の寸法と引いたときの形、弭槍、見本の矢を検査する。"""

import unittest
from collections import Counter
from itertools import pairwise

import numpy as np
from numpy.linalg import norm

from wakyu import SIZES, Wakyu, arrow, gauge
from wakyu.gara import GARA, HOLD, NODES, SHAKU, YAZURI, coat, rattan
from wakyu.profile import CORD, TIPS, WOOD, pins, rays
from wakyu.spear import BLADE, NECK, PIN, ROWS, spear

# 弓の長さ、張り顔、フルドロー。計算に使う値とは別に、ここにも書いて照合する。
SPEC = {
    "namisun": (2210.0, 150.0, 850.0),
    "nisun_nobi": (2270.0, 155.0, 900.0),
    "yonsun_nobi": (2330.0, 160.0, 950.0),
    "konari_issun_zume": (2180.0, 150.0, 825.0),
    "maruki": (2380.0, 150.0, 900.0),
    "maruki_hazuyari": (2380.0, 150.0, 900.0),
    "fusetake": (2360.0, 150.0, 850.0),
}
# 反り返しのある、今の和弓と同じ成りの弓。
CURVED = ("namisun", "nisun_nobi", "yonsun_nobi", "konari_issun_zume")


def tape(line):
    """曲線にメジャーを沿わせた長さ。"""
    return norm(np.diff(line, axis=0), axis=1).sum()


def closed(test, v, faces):
    """どの部品も閉じていて、面は外を向く。"""
    edges = Counter(e for f in faces for e in zip(f, f[1:] + f[:1]))
    for (p, q), n in edges.items():
        test.assertEqual((n, edges[q, p]), (1, 1))
    volume = sum(
        np.linalg.det(v[[f[0], f[i], f[i + 1]]])
        for f in faces
        for i in range(1, len(f) - 1)
    )
    test.assertGreater(volume, 0.0)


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
                count = 17676 + (len(bow.spear.vertices) if bow.spear else 0)
                previous = None
                for d in np.append(np.arange(brace, full), full):
                    p = bow.evaluate(d)
                    self.assertTrue(np.isfinite(p.mesh).all())
                    self.assertEqual(p.mesh.shape, (count, 3))
                    q = pins(p.mesh)
                    np.testing.assert_allclose(
                        q[[0, 15, 30]], [p.top, p.nock, p.bottom], atol=0.00001
                    )
                    # 弦の端は、弭の厚みの中心から決まった距離にある。
                    np.testing.assert_allclose(
                        norm(p.arc[bow.tips] - q[[0, 30]], axis=1),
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
                        step = norm(p.mesh - previous.mesh, axis=1)[:CORD].max()
                        self.assertLess(step, 1.001)
                    previous = p

    def test_nari(self):
        # 和弓に共通の成り。弦からいちばん離れるのは握りより上の鳥打ちで、弭は弦に沿う。
        for kind in CURVED:
            _, brace, _ = SPEC[kind]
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

    def test_plain_arc(self):
        # 伏竹弓は、反り返しのない弧。張り顔でもフルドローでも、端から端まで同じ向きに曲がる。
        bow = Wakyu("fusetake")
        for d in (bow.minimum, bow.maximum):
            a = np.degrees(rays(bow.evaluate(d).arc))
            self.assertGreater(np.diff(a).min(), 0.0)
        # フルドローの曲がりは、上下の弓でほぼ一様。
        s = np.cumsum(bow.ds) / bow.size.length
        turned = np.diff(np.interp(np.linspace(0.05, 0.95, 10), s, a))
        self.assertLess(turned.max(), 1.6 * turned.min())

    def test_wood(self):
        # 丸木弓は木目に沿って少し歪む。横へも、弓の成りの向きへも。
        for kind in ("maruki", "maruki_hazuyari"):
            with self.subTest(kind):
                bow = Wakyu(kind)
                step = np.diff(rays(bow.evaluate(bow.minimum).arc))
                self.assertGreater(np.count_nonzero(np.diff(np.sign(step))), 4)
                aside = np.cumsum(bow.dy) - np.cumsum(Wakyu("fusetake").dy)
                self.assertTrue(8.0 < np.ptp(aside) < 30.0, np.ptp(aside))
        # どの弓も、籐頭の高さが決めた割合にある。
        for kind, hold in (("maruki", 0.337), ("fusetake", 0.403)):
            low = Wakyu(kind).ds[443:].sum() / SPEC[kind][0]
            self.assertAlmostEqual(low, hold, places=4)

    def test_spear(self):
        a = spear()
        closed(self, a.vertices, a.faces)
        self.assertEqual(len(a.faces), len(a.paint))
        self.assertEqual(len(a.faces), len(a.smooth))
        self.assertAlmostEqual(a.vertices[:, 0].max(), NECK + BLADE)
        self.assertAlmostEqual(BLADE, 3 * 1000 / 33)
        plain, bow = Wakyu("maruki"), Wakyu("maruki_hazuyari")
        wide = np.ptp(bow.cross[:, :, 1], axis=1)
        # 目釘は袋から両側へ少し出る。
        at = np.searchsorted(np.cumsum(bow.ds), PIN)
        self.assertTrue(0.0 < 2 * abs(a.vertices[:, 2]).max() - wide[at] < 4.0)
        # 弦輪は袋のすぐ下に掛かり、弓はそこで細くならない。
        self.assertEqual(np.flatnonzero(bow.loop)[:3].tolist(), [21, 22, 23])
        self.assertEqual(ROWS, 21)
        base = np.ptp(plain.cross[:, :, 1], axis=1)
        self.assertGreater((wide - base)[ROWS:700].min(), -0.01)
        # その下の両脇が左右対称に張り出し、下へ斜めに細くなる。
        self.assertAlmostEqual(wide[25] - base[25], 9.0, delta=0.1)
        self.assertLess(np.diff(wide[25:46]).max(), 0.0)
        self.assertAlmostEqual(wide[50], base[50], delta=0.01)
        side = bow.cross[25][:, 1]
        self.assertAlmostEqual(side.max(), -side.min(), delta=0.1)
        # 弭槍は、引いても末弭に付いたまま形を変えない。
        for d in (bow.minimum, 500.0, bow.maximum):
            p = bow.evaluate(d)
            blade = p.mesh[CORD:]
            tip = blade[a.vertices[:, 0].argmax()]
            self.assertAlmostEqual(norm(tip - p.arc[0]), NECK + BLADE, delta=0.1)
            np.testing.assert_allclose(
                norm(blade - blade[0], axis=1),
                norm(a.vertices - a.vertices[0], axis=1),
                atol=0.00001,
            )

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
        # 断面は、弦側が的側より狭い。丸木弓だけは円。弦は弓身に当たらない。
        for kind, (_, brace, full) in SPEC.items():
            wood = kind.startswith("maruki")
            with self.subTest(kind):
                bow = Wakyu(kind)
                a = np.r_[bow.a0[0], (bow.a0[:-1] + bow.a0[1:]) / 2, bow.a0[-1]]
                for i in (100, 200, 300, 400, 460, 550, 650):
                    depth = bow.cross[i] @ [np.cos(a[i]), 0.0, -np.sin(a[i])]
                    side = abs(bow.cross[i][:, 1])
                    t = np.ptp(depth) / 4
                    if wood:
                        self.assertAlmostEqual(np.ptp(depth) / 2, side.max(), delta=0.1)
                    else:
                        rate = 0.95 if kind == "fusetake" else 0.85
                        self.assertLess(
                            side[depth < -t].max(), rate * side[depth > t].max()
                        )
                depth = bow.cross[432] @ [np.cos(a[432]), 0.0, -np.sin(a[432])]
                # 矢摺り節の厚みは7分。丸木弓は、そこが約29 mm。
                thick, near = (29.0, 0.3) if wood else (7 * 100 / 33, 0.1)
                self.assertAlmostEqual(np.ptp(depth), thick, delta=near)
                for d in (brace, brace + 50.0, 400.0, full):
                    p = bow.evaluate(d)
                    ring = p.mesh[:17304].reshape(721, 24, 3)
                    ring = ring[bow.tips[0] + 3 : bow.tips[1] - 2]
                    q = pins(p.mesh)
                    back = np.interp(ring[:, :, 2], q[::-1, 2], q[::-1, 0])
                    self.assertGreater((ring[:, :, 0] - back).min(), 2.0)

    def test_gara(self):
        # 数の決まった籐。矢摺籐と弭のきわの籐は数に入れない。
        bows = {kind: Wakyu(kind) for kind in SIZES}
        for kind in SIZES:
            for gara in GARA:
                with self.subTest((kind, gara)):
                    up, low, plain = rattan(gara, bows[kind].marks)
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
        up, low, _ = rattan("相位弓", bows["namisun"].marks)
        for rings, expected in ((up[::-1], [7, 3, 5, 7]), (low, [3, 5, 7])):
            gaps = np.array([b[0] - a[1] for a, b in pairwise(rings)])
            cut = np.flatnonzero(gaps > 10) + 1
            self.assertEqual(np.diff(np.r_[0, cut, len(rings)]).tolist(), expected)
        # 尺籐は、本弭の先から一尺ごと。三尺の所だけは矢摺籐が目印になる。
        for kind, bow in bows.items():
            *rings, top = rattan("尺籐", bow.marks)[2]
            self.assertEqual(top, YAZURI)
            far = np.array([bow.ds[(a + b) // 2 :].sum() for a, b in rings])
            far -= bow.ds[[(a + b) // 2 for a, b in rings]] / 2
            want = SHAKU * np.array([1, 2, 4, 5, 6, 7])
            np.testing.assert_allclose(far, want, atol=2.0, err_msg=kind)

    def test_nodes(self):
        # 竹の節は竹の面だけに出る。丸木弓にはなく、伏竹弓は的の側だけ。
        for kind, sides in (("namisun", "的弦"), ("fusetake", "的"), ("maruki", "")):
            bow = Wakyu(kind)
            polys = [
                [
                    24 * i + j,
                    24 * i + (j + 1) % 24,
                    24 * i + 24 + (j + 1) % 24,
                    24 * i + 24 + j,
                ]
                for i in range(720)
                for j in range(24)
            ]
            body = bow.size.nari.body
            names = coat("白木", bow.marks, polys, bow.cross, bow.loop, body)
            found = {"的": set(), "弦": set()}
            for p, name in zip(polys, names):
                if name == "竹の節":
                    i = p[0] // 24
                    x = bow.cross[i][[k % 24 for k in p[:2]], 0].mean()
                    found["的" if x > 0 else "弦"].add(i)
            for side, rows in found.items():
                # 矢摺節は握り革の下に隠れる。
                want = {n for n in NODES[side] if not HOLD[0] <= n < HOLD[1]}
                self.assertEqual(rows, want if side in sides else set(), kind)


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
        closed(self, v, a.faces)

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
                string = p.mesh[WOOD:CORD].reshape(31, 12, 3)[15]
                self.assertLess(abs(string[:, 1] - p.nock[1]).max(), arrow.GROOVE / 2)


if __name__ == "__main__":
    unittest.main()
