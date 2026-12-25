"""和弓の作画用形状。時刻や人形の姿勢への依存なし。NumPyだけで動く。単位はmm。"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.linalg import norm

DATA = Path(__file__).resolve().parents[1] / "wakyu-data.npz"
GRIP = 460  # 握りの中央の断面。ここの中心が原点


# 弓の成り。末弭から本弭まで、弓の長さを10等分した所での傾き（度）。
# 0は矢に直角。下へ行くほど弦から離れる所は負、弦に近づく所は正。
# 弭の反り、張り出す鳥打ち、まっすぐに近い握りという、和弓に共通の成りを表す。特定の弓の写しではない。
BRACED = (4, -10, -26, -20, -1, 7, 4, 0, 15, 26, 5)  # 張り顔
DRAWN = (-23, -33, -42, -31, -6, 7, 13, 17, 37, 52, 34)  # 並寸のフルドロー


@dataclass(frozen=True)
class Nari:
    """弓の成り。張り顔とフルドローの傾きと、断面、弦の掛かり方。"""

    braced: tuple  # 張り顔の傾き（度）。末弭から本弭まで等間隔
    drawn: tuple  # フルドローの傾き（度）
    tips: tuple = (1, 719)  # 弦を掛ける断面。上が末弭、下が本弭
    rings: tuple = ()  # 弦輪を巻く断面。輪は斜めで、弦側が弦の端、的側がその先に掛かる
    grow: float = 1.0  # 断面の表の幅と厚みを、比を変えずに全体に太くする倍率
    section: tuple = ()  # 断面の表。空なら形状データの断面をそのまま使う
    knot: float = 0.0  # 弭の弦側の面から弦の中心まで。弦輪の結び目の厚み
    bands: tuple = ()  # 塗り分け。末弭からの割合の始まりと終わり、色の名前
    cord: float = 1.0  # 弦の太さの、形状データに対する比
    aside: float = 1.0  # 弦と矢が弓の右を通る量の、形状データに対する比


# 古成。江戸時代前半のものと見られる弓から測った成り。
# いまの弓より上の先の反りが長く、握りの下がまっすぐで、下の先だけが強く曲がる。
KONARI = Nari(
    braced=(9, -22, -21, -8, -1, 2, 6, 3, 8, 23, 13),
    drawn=(-23, -39, -41, -19, -6, 6, 12, 19, 32, 54, 36),
    tips=(15, 705),
    rings=(13, 707),
    # 手本の弓は戦のない江戸時代の細い弓なので、矢摺り節（握りのすぐ上の節）で
    # 16.0mm の厚みが7分（21.2mm）になるまで、断面の比と先細りの比を変えずに太くする。
    grow=21.2 / 16.0,
    # 手本の弓の寸法。末弭からの割合、的側の幅、弦側の幅、厚み（mm）。
    # 内側が狭い、角の丸い台形。弦輪の近くで厚みが増し、その先は細い舌になる。
    section=(
        (0.0000, 6.5, 5.5, 5.5),
        (0.0020, 9.0, 7.5, 7.5),
        (0.0120, 11.5, 9.0, 9.0),
        (0.0150, 20.5, 12.5, 12.5),
        (0.0300, 21.0, 12.5, 13.0),
        (0.0550, 20.0, 11.5, 12.0),
        (0.1000, 21.5, 12.0, 12.5),
        (0.2500, 23.0, 14.0, 15.0),
        (0.5000, 23.0, 14.5, 16.0),
        (0.6130, 23.0, 14.5, 16.0),
        (0.6150, 25.0, 16.5, 17.0),
        (0.6650, 25.0, 16.5, 17.0),
        (0.6670, 23.0, 14.5, 16.0),
        (0.9000, 23.0, 15.0, 15.5),
        (0.9550, 23.5, 15.5, 14.0),
        (0.9850, 24.5, 16.0, 16.0),
        (0.9885, 12.0, 9.5, 10.5),
        (0.9980, 9.0, 7.5, 8.0),
        (1.0000, 6.5, 5.5, 5.5),
    ),
    knot=7.0,
    cord=0.5,
    # 黒漆の地に籐の巻き。握りは革。末弭の弦輪は赤い布で巻き、弦は漆で黒い。
    bands=(
        (0.052, 0.071, "籐の巻き"),
        (0.195, 0.221, "籐の巻き"),
        (0.249, 0.286, "籐の巻き"),
        (0.340, 0.365, "籐の巻き"),
        (0.420, 0.445, "籐の巻き"),
        (0.500, 0.525, "籐の巻き"),
        (0.579, 0.614, "籐の巻き"),
        (0.614, 0.666, "革"),
        (0.700, 0.723, "籐の巻き"),
        (0.831, 0.855, "籐の巻き"),
        (0.941, 0.958, "籐の巻き"),
    ),
    aside=1.1,
)


@dataclass(frozen=True)
class Size:
    """弓の種類ごとの寸法。張り顔は握りの弦側の面から弦まで、フルドローは同じ所から筈まで。"""

    label: str
    length: float  # 弓の長さ。末弭の先から本弭の先まで、弓の曲線に沿って測る
    brace: float  # 張り顔
    full: float  # フルドロー
    nari: Nari = Nari(BRACED, DRAWN)


SIZES = {
    "namisun": Size("並寸", 2210.0, 150.0, 850.0),
    "nisun_nobi": Size("二寸伸び", 2270.0, 155.0, 900.0),
    "yonsun_nobi": Size("四寸伸び", 2330.0, 160.0, 950.0),
    "konari_issun_zume": Size("古成 一寸詰め", 2180.0, 150.0, 825.0, KONARI),
}


def smooth(degrees, u):
    """等間隔の傾きを、3次のBスプラインで滑らかにつなぐ。uは末弭が0、本弭が1。"""
    v = np.radians(np.asarray(degrees, dtype="d"))
    v = np.r_[2.0 * v[0] - v[1], v, 2.0 * v[-1] - v[-2]]
    x = u * (len(degrees) - 1)
    i = np.minimum(x.astype(int), len(degrees) - 2)
    t = x - i
    b = (
        (1.0 - t) ** 3,
        3.0 * t**3 - 6.0 * t**2 + 4.0,
        -3.0 * t**3 + 3.0 * t**2 + 3.0 * t + 1.0,
        t**3,
    )
    return sum(w * v[i + k] for k, w in enumerate(b)) / 6.0


def unit(a):
    return a / norm(a)


def turn(a, b):
    a = unit(a)
    b = unit(b)
    x, y, z = np.cross(a, b)
    k = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + k + k @ k / (1.0 + a @ b)


def rays(a):
    d = np.diff(a, axis=0)
    return np.arctan2(-d[:, 0], -d[:, 2])


def walk(q):
    s = np.r_[0.0, np.cumsum(q)]
    return 0.5 * (s[1:] + s[:-1]) / s[-1]


def pins(x):
    return x[17304:].reshape(31, 12, 3).mean(1)


def spine(x):
    return x[:17304].reshape(721, 24, 3).mean(1)


@dataclass
class Pose:
    mesh: np.ndarray
    nock: np.ndarray
    top: np.ndarray
    bottom: np.ndarray
    draw: float

    @property
    def arc(self):
        return spine(self.mesh)

    @property
    def cords(self):
        return norm(np.stack([self.top, self.bottom]) - self.nock, axis=1)


class Wakyu:
    """弓身と上下の弦の長さを変えずに引く。"""

    def __init__(self, kind="namisun", data=DATA):
        if kind not in SIZES:
            raise ValueError("弓の種類は " + "、".join(SIZES))
        if not Path(data).is_file():
            raise FileNotFoundError("リリースの wakyu-data.npz を配置してください")
        self.kind = kind
        self.size = SIZES[kind]
        nari = self.size.nari
        self.tips = list(nari.tips)
        self.minimum = self.size.brace
        self.maximum = self.size.full
        with np.load(data, allow_pickle=False) as z:
            assert int(z["version"]) == 2
            start = z["wood"]
            self.n0 = z["arrow_local"][:3, 3]
        c = spine(start)
        self.p = pins(start)
        self.a0 = rays(c)
        self.cross = start[:17304].reshape(721, 24, 3) - c[:, None]
        self.twine = start[17304:].reshape(31, 12, 3) - self.p[:, None]
        # 現代の三種類で変えるのは弓の長さだけ。断面と、弦が弓の右を通る量は共通。
        d = np.diff(c, axis=0)
        ds = norm(d, axis=1)
        self.ds = ds * (self.size.length / ds.sum())
        self.dy = d[:, 1] * nari.aside
        self.twine = self.twine * nari.cord
        self.n0 = self.n0 * [1.0, nari.aside, 1.0]
        # 弦の端は、弭の厚みの中心から弦側へどれだけ離れるか。断面の表がある弓では面に掛ける。
        self.seat = np.zeros(2)
        if nari.section:
            self.cross = self.trapezoid(nari)
            self.seat = 0.5 * self.thick[self.tips] + nari.knot
        self.ds2 = np.sqrt(self.ds**2 - self.dy**2)
        # 引き尺の0。張り顔で、握りの中央の弦側の面がある位置。引いても動かさない。
        a = self.a0[GRIP - 1 : GRIP + 1].mean()
        self.face = -np.min(self.cross[GRIP] @ [np.cos(a), 0.0, -np.sin(a)])
        # 張り顔から並寸のフルドローまでに、接線が各区間でどれだけ回るか。
        self.rest, drawn = (
            smooth(a, walk(self.ds)) for a in (nari.braced, nari.drawn)
        )
        # 上下の弓は曲がる量を別々に決め、握りの上下24cmのあいだで滑らかにつなぐ。
        s = np.cumsum(self.ds) - 0.5 * self.ds
        s = self.ds[:GRIP].sum() - s
        t = np.clip((abs(s) - 40.0) / 200.0, 0.0, 1.0)
        upper = 0.5 + 0.5 * np.sign(s) * t * t * (3.0 - 2.0 * t)
        self.bend = np.c_[upper, 1.0 - upper] * (drawn - self.rest)[:, None]
        # 張り顔。上下の弭を同じ鉛直線に置き、弦と矢を直角にする。弦の長さが決まる。
        n = self.point(self.minimum)
        self.strung, angle = self.solve(
            np.zeros(2), lambda q: (q[:, 0] - n[0], np.array([[1.0, 0.0, 0.0]] * 2))
        )
        self.lengths = norm(self.ends(angle) - n, axis=1)

    def trapezoid(self, nari):
        """的側が広く、弦側が狭い、角の丸い台形の断面。頂点の並びは形状データと同じ。"""
        at, outer, inner, self.thick = np.array(nari.section).T
        s = np.r_[0.0, np.cumsum(self.ds)] / self.ds.sum()
        outer, inner, self.thick = (
            np.interp(s, at, a) * nari.grow for a in (outer, inner, self.thick)
        )
        # 形状データの断面を、厚みと幅の向きの角度に直し、角の丸い四角に置き直す。
        a = np.r_[self.a0[0], (self.a0[:-1] + self.a0[1:]) * 0.5, self.a0[-1]]
        n = np.stack([np.cos(a), 0.0 * a, -np.sin(a)], axis=1)
        depth = np.einsum("ijk,ik->ij", self.cross, n)
        side = self.cross[:, :, 1]
        t = np.arctan2(
            side / np.ptp(side, axis=1)[:, None],
            depth / np.ptp(depth, axis=1)[:, None],
        )
        c, w = np.cos(t), np.sin(t)
        # 的側は平らで角が立ち、弦側は角が丸い。
        e = np.where(depth > 0.0, 8.0, 3.6)
        k = (abs(c) ** e + abs(w) ** e) ** (-1.0 / e)
        depth, side = k * c, k * w
        wide = 0.5 * (outer + inner) + 0.5 * (outer - inner) * depth.T
        depth, side = (0.5 * self.thick * depth.T).T, (wide * side.T).T
        side *= (outer / np.ptp(side, axis=1))[:, None]
        # 弦輪。弭を巻く輪と、弦側の結び目。その前後の断面は、的側が先へ寄るように傾ける。
        up = depth / (0.5 * self.thick[:, None])
        lean = np.zeros_like(depth)
        self.loop = np.zeros(721, dtype=bool)
        for tip, ring in zip(self.tips, nari.rings, strict=True):
            away = abs(np.arange(721) - ring)
            self.loop |= away < 2
            knot = (away < 2)[:, None] * np.maximum(-up, 0.0) ** 3
            depth = depth - (nari.knot + 2.0) * knot
            side = side * (1.0 - 0.5 * knot)
            t = np.clip(1.0 - away / 13.0, 0.0, 1.0)
            shift = (tip - ring) * self.ds.mean()
            lean -= (shift * t * t * (3.0 - 2.0 * t))[:, None] * up
        depth += self.loop[:, None] * np.sign(up)
        side += self.loop[:, None] * np.sign(side)
        # 断面の点の平均を、弓の線の上に置く。
        depth, side, lean = (q - q.mean(1, keepdims=True) for q in (depth, side, lean))
        along = np.stack([-np.sin(a), 0.0 * a, -np.cos(a)], axis=1)
        out = depth[:, :, None] * n[:, None] + lean[:, :, None] * along[:, None]
        out[:, :, 1] = side
        return out

    def ends(self, angle):
        """上下の弦の端。"""
        a = np.array([angle[i - 1 : i + 1].mean() for i in self.tips])
        out = np.stack([-np.cos(a), 0.0 * a, np.sin(a)], axis=1)
        return self.centers(angle)[self.tips] + self.seat[:, None] * out

    def centers(self, angle):
        delta = np.c_[-self.ds2 * np.sin(angle), self.dy, -self.ds2 * np.cos(angle)]
        q = np.vstack([np.zeros(3), delta.cumsum(axis=0)])
        return q - q[GRIP]

    def point(self, d):
        """筈の位置。矢は水平のまま、握りのすぐ上をまっすぐ引かれる。"""
        return np.r_[-(d + self.face), self.n0[1:]]

    def solve(self, amount, compare):
        """上下の弓の曲がる量を、弦の端の位置についての2つの差が消えるまで直す。"""
        for _ in range(20):
            angle = self.rest + self.bend @ amount
            error, normal = compare(self.ends(angle))
            if np.max(abs(error)) < 1.0e-9:
                return amount, angle
            # 1区間が回ると、そこから先の弭がどちらへ動くか。弧長は変わらない。
            sweep = np.stack(
                [-self.ds2 * np.cos(angle), 0.0 * angle, self.ds2 * np.sin(angle)]
            )
            up, low = self.tips
            jac = np.stack(
                [
                    -sweep[:, up:GRIP] @ self.bend[up:GRIP],
                    sweep[:, GRIP:low] @ self.bend[GRIP:low],
                ]
            )
            if self.seat.any():
                # 弦を面に掛ける弓では、弭の向きが変わると弦の端も動く。
                for i, k in enumerate(self.tips):
                    a, b = angle[k - 1 : k + 1].mean(), self.bend[k - 1 : k + 1].mean(0)
                    out = np.array([np.sin(a), 0.0, np.cos(a)])
                    jac[i] += self.seat[i] * out[:, None] * b
            mat = np.einsum("ij,ijk->ik", normal, jac)
            amount = amount - np.linalg.solve(mat, error)
        raise ArithmeticError(("弓の形の収束を確認", self.kind, error))

    def slopes(self, d, n):
        def stretch(q):
            delta = q - n
            gaps = norm(delta, axis=1)
            return gaps - self.lengths, delta / gaps[:, None]

        u = (d - self.minimum) / (self.maximum - self.minimum)
        return self.solve(self.strung + u, stretch)[1]

    def evaluate(self, draw_mm):
        d = float(draw_mm)
        if not self.minimum <= d <= self.maximum:
            raise ValueError(f"引き尺の範囲 {self.minimum}〜{self.maximum} mm")
        n = self.point(d)
        a = self.slopes(d, n)
        q = self.centers(a)
        # 各断面は幅を変えずに接線の差だけ回す。握りの原点は断面460の中心。
        da = a - self.a0
        angle = np.r_[da[0], (da[:-1] + da[1:]) * 0.5, da[-1]]
        c = np.cos(angle)[:, None]
        s = np.sin(angle)[:, None]
        shaft = self.cross.copy()
        x, z = self.cross[:, :, 0], self.cross[:, :, 2]
        shaft[:, :, 0] = x * c + z * s
        shaft[:, :, 2] = z * c - x * s
        shaft += q[:, None]
        top, bottom = self.ends(a)
        up = turn(self.p[0] - self.n0, top - n)
        down = turn(self.p[-1] - self.n0, bottom - n)
        centers = np.vstack((np.linspace(top, n, 16), np.linspace(n, bottom, 16)[1:]))
        string = self.twine.copy()
        string[:15] = self.twine[:15] @ up.T
        string[16:] = self.twine[16:] @ down.T
        string += centers[:, None]
        mesh = np.vstack((shaft.reshape(-1, 3), string.reshape(-1, 3)))
        return Pose(mesh, n, top, bottom, d)

    def pull(self, extra_mm):
        """張り顔から余分に引く量を使うときの入口。"""
        return self.evaluate(self.minimum + float(extra_mm))


def gauge(x):
    """弓の前方の張り出し量、握り、両弭を結ぶ線の傾き。正面で右が正。"""
    angle = lambda a: np.rad2deg(np.arctan2(a[0], a[2]))
    return [
        float(x[:460, 0].max()),
        float(angle(x[445] - x[475])),
        float(angle(x[1] - x[719])),
    ]
