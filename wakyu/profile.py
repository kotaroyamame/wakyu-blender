"""和弓の作画用形状。時刻や人形の姿勢への依存なし。NumPyだけで動く。単位はmm。"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.linalg import norm

DATA = Path(__file__).resolve().parents[1] / "wakyu-data.npz"
GRIP = 460  # 握りの中央の断面。ここの中心が原点
TIPS = [1, 719]  # 弦を掛ける断面。上が末弭、下が本弭


@dataclass(frozen=True)
class Size:
    """弓の種類ごとの寸法。張り顔は握りの弦側の面から弦まで、フルドローは同じ所から筈まで。"""

    label: str
    length: float  # 弓の長さ。末弭の先から本弭の先まで、弓の曲線に沿って測る
    brace: float  # 張り顔
    full: float  # フルドロー


SIZES = {
    "namisun": Size("並寸", 2210.0, 150.0, 850.0),
    "nisun_nobi": Size("二寸伸び", 2270.0, 155.0, 900.0),
    "yonsun_nobi": Size("四寸伸び", 2330.0, 160.0, 950.0),
}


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
    """弓身と上下の弦の長さを変えずに、作画見本の曲がり方で引く。"""

    def __init__(self, kind="namisun", data=DATA):
        if kind not in SIZES:
            raise ValueError("弓の種類は " + "、".join(SIZES))
        if not Path(data).is_file():
            raise FileNotFoundError("リリースの wakyu-data.npz を配置してください")
        self.kind = kind
        self.size = SIZES[kind]
        self.minimum = self.size.brace
        self.maximum = self.size.full
        with np.load(data, allow_pickle=False) as z:
            assert int(z["version"]) == 1
            start = z["wood"]
            sketches = [spine(z["reference"][i]) for i in (0, 2)]
            self.n0 = z["arrow_local"][:3, 3]
        c = spine(start)
        self.p = pins(start)
        self.a0 = rays(c)
        self.cross = start[:17304].reshape(721, 24, 3) - c[:, None]
        self.twine = start[17304:].reshape(31, 12, 3) - self.p[:, None]
        # 種類によって変えるのは弓の長さだけ。断面と、弦が弓の右を通る量は共通。
        d = np.diff(c, axis=0)
        ds = norm(d, axis=1)
        self.ds = ds * (self.size.length / ds.sum())
        self.dy = d[:, 1]
        self.ds2 = np.sqrt(self.ds**2 - self.dy**2)
        # 引き尺の0。張り顔で、握りの中央の弦側の面がある位置。引いても動かさない。
        a = self.a0[GRIP - 1 : GRIP + 1].mean()
        self.face = -np.min(self.cross[GRIP] @ [np.cos(a), 0.0, -np.sin(a)])
        # 見本の「引かない」から「引き絞り」までに、接線が各区間でどれだけ回るか。
        self.rest, drawn = map(self.trace, sketches)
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
        self.lengths = norm(self.centers(angle)[TIPS] - n, axis=1)

    def trace(self, arc):
        """見本の接線を、握りから弭までの弧長の比で各区間に対応させる。"""
        a = rays(arc)
        ds = norm(np.diff(arc, axis=0), axis=1)
        limbs = (slice(0, GRIP), slice(GRIP, 720))
        return np.concatenate(
            [np.interp(walk(self.ds[g]), walk(ds[g]), a[g]) for g in limbs]
        )

    def centers(self, angle):
        delta = np.c_[-self.ds2 * np.sin(angle), self.dy, -self.ds2 * np.cos(angle)]
        q = np.vstack([np.zeros(3), delta.cumsum(axis=0)])
        return q - q[GRIP]

    def point(self, d):
        """筈の位置。矢は水平のまま、握りのすぐ上をまっすぐ引かれる。"""
        return np.r_[-(d + self.face), self.n0[1:]]

    def solve(self, amount, compare):
        """上下の弓の曲がる量を、弭の位置についての2つの差が消えるまで直す。"""
        for _ in range(20):
            angle = self.rest + self.bend @ amount
            error, normal = compare(self.centers(angle)[TIPS])
            if np.max(abs(error)) < 1.0e-9:
                return amount, angle
            # 1区間が回ると、そこから先の弭がどちらへ動くか。弧長は変わらない。
            sweep = np.stack(
                [-self.ds2 * np.cos(angle), 0.0 * angle, self.ds2 * np.sin(angle)]
            )
            jac = np.stack(
                [
                    -sweep[:, 1:GRIP] @ self.bend[1:GRIP],
                    sweep[:, GRIP:719] @ self.bend[GRIP:719],
                ]
            )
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
        top, bottom = q[TIPS]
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


def metrics(arc, ref):
    # 握りから各弭への弧長の比を合わせ、各点の水平位置を比べる。
    dx = []
    for g in [slice(460, None, -1), slice(460, None)]:

        def s(a):
            v = np.r_[0.0, np.cumsum(norm(np.diff(a, axis=0), axis=1))]
            return v / v[-1]

        dx.extend(arc[g, 0] - np.interp(s(arc[g]), s(ref[g]), ref[g, 0]))
    return [float(np.mean(np.array(dx) ** 2) ** 0.5), float(np.max(np.abs(dx)))]
