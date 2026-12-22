"""和弓の作画用形状。時刻や人形の姿勢への依存なし。NumPyだけで動く。"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.linalg import norm

DATA = Path(__file__).resolve().parents[1] / "wakyu-data.npz"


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
    stop: object
    draw: float

    @property
    def arc(self):
        return spine(self.mesh)

    @property
    def low(self):
        t = self.bottom - self.nock
        return float(np.arctan2(t[0], -t[2]))

    @property
    def cords(self):
        return norm(np.stack([self.top, self.bottom]) - self.nock, axis=1)


class Wakyu:
    """v22 は旧原画のキーを忠実に再生。kyudo233 は弓身と上下の弦の長さを固定する。"""

    def __init__(self, kind="kyudo233", data=DATA):
        if kind not in ("v22", "kyudo233"):
            raise ValueError("弓の種類は v22 または kyudo233")
        self.kind = kind
        self.minimum = 143.0 if kind == "v22" else 194.0
        self.maximum = 987.0
        if not Path(data).is_file():
            raise FileNotFoundError("リリースの wakyu-data.npz を配置してください")
        with np.load(data, allow_pickle=False) as z:
            assert int(z["version"]) == 1
            self.src = z["reference"]
            self.start = z["wood"]
            self.lengths = z["upper_lower"]
            self.stop0 = z["stop"]
            self.n0 = z["arrow_local"][:3, 3]
            self.height = np.polynomial.Chebyshev(z["height"], domain=[224.0, 530.0])
        self.draws = np.array([143.0, 565.0, 987.0])
        self.refs = np.stack([spine(g) for g in self.src])
        self.rod = self.start[:17304].reshape(721, 24, 3)
        self.wire = self.start[17304:].reshape(31, 12, 3)
        c = spine(self.start)
        self.p = pins(self.start)
        self.a0 = rays(c)
        self.cross = self.rod - c[:, None]
        self.twine = self.wire - self.p[:, None]
        d = np.diff(c, axis=0)
        self.ds = norm(d, axis=1)
        self.dy = d[:, 1]
        self.ds2 = norm(d[:, [0, 2]], axis=1)
        # 各断面の対応を、握りから弭への弧長に合わせる。弓の面外方向の形は保持。
        self.groups = [slice(0, 460), slice(460, 720)]
        self.s = [walk(self.ds[g]) for g in self.groups]
        self.a1 = self.reference(224.0)[0]
        z = abs((c[1:, 2] + c[:-1, 2]) * 0.5)
        t = np.clip((z - 85.0) / 740.0, 0.0, 1.0)
        self.w = (t * t * (3.0 - 2.0 * t))[:, None] * np.c_[
            np.arange(720) < 460, np.arange(720) >= 460
        ]
        self.r0 = self.w * self.a0[:, None]

    def keys(self, d):
        i = int(d > 565.0)
        return i, (d - self.draws[i]) / 422.0

    def reference(self, d):
        i, u = self.keys(d)
        g = self.refs[i] * (1 - u) + u * self.refs[i + 1]
        a = rays(g)
        ds = norm(np.diff(g, axis=0), axis=1)
        slopes = np.concatenate(
            [np.interp(s, walk(ds[t]), a[t]) for s, t in zip(self.s, self.groups)]
        )
        return slopes, g * (2330.0 / ds.sum())

    def centers(self, angle):
        delta = np.c_[-self.ds2 * np.sin(angle), self.dy, -self.ds2 * np.cos(angle)]
        q = np.vstack([np.zeros(3), delta.cumsum(axis=0)])
        return q - q[460]

    def point(self, d):
        if d <= 530.0:
            h = self.height(d)
        else:
            # 打起しから大三までの受け面の傾きを、残りの引きで滑らかに水平へ戻す。
            h = self.height(530.0) + self.height.deriv()(530.0) * 60.0 * (
                1.0 - np.exp(-(d - 530.0) / 60.0)
            )
        return np.r_[-d, self.n0[1], h]

    def slopes(self, d, n):
        # 打起しの初期形を維持し、引き尺53cmまでに立体見本の接線に合流する。
        target, _ = self.reference(d)
        u = np.clip((d - 224.0) / 306.0, 0.0, 1.0)
        s = min(1.0, u * 3.0)
        desired = target + (1.0 - u * s * (2.0 - s)) * (1.0 - u**4) * (
            self.a0 - self.a1
        )
        if d < 224.0:
            desired = self.a0
        # 1区間ずつ弧長を保持して積分。弦の上下にそれぞれ残る差をニュートン法で解消。
        # 張り顔からの3cmだけは、先に決めた鉛直の弦の基準位置を使う。
        pair = np.array([1, 719])
        basis = self.w if d >= 224.0 else np.column_stack([self.w, self.r0])
        angle = desired.copy()
        for i in range(10):
            q = self.centers(angle)[pair]
            delta = q - n
            gaps = norm(delta, axis=1)
            error = gaps - self.lengths
            if d < 224.0:
                error = np.r_[error, q[:, 0] + 194.0]
            if np.max(abs(error)) < 1.0e-8:
                return angle
            deriv = np.stack(
                [-self.ds2 * np.cos(angle), self.ds2 * np.sin(angle)], axis=1
            )
            jac = np.stack(
                [-deriv[1:460].T @ basis[1:460], deriv[460:719].T @ basis[460:719]]
            )
            mat = np.einsum("ij,ijk->ik", delta[:, [0, 2]] / gaps[:, None], jac)
            if d < 224.0:
                mat = np.vstack([mat, jac[:, 0]])
            angle -= basis @ np.linalg.solve(mat, error)
        raise ArithmeticError(("弦長の収束を確認", d, error))

    def evaluate(self, draw_mm):
        d = float(draw_mm)
        if not self.minimum <= d <= self.maximum:
            raise ValueError(f"引き尺の範囲 {self.minimum}〜{self.maximum} mm")
        if self.kind == "v22":
            i, u = self.keys(d)
            mesh = self.src[i] * (1.0 - u) + self.src[i + 1] * u
            top, n, bottom = pins(mesh)[[0, 15, 30]]
            return Pose(mesh, n, top, bottom, None, d)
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
        top, bottom = q[[1, 719]]
        up = turn(self.p[0] - self.n0, top - n)
        down = turn(self.p[-1] - self.n0, bottom - n)
        centers = np.vstack((np.linspace(top, n, 16), np.linspace(n, bottom, 16)[1:]))
        string = self.twine.copy()
        string[:15] = self.twine[:15] @ up.T
        string[16:] = self.twine[16:] @ down.T
        string += centers[:, None]
        stop = self.stop0.copy()
        stop[:3, :3] = up @ self.stop0[:3, :3]
        stop[:3, 3] = n + up @ (self.stop0[:3, 3] - self.n0)
        mesh = np.vstack((shaft.reshape(-1, 3), string.reshape(-1, 3)))
        return Pose(mesh, n, top, bottom, stop, d)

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
