"""見本の矢。筈の端が原点、先が +X、走り羽が +Z。NumPyだけで動く。単位はmm。"""

import numpy as np

LENGTH = 1020.0
FLETCHING = (30.0, 152.0)  # 羽の始まりと終わり。張り顔でも弓身に当たらない長さ
DEPTH = 4.0  # 筈の端から弦の中心まで
GROOVE = 4.7  # 筈の溝の幅
# 部分の名前、色（リニア）、粗さ
PAINTS = [
    ("箆", (0.36, 0.17, 0.06), 0.45),
    ("筈", (0.03, 0.02, 0.018), 0.5),
    ("糸", (0.17, 0.018, 0.016), 0.7),
    ("羽", (0.74, 0.71, 0.63), 0.8),
    ("羽の斑", (0.09, 0.055, 0.035), 0.8),
    ("矢尻", (0.10, 0.11, 0.12), 0.35),
]


class Arrow:
    """閉じた部品を集めた形。部品どうしは頂点を共有しない。"""

    def __init__(self):
        self.vertices = np.empty((0, 3))
        self.faces, self.paint, self.smooth = [], [], []

    def add(self, rings, paint, smooth=False):
        """点の数がそろった断面を順につなぎ、両端をふさぐ。"""
        rings = np.asarray(rings, dtype=float)
        m, n = rings.shape[:2]
        ids = np.arange(m * n).reshape(m, n)
        ring = np.roll(ids, -1, axis=1)
        side = np.stack([ids[:-1], ring[:-1], ring[1:], ids[1:]], axis=-1)
        faces = [*side.reshape(-1, 4), ids[0, ::-1], ids[-1]]
        # 面の向きを外側にそろえる。
        flat = rings.reshape(-1, 3)
        volume = sum(
            np.linalg.det(flat[[f[0], f[i], f[i + 1]]])
            for f in faces
            for i in range(1, len(f) - 1)
        )
        start = len(self.vertices)
        for f in faces:
            self.faces.append([int(i) + start for i in (f if volume > 0 else f[::-1])])
        self.vertices = np.vstack([self.vertices, flat])
        self.paint += [[p[0] for p in PAINTS].index(paint)] * len(faces)
        self.smooth += [smooth] * (len(faces) - 2) + [False, False]

    def tube(self, stations, paint, sides=16):
        """軸のまわりに丸い部品。stations は (x, 半径) の並び。"""
        t = np.arange(sides) * 2.0 * np.pi / sides
        self.add(
            [
                np.c_[np.full(sides, x), r * np.cos(t), r * np.sin(t)]
                for x, r in stations
            ],
            paint,
            smooth=True,
        )


def sample():
    a = Arrow()
    a.tube([(21.0, 4.5), (LENGTH - 20.0, 4.5)], "箆")
    a.tube([(12.5, 5.0), (21.5, 5.0)], "糸")
    a.tube([(24.0, 4.9), (33.0, 4.9)], "糸")
    a.tube([(148.0, 4.9), (164.0, 4.9)], "糸")
    head = [(-20.5, 4.8), (-9.0, 4.8), (-3.0, 3.4), (0.0, 1.0)]
    a.tube([(LENGTH + x, r) for x, r in head], "矢尻")
    # 筈。溝は縦で、幅は弦よりわずかに広い。底は、引いたときに折れる弦に沿わせて傾ける。
    radius, half = 5.2, GROOVE / 2
    t = np.linspace(-1.0, 1.0, 7) * np.arccos(half / radius)
    horn = np.c_[radius * np.cos(t), radius * np.sin(t)]
    t = np.linspace(-1.0, 1.0, 5) * np.arcsin(half / radius)
    core = np.c_[radius * np.sin(t), radius * np.cos(t)]
    core = np.vstack([core, [[half, 0.0], [-half, 0.0]]])
    for side in (1.0, -1.0):
        y, z = horn[:, 0] * side, horn[:, 1]
        a.add([np.c_[np.full(7, x), y, z] for x in (0.0, 13.0)], "筈")
        y, z = core[:, 0], core[:, 1] * side
        a.add([np.c_[x, y, z] for x in (6.4 + 0.8 * abs(z), np.full(7, 13.0))], "筈")
    # 羽は三枚。上が走り羽。
    start, stop = FLETCHING
    x = (
        np.array([0.0, 0.06, 0.26, 0.40, 0.60, 0.72, 0.86, 1.0]) * (stop - start)
        + start
    )
    top = np.array([6.0, 20.0, 18.6, 17.4, 15.4, 13.6, 10.2, 5.0])
    for angle in np.deg2rad([90.0, 210.0, 330.0]):
        out = np.array([0.0, np.cos(angle), np.sin(angle)])
        across = 0.4 * np.array([0.0, -np.sin(angle), np.cos(angle)])
        rings = [
            [
                [q, 0, 0] + r * out + s * across
                for r, s in ((3.5, -1), (3.5, 1), (h, 1), (h, -1))
            ]
            for q, h in zip(x, top)
        ]
        for i in range(len(x) - 1):
            a.add(rings[i : i + 2], "羽の斑" if i in (2, 4) else "羽")
    return a
