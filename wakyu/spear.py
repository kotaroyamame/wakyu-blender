"""弭槍。袋鎗と同じく、末弭にかぶせて目釘で留める。袋の口元が原点、先が +X、的の側が +Y。単位はmm。

袋は弓身の断面で表す（SOCKET）。ここで作るのは、袋から先の穂と、目釘。
"""

import numpy as np

from .arrow import Arrow

NAMES = ("黒い鉄", "鉄", "樋の鉄", "白木の側木")
SUN = 1000.0 / 33.0  # 一寸
BLADE = 3.0 * SUN  # 穂の長さ。三寸
NECK = 9.5  # 袋の先から、穂の根元の刃区まで
ROWS = 21  # 袋がかぶさる断面の数
# 袋の、先からの距離と外径。先が細く、口元へなだらかに太る。
SOCKET = (
    (0.0, 17.6),
    (4.0, 21.5),
    (8.5, 24.0),
    (13.5, 25.4),
    (18.0, 26.2),
    (28.0, 27.2),
    (46.0, 28.2),
    (70.0, 28.6),
)
PIN = 46.0  # 目釘の位置
# 穂の、根元からの割合と幅。両刃で、刃はほぼ平行。先だけを丸みのある山形に絞る。
EDGE = (
    (0.000, 20.0),
    (0.210, 19.6),
    (0.605, 19.0),
    (0.740, 18.3),
    (0.790, 17.6),
    (0.850, 15.4),
    (0.900, 12.0),
    (0.950, 7.2),
    (0.980, 3.4),
    (1.000, 0.4),
)
GROOVE = (0.210, 0.605)  # 樋。鎬の両側に、裏へ抜けない浅い溝を彫る


def ring(x, width, thick, groove=0.0, wide=1.0):
    """鎬の立つ、ひし形の断面。樋の所は、鎬と刃の中ほどをへこませる。"""
    half = 0.5 * width
    gap = wide * np.array([0.16, 0.11, -0.11, -0.16])
    place = np.r_[1.0, 0.45 + gap, 0.0]
    high = 0.5 * thick * (1.0 - place) + 0.25 * place
    high[2:4] -= groove
    side = np.r_[place, -place[-2::-1]] * half
    top = np.r_[high, high[-2::-1]]
    side = np.r_[side, side[::-1]]
    top = np.r_[top, -top[::-1]]
    return np.c_[np.full(len(side), x), side, top]


def spear():
    a = Arrow(NAMES)
    # 刃区から袋までの、細くくびれた首。
    neck = [(-1.0, 17.2, 15.0), (1.5, 16.6, 12.0), (5.0, 16.0, 9.0), (NECK, 16.2, 7.4)]
    a.add([ring(x, w, t) for x, w, t in neck], "鉄")
    # 首の鎬に重なる、袋の先の丸い山。
    t = np.linspace(0.0, np.pi, 11)
    for up in (1.0, -1.0):
        hill = []
        for q in (0.0, 0.3, 0.55, 0.75, 0.9, 0.98):
            x = 11.0 * q
            high = np.interp(x, [0.0, 1.5, 5.0, NECK], [7.5, 6.0, 4.5, 3.7])
            wide = 4.2 * np.sqrt(1.0 - q * q)
            hill.append(
                np.c_[
                    np.full(11, x),
                    wide * np.cos(t),
                    up * (high - 2.0 + 2.7 * np.sin(t) ** 0.5),
                ]
            )
        a.add(hill, "黒い鉄")
    # 穂。
    start, stop = GROOVE
    ends = [(0.0, 0.3), (0.001, 0.3), (0.004, 0.65), (0.010, 0.9), (0.018, 1.0)]
    wide = {start + d: w for d, w in ends} | {stop - d: w for d, w in ends}
    rings = []
    for u in sorted({q for q, _ in EDGE} | set(wide)):
        w = np.interp(u, *np.array(EDGE).T)
        thick = 7.0 * min(1.0, 0.25 + w / 20.0)
        deep = 1.3 if start < u < stop else 0.0
        rings.append(ring(NECK + u * BLADE, w, thick, deep, wide.get(u, 1.0)))
    first = len(a.paint)
    a.add(rings, "鉄")
    # 樋の底と側面は少し暗くする。
    for k in range(first, len(a.paint)):
        x, y, _ = a.vertices[a.faces[k]].mean(0)
        u = (x - NECK) / BLADE
        place = abs(y) / (0.5 * np.interp(u, *np.array(EDGE).T))
        if GROOVE[0] < u < GROOVE[1] and 0.30 < place < 0.60:
            a.paint[k] = NAMES.index("樋の鉄")
    # 目釘。弓の側面から袋と木を通す。
    t = np.arange(16) * np.pi / 8
    pin = [[-PIN + 3.0 * np.cos(q), 3.0 * np.sin(q)] for q in t]
    a.add([[(x, y, z) for x, y in pin] for z in (-14.8, 14.8)], "白木の側木")
    return a
