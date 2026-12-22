"""READMEの輪郭を、配布データと同じ頂点から正投影する。"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wakyu import Wakyu

b = Wakyu()
svg = [
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1140 650" width="1140" height="650">',
    "<title>和弓 233 cm。引き尺による輪郭の変化</title>",
    '<rect width="1140" height="650" rx="14" fill="#f6f3eb"/>',
]


def line(p, color, w):
    pts = " ".join(f"{x:.2f},{y:.2f}" for x, y in p)
    svg.append(
        f'<polyline fill="none" stroke="{color}" stroke-width="{w}" stroke-linejoin="round" stroke-linecap="round" points="{pts}"/>'
    )


def label(x, y, t, size, color="#16353d", font="sans-serif", where="start"):
    svg.append(
        f'<text x="{x}" y="{y}" font-size="{size}" font-family="{font}" fill="{color}" text-anchor="{where}">{t}</text>'
    )


label(43, 52, "和弓   /   233 cm", 28, font="serif")
label(1095, 51, "WAKYU    ·    BLENDER     /     01", 16, "#31635d", where="end")
line([(40, 76), (1100, 76)], "#c8d0c4", 1)
for j, d in enumerate([194.0, 224.0, 530.0, 900.0]):
    data = b.evaluate(d)
    cx = (158, 430, 727, 1040)[j]

    def screen(a, cx=cx):
        return a[:, [0, 2]] * [0.194, -0.194] + [cx, 392.0]

    if j != 3:
        line([(290 + 275 * j, 99), (290 + 275 * j, 617)], "#d9d6ca", 1)
    spine = screen(data.arc)
    n = screen(np.stack([data.top, data.nock, data.bottom]))
    line(n, "#4c5d5d", 1.5)
    line(spine[::2], "#502d1d", 5.75)
    line(spine[::2], "#bd712e", 3.9)
    line(spine[::2] + [1.0, 0.0], "#efb458", 1.1)
    for i, k in [(14, 22), (58, 63), (417, 443), (657, 662), (698, 706)]:
        line(spine[i:k], "#e0c387", 5.6)
    for i, k in [(0, 6), (444, 477), (714, 721)]:
        line(spine[i:k], "#155c59", 6.3)
    x, y = n[1]
    svg.append(
        f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4.6" fill="#c14620" stroke="#fff" stroke-width="1.2"/>'
    )
    center = 153 + 275 * j
    label(
        center,
        592,
        ["張り顔", "引き代 3 cm", "大三の例", "引き分けの例"][j],
        16,
        "#3d625d",
        where="middle",
    )
    label(center, 627, f"{d / 10:.1f} cm", 25, where="middle")
svg.append("</svg>")
with Path(sys.argv[1]).open("x") as f:
    f.write("\n".join(svg) + "\n")
