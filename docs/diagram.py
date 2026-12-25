"""READMEの図（輪郭と柄）を、配布データと同じ頂点から正投影する。"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wakyu import SIZES, Wakyu
from wakyu import arrow as ya
from wakyu.gara import GARA, HOLD, PAINTS, rattan

svg = []


def begin(title):
    svg[:] = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1493 690" width="1493" height="690">',
        f"<title>{title}</title>",
        '<rect width="1493" height="690" rx="14" fill="#f6f3eb"/>',
    ]


def save(path):
    with Path(path).open("x", encoding="utf-8", newline="\n") as f:
        f.write("\n".join([*svg, "</svg>"]) + "\n")


def line(p, color, w):
    pts = " ".join(f"{x:.2f},{y:.2f}" for x, y in p)
    svg.append(
        f'<polyline fill="none" stroke="{color}" stroke-width="{w}" stroke-linejoin="round" stroke-linecap="round" points="{pts}"/>'
    )


def fill(p, color):
    pts = " ".join(f"{x:.2f},{y:.2f}" for x, y in p)
    svg.append(f'<polygon fill="{color}" points="{pts}"/>')


def label(x, y, t, size, color="#16353d", font="sans-serif", where="start"):
    svg.append(
        f'<text x="{x}" y="{y}" font-size="{size}" font-family="{font}" fill="{color}" text-anchor="{where}">{t}</text>'
    )


begin("和弓の四種類。張り顔とフルドローの輪郭")
label(43, 52, "和弓   /   四種類", 28, font="serif")
label(1448, 51, "WAKYU    ·    BLENDER     /     02", 16, "#31635d", where="end")
line([(40, 76), (1453, 76)], "#c8d0c4", 1)
for j, (kind, size) in enumerate(SIZES.items()):
    b = Wakyu(kind)
    left = 40 + 353.3 * j
    if j:
        line([(left, 99), (left, 660)], "#d9d6ca", 1)
    label(left + 30, 120, size.label, 23, font="serif")
    label(
        left + 330,
        120,
        f"弓の長さ {size.length / 10:.0f} cm",
        17,
        "#3d625d",
        where="end",
    )
    for d, cx, name in ((size.brace, 82, "張り顔"), (size.full, 306, "フルドロー")):
        data = b.evaluate(d)

        def screen(a, cx=left + cx):
            return np.reshape(a, (-1, 3))[:, [0, 2]] * [0.194, -0.194] + [cx, 432.0]

        spine = screen(data.arc)
        n = screen([data.top, data.nock, data.bottom])
        line(n, "#4c5d5d", 1.5)
        if size.nari.bands:
            line(spine[::2], "#1d1a19", 4.8)
            for i, k, name_ in size.nari.bands:
                part = spine[round(i * 720) : round(k * 720) + 1]
                line(part, "#b98d4f" if name_ == "古い革" else "#7a3d22", 4.8)
        else:
            line(spine[::2], "#502d1d", 4.8)
            line(spine[::2], "#bd712e", 3.2)
            line(spine[::2] + [0.8, 0.0], "#efb458", 0.9)
            for i, k in [(14, 22), (58, 63), (417, 443), (657, 662), (698, 706)]:
                line(spine[i:k], "#e0c387", 4.8)
            line(spine[444:477], "#155c59", 5.4)
        if d == size.full:
            # 見本の矢。弓の手前を通る。
            tail = data.nock - [ya.DEPTH, 0.0, 0.0]
            root, edge, high = ya.vane()
            foot = np.c_[root, 0 * root, 0 * root][::-1]
            for up in (1.0, -0.5):
                rim = np.c_[edge, 0 * edge, up * high]
                fill(screen(tail + np.vstack([rim, foot])), "#a89a7c")
            line(screen([tail, tail + [ya.LENGTH, 0.0, 0.0]]), "#6b4a2c", 2.0)
        # 寸法線。握りの中央の高さで、弦側の面から筈の真下まで。
        (x0, y), (x1, _) = screen([[-b.face, 0.0, 0.0], [-b.face - d, 0.0, 0.0]])
        line([(x0, y), (x1, y)], "#c14620", 1.4)
        for x in (x0, x1):
            line([(x, y - 5), (x, y + 5)], "#c14620", 1.4)
        x, y = n[1]
        svg.append(
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4.6" fill="#c14620" stroke="#fff" stroke-width="1.2"/>'
        )
        center = left + (68 if d == size.brace else 225)
        label(center, 632, name, 16, "#3d625d", where="middle")
        label(center, 662, f"{d / 10:.1f} cm", 24, where="middle")
save(sys.argv[1])

# 柄。並寸の張り顔で並べる。
begin("弓の柄。並寸の張り顔")


def shade(name):
    rgb = np.array(PAINTS[name][:3]) ** (1 / 2.2) * 255
    return "#" + "".join(f"{round(c):02x}" for c in rgb)


label(43, 52, "弓の柄   /   六種類", 28, font="serif")
line([(40, 76), (1453, 76)], "#c8d0c4", 1)
size = SIZES["namisun"]
data = Wakyu("namisun").evaluate(size.brace)
for j, (gara, (ground, hold, cord)) in enumerate(GARA.items()):
    center = 40 + 235.5 * (j + 0.5)

    def screen(a, cx=center + 8):
        return np.reshape(a, (-1, 3))[:, [0, 2]] * [0.232, -0.232] + [cx, 427.0]

    spine = screen(data.arc)
    line(screen([data.top, data.nock, data.bottom]), shade(cord), 1.2)
    line(spine, "#4a3626" if ground == "白木の竹" else shade(ground), 6.4)
    if ground == "白木の竹":
        line(spine, shade(ground), 5.2)
    line(spine[HOLD[0] : HOLD[1] + 1], shade(hold), 7.0)
    up, low, plain = rattan(gara, size.length)
    for a, b in up + low + plain:
        # 端を丸めずに、籐の始まりと終わりを断面に合わせる。
        d = spine[b] - spine[a]
        side = np.array([-d[1], d[0]]) / np.hypot(*d) * 3.4
        part = spine[a : b + 1]
        fill(np.vstack([part + side, part[::-1] - side]), shade("籐"))
    label(center, 668, gara, 21, font="serif", where="middle")
save(sys.argv[2])
