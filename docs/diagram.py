"""READMEの図（輪郭と柄）を、配布データと同じ頂点から正投影する。"""

import sys
from itertools import pairwise
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wakyu import SIZES, Wakyu
from wakyu import arrow as ya
from wakyu.gara import GARA, HOLD, MARUKI, NODES, PAINTS, rattan
from wakyu.profile import CORD
from wakyu.spear import ROWS

svg = []


def begin(title, high=690):
    svg[:] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1493 {high}" width="1493" height="{high}">',
        f"<title>{title}</title>",
        f'<rect width="1493" height="{high}" rx="14" fill="#f6f3eb"/>',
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


def shade(name, light=1.0):
    rgb = (np.array(PAINTS[name][:3]) * light) ** (1 / 2.2) * 255
    return "#" + "".join(f"{round(min(c, 255)):02x}" for c in rgb)


def dress(spine, bow, gara, width):
    """柄の地、握り革、籐を、弓の線の上に描く。"""
    wood = bow.size.nari.body == "丸木"
    ground, hold, _ = (MARUKI if wood else {}).get(gara, GARA[gara])
    line(spine, "#4a3626" if ground == "白木の竹" else shade(ground), width)
    if ground == "白木の竹":
        line(spine, shade(ground), width - 1.2)
        for sign, rows in ((1, NODES["的"]), (-1, NODES["弦"])):
            for i in rows:
                # 横から見た図なので、節は的の側か弦の側の縁に短く描く。
                d = spine[i + 1] - spine[i - 1]
                side = np.array([-d[1], d[0]]) / np.hypot(*d) * -sign
                line([spine[i], spine[i] + side * width / 2], shade("竹の節"), 1.6)
    line(spine[HOLD[0] : HOLD[1] + 1], shade(hold), width + 0.6)
    up, low, plain = rattan(gara, bow.marks)
    for a, b in up + low + plain:
        # 端を丸めずに、籐の始まりと終わりを断面に合わせる。
        d = spine[b] - spine[a]
        side = np.array([-d[1], d[0]]) / np.hypot(*d) * (width / 2 + 0.2)
        part = spine[a : b + 1]
        fill(np.vstack([part + side, part[::-1] - side]), shade("籐"))


def solid(bow, axis, scale, cx, cy, until):
    """末弭から until 番目の断面までを、面ごとに描く。末弭の先が真上になるように立てる。"""
    pose = bow.evaluate(bow.minimum)
    up = pose.arc[0] - pose.arc[20]
    up /= np.linalg.norm(up)
    side = np.array([0.0, -1.0, 0.0])
    toward = np.cross(up, side) if axis == "的" else side
    turn = np.stack([np.cross(up, toward), up, toward], axis=1)

    def screen(a):
        return (np.atleast_2d(a) - pose.arc[0]) @ turn

    # 弦は弓の奥か横にあるので、先に描く。
    a, b = screen([pose.top, pose.nock])
    low = screen(pose.arc[until])[0, 1]
    b = a + (b - a) * (a[1] - low) / (a[1] - b[1])
    line(np.array([a, b])[:, :2] * [scale, -scale] + [cx, cy], shade("漆の弦"), 3.4)
    mesh = screen(pose.mesh)
    faces = []
    # 形の変わらない所は、断面をまとめて描く。
    cuts = [0, 1, 2, 4, 6, 10, 15, 20, 21, 22, 23, 24, 25, 32, 39, 46, until]
    for i, k in pairwise(cuts):
        color = "黒い鉄" if i < ROWS else "漆の弦" if i < bow.tips[0] else "茶漆"
        for j in range(24):
            a, b = 24 * i + j, 24 * i + (j + 1) % 24
            step = 24 * (k - i)
            faces.append(([a, b, b + step, a + step], color))
    iron = bow.spear
    for f, i in zip(iron.faces, iron.paint):
        faces.append(([CORD + k for k in f], iron.names[i]))
    shown = []
    for f, color in faces:
        q = mesh[f]
        n = np.cross(q[2] - q[0], q[-1] - q[1])
        n /= np.linalg.norm(n)
        if n[2] > 0.02:
            light = 0.75 + 0.45 * max(0.0, n @ [-0.45, 0.35, 0.82])
            shown.append((q[:, 2].mean(), q[:, :2], shade(color, light)))
    svg.append('<g stroke-width="0.8" stroke-linejoin="round">')
    for _, q, color in sorted(shown, key=lambda s: s[0]):
        pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in q * [scale, -scale] + [cx, cy])
        svg.append(f'<polygon fill="{color}" stroke="{color}" points="{pts}"/>')
    svg.append("</g>")


begin("和弓の七種類。張り顔とフルドローの輪郭", 1350)
label(43, 52, "和弓   /   七種類", 28, font="serif")
label(1448, 51, "WAKYU    ·    BLENDER     /     02", 16, "#31635d", where="end")
line([(40, 76), (1453, 76)], "#c8d0c4", 1)
for j, (kind, size) in enumerate(SIZES.items()):
    b = Wakyu(kind)
    left, top = 40 + 353.3 * (j % 4), 610 * (j // 4)
    drop = 45 if top else 0  # 下の段は弓が長いので、文字を下げる
    if j % 4:
        line([(left, top + 99), (left, top + drop + 660)], "#d9d6ca", 1)
    elif j:
        line([(40, top + 76), (1453, top + 76)], "#c8d0c4", 1)
    label(left + 30, top + 120, size.label, 23, font="serif")
    label(
        left + 330,
        top + 120,
        f"弓の長さ {size.length / 10:.0f} cm",
        17,
        "#3d625d",
        where="end",
    )
    for d, cx, name in ((size.brace, 82, "張り顔"), (size.full, 306, "フルドロー")):
        data = b.evaluate(d)

        def screen(a, cx=left + cx, cy=top + (475.0 if top else 432.0)):
            return np.reshape(a, (-1, 3))[:, [0, 2]] * [0.194, -0.194] + [cx, cy]

        spine = screen(data.arc)
        n = screen([data.top, data.nock, data.bottom])
        line(n, "#4c5d5d", 1.5)
        if size.nari.bands:
            line(spine[::2], "#1d1a19", 4.8)
            for i, k, name_ in size.nari.bands:
                part = spine[round(i * 720) : round(k * 720) + 1]
                line(part, "#b98d4f" if name_ == "古い革" else "#7a3d22", 4.8)
        elif size.nari.gara:
            dress(spine, b, size.nari.gara, 4.8)
            if b.spear:
                blade = data.mesh[CORD:]
                tip = blade[b.spear.vertices[:, 0].argmax()]
                line(screen([data.arc[0], tip]), shade("鉄"), 3.6)
                line(spine[:21], shade("黒い鉄"), 5.4)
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
        label(center, top + drop + 632, name, 16, "#3d625d", where="middle")
        label(center, top + drop + 662, f"{d / 10:.1f} cm", 24, where="middle")
# 弭槍を大きく描く。
left, top = 40 + 353.3 * 3, 610
line([(left, top + 99), (left, top + 705)], "#d9d6ca", 1)
label(left + 30, top + 120, "弭槍", 23, font="serif")
label(left + 330, top + 120, "穂の長さ 三寸（約9 cm）", 17, "#3d625d", where="end")
b = Wakyu("maruki_hazuyari")
for axis, cx, name in (("横", 115, "横から"), ("的", 262, "的の側から")):
    solid(b, axis, 1.8, left + cx, top + 360, 54)
    label(left + cx, top + 707, name, 16, "#3d625d", where="middle")
save(sys.argv[1])

# 柄。並寸の張り顔で並べる。
begin("弓の柄。並寸の張り顔")


label(43, 52, "弓の柄   /   六種類", 28, font="serif")
line([(40, 76), (1453, 76)], "#c8d0c4", 1)
size = SIZES["namisun"]
bow = Wakyu("namisun")
data = bow.evaluate(size.brace)
for j, (gara, (_, _, cord)) in enumerate(GARA.items()):
    center = 40 + 235.5 * (j + 0.5)

    def screen(a, cx=center + 8):
        return np.reshape(a, (-1, 3))[:, [0, 2]] * [0.232, -0.232] + [cx, 427.0]

    spine = screen(data.arc)
    line(screen([data.top, data.nock, data.bottom]), shade(cord), 1.2)
    dress(spine, bow, gara, 6.4)
    label(center, 668, gara, 21, font="serif", where="middle")
save(sys.argv[2])
