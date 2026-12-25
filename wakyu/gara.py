"""弓の柄。塗りと籐と弦の色を、面ごとに決める。NumPyだけで動く。

籐の位置は断面の番号で表す。末弭の先が0、本弭の先が720で、並寸なら1つが約3mm。
"""

import numpy as np

STRING = 17304  # ここから先の頂点は弦
YAZURI = (417, 443)  # 握りのすぐ上の矢摺籐
HOLD = (443, 479)  # 握り革
ENDS = ((18, 54), (682, 702))  # 弭のきわの長い籐（鏑籐）
SHAKU = 1000.0 / 3.3  # 一尺（mm）
# 白木に描く竹の節。的の側の竹に7つ、弦の側の竹に6つ、互い違いに並ぶ。
# 的の側：弭冠節、掛節、烏肩節、足付節、手下節、乙腰節、引掛節。
# 引掛節は、下の籐に隠れないように、籐の約3.5 cm上に置く。
# 弦の側：姫反節、上成節、目付節、矢摺節、下成節、小反節。矢摺節は矢摺籐と握り革の境にあり、見えない。
NODES = {
    "的": (86, 189, 293, 394, 492, 581, 645),
    "弦": (143, 243, 337, 443, 535, 615),
}
# 塗り、籐、革、弦の色（リニアのRGB）と粗さ。
PAINTS = {
    "黒漆": (0.010, 0.009, 0.010, 0.25),
    "朱漆": (0.480, 0.024, 0.008, 0.25),
    "白木の竹": (0.760, 0.560, 0.270, 0.45),
    "竹の節": (0.300, 0.130, 0.035, 0.55),
    "節の際": (0.840, 0.670, 0.390, 0.45),
    "白木の側木": (0.560, 0.290, 0.095, 0.55),
    "籐": (0.800, 0.650, 0.390, 0.45),
    "籐の巻き目": (0.620, 0.450, 0.220, 0.45),
    "黒い革": (0.030, 0.026, 0.025, 0.80),
    "緑の革": (0.025, 0.082, 0.060, 0.80),
    "漆の弦": (0.014, 0.011, 0.010, 0.35),
    "白い弦": (0.710, 0.590, 0.380, 0.70),
    "赤い弦輪": (0.420, 0.012, 0.022, 0.75),
    "古い籐": (0.105, 0.032, 0.014, 0.40),
    "古い革": (0.560, 0.350, 0.150, 0.80),
    "茶漆": (0.052, 0.017, 0.007, 0.25),
    "木地": (0.440, 0.235, 0.090, 0.55),
    "黒い鉄": (0.090, 0.092, 0.098, 0.45),
    "鉄": (0.420, 0.435, 0.450, 0.25),
    "樋の鉄": (0.170, 0.178, 0.190, 0.35),
}
# 柄の名前と、地、握り革、弦の色。
GARA = {
    "白木": ("白木の竹", "緑の革", "白い弦"),
    "尺籐": ("黒漆", "黒い革", "漆の弦"),
    "塗り弓 黒": ("黒漆", "黒い革", "漆の弦"),
    "塗り弓 朱": ("朱漆", "黒い革", "漆の弦"),
    "重籐": ("黒漆", "黒い革", "漆の弦"),
    "相位弓": ("黒漆", "黒い革", "漆の弦"),
}


# 丸木弓だけに使う地。一本の木に漆を塗った濃い茶色と、塗らない木地。
MARUKI = {
    "白木": ("木地", "黒い革", "白い弦"),
    "尺籐": ("茶漆", "黒い革", "漆の弦"),
}


def groups(start, stop, counts, wide, gap):
    """start から stop へ、籐を counts の数ずつ寄せて巻く。まとまりの間はどこも同じだけ空ける。"""
    step = np.sign(stop - start)
    used = sum(n * wide + (n - 1) * gap for n in counts)
    space = (abs(stop - start) - used) / (len(counts) + 1)
    at = space
    for n in counts:
        for _ in range(n):
            a = start + step * round(at)
            yield tuple(sorted((a, a + step * wide)))
            at += wide + gap
        at += space - gap


def rattan(gara, marks):
    """籐を巻く所。数える籐を握りの上と下に分け、数えない籐（矢摺籐と弭のきわなど）を別に返す。

    marks は、本弭の先から一尺ごとの所の断面の番号。
    """
    if gara == "重籐":
        up = groups(YAZURI[0], ENDS[0][1], [36], 7, 3)
        low = groups(HOLD[1] + 5, ENDS[1][0], [28], 5, 2)
        return [*up], [*low], [*ENDS, YAZURI, (HOLD[1], HOLD[1] + 5)]
    if gara == "相位弓":
        up = groups(YAZURI[0], ENDS[0][1], [7, 5, 3, 7], 5, 5)
        low = groups(HOLD[1], ENDS[1][0], [3, 5, 7], 4, 4)
        return [*up], [*low], [*ENDS, YAZURI]
    if gara.startswith("塗り弓"):
        return [], [], [(18, 28), (692, 702), YAZURI]
    if gara == "尺籐":
        # 弓を物差しに使えるように、一尺ごとに巻く。三尺の所は矢摺籐と握り革のあたりに来るので、
        # 重なるか、すきまが3 cm ほどより狭いときは巻かず、矢摺籐を目印にする。
        rings = [(round(m - 2.5), round(m - 2.5) + 5) for m in marks]
        rings = [r for r in rings if r[1] <= YAZURI[0] - 10 or r[0] >= HOLD[1]]
        return [], [], [*rings, YAZURI]
    return [], [], [(58, 63), (657, 662), YAZURI]


def paintwork(gara, marks, body="竹と木", iron=0):
    """断面ごとの色の名前と、弦の色の名前。iron は弭槍の袋がかぶさる断面の数。"""
    ground, hold, cord = (MARUKI if body == "丸木" else {}).get(gara, GARA[gara])
    row = np.full(720, ground, dtype=object)
    row[slice(*HOLD)] = hold
    up, low, plain = rattan(gara, marks)
    for a, b in up + low:
        row[a:b] = "籐"
    for a, b in plain:
        row[a:b] = np.where(np.arange(b - a) % 2, "籐の巻き目", "籐")
    row[:iron] = "黒い鉄"
    return row, cord


def coat(gara, marks, polys, cross, loop, body="竹と木", iron=0):
    """面ごとの色の名前。cross は断面の点（721×24×3）、loop は弦輪を巻く断面。"""
    row, cord = paintwork(gara, marks, body, iron)
    # 側面のうち、的側と弦側の竹にはさまれた木の部分。
    middle = (cross[250] + np.roll(cross[250], -1, axis=0)) / 2
    away = np.hypot(middle[:, 0], middle[:, 2])
    flank = away < 0.62 * away.max()
    if body == "木に竹":
        # 竹は的の側にだけ張る。
        flank = middle[:, 0] < 0.45 * middle[:, 0].max()
    names = []
    for p in polys:
        # 弭槍の下の弦輪は、首へ下りる面まで弦の色にする。
        under = 0 < iron <= min(p) // 24 < iron + 3
        if max(p) >= STRING or under or all(loop[k // 24] for k in p):
            names.append(cord)
            continue
        at = min(min(p) // 24, 719)
        name = row[at]
        columns = sorted({k % 24 for k in p})
        j = 23 if columns == [0, 23] else columns[0]
        if name == "白木の竹" and (flank[j] or len(columns) > 2):
            name = "白木の側木"
        elif name == "白木の竹":
            near = np.abs(
                np.array(NODES["的" if middle[j, 0] > 0 else "弦"]) - at
            ).min()
            name = {0: "竹の節", 1: "節の際"}.get(near, name)
        names.append(name)
    return names
