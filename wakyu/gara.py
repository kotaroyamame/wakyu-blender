"""弓の柄。塗りと籐と弦の色を、面ごとに決める。NumPyだけで動く。

籐の位置は断面の番号で表す。末弭の先が0、本弭の先が720で、並寸なら1つが約3mm。
"""

import numpy as np

STRING = 17304  # ここから先の頂点は弦
YAZURI = (417, 443)  # 握りのすぐ上の矢摺籐
HOLD = (443, 479)  # 握り革
ENDS = ((18, 54), (682, 702))  # 弭のきわの長い籐（鏑籐）
SHAKU = 1000.0 / 3.3  # 一尺（mm）
# 塗り、籐、革、弦の色（リニアのRGB）と粗さ。
PAINTS = {
    "黒漆": (0.010, 0.009, 0.010, 0.25),
    "朱漆": (0.480, 0.024, 0.008, 0.25),
    "白木の竹": (0.760, 0.560, 0.270, 0.45),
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
}
# 柄の名前と、地、握り革、弦の色。
GARA = {
    "白木": ("白木の竹", "緑の革", "白い弦"),
    "尺籐": ("白木の竹", "緑の革", "白い弦"),
    "塗り弓 黒": ("黒漆", "黒い革", "漆の弦"),
    "塗り弓 朱": ("朱漆", "黒い革", "漆の弦"),
    "重籐": ("黒漆", "黒い革", "漆の弦"),
    "相位弓": ("黒漆", "黒い革", "漆の弦"),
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


def rattan(gara, length):
    """籐を巻く所。数える籐を握りの上と下に分け、数えない籐（矢摺籐と弭のきわなど）を別に返す。"""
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
    long = (HOLD[0] - round(SHAKU / length * 720), HOLD[0])
    return [], [], [(58, 63), (657, 662), long if gara == "尺籐" else YAZURI]


def coat(gara, length, polys, cross, loop):
    """面ごとの色の名前。cross は断面の点（721×24×3）、loop は弦輪を巻く断面。"""
    ground, hold, cord = GARA[gara]
    row = np.full(720, ground, dtype=object)
    row[slice(*HOLD)] = hold
    up, low, plain = rattan(gara, length)
    for a, b in up + low:
        row[a:b] = "籐"
    for a, b in plain:
        row[a:b] = np.where(np.arange(b - a) % 2, "籐の巻き目", "籐")
    # 側面のうち、的側と弦側の竹にはさまれた木の部分。
    middle = (cross[250] + np.roll(cross[250], -1, axis=0)) / 2
    away = np.hypot(middle[:, 0], middle[:, 2])
    flank = away < 0.62 * away.max()
    names = []
    for p in polys:
        if max(p) >= STRING or all(loop[k // 24] for k in p):
            names.append(cord)
            continue
        name = row[min(min(p) // 24, 719)]
        columns = sorted({k % 24 for k in p})
        j = 23 if columns == [0, 23] else columns[0]
        if name == "白木の竹" and (flank[j] or len(columns) > 2):
            name = "白木の側木"
        names.append(name)
    return names
