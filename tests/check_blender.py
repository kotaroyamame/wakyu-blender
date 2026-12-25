"""保存したBlender部品を読み直し、寸法、引き尺の連動、矢、柄、アペンド、複数配置、キーフレームを照合。"""

import json
import sys
from pathlib import Path

import bpy
import numpy as np
from numpy.linalg import norm

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mathutils import Euler, Matrix, Vector
from mathutils.bvhtree import BVHTree

from wakyu import Wakyu
from wakyu import arrow as ya
from wakyu.gara import GARA, PAINTS
from wakyu.profile import CORD, WOOD, pins, spine

if not bpy.app.background or not bpy.data.filepath:
    raise RuntimeError("検査用のBlenderプロセスで実行してください")
data, output = map(Path, sys.argv[-2:])
src = bpy.data.filepath
# 弓の長さ、張り顔、フルドロー。計算に使う値とは別に、ここにも書いて照合する。
spec = {
    "namisun": ("和弓 並寸 221cm", 221.0, 15.0, 85.0),
    "nisun_nobi": ("和弓 二寸伸び 227cm", 227.0, 15.5, 90.0),
    "yonsun_nobi": ("和弓 四寸伸び 233cm", 233.0, 16.0, 95.0),
    "konari_issun_zume": ("和弓 古成 一寸詰め 218cm", 218.0, 15.0, 82.5),
    "maruki": ("和弓 丸木弓 238cm", 238.0, 15.0, 90.0),
    "maruki_hazuyari": ("和弓 丸木弓 弭槍 238cm", 238.0, 15.0, 90.0),
    "fusetake": ("和弓 伏竹弓 236cm", 236.0, 15.0, 85.0),
}
# はじめの柄。書いていない弓は「標準」。
first = {"maruki": "尺籐", "maruki_hazuyari": "尺籐", "fusetake": "重籐"}
s = bpy.context.scene
key = "引き尺_cm"
assert len(s.objects) == 5 * len(spec) and s.unit_settings.scale_length == 1.0
assert sorted(c.name for c in s.collection.children) == sorted(
    v[0] for v in spec.values()
)
for name, _, brace, full in spec.values():
    col = bpy.data.collections[name]
    assert col.asset_data and tuple(col.preview.image_size) == (256, 256), name
    assert np.ptp(np.array(col.preview.image_pixels_float)) > 0.1
    ui = s.objects[name].id_properties_ui(key).as_dict()
    shown = [ui["min"], ui["max"], ui["default"], s.objects[name][key]]
    np.testing.assert_allclose(shown, [brace, full, brace, brace], rtol=0, atol=1e-9)
    # 拡大されていない。アセットとして置くと、握りの中心が置いた所に来る。
    assert tuple(s.objects[name].scale) == (1.0, 1.0, 1.0), name
    assert col.instance_offset == s.objects[name].location, name
assert not bpy.data.libraries
assert not any(t.use_module for t in bpy.data.texts)
with np.load(data, allow_pickle=False) as z:
    colors = z["colors"][:, :4]
# ソリッド表示の色も、EEVEE や Cycles で写る色も、形状データの色と同じ。
wood = [m for m in bpy.data.materials if m.name.startswith("和弓")]
assert len(wood) == len(colors)
lacquer = [m for m in bpy.data.materials if m.name.startswith("柄 ")]
assert len(lacquer) == len(PAINTS)
assert len(bpy.data.materials) == len(colors) + len(lacquer) + len(ya.PAINTS)
# 古成の弦は、端から端まで漆の黒。
mesh = s.objects[spec["konari_issun_zume"][0]].data
cord = {
    mesh.materials[p.material_index] for p in mesh.polygons if p.vertices[0] >= WOOD
}
assert [m.name for m in cord] == ["柄 漆の弦"] and max(
    cord.pop().diffuse_color[:3]
) < 0.02
for m, color in zip(wood, colors):
    shader = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    for shown in (m.diffuse_color, shader.inputs["Base Color"].default_value):
        np.testing.assert_allclose(shown, color, atol=0.000001, err_msg=m.name)


def setdraw(o, x):
    o[key] = float(x / 10)
    o.update_tag()
    bpy.context.view_layer.update()


def shape(o):
    dg = bpy.context.evaluated_depsgraph_get()
    z = o.evaluated_get(dg)
    a = np.empty(len(o.data.vertices) * 3, "f")
    z.data.vertices.foreach_get("co", a)
    return a.reshape(-1, 3).astype(float) * 1000


def measure(o, kind):
    """計算式を使わず、表示中の頂点だけから寸法を測る。単位はcm。"""
    name, *expected = spec[kind]
    result = []
    for d in expected[1:]:
        setdraw(o, d * 10)
        v = shape(o)
        string = pins(v)
        if d == expected[1]:
            face = v[460 * 24 : 461 * 24, 0].min()
            assert np.ptp(string[:, 0]) < 0.001, "張り顔で弦がまっすぐ"
        length = norm(np.diff(spine(v), axis=0), axis=1).sum()
        result.append([length / 10, (face - string[15, 0]) / 10])
    (l0, brace), (l1, full) = result
    np.testing.assert_allclose(
        [l0, l1, brace, full], expected[:1] + expected, atol=0.01
    )
    print(name, f"弓の長さ {l0:.3f}、張り顔 {brace:.3f}、フルドロー {full:.3f} cm")
    return {"弓の長さ_cm": l0, "張り顔_cm": brace, "フルドロー_cm": full}


def scan(o, b, series):
    orig = o[key]
    assert o.data.shape_keys and len(o.children) == 4
    deps = [o.data.shape_keys] + list(o.children)
    for k in deps:
        for fc in k.animation_data.drivers:
            assert (
                fc.driver.type == "AVERAGE"
                and fc.driver.variables[0].targets[0].id == o
            )
    V = []
    for d in series:
        setdraw(o, d)
        p = b.evaluate(d)
        v = shape(o)
        arc = norm(np.diff(spine(v), axis=0), axis=1).sum()
        z = pins(v)[[15, 0, 30, 15]]
        marker = []
        for label in ["筈", "末弭", "本弭", "矢"]:
            child = next(i for i in o.children if i.name.startswith(label))
            marker.append(np.array(child.location) * 1000.0)
        e = norm(np.array(marker) - z, axis=1).max()
        D = norm(v - p.mesh, axis=1).max()
        wire = norm(z[1:3] - z[0], axis=1)
        assert D < 0.005 and e < 0.003 and abs(z[0, 0] + d + b.face) < 0.0006, (d, D, e)
        assert (
            abs(arc - b.size.length) < 0.002 and np.max(abs(wire - b.lengths)) < 0.002
        ), (d, arc, wire)
        V.append([D, e, arc, *wire])
    assert all(fc.driver.is_valid for k in deps for fc in k.animation_data.drivers)
    setdraw(o, orig * 10.0)
    print(b.kind, len(series), "最大差と長さ", np.max(V, axis=0), flush=True)
    return {
        "点数": len(V),
        "最小": np.min(V, axis=0).tolist(),
        "最大": np.max(V, axis=0).tolist(),
    }


def nocked(o):
    """弓につがえた矢の、見えている頂点。弓のローカル座標で、弦の掛かる所が原点。単位はmm。"""
    seat = next(i for i in o.children if i.name.startswith("矢"))
    dg = bpy.context.evaluated_depsgraph_get()

    def points(ob, matrix):
        a = np.empty(len(ob.data.vertices) * 3, "f")
        ob.data.vertices.foreach_get("co", a)
        a = np.c_[a.reshape(-1, 3), np.ones(len(a) // 3)]
        return (a @ np.array(o.matrix_world.inverted() @ matrix).T)[:, :3] * 1000

    z = seat.evaluated_get(dg)
    shown = [points(z, z.matrix_world)]
    for i in dg.object_instances:
        if i.is_instance and i.parent and i.parent.original == seat:
            shown.append(points(i.object, i.matrix_world))
    return np.concatenate(shown) - pins(shape(o))[15]


def choose(o, **values):
    """「矢をつがえる」の欄に値を入れる。"""
    seat = next(i for i in o.children if i.name.startswith("矢"))
    m = seat.modifiers["矢をつがえる"]
    for name, v in values.items():
        fields = m.node_group.interface.items_tree
        m[next(i.identifier for i in fields if i.name == name)] = v
    seat.update_tag()
    bpy.context.view_layer.update()
    return seat


def quarrel(label, vertices, faces, matrix):
    """頂点を matrix で動かした矢を、離れた所に置く。"""
    mesh = bpy.data.meshes.new(label)
    mesh.from_pydata([matrix @ Vector(v * 0.001) for v in vertices], [], faces)
    mesh.update()
    ob = bpy.data.objects.new(label, mesh)
    ob.location = (3.0, 2.0, 1.0)
    ob.rotation_euler = (0.4, 1.0, 2.0)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def aim(o, b):
    """見本の矢と、向きも原点もばらばらな矢が、弦の掛かる所に正しく合うか。"""
    a = ya.sample()
    seated = a.vertices - [ya.DEPTH, 0.0, 0.0]
    tip = ya.LENGTH
    # 先が開いた雁股の矢。羽より広い平らな刃があっても、前後を取り違えない。
    blade = [[tip - 90, 0, 0], [tip + 20, 50, 0], [tip - 30, 0, 0], [tip + 20, -50, 0]]
    n = len(a.vertices)
    fork = np.vstack([a.vertices, blade, blade])
    fork_faces = a.faces + [[n + i for i in f] for f in ([0, 1, 2], [0, 2, 3])]
    fork_faces += [[n + 4 + i for i in f] for f in ([2, 1, 0], [3, 2, 0])]
    lie = [Matrix.Rotation(np.deg2rad(t), 4, "Z") for t in (0, 90, 180, 215)]
    lie[1] = Matrix.Translation((0.3, -2.0, 0.7)) @ lie[1]
    stand = [
        Euler(np.deg2rad(t)).to_matrix().to_4x4() for t in ([0, -90, 0], [0, 90, 0])
    ]
    stand.append(
        Matrix.Translation((-0.5, 1.0, 0.1)) @ Euler((2, 1, 3)).to_matrix().to_4x4()
    )
    worst = 0.0

    def compare(expected, upright):
        nonlocal worst
        got = nocked(o)
        assert got.shape == expected.shape, (got.shape, expected.shape)
        if not upright:
            # 立てた矢や斜めの矢では、軸のまわりの角度は比べない。
            got, expected = (
                np.c_[p[:, 0], np.hypot(p[:, 1], p[:, 2])] for p in (got, expected)
            )
        worst = max(worst, norm(got - expected, axis=1).max())
        assert worst < 0.005, worst

    for d in (b.minimum, 0.5 * (b.minimum + b.maximum), b.maximum):
        setdraw(o, d)
        seat = choose(o, 矢=None)
        compare(seated, True)
        # 見本の矢は、弓にも弦にも当たらない。張り顔では羽が握りの横に来るので、羽は除く。
        v = shape(o)
        vanes = [i for i, p in enumerate(ya.PAINTS) if p[0].startswith("羽")]
        beside = vanes if d == b.minimum else []
        trees = [
            BVHTree.FromPolygons(
                p.tolist(),
                [tuple(f.vertices) for f in m.polygons if f.material_index not in skip],
            )
            for p, m, skip in (
                (v, o.data, []),
                (nocked(o) + pins(v)[15], seat.data, beside),
            )
        ]
        assert not trees[0].overlap(trees[1]), (o.name, d)
        for vertices, faces in ((a.vertices, a.faces), (fork, fork_faces)):
            for m in lie + stand:
                ob = quarrel("試す矢", vertices, faces, m)
                choose(o, 矢=ob)
                compare(vertices - [ya.DEPTH, 0.0, 0.0], m in lie)
                bpy.data.objects.remove(ob)
    # 両端が同じ形の棒でも、軸は傾かない。原点に近い端が筈になる。
    t = np.arange(8) * np.pi / 4
    ring = np.c_[0 * t, 4 * np.cos(t), 4 * np.sin(t)]
    rod = np.vstack([ring, ring + [1000, 0, 0]])
    sides = [[i, (i + 1) % 8, (i + 1) % 8 + 8, i + 8] for i in range(8)]
    for m in (lie[0], *lie[2:], *stand[:2]):
        ob = quarrel("棒", rod, sides, m)
        choose(o, 矢=ob)
        compare(rod - [ya.DEPTH, 0, 0], m in lie)
        bpy.data.objects.remove(ob)
    # 元の矢は、隠しても、どのコレクションに入れなくてもよい。
    ob = quarrel("試す矢", a.vertices * 100, a.faces, lie[1])
    ob.scale = (0.01, 0.01, 0.01)
    ob.hide_viewport = ob.hide_render = True
    bpy.context.scene.collection.objects.unlink(ob)
    choose(o, 矢=ob)
    compare(seated, True)
    # 調整の欄。
    choose(o, 弦が掛かる深さ=0.0)
    compare(a.vertices, True)
    choose(o, 弦が掛かる深さ=ya.DEPTH * 0.001, 先と筈を入れ替える=True)
    compare([[tip - ya.DEPTH, 0, 0]] + a.vertices * [-1, 1, 1], False)
    choose(o, 先と筈を入れ替える=False, 羽の向き=np.pi)
    compare(seated * [1, -1, -1], True)
    choose(o, 羽の向き=0.0, 矢=None)
    # 部品に分かれた矢。
    parts = bpy.data.collections.new("試す部品")
    paint = np.array(a.paint)
    for i in range(len(ya.PAINTS)):
        faces = [f for f, p in zip(a.faces, paint) if p == i]
        used = sorted({v for f in faces for v in f})
        at = {v: j for j, v in enumerate(used)}
        ob = quarrel(
            "部品", a.vertices[used], [[at[v] for v in f] for f in faces], lie[3]
        )
        ob.location = ob.rotation_euler = (0, 0, 0)
        bpy.context.scene.collection.objects.unlink(ob)
        parts.objects.link(ob)
    choose(o, 部品に分かれた矢=parts)
    order = np.concatenate(
        [
            sorted({v for f, p in zip(a.faces, paint) if p == i for v in f})
            for i in range(6)
        ]
    )
    got = nocked(o)
    assert norm(got - seated[order], axis=1).max() < 0.005
    choose(o, 部品に分かれた矢=None)
    assert [m.name for m in o.modifiers] == ["弓の柄"]
    assert len(shape(o)) == CORD + (len(b.spear.vertices) if b.spear else 0)
    print("矢の位置と向きのずれ", f"{worst:.5f} mm", flush=True)
    return worst


def dress(o, kind):
    """柄を順に選び、表示中の面の色を末弭から本弭まで読んで、籐の数と地の色を確かめる。"""
    m = o.modifiers["弓の柄"]
    tree = m.node_group.interface.items_tree
    field = next(i.identifier for i in tree if i.name == "柄")
    items = m.id_properties_ui(field).as_dict()["items"]
    number = {i[0]: i[4] for i in items}
    assert list(number.items()) == [(n, i) for i, n in enumerate(["標準", *GARA])]
    start = m[field]
    assert start == number[first.get(kind, "標準")]
    before = shape(o)

    def rows():
        dg = bpy.context.evaluated_depsgraph_get()
        me = o.evaluated_get(dg).data
        found = {}
        for p in me.polygons:
            v = p.vertices
            name = me.materials[p.material_index].name.removeprefix("柄 ")
            place = min(v) // 24
            if v[0] >= WOOD:
                place = "弦" if v[0] < CORD else "弭槍"
            found.setdefault(place, set()).add(name)
        cord = found.pop("弦")
        # 弭槍と、末弭にかぶさる袋は、どの柄でも同じ鉄の色。
        iron = {"黒い鉄", "鉄", "樋の鉄", "白木の側木"}
        assert found.pop("弭槍", None) == (iron if "弭槍" in o.name else None)
        if "弭槍" in o.name:
            assert all(found[i] == {"黒い鉄"} for i in range(21))
            # 頂点グループ「弭槍」で選べる面は、鉄の色の面と同じ。
            index = o.vertex_groups["弭槍"].index
            inside = {
                v.index for v in me.vertices if index in {g.group for g in v.groups}
            }
            for p in me.polygons:
                name = me.materials[p.material_index].name.removeprefix("柄 ")
                assert inside.issuperset(p.vertices) == (name in iron)
        return [found[i] for i in range(720)], cord

    shown = rows()
    m[field] = 0
    o.update_tag()
    bpy.context.view_layer.update()
    plain = rows()
    # はじめの柄がある弓は、「標準」もその柄と同じ色。
    assert plain == shown
    counts = {"重籐": (36, 28), "相位弓": (22, 15)}
    grounds = {
        "尺籐": "黒漆",
        "塗り弓 黒": "黒漆",
        "塗り弓 朱": "朱漆",
        "重籐": "黒漆",
        "相位弓": "黒漆",
    }
    if kind.startswith("maruki"):
        grounds |= {"白木": "木地", "尺籐": "茶漆"}
    for name, i in number.items():
        m[field] = i
        o.update_tag()
        bpy.context.view_layer.update()
        found, cord = rows()
        np.testing.assert_array_equal(shape(o), before)
        if i == 0:
            continue
        assert (found == plain[0]) == (name == first.get(kind)), name
        ground = grounds.get(name, "白木の竹")
        assert ground in set().union(*found[100:400]), name
        assert cord == {"漆の弦" if "漆" in ground else "白い弦"}, name
        wound = ["籐" in f or "籐の巻き目" in f for f in found]
        assert all(wound[417:443]) and not any(wound[443:479]), name
        nodes = sum("竹の節" in f for f in found)
        bamboo = {"maruki": 0, "maruki_hazuyari": 0, "fusetake": 7}.get(kind, 12)
        assert nodes == (bamboo if name == "白木" else 0), (name, nodes)
        if name == "尺籐":
            # 矢摺籐のほかに、握りの上に4か所、下に2か所。
            starts = np.flatnonzero(np.diff(np.r_[0, wound]) == 1)
            assert ((starts < 417).sum(), (starts > 479).sum()) == (4, 2), starts
        if name in counts:
            # 矢摺籐、弭のきわ、握りのすぐ下は、数に入れない。
            starts = np.flatnonzero(np.diff(np.r_[0, wound]) == 1)
            up, low = (starts < 417).sum() - 1, (starts > 479).sum() - 1
            assert (up, low) == counts[name], (name, up, low)
    m[field] = 0
    o.update_tag()
    bpy.context.view_layer.update()
    assert rows() == plain
    m[field] = start
    o.update_tag()
    bpy.context.view_layer.update()
    print(o.name, "柄", len(number), "種", flush=True)


bows = {k: Wakyu(k, data) for k in spec}
result = {}
for k, b in bows.items():
    o = s.objects[spec[k][0]]
    result[k] = measure(o, k)
    # 保存した曲線の節目と、その中間の両方で照合する。
    series = np.append(np.arange(b.minimum, b.maximum, 0.5), b.maximum)
    result[k].update(scan(o, b, series))
    result[k]["矢のずれ_mm"] = aim(o, b)
    dress(o, k)


def append(nm):
    with bpy.data.libraries.load(src, link=False) as (_a, c):
        c.collections = [nm]
    co = c.collections[0]
    bpy.context.scene.collection.children.link(co)
    bpy.context.view_layer.update()
    return next(x for x in co.objects if x.type == "MESH" and not x.parent)


# 画面の「アペンド」と同じ操作で、弓身、空オブジェクト3つ、矢のほかには何も増えない。
bpy.ops.wm.read_factory_settings(use_empty=True)
where = src + "/Collection/"
bpy.ops.wm.append(directory=where, filename=spec["namisun"][0])
assert len(bpy.context.scene.objects) == len(bpy.data.objects) == 5
bpy.ops.wm.read_factory_settings(use_empty=True)
kinds = ["namisun", *spec]
crowd = [append(spec[k][0]) for k in kinds]
A, B, C, *_ = crowd
assert A != B and A.data != B.data
for ob, n in zip(crowd, kinds):
    b = bows[n]
    ob.location = (0.5, -0.2, 0.9)
    ob.rotation_euler = (0.31, -0.48, 0.12)
    scan(ob, b, [b.minimum, b.minimum + 30.0, 317.34, 530.0, b.maximum])
    for q, item in zip(pins(shape(ob))[[15, 0, 30]], ["筈", "末弭", "本弭"]):
        child = next(i for i in ob.children if i.name.startswith(item))
        assert (
            ob.matrix_world @ Vector(q * 0.001) - child.matrix_world.translation
        ).length < 0.000003
# 同じ矢を2本の弓につがえ、残りの弓は見本の矢のままにする。
a = ya.sample()
short = a.vertices * [0.9, 1.0, 1.0]
ob = quarrel("短い矢", short, a.faces, Matrix.Rotation(2.5, 4, "Z"))
for bow in (A, C):
    choose(bow, 矢=ob)
arrows = [(short if o in (A, C) else a.vertices) - [ya.DEPTH, 0, 0] for o in crowd]
# 1本目だけを張り顔からフルドローまで動かし、ほかの弓は止めておく。
still = []
for ob, n, u in zip(crowd[1:], kinds[1:], (0.8, 0.5, 1.0, 0.6, 0.3, 0.9, 0.7)):
    b = bows[n]
    still.append((ob, b.minimum + u * (b.maximum - b.minimum), b.face))
    setdraw(*still[-1][:2])
b = bows[kinds[0]]
keys = {1: b.minimum, 25: 0.5 * (b.minimum + b.maximum), 50: b.maximum}
for f, d in keys.items():
    setdraw(A, d)
    A.keyframe_insert(data_path='["' + key + '"]', frame=f)
for f in range(1, 51):
    bpy.context.scene.frame_set(f)
    d = A[key] * 10
    assert abs(pins(shape(A))[15, 0] + d + b.face) < 0.001
    for ob, fixed, face in still:
        assert abs(pins(shape(ob))[15, 0] + fixed + face) < 0.001
    for ob, expected in zip(crowd, arrows):
        assert norm(nocked(ob) - expected, axis=1).max() < 0.005
    if f in keys:
        assert abs(d - keys[f]) < 0.0001
result["別シーンに追加した弓の数"] = len(kinds)
result["独立駆動の確認コマ数"] = 50
with output.open("x") as f:
    json.dump(result, f, ensure_ascii=False, indent=2)
print("寸法・再読込・矢・柄・別シーンへの追加・キーフレーム・複数本の独立駆動を確認")
