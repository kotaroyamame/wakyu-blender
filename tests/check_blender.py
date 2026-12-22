"""保存したBlender部品を読み直し、寸法、引き尺の連動、アペンド、複数配置、キーフレームを照合。"""

import json
import sys
from pathlib import Path

import bpy
import numpy as np
from numpy.linalg import norm

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mathutils import Vector

from wakyu import Wakyu
from wakyu.profile import pins, spine

if not bpy.app.background or not bpy.data.filepath:
    raise RuntimeError("検査用のBlenderプロセスで実行してください")
data, output = map(Path, sys.argv[-2:])
src = bpy.data.filepath
# 弓の長さ、張り顔、フルドロー。計算に使う値とは別に、ここにも書いて照合する。
spec = {
    "namisun": ("和弓 並寸 221cm", 221.0, 15.0, 85.0),
    "nisun_nobi": ("和弓 二寸伸び 227cm", 227.0, 15.5, 90.0),
    "yonsun_nobi": ("和弓 四寸伸び 233cm", 233.0, 16.0, 95.0),
}
s = bpy.context.scene
key = "引き尺_cm"
assert len(s.objects) == 12 and s.unit_settings.scale_length == 1.0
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
assert len(bpy.data.materials) == len(colors)
for m, color in zip(bpy.data.materials, colors):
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
    a = np.empty(17676 * 3, "f")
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
    assert o.data.shape_keys and len(o.children) == 3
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
        z = pins(v)[[15, 0, 30]]
        marker = []
        for label in ["筈", "末弭", "本弭"]:
            child = next(i for i in o.children if i.name.startswith(label))
            marker.append(np.array(child.location) * 1000.0)
        e = norm(np.array(marker) - z, axis=1).max()
        D = norm(v - p.mesh, axis=1).max()
        wire = norm(z[1:] - z[0], axis=1)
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


bows = {k: Wakyu(k, data) for k in spec}
result = {}
for k, b in bows.items():
    o = s.objects[spec[k][0]]
    result[k] = measure(o, k)
    # 保存した曲線の節目と、その中間の両方で照合する。
    series = np.append(np.arange(b.minimum, b.maximum, 0.5), b.maximum)
    result[k].update(scan(o, b, series))


def append(nm):
    with bpy.data.libraries.load(src, link=False) as (_a, c):
        c.collections = [nm]
    co = c.collections[0]
    bpy.context.scene.collection.children.link(co)
    bpy.context.view_layer.update()
    return next(x for x in co.objects if x.type == "MESH")


bpy.ops.wm.read_factory_settings(use_empty=True)
kinds = ["namisun", "namisun", "nisun_nobi", "yonsun_nobi"]
A, B, C, E = (append(spec[k][0]) for k in kinds)
assert A != B and A.data != B.data
for ob, n in zip((A, B, C, E), kinds):
    b = bows[n]
    ob.location = (0.5, -0.2, 0.9)
    ob.rotation_euler = (0.31, -0.48, 0.12)
    scan(ob, b, [b.minimum, b.minimum + 30.0, 317.34, 530.0, b.maximum])
    for q, item in zip(pins(shape(ob))[[15, 0, 30]], ["筈", "末弭", "本弭"]):
        child = next(i for i in ob.children if i.name.startswith(item))
        assert (
            ob.matrix_world @ Vector(q * 0.001) - child.matrix_world.translation
        ).length < 0.000003
# 1本目だけを張り顔からフルドローまで動かし、ほかの3本は止めておく。
still = []
for ob, n, u in zip((B, C, E), kinds[1:], (0.8, 0.5, 1.0)):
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
    if f in keys:
        assert abs(d - keys[f]) < 0.0001
result["別シーンに追加した弓の数"] = len(kinds)
result["独立駆動の確認コマ数"] = 50
with output.open("x") as f:
    json.dump(result, f, ensure_ascii=False, indent=2)
print("寸法・再読込・別シーンへの追加・キーフレーム・複数本の独立駆動を確認")
