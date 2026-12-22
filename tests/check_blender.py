"""保存したBlender部品を読み直し、引き尺の連動、アペンド、複数配置、キーフレームを照合。"""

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
names = {"kyudo233": "和弓 233cm", "v22": "和弓 223cm V22"}
s = bpy.context.scene
key = "引き尺_cm"
assert len(s.objects) == 8
for name in names.values():
    col = bpy.data.collections[name]
    assert col.asset_data and tuple(col.preview.image_size) == (256, 256), name
    assert np.ptp(np.array(col.preview.image_pixels_float)) > 0.1
assert not bpy.data.libraries
assert not any(t.use_module for t in bpy.data.texts)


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
        assert D < 0.005 and e < 0.003 and abs(z[0, 0] + d) < 0.0006, (d, D, e)
        if b.kind == "kyudo233":
            assert (
                abs(arc - 2330.0) < 0.002 and np.max(abs(wire - b.lengths)) < 0.002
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


result = {}
for k, name in names.items():
    b = Wakyu(k, data)
    d = np.unique(
        np.r_[
            np.arange(b.minimum, 987.01, 0.5 if k == "kyudo233" else 2.0),
            530.0,
            565.0,
            987.0,
            224.0,
        ]
    )
    result[k] = scan(s.objects[name], b, d)


def append(nm):
    with bpy.data.libraries.load(src, link=False) as (_a, c):
        c.collections = [nm]
    co = c.collections[0]
    bpy.context.scene.collection.children.link(co)
    bpy.context.view_layer.update()
    return next(x for x in co.objects if x.type == "MESH")


bpy.ops.wm.read_factory_settings(use_empty=True)
A = append(names["kyudo233"])
B = append(names["kyudo233"])
C = append(names["v22"])
assert A != B and A.data != B.data
for ob, n in [(A, "kyudo233"), (B, "kyudo233"), (C, "v22")]:
    ob.location = (0.5, -0.2, 0.9)
    ob.rotation_euler = (0.31, -0.48, 0.12)
    scan(ob, Wakyu(n, data), [224.0, 317.34, 530.0, 565.0, 987.0])
    for q, item in zip(pins(shape(ob))[[15, 0, 30]], ["筈", "末弭", "本弭"]):
        child = next(i for i in ob.children if i.name.startswith(item))
        assert (
            ob.matrix_world @ Vector(q * 0.001) - child.matrix_world.translation
        ).length < 0.000003
setdraw(B, 740.0)
setdraw(C, 565.0)
for f, d in [(1, 224.0), (25, 530.0), (50, 840.0)]:
    setdraw(A, d)
    A.keyframe_insert(data_path='["' + key + '"]', frame=f)
for f in range(1, 51):
    bpy.context.scene.frame_set(f)
    d = A[key] * 10
    assert abs(pins(shape(A))[15, 0] + d) < 0.001
    assert (
        abs(pins(shape(B))[15, 0] + 740.0) < 0.001
        and abs(pins(shape(C))[15, 0] + 565.0) < 0.001
    )
    if f in [1, 25, 50]:
        assert abs(d - {1: 224.0, 25: 530.0, 50: 840.0}[f]) < 0.0001
result["別シーンに追加した弓の数"] = 3
result["独立駆動の確認コマ数"] = 50
with output.open("x") as f:
    json.dump(result, f, ensure_ascii=False, indent=2)
print("再読込・別シーンへの追加・キーフレーム・複数本の独立駆動を確認")
