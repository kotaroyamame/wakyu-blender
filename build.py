"""Blender共通和弓。通常のプロパティ、ドライバー、シェイプキーだけを保存する。"""

import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Quaternion

sys.dont_write_bytecode = True
import hashlib
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import itertools

from wakyu.coefficients import compress

if not bpy.app.background or bpy.data.filepath:
    raise RuntimeError("新規のバックグラウンドプロセスで起動してください")
if "--" not in sys.argv or len(sys.argv[sys.argv.index("--") + 1 :]) != 2:
    raise ValueError("入力の wakyu-data.npz と出力の .blend を指定してください")
src, out = (Path(t).resolve() for t in sys.argv[sys.argv.index("--") + 1 :])
if out.exists() or out.is_symlink() or out.suffix != ".blend":
    raise ValueError("新しい .blend の保存先を指定してください")
if (
    hashlib.sha256(src.read_bytes()).hexdigest()
    != "b2592509a088e836414d511a68c55eb01b5349eaab800f19feaa4bbcf007d537"
):
    raise ValueError("データがv1.0.0と一致しません")
scratch = tempfile.TemporaryDirectory(prefix="wakyu-")
folder = Path(scratch.name)
for kind in ("v22", "kyudo233"):
    compress(src, kind, folder / (kind + ".npz"))
bpy.ops.wm.read_factory_settings(use_empty=True)
s = bpy.context.scene
s.name = "共通和弓　｜　引き尺を変更"
s.unit_settings.system = "METRIC"
s.unit_settings.length_unit = "CENTIMETERS"
s.render.fps = 60
s.frame_start = 1
s.frame_end = 180
s.world = bpy.data.worlds.new("撮影背景")
s.world.color = (0.77, 0.76, 0.70)
s.view_settings.view_transform = "Standard"
s.view_settings.look = "None"
s.render.engine = "BLENDER_WORKBENCH"
s.display.shading.color_type = "MATERIAL"
s.display.shading.light = "STUDIO"
s.display.shading.studio_light = "paint.sl"
s.display.shading.show_cavity = True
s.display.shading.cavity_type = "WORLD"
s.render.film_transparent = True
s.render.filepath = "//"
# ファイル選択画面には製作者の作業先を記録しない。
for screen in bpy.data.screens:
    for area in screen.areas:
        for space in area.spaces:
            if space.type == "FILE_BROWSER" and space.params is not None:
                space.params.directory = b"/" * 1022
                space.params.directory = b"//"
                space.params.filename = ""
with np.load(src, allow_pickle=False) as data:
    indexes = data["materials"].astype(np.int32)
    polys = [
        p.tolist() for p in np.split(data["vertices"], np.cumsum(data["faces"])[:-1])
    ]
    paints = []
    for i, color in enumerate(data["colors"]):
        m = bpy.data.materials.new(f"和弓 {i + 1:02d}")
        m.diffuse_color = color[:4]
        m.roughness = float(color[4])
        paints.append(m)
key = "引き尺_cm"


def drive(f, ob, x, y):
    for m in list(f.modifiers):
        f.modifiers.remove(m)
    d = f.driver
    d.type = "AVERAGE"
    var = d.variables.new()
    var.name = "draw"
    var.type = "SINGLE_PROP"
    var.targets[0].id = ob
    var.targets[0].data_path = '["' + key + '"]'
    f.extrapolation = "CONSTANT"
    pts = f.keyframe_points
    pts.clear()
    pts.add(len(x))
    pts.foreach_set("co", np.stack([x, y], axis=1).astype("f").ravel())
    for pt in pts:
        pt.interpolation = "LINEAR"
    f.update()


def preview(col, xyz, new):
    # アセットブラウザーに原稿と同じ輪郭を収める。正面の張り顔と既定の引き尺。
    n = 256
    pic = np.full((n, n, 4), [0.939, 0.926, 0.889, 1.0], dtype="f")
    tone = [0.026, 0.36, 0.32] if new else [0.58, 0.17, 0.068]
    pic[12:16, 18:238, :3] = tone

    def trace(pts, color, radius, x0):
        points = pts[:, [0, 2]] * 101.0 + [x0, 100.0]
        for a, b in itertools.pairwise(points):
            p = np.minimum(a, b)
            q = np.maximum(a, b)
            left, lower = np.maximum(0, np.floor(p - radius - 1)).astype(int)
            right, upper = np.minimum(n, np.ceil(q + radius + 1)).astype(int)
            y, x = np.ogrid[lower:upper, left:right]
            d = b - a
            t = np.clip(
                ((x - a[0]) * d[0] + (y - a[1]) * d[1]) / (d @ d + 1.0e-9), 0, 1
            )
            shade = np.clip(
                radius + 0.5 - np.hypot(x - a[0] - t * d[0], y - a[1] - t * d[1]), 0, 1
            )[:, :, None]
            panel = pic[lower:upper, left:right, :3]
            panel += (color - panel) * shade

    for j, (data, left) in enumerate(zip(xyz, [78.0, 191.0])):
        cord = data[17304:].reshape(31, 12, 3).mean(1)
        rod = data[:17304].reshape(721, 24, 3).mean(1)
        trace(cord, [0.19, 0.17, 0.14], 0.95, left)
        trace(rod[::3], [0.23, 0.117, 0.04], 2.4, left)
        trace(rod[::3], [0.88, 0.507, 0.148] if j else [0.67, 0.53, 0.36], 1.33, left)
        trace(rod[445:477], tone, 2.6, left)
    p = col.preview_ensure()
    p.image_size = (n, n)
    p.image_pixels_float = pic.ravel()
    p.is_image_custom = True


def make(kind, name, loc, default):
    isnew = kind == "kyudo233"
    with np.load(folder / (kind + ".npz")) as z:
        x = z["samples"] * 0.1
        v = z["base"] * 0.001
        delta = z["basis"] * 0.001
        wt = z["weights"]
        markers = z["markers"] * 0.001
    col = bpy.data.collections.new(name)
    s.collection.children.link(col)
    mesh = bpy.data.meshes.new(name + "・弓身と弦")
    mesh.from_pydata(v.tolist(), [], polys)
    for m in paints:
        mesh.materials.append(m)
    mesh.polygons.foreach_set("material_index", indexes)
    mesh.polygons.foreach_set("use_smooth", np.ones(len(polys), dtype=bool))
    mesh.update()
    bow = bpy.data.objects.new(name, mesh)
    col.objects.link(bow)
    bow.location = loc
    bow[key] = float(default)
    bow.id_properties_ui(key).update(
        min=float(x.min()),
        max=float(x.max()),
        soft_min=float(x.min()),
        soft_max=float(x.max()),
        default=float(default),
        precision=2,
        step=10.0,
        description="握りから矢筈まで、矢の方向に沿った距離。単位はcm。"
        + (
            "張り顔 19.4、打起し 22.4、大三の試案 53.0。"
            if isnew
            else "張り顔 14.3、中間 56.5、引き絞り 98.7。"
        ),
    )
    bow.property_overridable_library_set('["' + key + '"]', True)
    for tag, ii in [
        ("握り", range(460 * 24, 461 * 24)),
        ("末弭", range(17304, 17316)),
        ("筈", range(17484, 17496)),
        ("本弭", range(17664, 17676)),
        ("弓身", range(17304)),
        ("弦", range(17304, 17676)),
    ]:
        bow.vertex_groups.new(name=tag).add(list(ii), 1.0, "REPLACE")
    bow.shape_key_add(name="張り顔", from_mix=False)
    mesh.shape_keys.name = name + "・引き尺連動"
    for i, g in enumerate(delta):
        sh = bow.shape_key_add(name=f"しなり {i + 1:02d}", from_mix=False)
        sh.data.foreach_set("co", np.ascontiguousarray(v + g, dtype="f").ravel())
        sh.slider_min = -1.1
        sh.slider_max = 1.1
        drive(sh.driver_add("value"), bow, x, wt[:, i])
    for i, label in enumerate(["筈", "末弭", "本弭"]):
        o = bpy.data.objects.new(label + "｜" + name, None)
        o.empty_display_type = "PLAIN_AXES"
        o.empty_display_size = 0.014 if i == 0 else 0.010
        o.parent = bow
        o.hide_select = True
        o.show_in_front = True
        col.objects.link(o)
        for j in range(3):
            drive(o.driver_add("location", j), bow, x, markers[:, i, j])
    col.asset_mark()
    col.asset_data.description = (
        "握り原点。弓を選択しオブジェクトのカスタムプロパティ「引き尺_cm」を変更。"
        + ("弓材と上下の弦の長さを保持。" if isnew else "V22の元の3形状を再生。")
    )
    for tag in ["和弓", "弓道", "日本の弓", kind]:
        col.asset_data.tags.new(tag)
    preview(
        col,
        [v, v + np.einsum("i,ijk->jk", wt[np.argmin(abs(x - default))], delta)],
        isnew,
    )
    print(
        name,
        len(mesh.vertices),
        len(delta),
        "成分",
        float(x.min()),
        float(x.max()),
        flush=True,
    )
    return bow


a = make("kyudo233", "和弓 233cm", (0.45, 0, 0), 53.0)
b = make("v22", "和弓 223cm V22", (-0.39, 0, 0), 56.5)
for o in bpy.context.view_layer.objects:
    o.select_set(False)
a.select_set(True)
bpy.context.view_layer.objects.active = a
s.frame_set(1)
bpy.context.view_layer.update()
# 開いた時に両方を正面から確認できるようにする。人形や外部スクリプトを含めない。
for screen in bpy.data.screens:
    for area in screen.areas:
        sp = area.spaces.active
        if area.type == "PROPERTIES":
            sp.context = "OBJECT"
        if area.type == "VIEW_3D":
            sp.shading.type = "SOLID"
            sp.shading.color_type = "MATERIAL"
            sp.shading.light = "STUDIO"
            sp.shading.studio_light = "paint.sl"
            sp.shading.show_cavity = True
            sp.shading.background_type = "VIEWPORT"
            sp.shading.background_color = (0.79, 0.79, 0.75)
            sp.overlay.show_overlays = False
            sp.region_3d.view_perspective = "ORTHO"
            sp.region_3d.view_location = (-0.191, 0, 0.316)
            sp.region_3d.view_distance = 2.70
            sp.region_3d.view_rotation = Quaternion((0.70710678, 0.70710678, 0, 0))
info = bpy.data.texts.new("使い方.txt")
info.write("""和弓ライブラリ v1
右が現代弓道の233cm、左が元のV22。どちらも握りの位置が原点。
弓身を選択し、オブジェクトプロパティのいちばん下にあるカスタムプロパティを開きます。
引き尺_cm の数字をドラッグ、または数値を入力してください。キーフレームも設定できます。
233cm は張り顔19.4、打起し22.4、大三の試案53.0。V22は14.3、56.5、98.7。
他のシーンに持ち込むときはファイル → アペンド → このファイル → Collection → 必要な弓を選択。
筈・末弭・本弭の空オブジェクトが追従します。弓身を移動・回転して配置してください。
弦を引く設定は弓身の引き尺だけです。個別のシェイプキーを編集する必要はありません。
スクリプトの自動実行は不要。実射の張力や弾道の計算には使えません。
""")
info.use_fake_user = True
bpy.context.preferences.filepaths.save_version = 0
assert len(s.objects) == 8
scratch.cleanup()
bpy.ops.wm.save_as_mainfile(
    filepath=str(out.absolute()), compress=True, check_existing=True
)
