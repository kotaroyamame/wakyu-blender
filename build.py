"""Blender共通和弓。通常のプロパティ、ドライバー、シェイプキー、ジオメトリノードだけを保存する。"""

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

from nocking import NAME, nocking
from patterns import PATTERN, patterns
from wakyu import SIZES, Wakyu
from wakyu import arrow as ya
from wakyu.coefficients import compress
from wakyu.gara import GARA, PAINTS, coat

if not bpy.app.background or bpy.data.filepath:
    raise RuntimeError("新規のバックグラウンドプロセスで起動してください")
if "--" not in sys.argv or len(sys.argv[sys.argv.index("--") + 1 :]) != 2:
    raise ValueError("入力の wakyu-data.npz と出力の .blend を指定してください")
src, out = (Path(t).resolve() for t in sys.argv[sys.argv.index("--") + 1 :])
if out.exists() or out.is_symlink() or out.suffix != ".blend":
    raise ValueError("新しい .blend の保存先を指定してください")
if (
    hashlib.sha256(src.read_bytes()).hexdigest()
    != "4b382dfe29b5d51629b4bd1631024f880a92c3b97296732deb614855c8d5952b"
):
    raise ValueError("wakyu-data.npz が配布したものと一致しません")
scratch = tempfile.TemporaryDirectory(prefix="wakyu-")
folder = Path(scratch.name)
for kind in SIZES:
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
    colors = data["colors"]


def paint(name, color, roughness):
    m = bpy.data.materials.new(name)
    m.diffuse_color = color
    m.roughness = float(roughness)
    # EEVEE と Cycles でも、ソリッド表示と同じ色で写るようにする。
    shader = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    shader.inputs["Base Color"].default_value = color
    shader.inputs["Roughness"].default_value = float(roughness)
    return m


paints = [paint(f"和弓 {i + 1:02d}", c[:4], c[4]) for i, c in enumerate(colors)]
slots = paints + [paint("柄 " + n, (*c[:3], 1.0), c[3]) for n, c in PAINTS.items()]
number = {n: len(paints) + i for i, n in enumerate(PAINTS)}
key = "引き尺_cm"


def original(bands, loop):
    """柄を選ばないときの色。帯があれば黒漆の地に塗り分け、なければ形状データの色のまま。"""
    index = np.full_like(indexes, number["漆の弦"]) if bands else indexes.copy()
    for i, p in enumerate(polys):
        if max(p) >= 17304:
            continue
        at = (min(p) // 24 + 0.5) / 720
        if all(loop[k // 24] for k in p):
            red = number["赤い弦輪" if at < 0.5 else "漆の弦"]
            index[i] = red if bands else indexes[-20]
        elif bands:
            index[i] = number[next((c for a, b, c in bands if a <= at < b), "黒漆")]
    return index


sample = ya.sample()
sample_paints = [paint("見本の矢 " + n, (*c, 1.0), r) for n, c, r in ya.PAINTS]
nock = nocking(ya.DEPTH * 0.001)
pattern = patterns(GARA)


def example(name):
    """見本の矢のメッシュ。弓ごとに分けて、1本を直してもほかの弓に響かないようにする。"""
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata((sample.vertices * 0.001).tolist(), [], sample.faces)
    for m in sample_paints:
        mesh.materials.append(m)
    mesh.polygons.foreach_set("material_index", sample.paint)
    mesh.polygons.foreach_set("use_smooth", sample.smooth)
    mesh.update()
    return mesh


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


def preview(col, xyz, tone, bands):
    # アセットブラウザーに原稿と同じ輪郭を収める。正面の張り顔とフルドロー。種類の色は下線だけ。
    n = 256
    pic = np.full((n, n, 4), [0.939, 0.926, 0.889, 1.0], dtype="f")
    pic[7:11, 18:238, :3] = tone

    def trace(pts, color, radius, x0):
        points = pts[:, [0, 2]] * 101.0 + [x0, 99.0]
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

    for j, (data, left) in enumerate(zip(xyz, [27.0, 217.0])):
        cord = data[17304:].reshape(31, 12, 3).mean(1)
        rod = data[:17304].reshape(721, 24, 3).mean(1)
        trace(cord, [0.19, 0.17, 0.14], 0.95, left)
        if bands:
            trace(rod[::3], [0.10, 0.09, 0.09], 2.2, left)
            for a, b, c in bands:
                shown = np.array(PAINTS[c][:3]) ** 0.4545
                trace(rod[round(a * 720) : round(b * 720) + 1], shown, 2.2, left)
        else:
            trace(rod[::3], [0.23, 0.117, 0.04], 2.4, left)
            trace(
                rod[::3], [0.88, 0.507, 0.148] if j else [0.67, 0.53, 0.36], 1.33, left
            )
            trace(rod[445:477], [0.21, 0.33, 0.30], 2.6, left)
        shaft = np.array([[0.0, 0.0, 0.0], [ya.LENGTH * 0.001, 0.0, 0.0]])
        trace(cord[15] + shaft, [0.46, 0.27, 0.11], 0.9, left)
        vane = cord[15] + shaft[1] * np.array([ya.FLETCHING]).T / ya.LENGTH
        trace(vane, [0.30, 0.22, 0.17], 2.0, left)
    p = col.preview_ensure()
    p.image_size = (n, n)
    p.image_pixels_float = pic.ravel()
    p.is_image_custom = True


def make(kind, x0, tone):
    size = SIZES[kind]
    name = f"和弓 {size.label} {size.length / 10:.0f}cm"
    with np.load(folder / (kind + ".npz")) as z:
        x = z["samples"] / 10.0
        v = z["base"] * 0.001
        delta = z["basis"] * 0.001
        wt = z["weights"]
        markers = z["markers"] * 0.001
    col = bpy.data.collections.new(name)
    s.collection.children.link(col)
    mesh = bpy.data.meshes.new(name + "・弓身と弦")
    mesh.from_pydata(v.tolist(), [], polys)
    bands = size.nari.bands
    for m in slots:
        mesh.materials.append(m)
    shape = Wakyu(kind, src)
    mesh.polygons.foreach_set("material_index", original(bands, shape.loop))
    for gara in GARA:
        names = coat(gara, size.length, polys, shape.cross, shape.loop)
        layer = mesh.attributes.new("柄 " + gara, "INT", "FACE")
        layer.data.foreach_set("value", [number[n] for n in names])
    mesh.polygons.foreach_set("use_smooth", np.ones(len(polys), dtype=bool))
    mesh.update()
    bow = bpy.data.objects.new(name, mesh)
    col.objects.link(bow)
    bow.location = (x0, 0, 0)
    # アセットとして置いたとき、握りの中心が置いた所に来る。
    col.instance_offset = bow.location
    bow[key] = float(x.min())
    bow.id_properties_ui(key).update(
        min=float(x.min()),
        max=float(x.max()),
        soft_min=float(x.min()),
        soft_max=float(x.max()),
        default=float(x.min()),
        precision=2,
        step=10.0,
        description="握りの弦側の面から筈まで、矢の方向に沿った距離。単位はcm。"
        f"張り顔 {x.min():.1f}、フルドロー {x.max():.1f}。",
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
    m = bow.modifiers.new(PATTERN, "NODES")
    m.node_group = pattern
    m.show_group_selector = m.show_manage_panel = False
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
    # 矢。筈の所が原点。弓身には手を加えず、別のオブジェクトにする。
    o = bpy.data.objects.new("矢｜" + name, example("見本の矢｜" + name))
    o.parent = bow
    o.lock_location = (True, True, True)
    col.objects.link(o)
    for j in range(3):
        drive(o.driver_add("location", j), bow, x, markers[:, 0, j])
    m = o.modifiers.new(NAME, "NODES")
    m.node_group = nock
    m.show_group_selector = m.show_manage_panel = False
    col.asset_mark()
    col.asset_data.description = (
        "握り原点。インポート方法を「アペンド」にして置き、"
        "弓を選択してカスタムプロパティ「引き尺_cm」を変更。"
        "モディファイアー「弓の柄」で、白木、塗り弓、重籐などの柄に替えられる。"
        "つがえてある矢を選ぶと、モディファイアー「矢をつがえる」で好きな矢に替えられる。"
        f"弓の長さ {size.length / 10:.0f} cm（弓の曲線に沿って測る）、"
        f"張り顔 {x.min():.1f} cm、フルドロー {x.max():.1f} cm。"
    )
    for tag in ["和弓", "弓道", "日本の弓", size.label]:
        col.asset_data.tags.new(tag)
    preview(col, [v, v + np.einsum("i,ijk->jk", wt[-1], delta)], tone, bands)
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


# 左から並寸、二寸伸び、四寸伸び、古成。どの弓をどこまで引いても、隣の弓や矢に重ならない間隔で置く。
tones = (
    [0.026, 0.36, 0.32],
    [0.58, 0.17, 0.068],
    [0.11, 0.17, 0.42],
    [0.05, 0.04, 0.04],
)
places = (-1.85, 0.0, 1.85, 3.70)
bows = [make(kind, x0, t) for kind, x0, t in zip(SIZES, places, tones, strict=True)]
for o in bpy.context.view_layer.objects:
    o.select_set(False)
bows[0].select_set(True)
bpy.context.view_layer.objects.active = bows[0]
s.frame_set(1)
bpy.context.view_layer.update()
# 開いた時に四本を正面から確認できるようにする。人形や外部スクリプトを含めない。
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
            sp.region_3d.view_location = (1.05, 0, 0.32)
            sp.region_3d.view_distance = 5.8
            sp.region_3d.view_rotation = Quaternion((0.70710678, 0.70710678, 0, 0))
info = bpy.data.texts.new("使い方.txt")
table = "\n".join(
    f"{z.label}　弓の長さ {z.length / 10:.0f}　張り顔 {z.brace / 10:.1f}　"
    f"フルドロー {z.full / 10:.1f}"
    for z in SIZES.values()
)
face = Wakyu("namisun", src).face / 10
info.write(f"""和弓ライブラリ v2.4
左から並寸、二寸伸び、四寸伸び、古成 一寸詰め。どれも握りの位置が原点。寸法の単位は cm。
{table}

弓の長さは、末弭の先から本弭の先まで、弓の曲線に沿って測った値です。
張り顔は、引いていないときの、握りの中央の弦側の面から弦までの距離です。
フルドローと引き尺は、同じ所から筈まで、矢の方向に測ります。握りの中心からなら {face:.2f} を足します。

弓身を選択し、オブジェクトプロパティのいちばん下にあるカスタムプロパティを開きます。
引き尺_cm の数字をドラッグ、または数値を入力してください。キーフレームも設定できます。

弓の柄は、弓身を選択し、モディファイアープロパティ（青いスパナ）の「弓の柄」の「柄」で選びます。
標準、白木、尺籐、塗り弓 黒、塗り弓 朱、重籐、相位弓があります。塗り、籐、握り革、弦の色が替わります。
glTF に書き出すときは「モディファイアーを適用」にチェックを付けると、選んだ柄で出ます。
FBX では、チェックを外すと引く動きが出て標準の色になり、付けたままだと柄だけが出ます。

つがえてある矢は見本です。好きな矢に替えるときは、つがえてある矢を選び、
モディファイアープロパティ（青いスパナ）の「矢をつがえる」の「矢」で、自分の矢を選びます。
矢の原点や向きは問いません。前後が逆になったときなどは「合わないときの調整」を開きます。
矢が要らないときは、つがえてある矢を選んで消してください。弓には影響しません。

他のシーンに持ち込むときはファイル → アペンド → このファイル → Collection → 必要な弓を選択。
矢と、筈・末弭・本弭の空オブジェクトが追従します。弓身を移動・回転して配置してください。
移動や回転を「適用」（Ctrl+A）すると、矢と空オブジェクトが弦から外れるので使わないでください。
弦を引く設定は弓身の引き尺だけです。個別のシェイプキーを編集する必要はありません。
スクリプトの自動実行は不要。実射の張力や弾道の計算には使えません。
""")
info.use_fake_user = True
bpy.context.preferences.filepaths.save_version = 0
assert len(s.objects) == 20
scratch.cleanup()
bpy.ops.wm.save_as_mainfile(
    filepath=str(out.absolute()), compress=True, check_existing=True
)
