"""好きな矢を弓につがえるノードグループ。build.py から使う。"""

import bpy

NAME = "矢をつがえる"


def nocking(depth):
    """矢の軸と筈の側を形から見つけ、弦の掛かる所を原点に、先を +X に向けて出す。単位はm。"""
    g = bpy.data.node_groups.new(NAME, "GeometryNodeTree")
    g.is_modifier = True

    def field(name, kind, parent=None, **options):
        s = g.interface.new_socket(name, socket_type="NodeSocket" + kind, parent=parent)
        for k, v in options.items():
            setattr(s, k, v)

    g.interface.new_socket(
        "つがえた矢", in_out="OUTPUT", socket_type="NodeSocketGeometry"
    )
    field("見本の矢", "Geometry")
    field(
        "矢",
        "Object",
        description="つがえる矢。空のままなら見本の矢を使う。メッシュで作った矢なら、"
        "原点、向き、置き場所を問わない。選んだ元の矢は隠してよい",
    )
    tune = g.interface.new_panel("合わないときの調整", default_closed=True)
    field(
        "先と筈を入れ替える",
        "Bool",
        tune,
        description="矢が前後逆につがえられたときに使う",
    )
    field(
        "羽の向き",
        "Float",
        tune,
        subtype="ANGLE",
        description="矢を軸のまわりに回す角度",
    )
    field(
        "弦が掛かる深さ",
        "Float",
        tune,
        subtype="DISTANCE",
        default_value=depth,
        min_value=-0.05,
        max_value=0.05,
        description="筈の端から弦の中心までの距離。0 にすると、筈の端が弦の中心に来る",
    )
    field(
        "部品に分かれた矢",
        "Collection",
        tune,
        description="矢がいくつかのオブジェクトに分かれているとき、全部を入れた"
        "コレクションを選ぶ。上の「矢」の代わりに使われる。元の部品を隠すときは、"
        "コレクションのチェックを外す",
    )
    given = g.nodes.new("NodeGroupInput").outputs

    def put(socket, value):
        if isinstance(value, bpy.types.NodeSocket):
            g.links.new(value, socket)
        elif value is not None:
            socket.default_value = value

    def node(kind, *values, link=None, **options):
        n = g.nodes.new(kind)
        for k, v in options.items():
            setattr(n, k, v)
        live = [s for s in n.inputs if s.enabled and not s.is_unavailable]
        for s, v in zip(live, values):
            put(s, v)
        for k, v in (link or {}).items():
            put(next(s for s in live if s.name == k), v)
        return n

    def out(n, name=None):
        live = (s for s in n.outputs if s.enabled and not s.is_unavailable)
        return next(s for s in live if name in (None, s.name))

    def vec(op, *v):
        return out(node("ShaderNodeVectorMath", *v, operation=op))

    def scale(v, k):
        return out(
            node("ShaderNodeVectorMath", v, operation="SCALE", link={"Scale": k})
        )

    def num(op, *v):
        return out(node("ShaderNodeMath", *v, operation=op))

    def test(op, x, y):
        return out(node("FunctionNodeCompare", x, y, data_type="FLOAT", operation=op))

    def both(op, *v):
        return out(node("FunctionNodeBooleanMath", *v, operation=op))

    def on(domain, value):
        kind = "FLOAT_VECTOR" if value.type == "VECTOR" else "FLOAT"
        return out(
            node("GeometryNodeFieldOnDomain", value, data_type=kind, domain=domain)
        )

    def stat(name, value, pick=None, domain="POINT"):
        kind = "FLOAT_VECTOR" if value.type == "VECTOR" else "FLOAT"
        n = node(
            "GeometryNodeAttributeStatistic",
            arrow,
            pick,
            value,
            data_type=kind,
            domain=domain,
        )
        return out(n, name)

    def choose(flag, no, yes, kind="VECTOR"):
        return out(node("GeometryNodeSwitch", flag, no, yes, input_type=kind))

    # 選んだ矢。拡大縮小は形に含め、置き場所と向きは使わない。何も選んでいなければ見本の矢。
    one = node("GeometryNodeObjectInfo", given["矢"], True, transform_space="ORIGINAL")
    size = out(one, "Scale")
    picked = test("GREATER_THAN", vec("LENGTH", size), 0.0)
    # 左右を反転した矢の拡大は、3方向とも負で届く。前後と上下は正に戻す。
    flipped = test("LESS_THAN", vec("DOT_PRODUCT", size, (1.0, 1.0, 1.0)), 0.0)
    size = choose(flipped, size, vec("MULTIPLY", size, (-1.0, 1.0, -1.0)))
    one = node("GeometryNodeTransform", out(one, "Geometry"), link={"Scale": size})
    many = node(
        "GeometryNodeCollectionInfo",
        given["部品に分かれた矢"],
        transform_space="ORIGINAL",
    )
    count = node("GeometryNodeAttributeDomainSize", out(many), component="INSTANCES")
    parts = test("GREATER_THAN", out(count, "Instance Count"), 0.5)
    given_arrow = choose(picked, given["見本の矢"], out(one), "GEOMETRY")
    given_arrow = choose(parts, given_arrow, out(many), "GEOMETRY")
    # 測るときだけ実体にする。出すのは元の矢のままなので、色や模様は変わらない。
    arrow = out(node("GeometryNodeRealizeInstances", given_arrow))
    here = out(node("GeometryNodeInputPosition"))
    # いちばん遠い点の方向から始め、形が長く伸びた向きに寄せて、軸の見当を付ける。
    rel = vec("SUBTRACT", here, stat("Mean", here))
    far = vec("LENGTH", rel)
    tip = test("GREATER_EQUAL", far, num("MULTIPLY", stat("Max", far), 0.9999))
    axis = vec("NORMALIZE", stat("Mean", rel, tip))
    for _ in range(2):
        axis = stat("Sum", scale(rel, vec("DOT_PRODUCT", rel, axis)))
        axis = vec("NORMALIZE", axis)
    # 両端の断面の中心を結んで、軸を決め直す。
    along = vec("DOT_PRODUCT", rel, axis)
    low, high = stat("Min", along), stat("Max", along)
    thin = num("MULTIPLY", num("SUBTRACT", high, low), 0.005)
    ends = (
        stat("Mean", here, test("LESS_EQUAL", along, num("ADD", low, thin))),
        stat("Mean", here, test("GREATER_EQUAL", along, num("SUBTRACT", high, thin))),
    )
    axis = vec("NORMALIZE", vec("SUBTRACT", ends[1], ends[0]))
    rel = vec("SUBTRACT", here, ends[0])
    along = vec("DOT_PRODUCT", rel, axis)
    low, high = stat("Min", along), stat("Max", along)
    ends = [vec("ADD", ends[0], scale(axis, v)) for v in (low, high)]
    length = num("SUBTRACT", high, low)
    # 羽のある側が筈。軸を含む向きに立つ平らな面を羽とみなし、鏑や箆のような丸い面は
    # 数えない。平らな矢尻と区別するため、端から離れた面ほど重く数える。
    around = vec("CROSS_PRODUCT", axis, rel)
    normal = on("FACE", out(node("GeometryNodeInputNormal"), "True Normal"))
    wide = num("ABSOLUTE", vec("DOT_PRODUCT", normal, around))
    wide = on("CORNER", wide)
    off = vec("DOT_PRODUCT", normal, vec("CROSS_PRODUCT", around, axis))
    flat = num("SUBTRACT", wide, num("MULTIPLY", num("ABSOLUTE", off), 2.0))
    flat = num("DIVIDE", flat, num("ADD", wide, num("MULTIPLY", length, 1e-6)))
    vane = num("MAXIMUM", flat, 0.0)
    vane = num("MULTIPLY", vane, out(node("GeometryNodeInputMeshFaceArea")))
    place = num("DIVIDE", num("SUBTRACT", along, low), length)
    place = num("SUBTRACT", place, 0.5)
    inside = num("SUBTRACT", 0.5, num("ABSOLUTE", place))
    vane = num("MULTIPLY", vane, num("POWER", inside, 3.0))
    vane = num("MULTIPLY", vane, num("SIGN", place))
    lean = stat("Sum", vane, test("LESS_THAN", inside, 0.3), "FACE")
    # 羽がなければ、矢の原点に近い端を筈にする。
    near = num("SUBTRACT", vec("LENGTH", ends[1]), vec("LENGTH", ends[0]))
    near = num("MULTIPLY", near, num("MULTIPLY", length, 1e-9))
    turned = both("XOR", test("GREATER_THAN", lean, near), given["先と筈を入れ替える"])
    end = choose(turned, *ends)
    ahead = choose(turned, axis, scale(axis, -1.0))
    # 矢の先を +X に向けて、弦の掛かる所を原点へ運ぶ。元の矢で上を向いた羽が上に来る。
    # 立てて作った矢では、正面（-Y）を向いた羽を上にする。
    upright = out(node("ShaderNodeSeparateXYZ", ahead), "Z")
    upright = test("GREATER_THAN", num("ABSOLUTE", upright), 0.9)
    aim = node(
        "FunctionNodeAxesToRotation",
        ahead,
        choose(upright, (0.0, 0.0, 1.0), (0.0, -1.0, 0.0)),
        primary_axis="X",
        secondary_axis="Z",
    )
    roll = out(node("ShaderNodeCombineXYZ", given["羽の向き"]))
    turn = out(
        node(
            "FunctionNodeRotateRotation",
            out(node("FunctionNodeInvertRotation", out(aim))),
            out(node("FunctionNodeEulerToRotation", roll)),
            rotation_space="GLOBAL",
        )
    )
    shift = vec(
        "ADD",
        out(node("ShaderNodeCombineXYZ", given["弦が掛かる深さ"])),
        out(node("FunctionNodeRotateVector", end, turn)),
    )
    placed = node(
        "GeometryNodeTransform",
        given_arrow,
        link={"Translation": scale(shift, -1.0), "Rotation": turn},
    )
    g.links.new(out(placed), g.nodes.new("NodeGroupOutput").inputs[0])
    # 選んだ物に形がなければ、モディファイアーの欄に案内を出す。
    points = out(node("GeometryNodeAttributeDomainSize", arrow), "Point Count")
    lost = test("LESS_THAN", points, 0.5)
    for kind, text in (
        ("WARNING", "選んだ物にメッシュがありません"),
        ("INFO", "部品に分かれた矢は調整の欄で選びます"),
    ):
        node("GeometryNodeWarning", lost, text, warning_type=kind)
    return g
