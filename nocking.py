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
    # 両端が同じ形だと遠い点は両側にあるので、最初の1点の側へ折り返してから平均する。
    rel = vec("SUBTRACT", here, stat("Mean", here))
    far = vec("LENGTH", rel)
    tip = test("GREATER_EQUAL", far, num("MULTIPLY", stat("Max", far), 0.9999))
    index = out(node("GeometryNodeInputIndex"))
    first = num("ABSOLUTE", num("SUBTRACT", index, stat("Min", index, tip)))
    first = stat("Mean", rel, test("LESS_THAN", first, 0.5))
    side = num("SIGN", vec("DOT_PRODUCT", rel, first))
    axis = vec("NORMALIZE", stat("Mean", scale(rel, side), tip))
    for _ in range(2):
        axis = stat("Sum", scale(rel, vec("DOT_PRODUCT", rel, axis)))
        axis = vec("NORMALIZE", axis)
    # 両端の断面の中心を結んで、軸を決め直す。
    along = vec("DOT_PRODUCT", rel, axis)
    low, high = stat("Min", along), stat("Max", along)
    thin = num("MULTIPLY", num("SUBTRACT", high, low), 0.005)
    caps = (
        test("LESS_EQUAL", along, num("ADD", low, thin)),
        test("GREATER_EQUAL", along, num("SUBTRACT", high, thin)),
    )
    ends = [stat("Mean", here, cap) for cap in caps]
    axis = vec("NORMALIZE", vec("SUBTRACT", ends[1], ends[0]))
    rel = vec("SUBTRACT", here, ends[0])
    along = vec("DOT_PRODUCT", rel, axis)
    low, high = stat("Min", along), stat("Max", along)
    ends = [vec("ADD", ends[0], scale(axis, v)) for v in (low, high)]
    length = num("SUBTRACT", high, low)
    # 羽のある側が筈。軸を含む向きに立つ平らな面を羽とみなし、鏑や箆のような丸い面や、
    # 軸に直角な切り口は数えない。反った矢でも箆を羽と取り違えないように、軸を18ほどの
    # 区間に分け、区間ごとの中心から測る（端数は、断面が区間の境に重ならないようにするため）。
    place = num("DIVIDE", num("SUBTRACT", along, low), length)
    place = num("SUBTRACT", place, 0.5)
    around = vec("CROSS_PRODUCT", axis, rel)
    part = num("ROUND", num("MULTIPLY", place, 17.7))
    core = node("GeometryNodeFieldAverage", around, part, data_type="FLOAT_VECTOR")
    around = vec("SUBTRACT", around, out(core, "Mean"))
    reach = vec("LENGTH", around)
    normal = on("FACE", out(node("GeometryNodeInputNormal"), "True Normal"))
    wide = on("CORNER", num("ABSOLUTE", vec("DOT_PRODUCT", normal, around)))
    off = vec("DOT_PRODUCT", normal, vec("CROSS_PRODUCT", around, axis))
    flat = num("SUBTRACT", wide, num("MULTIPLY", num("ABSOLUTE", off), 2.0))
    flat = num("DIVIDE", num("MAXIMUM", flat, 0.0), on("CORNER", reach))
    vane = num("MULTIPLY", flat, flat)
    vane = num("MULTIPLY", vane, out(node("GeometryNodeInputMeshFaceArea")))
    # 先に付く矢尻を軽くするため、端から離れた面ほど重く数える。
    inside = num("SUBTRACT", 0.5, num("ABSOLUTE", place))
    vane = num("MULTIPLY", vane, num("POWER", inside, 3.0))
    # 平たい矢尻の面はどれも同じ向き、羽は何枚かが違う向きに立つ。面の向きの角度を2倍に
    # して足し合わせ（表と裏を同じに扱うため）、向きのそろった分はほとんど数えない。
    upright = out(node("ShaderNodeSeparateXYZ", axis), "Z")
    upright = test("GREATER_THAN", num("ABSOLUTE", upright), 0.9)
    up = choose(upright, (0.0, 0.0, 1.0), (0.0, -1.0, 0.0))
    flank = vec("NORMALIZE", vec("CROSS_PRODUCT", up, axis))
    lift = vec("CROSS_PRODUCT", axis, flank)
    c, s = vec("DOT_PRODUCT", normal, flank), vec("DOT_PRODUCT", normal, lift)
    double = node(
        "ShaderNodeCombineXYZ",
        num("SUBTRACT", num("MULTIPLY", c, c), num("MULTIPLY", s, s)),
        num("MULTIPLY", num("MULTIPLY", c, s), 2.0),
    )
    double = scale(out(double), vane)
    every, score = [], []
    for side in (test("LESS_THAN", place, -0.2), test("GREATER_THAN", place, 0.2)):
        every.append(stat("Sum", vane, side, "FACE"))
        same = vec("LENGTH", stat("Sum", double, side, "FACE"))
        score.append(num("SUBTRACT", every[-1], num("MULTIPLY", same, 0.98)))
    # 羽が片側だけにあれば -1 か 1、どちらにもなければ 0。
    tiny = num("MULTIPLY", num("MULTIPLY", length, length), 1e-8)
    lean = num("SUBTRACT", score[1], score[0])
    lean = num("DIVIDE", lean, num("ADD", num("ADD", *every), tiny))
    # 羽で決まらなければ、とがった端を先とみなす。それでも決まらなければ、元の矢の原点に
    # 近い端を筈とみなす。原点が真ん中なら、+X、+Y、+Z の側を先とみなす。
    sharp = [
        test("LESS_THAN", stat("Mean", reach, cap), num("MULTIPLY", length, 0.0025))
        for cap in caps
    ]
    sharp = num("MULTIPLY", num("SUBTRACT", sharp[1], sharp[0]), 0.3)
    near = num("SUBTRACT", vec("LENGTH", ends[1]), vec("LENGTH", ends[0]))
    near = num("MULTIPLY", num("DIVIDE", near, length), 1e-3)
    plus = num("SIGN", vec("DOT_PRODUCT", axis, (1.0, 1.0, 1.0)))
    hint = num("ADD", num("ADD", sharp, near), num("MULTIPLY", plus, 1e-5))
    turned = both("XOR", test("GREATER_THAN", lean, hint), given["先と筈を入れ替える"])
    end = choose(turned, *ends)
    ahead = choose(turned, axis, scale(axis, -1.0))
    # 矢の先を +X に向けて、弦の掛かる所を原点へ運ぶ。元の矢で上を向いた羽が上に来る。
    # 立てて作った矢では、正面（-Y）を向いた羽を上にする。寝かせて作った薄い板（矢の絵を
    # 貼った板など）は、そのままでは正面から見えないので、上の面を正面へ向ける。
    high = stat("Range", vec("DOT_PRODUCT", rel, lift))
    broad = stat("Range", vec("DOT_PRODUCT", rel, flank))
    card = test("LESS_THAN", high, num("MULTIPLY", broad, 0.03))
    flank = choose(turned, flank, scale(flank, -1.0))
    aim = node(
        "FunctionNodeAxesToRotation",
        ahead,
        choose(card, up, flank),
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
    # ノードエディターで開いたときに読めるよう、計算の順に左から右へ並べる。
    column, rows = {}, {}
    for n in g.nodes:
        before = [column[k.from_node.name] for s in n.inputs for k in s.links]
        column[n.name] = c = max(before, default=-1) + 1
        rows[c] = rows.get(c, 0) + 1
        n.location = (c * 220.0, rows[c] * -340.0)
    return g
