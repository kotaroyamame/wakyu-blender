"""弓の柄を選ぶノードグループ。build.py から使う。"""

import bpy

PATTERN = "弓の柄"
PLAIN = "標準"


def patterns(names):
    """面ごとに記録した柄の番号を、選んだ名前に応じてマテリアルの番号にする。"""
    g = bpy.data.node_groups.new(PATTERN, "GeometryNodeTree")
    g.is_modifier = True
    g.interface.new_socket("弓", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    g.interface.new_socket("弓", in_out="INPUT", socket_type="NodeSocketGeometry")
    choice = g.interface.new_socket("柄", in_out="INPUT", socket_type="NodeSocketMenu")
    choice.description = "弓身の塗りと籐、握り革、弦の色をまとめて替える"
    given = g.nodes.new("NodeGroupInput")
    shown = g.nodes.new("NodeGroupOutput")
    menu = g.nodes.new("GeometryNodeMenuSwitch")
    menu.data_type = "INT"
    # はじめからある二つを名前だけ替えて使い、番号を0から並べる。
    for i, name in enumerate([PLAIN, *names]):
        if i < len(menu.enum_items):
            menu.enum_items[i].name = name
        else:
            menu.enum_items.new(name)
    for i, name in enumerate([PLAIN, *names]):
        if name == PLAIN:
            source = g.nodes.new("GeometryNodeInputMaterialIndex").outputs[0]
        else:
            read = g.nodes.new("GeometryNodeInputNamedAttribute")
            read.data_type = "INT"
            read.inputs["Name"].default_value = "柄 " + name
            source = read.outputs["Attribute"]
        g.links.new(source, menu.inputs[name])
        source.node.location = (0, -160 * i)
    paint = g.nodes.new("GeometryNodeSetMaterialIndex")
    g.links.new(given.outputs["柄"], menu.inputs["Menu"])
    g.links.new(given.outputs["弓"], paint.inputs["Geometry"])
    g.links.new(menu.outputs["Output"], paint.inputs["Material Index"])
    g.links.new(paint.outputs["Geometry"], shown.inputs["弓"])
    choice.default_value = PLAIN
    for node, x in ((given, -260), (menu, 260), (paint, 520), (shown, 780)):
        node.location = (x, 120)
    return g
