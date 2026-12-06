"""
Sound Object Machine — Blender builder.

This file runs INSIDE Blender (live, through the Blender MCP tool
`execute_blender_code`, or in background mode for rendering).
It turns a "recipe" (made by machine/translate.py from a sound and its
matched images) into a lit, atmospheric 3D object.

Entry point:  build(recipe, scene_name="Sound Object Machine", live=False)
"""
import bpy
import bmesh
import math
import random
import os
from mathutils import Vector, Matrix

OBJ_COLL = "SoundObject"      # exported to GLB
ATMO_COLL = "Atmosphere"      # lights, dust, camera (not exported)


# ---------------------------------------------------------------- helpers
def srgb_to_linear(c):
    out = []
    for v in c[:3]:
        v = max(0.0, min(1.0, float(v)))
        out.append(v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4)
    return tuple(out)


def _set_input(node, names, value):
    for n in names:
        if n in node.inputs:
            node.inputs[n].default_value = value
            return True
    return False


def make_material(name, color=(0.8, 0.8, 0.8), metallic=0.0, rough=0.5,
                  transmission=0.0, emission=None, emit_strength=0.0,
                  ior=1.45, image_path=None, coat=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes.get("Principled BSDF")
    lin = srgb_to_linear(color)
    b.inputs["Base Color"].default_value = (*lin, 1.0)
    b.inputs["Metallic"].default_value = metallic
    b.inputs["Roughness"].default_value = rough
    _set_input(b, ["IOR"], ior)
    _set_input(b, ["Transmission Weight", "Transmission"], transmission)
    _set_input(b, ["Coat Weight", "Clearcoat"], coat)
    if emission is not None:
        _set_input(b, ["Emission Color", "Emission"], (*srgb_to_linear(emission), 1.0))
        _set_input(b, ["Emission Strength"], emit_strength)
    if image_path and os.path.exists(image_path):
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = bpy.data.images.load(image_path, check_existing=True)
        nt.links.new(tex.outputs["Color"], b.inputs["Base Color"])
        _set_input(b, ["Emission Strength"], 0.0)
    m.diffuse_color = (*lin, 1.0)              # used by the Workbench three views
    m.metallic = metallic
    m.roughness = rough
    return m


def new_mesh_object(name, bm, mats, coll, smooth=True, location=(0, 0, 0)):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    if smooth:
        for p in me.polygons:
            p.use_smooth = True
    for m in mats:
        me.materials.append(m)
    ob = bpy.data.objects.new(name, me)
    ob.location = location
    coll.objects.link(ob)
    return ob


def faces_of(verts):
    fs = set()
    for v in verts:
        fs.update(v.link_faces)
    return fs


def add_cyl(bm, p0, p1, r, segs=8, mat_index=0):
    """Cylinder from p0 to p1 into an existing bmesh."""
    p0, p1 = Vector(p0), Vector(p1)
    d = p1 - p0
    L = d.length
    if L < 1e-6:
        return
    rot = d.to_track_quat("Z", "Y").to_matrix().to_4x4()
    mat = Matrix.Translation((p0 + p1) / 2) @ rot
    ret = bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=segs,
                                radius1=r, radius2=r, depth=L, matrix=mat)
    for f in faces_of(ret["verts"]):
        f.material_index = mat_index


def add_tube(bm, pts, r, segs=8, mat_index=0, closed=False):
    pts = [Vector(p) for p in pts]
    if closed:
        pts = pts + [pts[0]]
    for a, b in zip(pts[:-1], pts[1:]):
        add_cyl(bm, a, b, r, segs, mat_index)
    # small spheres on the joints hide the seams
    for p in pts:
        ret = bmesh.ops.create_icosphere(bm, subdivisions=1, radius=r * 1.02,
                                         matrix=Matrix.Translation(p))
        for f in faces_of(ret["verts"]):
            f.material_index = mat_index


def add_sphere(bm, center, radius, mat_index=0, u=24, v=14, scale=(1, 1, 1)):
    m = Matrix.Translation(center) @ Matrix.Diagonal((*scale, 1.0))
    ret = bmesh.ops.create_uvsphere(bm, u_segments=u, v_segments=v, radius=radius, matrix=m)
    for f in faces_of(ret["verts"]):
        f.material_index = mat_index
    return ret["verts"]


def get_coll(scene, name):
    c = bpy.data.collections.get(name)
    if c is None:
        c = bpy.data.collections.new(name)
    if c.name not in scene.collection.children:
        scene.collection.children.link(c)
    return c


def clear_coll(c):
    for ob in list(c.objects):
        data = ob.data
        bpy.data.objects.remove(ob, do_unlink=True)
        if data is not None and getattr(data, "users", 1) == 0:
            try:
                if isinstance(data, bpy.types.Mesh):
                    bpy.data.meshes.remove(data)
                elif isinstance(data, bpy.types.Light):
                    bpy.data.lights.remove(data)
                elif isinstance(data, bpy.types.Camera):
                    bpy.data.cameras.remove(data)
            except Exception:
                pass



# ---------------------------------------------------------------- materials
def picture_material(name, image_path, glow_color=None, glow=0.0, rough=0.55):
    """A material that shows one of the chosen images (glowing if it is a lampshade)."""
    m = make_material(name, (1, 1, 1), rough=rough)
    if not (image_path and os.path.exists(image_path)):
        return m
    nt = m.node_tree
    b = nt.nodes.get("Principled BSDF")
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(image_path, check_existing=True)
    nt.links.new(tex.outputs["Color"], b.inputs["Base Color"])
    if glow > 0:
        ec = "Emission Color" if "Emission Color" in b.inputs else "Emission"
        nt.links.new(tex.outputs["Color"], b.inputs[ec])
        _set_input(b, ["Emission Strength"], glow)
        _set_input(b, ["Transmission Weight", "Transmission"], 0.35)
    try:
        px = list(tex.image.pixels[: 4 * 64])
        avg = [sum(px[i::4]) / max(1, len(px[i::4])) for i in range(3)]
        m.diffuse_color = (*avg, 1)
    except Exception:
        pass
    return m


def build_materials(r):
    pal = r["palette"]
    glow = r.get("light_srgb", [1.0, 0.8, 0.6])
    g = r.get("glow", 0.5)
    mats = {
        "brass": make_material("som_brass", (0.85, 0.66, 0.36), metallic=1.0, rough=0.28),
        "wood": make_material("som_wood", pal["plinth"], rough=0.5, coat=0.12),
        "stone": make_material("som_stone", _mix3(pal["plinth"], (0.55, 0.53, 0.5), 0.5), rough=0.75),
        "marble": make_material("som_marble", (0.92, 0.90, 0.86), rough=0.18, coat=0.6),
        "thread": make_material("som_thread", (0.85, 0.85, 0.82), metallic=1.0, rough=0.25),
        "glow": make_material("som_glow", glow, emission=glow, emit_strength=3.0),
        "accent": make_material("som_accent", pal["accent"], rough=0.35, coat=0.4),
        "white": make_material("som_white", (0.95, 0.93, 0.88), rough=0.4, coat=0.3),
        "dark": make_material("som_dark", (0.08, 0.07, 0.07), rough=0.4),
        "water": make_material("som_water", _mix3(pal["accent"], (0.5, 0.75, 0.95), 0.5), rough=0.05,
                               transmission=1.0, ior=1.33, emission=(0.5, 0.75, 1.0), emit_strength=0.1),
        "moon": make_material("som_moon", (1.0, 0.95, 0.8), emission=(1.0, 0.93, 0.75), emit_strength=2.5),
        "leaf": make_material("som_leaf", _mix3(pal["accent"], (0.35, 0.55, 0.3), 0.45), rough=0.5),
        "paper": make_material("som_paper", (0.97, 0.94, 0.86), rough=0.7, transmission=0.4,
                               emission=glow, emit_strength=0.6),
    }
    body = pal["body"]
    kind = r.get("material", "ceramic")
    if kind == "frosted_glass":
        mats["body"] = make_material("som_body", body, rough=0.32, transmission=1.0,
                                     emission=glow, emit_strength=0.12 + 0.4 * g)
    elif kind == "glass":
        mats["body"] = make_material("som_body", body, rough=0.08, transmission=1.0, ior=1.5,
                                     emission=glow, emit_strength=0.05 + 0.15 * g)
    elif kind == "paper":
        mats["body"] = make_material("som_body", body, rough=0.6, transmission=0.55,
                                     emission=glow, emit_strength=0.4 + 0.9 * g)
    elif kind == "brass":
        mats["body"] = mats["brass"]
    else:
        mats["body"] = make_material("som_body", body, rough=0.3, coat=0.5)
    acc = pal["accent"]
    hang = {}
    hang["drop"] = make_material("som_hang_drop", acc, rough=0.05, transmission=1.0, ior=1.5,
                                 emission=acc, emit_strength=0.15)
    hang["bead"] = hang["drop"]
    hang["bell"] = make_material("som_hang_bell", (0.9, 0.72, 0.4), metallic=1.0, rough=0.22)
    hang["leaf"] = make_material("som_hang_leaf", acc, rough=0.4, emission=acc, emit_strength=0.25)
    hang["shard"] = make_material("som_hang_shard", acc, rough=0.04, transmission=0.85, ior=1.6,
                                  emission=acc, emit_strength=0.4)
    hang["strand"] = make_material("som_hang_strand", _mix3(acc, glow, 0.5), rough=0.1, transmission=0.6,
                                   emission=glow, emit_strength=1.2)
    hang["flame"] = make_material("som_hang_flame", glow, emission=glow, emit_strength=4.0)
    hang["star"] = make_material("som_hang_star", (1.0, 0.85, 0.5), metallic=1.0, rough=0.2,
                                 emission=(1.0, 0.85, 0.5), emit_strength=1.5)
    hang["house"] = make_material("som_hang_house", (0.95, 0.92, 0.86), rough=0.45, emission=glow, emit_strength=0.25)
    hang["cloud"] = make_material("som_hang_cloud", (0.97, 0.96, 0.95), rough=0.6, emission=glow, emit_strength=0.15)
    for k in ("bird", "fish", "butterfly"):
        hang[k] = make_material(f"som_hang_{k}", acc, rough=0.35, coat=0.4)
    hang["flower"] = make_material("som_hang_flower", acc, rough=0.4, emission=acc, emit_strength=0.35)
    hang["lantern"] = make_material("som_hang_lantern", _mix3(acc, (1, 0.85, 0.6), 0.5), rough=0.6,
                                    transmission=0.4, emission=glow, emit_strength=2.0)
    mats["hang"] = hang
    return mats


def _mix3(a, b, t):
    return [a[i] * (1 - t) + b[i] * t for i in range(3)]


# ---------------------------------------------------------------- the profile (sound -> silhouette)
def profile_fn(r):
    """Radius factor along the height (t = 0 bottom ... 1 top), from the sound envelope."""
    env = list(r.get("profile") or [0.5] * 12)
    sm = [(env[max(0, i - 1)] + 2 * env[i] + env[min(len(env) - 1, i + 1)]) / 4 for i in range(len(env))]

    def f(t):
        x = t * (len(sm) - 1)
        i = int(min(len(sm) - 2, max(0, math.floor(x))))
        u = x - i
        u = u * u * (3 - 2 * u)
        return sm[i] * (1 - u) + sm[i + 1] * u
    return f


def lathe(bm, rings, segs, mat_index=0, ribs=0, rib_amp=0.0, twist=0.0, cap_bottom=True, cap_top=True,
          uv=False, v_range=(0.0, 1.0)):
    """Spin a list of (radius, z) rings around Z, like a potter's wheel."""
    uvl = bm.loops.layers.uv.verify() if uv else None
    grid = []
    n = len(rings)
    for k, (rad, z) in enumerate(rings):
        t = k / max(1, n - 1)
        row = []
        for j in range(segs):
            a = j / segs * math.tau
            rr = rad * (1 + rib_amp * math.cos(ribs * (a + twist * t * math.tau / max(1, ribs)))) if ribs else rad
            row.append(bm.verts.new((rr * math.cos(a), rr * math.sin(a), z)))
        grid.append(row)
    faces = []
    for k in range(n - 1):
        for j in range(segs):
            j2 = (j + 1) % segs
            f = bm.faces.new((grid[k][j], grid[k][j2], grid[k + 1][j2], grid[k + 1][j]))
            f.material_index = mat_index
            faces.append(f)
            if uvl:
                v0 = v_range[0] + (v_range[1] - v_range[0]) * k / (n - 1)
                v1 = v_range[0] + (v_range[1] - v_range[0]) * (k + 1) / (n - 1)
                u0, u1 = j / segs, (j + 1) / segs
                for loop, uvv in zip(f.loops, [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]):
                    loop[uvl].uv = uvv
    if cap_bottom:
        f = bm.faces.new(list(reversed(grid[0])))
        f.material_index = mat_index
    if cap_top:
        f = bm.faces.new(grid[-1])
        f.material_index = mat_index
    bmesh.ops.recalc_face_normals(bm, faces=faces)
    return grid


def ring_attach(rng, count, radius, z, jitter=0.0):
    pts = []
    for i in range(count):
        a = i / max(1, count) * math.tau + rng.uniform(-jitter, jitter)
        pts.append(Vector((radius * math.cos(a), radius * math.sin(a), z)))
    return pts


# ---------------------------------------------------------------- hanging items
def element(bm, shape, s, rng, mat_index):
    """Shape centred on the origin, hanging from its top. Returns the offset of its top."""
    if shape in ("drop", "flame"):
        vs = add_sphere(bm, (0, 0, 0), s, mat_index, 18, 12)
        for v in vs:
            z = v.co.z / s
            if z > 0:
                k = 1 - 0.85 * z
                v.co.x *= k
                v.co.y *= k
                v.co.z *= 1 + 1.3 * z
        return s * 2.2
    if shape == "bead":
        ret = bmesh.ops.create_icosphere(bm, subdivisions=2, radius=s * 0.8)
        for f in faces_of(ret["verts"]):
            f.material_index = mat_index
        return s * 0.8
    if shape == "leaf":
        add_sphere(bm, (0, 0, 0), s, mat_index, 12, 10, scale=(0.55, 0.12, 1.25))
        return s * 1.25
    if shape == "shard":
        ret = bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=True, segments=5, radius1=s * 0.45,
                                    radius2=0.0, depth=s * 2.4, matrix=Matrix.Rotation(math.pi, 4, "X"))
        for f in faces_of(ret["verts"]):
            f.material_index = mat_index
        return s * 1.2
    if shape == "bell":
        ret = bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=18,
                                    radius1=s * 0.75, radius2=s * 0.28, depth=s * 1.1)
        for f in faces_of(ret["verts"]):
            f.material_index = mat_index
        add_sphere(bm, (0, 0, -s * 0.6), s * 0.18, mat_index, 8, 6)
        return s * 0.55
    if shape == "star":
        n = 5
        ring = []
        for i in range(2 * n):
            a = math.pi / 2 + i * math.pi / n
            rr = s if i % 2 == 0 else s * 0.45
            ring.append(bm.verts.new((rr * math.cos(a), 0, rr * math.sin(a))))
        f = bm.faces.new(ring)
        ext = bmesh.ops.extrude_face_region(bm, geom=[f])
        nv = [e for e in ext["geom"] if isinstance(e, bmesh.types.BMVert)]
        bmesh.ops.translate(bm, verts=nv, vec=(0, s * 0.3, 0))
        bmesh.ops.recalc_face_normals(bm, faces=list(faces_of(ring + nv)))
        for fc in faces_of(ring + nv):
            fc.material_index = mat_index
        return s
    if shape in MINI:
        return MINI[shape](bm, s * 1.9, rng, mat_index)
    add_sphere(bm, (0, 0, 0), s, mat_index)
    return s


# small figurative things that can hang (read from the drawing): centred, top offset returned
def _mini_house(bm, s, rng, mi):
    w, h = s, s * 0.8
    ret = bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((0, 0, -h * 0.5 - s * 0.55)) @
                                Matrix.Diagonal((w, w * 0.8, h, 1)))
    for f in faces_of(ret["verts"]):
        f.material_index = mi
    ret = bmesh.ops.create_cone(bm, cap_ends=True, segments=4, radius1=w * 0.82, radius2=0.0, depth=s * 0.55,
                                matrix=Matrix.Translation((0, 0, -s * 0.28)) @ Matrix.Rotation(math.pi / 4, 4, "Z"))
    for f in faces_of(ret["verts"]):
        f.material_index = mi
    return 0.0


def _mini_cloud(bm, s, rng, mi):
    for k in range(5):
        add_sphere(bm, ((k - 2) * s * 0.42, rng.uniform(-0.1, 0.1) * s, -s * 0.5 + (0.25 if k in (1, 2, 3) else 0) * s),
                   s * (0.42 if k in (1, 2, 3) else 0.3), mi, 12, 8)
    return s * 0.15


def _mini_bird(bm, s, rng, mi):
    add_sphere(bm, (0, 0, -s * 0.5), s * 0.5, mi, 12, 8, scale=(1.4, 0.8, 0.8))
    add_sphere(bm, (s * 0.6, 0, -s * 0.2), s * 0.3, mi, 10, 8)
    add_sphere(bm, (-s * 0.7, 0, -s * 0.35), s * 0.3, mi, 8, 6, scale=(1.3, 0.4, 0.25))
    for side in (-1, 1):
        add_sphere(bm, (0, side * s * 0.4, -s * 0.3), s * 0.42, mi, 10, 6, scale=(1.0, 0.25, 0.5))
    return 0.0


def _mini_fish(bm, s, rng, mi):
    add_sphere(bm, (0, 0, -s * 0.5), s * 0.55, mi, 14, 8, scale=(1.5, 0.45, 0.8))
    add_sphere(bm, (-s * 0.95, 0, -s * 0.5), s * 0.35, mi, 8, 6, scale=(0.6, 0.15, 1.2))
    return 0.0


def _mini_lantern(bm, s, rng, mi):
    vs = add_sphere(bm, (0, 0, -s * 0.75), s * 0.55, mi, 24, 12, scale=(1, 1, 1.25))
    for v in vs:
        a = math.atan2(v.co.y, v.co.x)
        k = 1 + 0.06 * math.cos(10 * a)
        v.co.x *= k
        v.co.y *= k
    add_cyl(bm, (0, 0, -s * 0.12), (0, 0, -s * 0.05), s * 0.2, 12, mi)
    add_cyl(bm, (0, 0, -s * 1.45), (0, 0, -s * 1.38), s * 0.2, 12, mi)
    return 0.0


def _mini_flower(bm, s, rng, mi):
    for p in range(6):
        a = p / 6 * math.tau
        add_sphere(bm, (math.cos(a) * s * 0.4, 0, -s * 0.5 + math.sin(a) * s * 0.4), s * 0.3, mi, 10, 6,
                   scale=(1, 0.3, 1))
    add_sphere(bm, (0, -s * 0.05, -s * 0.5), s * 0.2, mi, 10, 6)
    return 0.0


def _mini_butterfly(bm, s, rng, mi):
    for side in (-1, 1):
        add_sphere(bm, (side * s * 0.45, 0, -s * 0.35), s * 0.45, mi, 10, 6, scale=(1, 0.12, 0.8))
        add_sphere(bm, (side * s * 0.35, 0, -s * 0.85), s * 0.3, mi, 10, 6, scale=(1, 0.12, 0.8))
    add_sphere(bm, (0, 0, -s * 0.55), s * 0.08, mi, 8, 6, scale=(1, 1, 5))
    return 0.0


MINI = {"house": _mini_house, "cloud": _mini_cloud, "bird": _mini_bird, "fish": _mini_fish,
        "lantern": _mini_lantern, "flower": _mini_flower, "butterfly": _mini_butterfly}


def hanging_item(name, coll, attach, length, shape, size, mats, rng, thread_r=0.0012, strand=False):
    """One thread with an element at its end. A strand also carries beads all along the thread."""
    bm = bmesh.new()
    top_offset = element(bm, shape, size, rng, 1)
    bmesh.ops.translate(bm, verts=list(bm.verts), vec=(0, 0, -length - top_offset))
    add_cyl(bm, (0, 0, 0), (0, 0, -length), thread_r, 6, 0)
    if strand:
        step = size * 2.4
        for k in range(1, max(1, int(length / step))):
            ret = bmesh.ops.create_icosphere(bm, subdivisions=1, radius=size * 0.42,
                                             matrix=Matrix.Translation((0, 0, -k * step)))
            for f in faces_of(ret["verts"]):
                f.material_index = 2
    ob = new_mesh_object(name, bm, [mats["thread"], mats["hang"].get(shape, mats["hang"]["bead"]),
                                    mats["hang"]["strand"]], coll, location=attach)
    ob.rotation_euler = (0, 0, rng.uniform(0, math.tau))
    return ob


def picture_item(coll, attach, length, size, image_path, mats):
    bm = bmesh.new()
    zc = -length - size
    rot = Matrix.Rotation(math.radians(90), 4, "X")
    ret = bmesh.ops.create_circle(bm, cap_ends=True, segments=40, radius=size,
                                  matrix=Matrix.Translation((0, -0.004, zc)) @ rot)
    uv = bm.loops.layers.uv.verify()
    for f in faces_of(ret["verts"]):
        f.material_index = 2
        for loop in f.loops:
            co = loop.vert.co
            loop[uv].uv = ((co.x / size) * 0.5 + 0.5, ((co.z - zc) / size) * 0.5 + 0.5)
    frame = bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=40,
                                  radius1=size * 1.12, radius2=size * 1.12, depth=0.006,
                                  matrix=Matrix.Translation((0, 0, zc)) @ rot)
    for f in faces_of(frame["verts"]):
        f.material_index = 1
    add_cyl(bm, (0, 0, 0), (0, 0, zc + size * 1.12), 0.0012, 6, 0)
    pic = picture_material("som_picture", image_path)
    return new_mesh_object("hang_picture", bm, [mats["thread"], mats["brass"], pic], coll, location=attach)


# ---------------------------------------------------------------- stands and plinths
def stem(coll, mats, z0, z_top, base_r):
    bm = bmesh.new()
    add_cyl(bm, (0, 0, z0), (0, 0, z0 + 0.012), base_r, 40, 0)
    add_cyl(bm, (0, 0, z0 + 0.012), (0, 0, z_top), 0.008, 16, 0)
    add_sphere(bm, (0, 0, z0 + 0.024), 0.016, 0, 16, 10)
    return new_mesh_object("stand", bm, [mats["brass"]], coll)


def plinth(coll, mats, kind, pr, rng):
    bm = bmesh.new()
    h = 0.058
    mat = mats["stone"] if kind == "stone" else mats["wood"]
    if kind == "square":
        ret = bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((0, 0, h / 2)) @
                                    Matrix.Diagonal((pr * 1.8, pr * 1.8, h, 1)))
        for f in faces_of(ret["verts"]):
            f.material_index = 0
        ret = bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((0, 0, 0.026)) @
                                    Matrix.Diagonal((pr * 1.82, pr * 1.82, 0.008, 1)))
        for f in faces_of(ret["verts"]):
            f.material_index = 1
    elif kind == "stepped":
        add_cyl(bm, (0, 0, 0), (0, 0, h * 0.55), pr * 1.05, 64, 0)
        add_cyl(bm, (0, 0, h * 0.55), (0, 0, h), pr * 0.82, 64, 0)
        add_cyl(bm, (0, 0, h * 0.5), (0, 0, h * 0.56), pr * 1.06, 64, 1)
    elif kind == "octagon":
        add_cyl(bm, (0, 0, 0), (0, 0, h), pr, 8, 0)
        add_cyl(bm, (0, 0, 0.022), (0, 0, 0.03), pr * 1.012, 8, 1)
    elif kind == "stone":
        vs = add_sphere(bm, (0, 0, h * 0.5), pr, 0, 40, 16, scale=(1.0, 0.9, 0.16))
        for v in vs:
            k = 1 + 0.06 * math.sin(3 * math.atan2(v.co.y, v.co.x) + 1.3) + rng.uniform(-0.015, 0.015)
            v.co.x *= k
            v.co.y *= k
            v.co.z = min(v.co.z, h)
    else:
        add_cyl(bm, (0, 0, 0), (0, 0, h), pr, 64, 0)
        add_cyl(bm, (0, 0, 0.022), (0, 0, 0.03), pr * 1.012, 64, 1)
    ob = new_mesh_object("plinth", bm, [mat, mats["brass"]], coll, smooth=kind in ("stone",))
    bv = ob.modifiers.new("bevel", "BEVEL")
    bv.width = 0.004
    bv.segments = 3
    return ob, h


# ---------------------------------------------------------------- bodies (all shaped by the sound profile)
def body_vessel(coll, mats, r, rng, z0, W, H):
    f = profile_fn(r)
    rings = []
    n = 40
    for k in range(n):
        t = k / (n - 1)
        shape = 0.42 + 0.58 * f(t)
        shape *= 0.55 + 0.45 * math.sin(math.pi * min(1, 0.15 + t * 0.85))   # foot and shoulder
        if t > 0.86:                                                            # neck and lip
            shape = min(shape, 0.36 + 0.4 * ((t - 0.86) / 0.14) ** 3)
        rings.append((W / 2 * shape, z0 + t * H))
    bm = bmesh.new()
    lathe(bm, rings, 64, 0, ribs=r.get("ribs", 0), rib_amp=0.018, twist=r.get("twist", 0), cap_top=False)
    ob = new_mesh_object("body", bm, [mats["body"]], coll)
    sol = ob.modifiers.new("thickness", "SOLIDIFY")
    sol.thickness = 0.004
    # the first image is painted on a band around the belly
    pic = r.get("picture") if r.get("picture_mode") == "band" else None
    if pic and os.path.exists(pic):
        k0, k1 = int(n * 0.38), int(n * 0.68)
        band = [(rad * 1.012, z) for rad, z in rings[k0:k1]]
        bm2 = bmesh.new()
        lathe(bm2, band, 64, 0, cap_bottom=False, cap_top=False, uv=True)
        new_mesh_object("picture_band", bm2, [picture_material("som_band", pic, rough=0.35)], coll)
        bm3 = bmesh.new()
        for rad, z in (band[0], band[-1]):
            ring = [(rad * 1.01 * math.cos(a), rad * 1.01 * math.sin(a), z)
                    for a in [j / 64 * math.tau for j in range(64)]]
            add_tube(bm3, ring, 0.0022, 6, 0, closed=True)
        new_mesh_object("band_rims", bm3, [mats["brass"]], coll)
    # glowing mouth
    bm4 = bmesh.new()
    add_sphere(bm4, (0, 0, z0 + H * 0.97), rings[-1][0] * 0.8, 0, 20, 10, scale=(1, 1, 0.5))
    new_mesh_object("mouth_glow", bm4, [mats["glow"]], coll)
    k_sh = int(n * 0.45) + max(range(int(n * 0.9) - int(n * 0.45)), key=lambda i: rings[int(n * 0.45) + i][0])
    shoulder = rings[k_sh]                                    # hang from the shoulder, not from the foot
    below = max(q[0] for q in rings[:k_sh + 1])
    R = max(shoulder[0], below) * 1.06
    if R > shoulder[0] * 1.08:                                # a brass collar holds the threads outside the body
        bm5 = bmesh.new()
        ring = [(R * math.cos(a), R * math.sin(a), shoulder[1]) for a in [j / 64 * math.tau for j in range(64)]]
        add_tube(bm5, ring, 0.0028, 6, 0, closed=True)
        for j in range(4):
            a = j / 4 * math.tau + 0.4
            add_cyl(bm5, (shoulder[0] * 0.98 * math.cos(a), shoulder[0] * 0.98 * math.sin(a), shoulder[1]),
                    (R * math.cos(a), R * math.sin(a), shoulder[1]), 0.0022, 6, 0)
        new_mesh_object("collar", bm5, [mats["brass"]], coll)
    attach = ring_attach(rng, r["hang_count"], R, shoulder[1] - 0.004, 0.08)
    return {"top": Vector((0, 0, z0 + H)), "rim": (rings[-1][0], z0 + H), "attach": attach,
            "light": Vector((0, 0, z0 + H * 1.1)), "height": z0 + H, "radius_at": _radius_at(rings),
            "max_len": max(0.03, shoulder[1] - z0 - 0.03), "outside_light": True}


def _radius_at(rings):
    z0, z1 = rings[0][1], rings[-1][1]

    def f(t):
        z = z0 + (z1 - z0) * t
        best = min(rings, key=lambda q: abs(q[1] - z))
        return best[0], z
    return f


def body_lampshade(coll, mats, r, rng, z0, W, H):
    f = profile_fn(r)
    pend = r.get("mount") == "pendant"
    zs = z0 + (0.0 if pend else H * 0.45)
    hs = H * 0.6
    if not pend:
        stem(coll, mats, z0, zs + hs * 0.6, W * 0.22)
    rings = []
    n = 28
    for k in range(n):
        t = k / (n - 1)
        shape = (0.55 + 0.45 * f(t)) * (1.0 - 0.38 * t)       # wider at the bottom, like a shade
        rings.append((W / 2 * shape, zs + t * hs))
    pic = r.get("picture") if r.get("picture_mode") == "shade" else None
    bm = bmesh.new()
    lathe(bm, rings, 64, 0, ribs=r.get("ribs", 0), rib_amp=0.02, twist=r.get("twist", 0),
          cap_bottom=False, cap_top=False, uv=True)
    lc = r.get("light_srgb", [1, 0.8, 0.6])
    mat = picture_material("som_shade", pic, glow_color=lc, glow=0.9 + 1.2 * r.get("glow", 0.5)) if pic \
        else mats["body"]
    ob = new_mesh_object("body", bm, [mat], coll)
    sol = ob.modifiers.new("thickness", "SOLIDIFY")
    sol.thickness = 0.003
    bm2 = bmesh.new()
    for rad, z in (rings[0], rings[-1]):
        ring = [(rad * math.cos(a), rad * math.sin(a), z) for a in [j / 64 * math.tau for j in range(64)]]
        add_tube(bm2, ring, 0.003, 6, 0, closed=True)
    new_mesh_object("shade_rims", bm2, [mats["brass"]], coll)
    bm3 = bmesh.new()
    add_sphere(bm3, (0, 0, zs + hs * 0.45), W * 0.08, 0)
    new_mesh_object("bulb", bm3, [mats["glow"]], coll)
    attach = ring_attach(rng, r["hang_count"], rings[0][0] * 0.98, rings[0][1], 0.05)
    return {"top": Vector((0, 0, zs + hs)), "rim": (rings[-1][0], zs + hs), "attach": attach,
            "light": Vector((0, 0, zs + hs * 0.45)), "height": zs + hs, "radius_at": _radius_at(rings),
            "max_len": max(0.03, zs - z0 - 0.04)}


def body_cage(coll, mats, r, rng, z0, W, H):
    f = profile_fn(r)
    pend = r.get("mount") == "pendant"
    zb = z0 + (0.0 if pend else H * 0.3)
    hc = H * 0.7
    if not pend:
        stem(coll, mats, z0, zb, W * 0.22)
    nb = max(8, r.get("ribs", 12))
    tw = r.get("twist", 0.3)
    n = 22
    rings = []
    for k in range(n):
        t = k / (n - 1)
        dome = math.cos(max(0.0, (t - 0.6) / 0.4) * math.pi / 2) if t > 0.6 else 1.0
        rings.append((W / 2 * (0.6 + 0.4 * f(t)) * dome, zb + t * hc))
    bm = bmesh.new()
    for i in range(nb):
        a0 = i / nb * math.tau
        pts = []
        for k, (rad, z) in enumerate(rings):
            a = a0 + tw * 0.6 * k / n
            pts.append((rad * math.cos(a), rad * math.sin(a), z))
        add_tube(bm, pts, 0.0026, 6, 0)
    for k in (0, n // 3, int(n * 0.6)):
        rad, z = rings[k]
        ring = [(rad * math.cos(a), rad * math.sin(a), z) for a in [j / 48 * math.tau for j in range(48)]]
        add_tube(bm, ring, 0.0034, 6, 0, closed=True)
    add_cyl(bm, (0, 0, zb - 0.01), (0, 0, zb), rings[0][0] * 1.03, 48, 0)
    top = rings[-1][1]
    hook = [(0.03 * math.sin(u), 0, top + 0.03 + 0.03 * math.cos(u)) for u in [j / 16 * math.pi * 1.6 for j in range(17)]]
    add_tube(bm, [(0, 0, top)] + hook, 0.0035, 8, 0)
    bars = make_material("som_cage", _mix3(r["palette"]["body"], (0.85, 0.66, 0.36), 0.35), metallic=0.85, rough=0.3)
    new_mesh_object("body", bm, [bars], coll)
    bm2 = bmesh.new()
    add_sphere(bm2, (0, 0, zb + hc * 0.4), W * 0.07, 0)
    new_mesh_object("bulb", bm2, [mats["glow"]], coll)
    attach = ring_attach(rng, r["hang_count"], rings[0][0] * 1.03, zb - 0.01, 0.06)
    return {"top": Vector((0, 0, top + 0.06)), "rim": (rings[int(n * 0.6)][0], rings[int(n * 0.6)][1]),
            "attach": attach, "light": Vector((0, 0, zb + hc * 0.4)), "height": top + 0.06,
            "radius_at": _radius_at(rings), "max_len": max(0.03, zb - z0 - 0.04), "inside": True}


def body_tower(coll, mats, r, rng, z0, W, H):
    f = profile_fn(r)
    tiers = int(r.get("tiers", 3))
    bm = bmesh.new()
    bmg = bmesh.new()
    th = H * 0.78 / tiers
    z = z0
    ledges = []
    rings = []
    for t in range(tiers):
        R = W / 2 * (0.5 + 0.5 * f((t + 0.5) / tiers)) * (1 - 0.13 * t)
        add_cyl(bm, (0, 0, z), (0, 0, z + th), R, 40, 0)
        add_cyl(bm, (0, 0, z + th), (0, 0, z + th + 0.008), R * 1.1, 40, 1)
        nw = 4 + t % 3 * 2
        for j in range(nw):                             # arched glowing windows
            a = j / nw * math.tau + t * 0.4
            m = Matrix.Translation((R * 1.002 * math.cos(a), R * 1.002 * math.sin(a), z + th * 0.52)) @ \
                Matrix.Rotation(a + math.pi / 2, 4, "Z") @ Matrix.Rotation(math.pi / 2, 4, "X") @ \
                Matrix.Diagonal((th * 0.16, th * 0.3, 1, 1))
            bmesh.ops.create_circle(bmg, cap_ends=True, segments=16, radius=1.0, matrix=m)
        ledges.append((z + th + 0.004, R * 1.1))
        rings.append((R, z + th / 2))
        z += th + 0.008
    roof_h = H * 0.22
    ret = bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=40, radius1=ledges[-1][1] * 1.05,
                                radius2=0.002, depth=roof_h, matrix=Matrix.Translation((0, 0, z + roof_h / 2)))
    for fc in faces_of(ret["verts"]):
        fc.material_index = 1
    add_sphere(bm, (0, 0, z + roof_h + 0.012), 0.014, 1, 16, 10)
    new_mesh_object("body", bm, [mats["body"], mats["brass"]], coll)
    new_mesh_object("windows", bmg, [mats["glow"]], coll, smooth=False)
    attach = []
    for i in range(r["hang_count"]):
        zz, rr = ledges[i % len(ledges)]
        a = i / max(1, r["hang_count"]) * math.tau * 3.1 + i * 0.37
        attach.append(Vector((rr * 0.98 * math.cos(a), rr * 0.98 * math.sin(a), zz)))
    return {"top": Vector((0, 0, z + roof_h + 0.03)), "rim": (ledges[-1][1], ledges[-1][0]), "attach": attach,
            "light": Vector((0, 0, z0 + H * 0.4)), "height": z + roof_h + 0.03, "radius_at": _radius_at(rings),
            "max_len": th * 0.45, "outside_light": True}


def body_cloud(coll, mats, r, rng, z0, W, H):
    f = profile_fn(r)
    pend = r.get("mount") == "pendant"
    zc = z0 + (W * 0.22 if pend else H * 0.7)
    if not pend:
        stem(coll, mats, z0, zc, W * 0.22)
    n = 7 + int(r.get("irregularity", 0.5) * 6)
    bm = bmesh.new()
    add_sphere(bm, (0, 0, zc), W * 0.26, 0, 24, 14, scale=(1.5, 0.85, 0.8))
    for i in range(n):
        t = i / max(1, n - 1)
        x = (t - 0.5) * W * 0.95
        rad = W * (0.1 + 0.2 * f(t)) * (1.1 - abs(t - 0.5))
        add_sphere(bm, (x, rng.uniform(-0.1, 0.1) * W, zc + rad * 0.4 + rng.uniform(-0.02, 0.06) * W), rad, 0, 20, 12)
    ob = new_mesh_object("body", bm, [mats["body"]], coll)
    rm = ob.modifiers.new("remesh", "REMESH")
    rm.mode = "VOXEL"
    rm.voxel_size = W / 60
    rm.use_smooth_shade = True
    sm = ob.modifiers.new("smooth", "SMOOTH")
    sm.factor = 1.0
    sm.iterations = 12
    attach = []
    for i in range(r["hang_count"]):
        x = rng.uniform(-0.45, 0.45) * W
        attach.append(Vector((x, rng.uniform(-0.15, 0.15) * W, zc - W * 0.17)))
    rings = [(W * 0.4, zc - W * 0.2), (W * 0.45, zc), (W * 0.3, zc + W * 0.25)]
    return {"top": Vector((0, 0, zc + W * 0.3)), "rim": (W * 0.3, zc + W * 0.22), "attach": attach,
            "light": Vector((0, 0, zc)), "height": zc + W * 0.32, "radius_at": _radius_at(rings),
            "max_len": max(0.03, zc - z0 - W * 0.2 - 0.05)}


def body_orb(coll, mats, r, rng, z0, W, H):
    f = profile_fn(r)
    D = min(W, H * 0.75)
    pend = r.get("mount") == "pendant"
    zc0 = z0 if pend else z0 + H - D
    if not pend:
        stem(coll, mats, z0, zc0 + 0.01, W * 0.22)
    n = 30
    rings = []
    for k in range(n):
        t = k / (n - 1)
        rings.append((D / 2 * max(0.02, math.sin(math.pi * t)) ** 0.85 * (0.82 + 0.18 * f(t)), zc0 + t * D))
    bm = bmesh.new()
    lathe(bm, rings, 64, 0, ribs=r.get("ribs", 0), rib_amp=0.03, twist=r.get("twist", 0))
    new_mesh_object("body", bm, [mats["body"]], coll)
    bm2 = bmesh.new()
    nm = 3 + r.get("ribs", 6) // 6
    for i in range(nm):                                  # brass meridians
        a = i / nm * math.pi
        pts = [(rad * 1.01 * math.cos(a), rad * 1.01 * math.sin(a), z) for rad, z in rings] + \
              [(-rad * 1.01 * math.cos(a), -rad * 1.01 * math.sin(a), z) for rad, z in reversed(rings)]
        add_tube(bm2, pts, 0.0022, 6, 0)
    new_mesh_object("meridians", bm2, [mats["brass"]], coll)
    bm3 = bmesh.new()
    add_sphere(bm3, (0, 0, zc0 + D / 2), D * 0.12, 0)
    new_mesh_object("bulb", bm3, [mats["glow"]], coll)
    eq = rings[n // 2]
    attach = ring_attach(rng, r["hang_count"], eq[0] * 0.75, zc0 + D * 0.2, 0.05)
    return {"top": Vector((0, 0, zc0 + D)), "rim": (rings[int(n * 0.8)][0], rings[int(n * 0.8)][1]),
            "attach": attach, "light": Vector((0, 0, zc0 + D / 2)), "height": zc0 + D,
            "radius_at": _radius_at(rings), "max_len": max(0.03, zc0 - z0 - 0.04)}


def body_chandelier(coll, mats, r, rng, z0, W, H):
    """Rings of brass under a hub, a curtain of strings below (read from drawings of chandeliers)."""
    f = profile_fn(r)
    tiers = max(1, min(3, int(r.get("tiers", 2)) - 1))
    zt = z0 + H * 0.35
    bm = bmesh.new()
    rings = []
    for k in range(tiers):
        t = k / max(1, tiers)
        rad = W / 2 * (0.7 + 0.5 * f(1 - t)) * (1 - 0.22 * k)
        z = z0 + k * H * 0.12
        rings.append((rad, z))
        ring = [(rad * math.cos(a), rad * math.sin(a), z) for a in [j / 64 * math.tau for j in range(64)]]
        add_tube(bm, ring, 0.004, 8, 0, closed=True)
        for j in range(6):                                        # chains to the hub
            a = j / 6 * math.tau + k * 0.3
            add_cyl(bm, (rad * math.cos(a), rad * math.sin(a), z), (0, 0, zt), 0.0014, 6, 0)
    add_sphere(bm, (0, 0, zt), W * 0.045, 0, 16, 10)
    add_cyl(bm, (0, 0, zt), (0, 0, zt + H * 0.1), 0.004, 8, 0)
    new_mesh_object("body", bm, [mats["brass"]], coll)
    bm2 = bmesh.new()
    for k, (rad, z) in enumerate(rings):                          # small candle-bulbs on the rings
        for j in range(8 + 4 * k):
            a = j / (8 + 4 * k) * math.tau
            add_sphere(bm2, (rad * math.cos(a), rad * math.sin(a), z + 0.012), 0.007, 0, 8, 6)
    new_mesh_object("bulbs", bm2, [mats["glow"]], coll)
    attach = []
    n = r["hang_count"]
    for i in range(n):
        rad, z = rings[i % len(rings)]
        a = i / n * math.tau * len(rings) + (i % len(rings)) * 0.21
        attach.append(Vector((rad * math.cos(a), rad * math.sin(a), z - 0.004)))
    return {"top": Vector((0, 0, zt + H * 0.1)), "rim": (rings[0][0], rings[0][1]), "attach": attach,
            "light": Vector((0, 0, z0 + 0.02)), "height": zt + H * 0.1, "radius_at": _radius_at(rings + [(0.02, zt)]),
            "max_len": 9}


def body_cluster(coll, mats, r, rng, z0, W, H):
    """No single body: a hoop carries a swarm of things on threads of many lengths (a mobile)."""
    bm = bmesh.new()
    rad = W * 0.45
    zt = z0
    ring = [(rad * math.cos(a), rad * math.sin(a), zt) for a in [j / 64 * math.tau for j in range(64)]]
    add_tube(bm, ring, 0.003, 8, 0, closed=True)
    ring2 = [(rad * 0.5 * math.cos(a), rad * 0.5 * math.sin(a), zt + 0.03) for a in [j / 48 * math.tau for j in range(48)]]
    add_tube(bm, ring2, 0.0025, 8, 0, closed=True)
    for j in range(3):
        a = j / 3 * math.tau
        add_cyl(bm, (rad * math.cos(a), rad * math.sin(a), zt), (0, 0, zt + H * 0.25), 0.0012, 6, 0)
    add_sphere(bm, (0, 0, zt + H * 0.25), 0.012, 0, 12, 8)
    new_mesh_object("body", bm, [mats["brass"]], coll)
    attach = []
    n = r["hang_count"]
    for i in range(n):
        rr = rad * (1.0 if i % 3 else 0.5) * rng.uniform(0.85, 1.0)
        a = rng.uniform(0, math.tau)
        attach.append(Vector((rr * math.cos(a), rr * math.sin(a), zt + (0.03 if rr < rad * 0.6 else 0))))
    return {"top": Vector((0, 0, zt + H * 0.25)), "rim": (rad, zt), "attach": attach, "light": Vector((0, 0, zt - H * 0.3)),
            "height": zt + H * 0.25, "radius_at": _radius_at([(rad, zt - 0.1), (rad, zt)]), "max_len": 9}


def body_pagoda(coll, mats, r, rng, z0, W, H):
    """Stacked storeys with curved, flared roofs; bells hang from the eaves."""
    f = profile_fn(r)
    tiers = max(2, min(5, int(r.get("tiers", 3))))
    th = H * 0.8 / tiers
    bm = bmesh.new()
    bmg = bmesh.new()
    z = z0
    eaves = []
    rings = []
    for k in range(tiers):
        R = W / 2 * (0.42 + 0.3 * f((k + 0.5) / tiers)) * (1 - 0.12 * k)
        add_cyl(bm, (0, 0, z), (0, 0, z + th * 0.6), R, 8, 0)
        add_cyl(bmg, (0, 0, z + th * 0.18), (0, 0, z + th * 0.45), R * 1.003, 8, 0)
        roof = []                                                  # curved roof, edges lifted
        for q in range(8):
            u = q / 7
            rr = R * (1.65 - 1.0 * u)
            zz = z + th * 0.6 + th * 0.38 * (u ** 0.7) - th * 0.08 * (1 - u) ** 3
            roof.append((rr, zz))
        lathe(bm, roof, 8, 1, cap_bottom=True, cap_top=True)
        eaves.append((R * 1.6, z + th * 0.6))
        rings.append((R, z + th * 0.3))
        z += th
    add_cyl(bm, (0, 0, z - th * 0.05), (0, 0, z + H * 0.15), 0.006, 8, 2)
    for k in range(4):
        add_sphere(bm, (0, 0, z + H * 0.03 * (k + 1)), 0.014 - 0.002 * k, 2, 12, 8)
    new_mesh_object("body", bm, [mats["body"], mats["accent"], mats["brass"]], coll, smooth=False)
    new_mesh_object("windows", bmg, [mats["glow"]], coll, smooth=False)
    attach = []
    for i in range(r["hang_count"]):
        rr, zz = eaves[i % len(eaves)]
        a = ((i // len(eaves)) % 8) * math.tau / 8                     # the corners of the roofs
        attach.append(Vector((rr * 0.98 * math.cos(a), rr * 0.98 * math.sin(a), zz)))
    return {"top": Vector((0, 0, z + H * 0.15)), "rim": (eaves[-1][0] * 0.6, z), "attach": attach,
            "light": Vector((0, 0, z0 + H * 0.3)), "height": z + H * 0.15, "radius_at": _radius_at(rings),
            "max_len": th * 0.6, "outside_light": True}


def body_balloon(coll, mats, r, rng, z0, W, H):
    """An envelope shaped by the profile, ropes and a small basket."""
    f = profile_fn(r)
    pend = r.get("mount") == "pendant"
    zb = z0 + (0.0 if pend else H * 0.25)
    if not pend:
        stem(coll, mats, z0, zb, W * 0.2)
    basket_h = H * 0.08
    zc = zb + basket_h + H * 0.12
    D = H * 0.6
    n = 30
    rings = []
    for k in range(n):
        t = k / (n - 1)
        base = math.sin(math.pi * (0.12 + 0.88 * t)) ** 0.8 * (0.35 + 0.65 * min(1, t * 2.2))
        rings.append((W / 2 * base * (0.85 + 0.15 * f(t)), zc + t * D))
    bm = bmesh.new()
    lathe(bm, rings, 48, 0, ribs=max(8, r.get("ribs", 12)), rib_amp=0.03, twist=r.get("twist", 0))
    new_mesh_object("body", bm, [mats["body"]], coll)
    bm2 = bmesh.new()
    br = W * 0.12
    add_cyl(bm2, (0, 0, zb), (0, 0, zb + basket_h), br, 24, 1)
    for j in range(8):
        a = j / 8 * math.tau
        p0 = (br * math.cos(a), br * math.sin(a), zb + basket_h)
        p1 = (rings[1][0] * math.cos(a), rings[1][0] * math.sin(a), rings[1][1])
        add_cyl(bm2, p0, p1, 0.0012, 6, 0)
    new_mesh_object("basket", bm2, [mats["thread"], mats["wood"]], coll)
    bm3 = bmesh.new()
    add_sphere(bm3, (0, 0, zc + D * 0.08), W * 0.05, 0)
    new_mesh_object("bulb", bm3, [mats["glow"]], coll)
    attach = ring_attach(rng, r["hang_count"], br * 1.05, zb, 0.1)
    return {"top": Vector((0, 0, zc + D)), "rim": (rings[int(n * 0.85)][0], rings[int(n * 0.85)][1]), "attach": attach,
            "light": Vector((0, 0, zc + D * 0.4)), "height": zc + D, "radius_at": _radius_at(rings),
            "max_len": max(0.03, zb - z0 - 0.03) if not pend else 9}


def body_tree(coll, mats, r, rng, z0, W, H):
    """A small tree lamp: the trunk splits into branches, leaves glow, things hang from the tips."""
    f = profile_fn(r)
    bm = bmesh.new()
    tips = []

    def grow(p, d, L, depth, rad):
        q = p + d * L
        mid = (p + q) / 2 + Vector((rng.uniform(-1, 1), rng.uniform(-1, 1), 0)) * L * 0.1
        add_tube(bm, [p, mid, q], rad, 8, 0)
        if depth == 0:
            tips.append(q)
            return
        for k in range(2 + (depth == 3)):
            nd = (d + Vector((rng.uniform(-0.9, 0.9), rng.uniform(-0.9, 0.9), rng.uniform(-0.05, 0.35)))).normalized()
            grow(q, nd, L * 0.68, depth - 1, rad * 0.65)
    grow(Vector((0, 0, z0)), Vector((0, 0, 1)), H * 0.38, 3, W * 0.04)
    new_mesh_object("body", bm, [mats["wood"]], coll)
    bm2 = bmesh.new()
    for i, t in enumerate(tips):
        k = 0.6 + 0.6 * f(min(1, (t.z - z0) / max(H, 1e-3)))
        for j in range(3):
            c = t + Vector((rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-0.3, 1))) * W * 0.06
            add_sphere(bm2, c, W * 0.07 * k, 0, 12, 8, scale=(1.2, 1.2, 0.8))
    leaves = new_mesh_object("leaves", bm2, [mats["leaf"]], coll)
    top = max(t.z for t in tips) + W * 0.08
    attach = [Vector((t.x, t.y, t.z - W * 0.04)) for t in tips]
    attach = (attach * (r["hang_count"] // max(1, len(attach)) + 1))[:r["hang_count"]]
    attach = [a + Vector((rng.uniform(-1, 1), rng.uniform(-1, 1), 0)) * W * 0.04 for a in attach]
    rings = [(W * 0.08, z0), (W * 0.35, z0 + H * 0.5), (W * 0.45, top)]
    return {"top": Vector((0, 0, top)), "rim": (W * 0.3, top - W * 0.05), "attach": attach,
            "light": Vector((0, 0, z0 + H * 0.55)), "height": top, "radius_at": _radius_at(rings),
            "max_len": max(0.03, min(a.z for a in attach) - z0 - 0.05), "outside_light": True}


def body_house(coll, mats, r, rng, z0, W, H):
    """A little house: walls, a pitched roof, a chimney, glowing windows."""
    w, d, h = W * 0.7, W * 0.5, H * 0.45
    bm = bmesh.new()
    ret = bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((0, 0, z0 + h / 2)) @ Matrix.Diagonal((w, d, h, 1)))
    for fc in faces_of(ret["verts"]):
        fc.material_index = 0
    ov, rh, zr = 0.06 * W, h * 0.8, z0 + h
    p = [(-w / 2 - ov, -d / 2 - ov, zr), (w / 2 + ov, -d / 2 - ov, zr), (0, -d / 2 - ov, zr + rh),
         (-w / 2 - ov, d / 2 + ov, zr), (w / 2 + ov, d / 2 + ov, zr), (0, d / 2 + ov, zr + rh)]
    V = [bm.verts.new(q) for q in p]
    fs = [bm.faces.new((V[0], V[1], V[2])), bm.faces.new((V[3], V[5], V[4])), bm.faces.new((V[0], V[2], V[5], V[3])),
          bm.faces.new((V[1], V[4], V[5], V[2])), bm.faces.new((V[0], V[3], V[4], V[1]))]
    for fc in fs:
        fc.material_index = 1
    bmesh.ops.recalc_face_normals(bm, faces=fs)
    cm = Matrix.Translation((w * 0.22, d * 0.1, zr + rh * 0.55)) @ Matrix.Diagonal((W * 0.07, W * 0.07, rh * 0.7, 1))
    ret = bmesh.ops.create_cube(bm, size=1.0, matrix=cm)
    for fc in faces_of(ret["verts"]):
        fc.material_index = 1
    ob = new_mesh_object("body", bm, [mats["body"], mats["accent"]], coll, smooth=False)
    bev = ob.modifiers.new("bevel", "BEVEL")
    bev.width = 0.004
    bev.segments = 2
    bmw = bmesh.new()
    nwin = 2 + int(r.get("irregularity", 0.5) * 2)
    for i in range(nwin):
        x = (i + 0.5) / nwin * w - w / 2
        mw = Matrix.Translation((x, -d / 2 - 0.002, z0 + h * 0.6)) @ Matrix.Rotation(math.radians(90), 4, "X")
        bmesh.ops.create_grid(bmw, x_segments=1, y_segments=1, size=W * 0.055, matrix=mw)
    md = Matrix.Translation((w * 0.3 if nwin % 2 else 0, -d / 2 - 0.002, z0 + h * 0.2)) @ \
        Matrix.Rotation(math.radians(90), 4, "X") @ Matrix.Diagonal((0.7, 1.4, 1, 1))
    bmesh.ops.create_grid(bmw, x_segments=1, y_segments=1, size=W * 0.055, matrix=md)
    new_mesh_object("windows", bmw, [mats["glow"]], coll, smooth=False)
    attach = []
    for i in range(r["hang_count"]):
        t = rng.uniform(-0.48, 0.48)
        yy = -d / 2 - ov if i % 2 == 0 else d / 2 + ov
        attach.append(Vector((t * (w + 2 * ov), yy, zr - 0.002)))
    rings = [(w / 2, z0 + h * 0.3), (w / 2, z0 + h * 0.6)]
    return {"top": Vector((0, 0, zr + rh)), "rim": (w * 0.3, zr + rh * 0.6), "attach": attach,
            "light": Vector((0, 0, z0 + h * 0.5)), "height": zr + rh, "radius_at": _radius_at(rings),
            "max_len": h * 0.8, "outside_light": True}


BODIES = {"vessel": body_vessel, "lampshade": body_lampshade, "cage": body_cage,
          "tower": body_tower, "cloud": body_cloud, "orb": body_orb, "chandelier": body_chandelier,
          "cluster": body_cluster, "pagoda": body_pagoda, "balloon": body_balloon, "tree": body_tree,
          "house": body_house}
PENDANT_OK = {"cage", "cloud", "orb", "lampshade", "chandelier", "cluster", "balloon"}


# ---------------------------------------------------------------- motifs (from the images)
def _obj(name, bm, mats, coll, loc=(0, 0, 0), rot_z=0.0, smooth=True):
    ob = new_mesh_object(name, bm, mats, coll, smooth=smooth, location=loc)
    ob.rotation_euler = (0, 0, rot_z)
    return ob


def motif_bird(coll, mats, loc, facing, s, rng, i):
    bm = bmesh.new()
    add_sphere(bm, (0, 0, s * 0.55), s * 0.5, 0, 16, 10, scale=(1.35, 0.85, 0.85))
    add_sphere(bm, (s * 0.62, 0, s * 0.95), s * 0.3, 0, 14, 10)
    ret = bmesh.ops.create_cone(bm, cap_ends=True, segments=8, radius1=s * 0.08, radius2=0, depth=s * 0.28,
                                matrix=Matrix.Translation((s * 0.98, 0, s * 0.93)) @ Matrix.Rotation(math.pi / 2, 4, "Y"))
    for f in faces_of(ret["verts"]):
        f.material_index = 1
    add_sphere(bm, (-s * 0.75, 0, s * 0.7), s * 0.3, 0, 10, 8, scale=(1.3, 0.5, 0.25))           # tail
    for side in (-1, 1):                                                                   # wings
        add_sphere(bm, (-s * 0.05, side * s * 0.38, s * 0.68), s * 0.42, 0, 12, 8, scale=(1.1, 0.25, 0.5))
        add_sphere(bm, (s * 0.78, side * s * 0.15, s * 1.02), s * 0.04, 2, 8, 6)               # eyes
    add_cyl(bm, (0, 0, s * 0.2), (0, 0, 0), s * 0.03, 6, 1)
    ob = _obj(f"motif_bird_{i}", bm, [mats["accent"], mats["brass"], mats["dark"]], coll, loc, facing)
    ob.rotation_euler.y = rng.uniform(-0.15, 0.1)
    return ob


def motif_flower(coll, mats, top, s, rng, count=3):
    bm = bmesh.new()
    n = 2 + count
    for i in range(n):
        a = i / n * math.tau + rng.uniform(-0.3, 0.3)
        L = s * rng.uniform(1.4, 2.6)
        bend = rng.uniform(0.25, 0.5)
        pts = [(math.cos(a) * L * bend * (k / 6) ** 1.6, math.sin(a) * L * bend * (k / 6) ** 1.6, L * k / 6) for k in range(7)]
        add_tube(bm, pts, s * 0.035, 6, 1)
        hx, hy, hz = pts[-1]
        for p in range(6):                                                        # petals
            pa = p / 6 * math.tau
            add_sphere(bm, (hx + math.cos(pa) * s * 0.22, hy + math.sin(pa) * s * 0.22, hz + s * 0.03),
                       s * 0.17, 0, 10, 6, scale=(1, 1, 0.35))
        add_sphere(bm, (hx, hy, hz + s * 0.08), s * 0.11, 2, 10, 6)
        lx, ly, lz = pts[3]
        add_sphere(bm, (lx + s * 0.15, ly, lz), s * 0.16, 1, 10, 6, scale=(1.4, 0.3, 0.6))
    return _obj("motif_flowers", bm, [mats["accent"], mats["leaf"], mats["glow"]], coll, top)


def motif_branch(coll, mats, top, s, rng, count=1):
    bm = bmesh.new()

    def grow(p, d, L, depth):
        q = p + d * L
        add_tube(bm, [p, (p + q) / 2 + Vector((rng.uniform(-1, 1), rng.uniform(-1, 1), 0)) * L * 0.08, q],
                 s * 0.03 * (depth + 1) / 3, 6, 0)
        if depth == 0:
            for k in range(3):
                add_sphere(bm, q + Vector((rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(0, 1))) * s * 0.18,
                           s * 0.16, 1, 10, 6, scale=(1.3, 0.35, 0.7))
            return
        for k in range(2):
            nd = (d + Vector((rng.uniform(-0.7, 0.7), rng.uniform(-0.7, 0.7), rng.uniform(-0.1, 0.4)))).normalized()
            grow(q, nd, L * 0.7, depth - 1)
    grow(Vector((0, 0, 0)), Vector((rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2), 1)).normalized(), s * 1.3, 2)
    return _obj("motif_branch", bm, [mats["brass"], mats["leaf"]], coll, top)


def motif_moon(coll, mats, top, s):
    bm = bmesh.new()
    pts = []
    for k in range(48):                       # crescent outline: outer circle minus offset inner circle
        a = -math.pi / 2 + k / 47 * math.pi * 1.0
        pts.append((s * math.cos(a) + 0, s * math.sin(a)))
    for k in range(47, -1, -1):
        a = -math.pi / 2 + k / 47 * math.pi
        pts.append((s * 0.62 * math.cos(a) - s * 0.25, s * 0.86 * math.sin(a)))
    vs = [bm.verts.new((x, 0, z)) for x, z in pts[:-1]]
    f = bm.faces.new(vs)
    ext = bmesh.ops.extrude_face_region(bm, geom=[f])
    nv = [e for e in ext["geom"] if isinstance(e, bmesh.types.BMVert)]
    bmesh.ops.translate(bm, verts=nv, vec=(0, s * 0.28, 0))
    bmesh.ops.translate(bm, verts=list(bm.verts), vec=(0, -s * 0.14, s * 1.6))
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    for fc in bm.faces:
        fc.material_index = 0
    add_cyl(bm, (0, 0, 0), (0, 0, s * 0.62), 0.0015, 6, 1)
    ob = _obj("motif_moon", bm, [mats["moon"], mats["thread"]], coll, top, smooth=False)
    bv = ob.modifiers.new("bevel", "BEVEL")
    bv.width = s * 0.1
    bv.segments = 4
    return ob


def motif_cloud(coll, mats, top, s, rng):
    bm = bmesh.new()
    for i in range(6):
        add_sphere(bm, ((i - 2.5) * s * 0.28, rng.uniform(-0.1, 0.1) * s, s * 0.9 + rng.uniform(0, 0.25) * s
                        * (1 - abs(i - 2.5) / 3)), s * rng.uniform(0.25, 0.38), 0, 16, 10)
    add_cyl(bm, (0, 0, 0), (0, 0, s * 0.75), 0.0015, 6, 1)
    ob = _obj("motif_cloud", bm, [mats["white"], mats["thread"]], coll, top)
    sm = ob.modifiers.new("smooth", "SMOOTH")
    sm.iterations = 6
    return ob


def motif_boat(coll, mats, loc, s, rot):
    bm = bmesh.new()
    vs = add_sphere(bm, (0, 0, 0), s, 0, 24, 12, scale=(1.0, 0.38, 0.42))
    for v in vs:
        if v.co.z > 0:
            v.co.z = 0
        if v.co.x > s * 0.5:
            v.co.z += (v.co.x - s * 0.5) * 0.5 if v.co.z > -0.001 else 0
    bmesh.ops.translate(bm, verts=vs, vec=(0, 0, s * 0.35))
    add_cyl(bm, (0, 0, s * 0.3), (0, 0, s * 1.6), s * 0.025, 6, 1)
    tri = [bm.verts.new(p) for p in ((s * 0.05, 0, s * 1.55), (s * 0.05, 0, s * 0.5), (s * 0.75, 0, s * 0.5))]
    f = bm.faces.new(tri)
    ext = bmesh.ops.extrude_face_region(bm, geom=[f])
    nv = [e for e in ext["geom"] if isinstance(e, bmesh.types.BMVert)]
    bmesh.ops.translate(bm, verts=nv, vec=(0, s * 0.03, 0))
    for fc in faces_of(tri + nv):
        fc.material_index = 2
    ob = _obj("motif_boat", bm, [mats["accent"], mats["brass"], mats["paper"]], coll, loc, rot)
    # a ring of waves around the boat
    bm2 = bmesh.new()
    pts = [(s * 1.3 * math.cos(a), s * 0.75 * math.sin(a), s * 0.12 + s * 0.05 * math.sin(7 * a))
           for a in [j / 48 * math.tau for j in range(48)]]
    add_tube(bm2, pts, s * 0.07, 8, 0, closed=True)
    _obj("motif_waves", bm2, [mats["water"]], coll, loc, rot)
    return ob


def motif_house(coll, mats, loc, s, rot, rng, i):
    bm = bmesh.new()
    w, d, h = s, s * 0.8, s * rng.uniform(0.7, 1.1)
    ret = bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((0, 0, h / 2)) @ Matrix.Diagonal((w, d, h, 1)))
    for f in faces_of(ret["verts"]):
        f.material_index = 0
    rh = h * 0.6
    p = [(-w / 2 - s * 0.06, -d / 2 - s * 0.06, h), (w / 2 + s * 0.06, -d / 2 - s * 0.06, h), (0, -d / 2 - s * 0.06, h + rh),
         (-w / 2 - s * 0.06, d / 2 + s * 0.06, h), (w / 2 + s * 0.06, d / 2 + s * 0.06, h), (0, d / 2 + s * 0.06, h + rh)]
    V = [bm.verts.new(q) for q in p]
    fs = [bm.faces.new((V[0], V[1], V[2])), bm.faces.new((V[3], V[5], V[4])), bm.faces.new((V[0], V[2], V[5], V[3])),
          bm.faces.new((V[1], V[4], V[5], V[2])), bm.faces.new((V[0], V[3], V[4], V[1]))]
    for f in fs:
        f.material_index = 1
    bmesh.ops.recalc_face_normals(bm, faces=fs)
    for x in (-w * 0.22, w * 0.22):
        m = Matrix.Translation((x, -d / 2 - 0.0015, h * 0.55)) @ Matrix.Rotation(math.pi / 2, 4, "X")
        ret = bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=s * 0.12, matrix=m)
        for f in faces_of(ret["verts"]):
            f.material_index = 2
    return _obj(f"motif_house_{i}", bm, [mats["white"], mats["accent"], mats["glow"]], coll, loc, rot, smooth=False)


def motif_mountains(coll, mats, loc, s, rot, rng):
    bm = bmesh.new()
    for k in range(3):
        h = s * rng.uniform(0.8, 1.5)
        ret = bmesh.ops.create_cone(bm, cap_ends=True, segments=7, radius1=s * rng.uniform(0.5, 0.8), radius2=s * 0.03,
                                    depth=h, matrix=Matrix.Translation(((k - 1) * s * 0.7, rng.uniform(-0.2, 0.2) * s, h / 2)))
        for v in ret["verts"]:
            v.co.x += rng.uniform(-0.05, 0.05) * s
            v.co.y += rng.uniform(-0.05, 0.05) * s
        for f in faces_of(ret["verts"]):
            f.material_index = 0
        cap = bmesh.ops.create_cone(bm, cap_ends=True, segments=7, radius1=s * 0.17, radius2=s * 0.02, depth=h * 0.22,
                                    matrix=Matrix.Translation(((k - 1) * s * 0.7 + 0, 0, h * 0.86)))
        for f in faces_of(cap["verts"]):
            f.material_index = 1
    return _obj("motif_mountains", bm, [mats["stone"], mats["white"]], coll, loc, rot, smooth=False)


def motif_figure(coll, mats, loc, s, rot, i):
    bm = bmesh.new()
    ret = bmesh.ops.create_cone(bm, cap_ends=True, segments=24, radius1=s * 0.32, radius2=s * 0.12, depth=s * 1.0,
                                matrix=Matrix.Translation((0, 0, s * 0.5)))
    for f in faces_of(ret["verts"]):
        f.material_index = 0
    add_sphere(bm, (0, 0, s * 1.18), s * 0.2, 1, 16, 10)
    add_sphere(bm, (0, 0, s * 1.3), s * 0.21, 0, 16, 10, scale=(1, 1, 0.45))
    return _obj(f"motif_figure_{i}", bm, [mats["accent"], mats["white"]], coll, loc, rot)


def motif_candle(coll, mats, loc, s, i):
    bm = bmesh.new()
    add_cyl(bm, (0, 0, 0), (0, 0, s), s * 0.18, 16, 0)
    add_cyl(bm, (0, 0, -0.002), (0, 0, s * 0.05), s * 0.3, 16, 2)
    vs = add_sphere(bm, (0, 0, 0), s * 0.12, 1, 12, 8)
    for v in vs:
        if v.co.z > 0:
            v.co.x *= 1 - 0.8 * v.co.z / (s * 0.12)
            v.co.y *= 1 - 0.8 * v.co.z / (s * 0.12)
            v.co.z *= 2.4
    bmesh.ops.translate(bm, verts=vs, vec=(0, 0, s * 1.15))
    return _obj(f"motif_candle_{i}", bm, [mats["white"], mats["hang"]["flame"], mats["brass"]], coll, loc)


def motif_clock(coll, mats, center, normal_angle, s):
    bm = bmesh.new()
    rot = Matrix.Rotation(math.pi / 2, 4, "X")
    ret = bmesh.ops.create_cone(bm, cap_ends=True, segments=48, radius1=s, radius2=s, depth=s * 0.12, matrix=rot)
    for f in faces_of(ret["verts"]):
        f.material_index = 0
    ret = bmesh.ops.create_cone(bm, cap_ends=True, segments=48, radius1=s * 1.1, radius2=s * 1.1, depth=s * 0.08,
                                matrix=Matrix.Translation((0, s * 0.03, 0)) @ rot)
    for f in faces_of(ret["verts"]):
        f.material_index = 1
    for k in range(12):
        a = k / 12 * math.tau
        add_sphere(bm, (s * 0.8 * math.cos(a), -s * 0.07, s * 0.8 * math.sin(a)), s * 0.05, 2, 8, 6)
    add_cyl(bm, (0, -s * 0.08, 0), (s * 0.15, -s * 0.08, s * 0.5), s * 0.03, 6, 2)
    add_cyl(bm, (0, -s * 0.09, 0), (s * 0.6, -s * 0.09, -s * 0.12), s * 0.022, 6, 2)
    ob = _obj("motif_clock", bm, [mats["white"], mats["brass"], mats["dark"]], coll, center, normal_angle)
    return ob


def motif_windows(coll, mats, radius_at, s, count=4):
    bm = bmesh.new()
    for j in range(count):
        t = 0.25 + 0.08 * (j % 2)
        rad, z = radius_at(t)
        a = -math.pi / 2 + (j - (count - 1) / 2) * 0.55
        m = Matrix.Translation((rad * 1.01 * math.cos(a), rad * 1.01 * math.sin(a), z)) @ \
            Matrix.Rotation(a + math.pi / 2, 4, "Z") @ Matrix.Rotation(math.pi / 2, 4, "X") @ Matrix.Diagonal((s * 0.5, s, 1, 1))
        bmesh.ops.create_circle(bm, cap_ends=True, segments=20, radius=1.0, matrix=m)
    return _obj("motif_windows", bm, [mats["glow"]], coll, smooth=False)


def motif_spiral(coll, mats, radius_at, s, turns=2.5):
    bm = bmesh.new()
    pts = []
    for k in range(120):
        t = 0.08 + 0.84 * k / 119
        rad, z = radius_at(t)
        a = turns * math.tau * k / 119
        pts.append((rad * 1.06 * math.cos(a), rad * 1.06 * math.sin(a), z))
    add_tube(bm, pts, s * 0.04, 6, 0)
    for k in range(0, 120, 13):                                    # little notes along the ribbon
        x, y, z = pts[k]
        add_sphere(bm, (x * 1.04, y * 1.04, z + s * 0.1), s * 0.09, 1, 10, 6, scale=(1.2, 1.2, 0.8))
    return _obj("motif_spiral", bm, [mats["brass"], mats["accent"]], coll)


def motif_umbrella(coll, mats, top, s):
    bm = bmesh.new()
    rings = [(s * (1 - u) ** 0.6 * 1.0 + 0.002, s * 0.9 + s * 0.45 * u) for u in [k / 10 for k in range(11)]]
    lathe(bm, rings, 16, 0, ribs=8, rib_amp=0.06, cap_bottom=False, cap_top=True)
    add_cyl(bm, (0, 0, 0), (0, 0, s * 1.4), s * 0.03, 6, 1)
    hook = [(s * 0.12 * (1 - math.cos(u)), 0, -s * 0.12 * math.sin(u)) for u in [k / 8 * math.pi for k in range(9)]]
    add_tube(bm, hook, s * 0.03, 6, 1)
    ob = _obj("motif_umbrella", bm, [mats["accent"], mats["brass"]], coll, top)
    sol = ob.modifiers.new("thick", "SOLIDIFY")
    sol.thickness = 0.002
    return ob


def motif_sun(coll, mats, top, s):
    bm = bmesh.new()
    add_cyl(bm, (0, 0, 0), (0, 0, s * 0.75), 0.0015, 6, 1)
    c = Vector((0, 0, s * 1.45))
    rot = Matrix.Rotation(math.pi / 2, 4, "X")
    ret = bmesh.ops.create_cone(bm, cap_ends=True, segments=32, radius1=s * 0.45, radius2=s * 0.45, depth=s * 0.12,
                                matrix=Matrix.Translation(c) @ rot)
    for f in faces_of(ret["verts"]):
        f.material_index = 0
    for k in range(12):
        a = k / 12 * math.tau
        p0 = c + Vector((math.cos(a), 0, math.sin(a))) * s * 0.55
        p1 = c + Vector((math.cos(a), 0, math.sin(a))) * s * (0.85 if k % 2 else 0.7)
        add_cyl(bm, p0, p1, s * 0.04, 6, 0)
    return _obj("motif_sun", bm, [mats["moon"], mats["thread"]], coll, top)


def motif_mushrooms(coll, mats, loc, s, rot, rng):
    bm = bmesh.new()
    for k in range(3):
        x, y = (k - 1) * s * 0.7, rng.uniform(-0.25, 0.25) * s
        h = s * rng.uniform(0.6, 1.2)
        add_cyl(bm, (x, y, 0), (x, y, h), s * 0.12, 10, 1)
        vs = add_sphere(bm, (x, y, h), s * rng.uniform(0.35, 0.5), 0, 16, 8, scale=(1, 1, 0.55))
        for v in vs:
            v.co.z = max(v.co.z, h - s * 0.02)
    return _obj("motif_mushrooms", bm, [mats["accent"], mats["white"]], coll, loc, rot)


def motif_trees(coll, mats, loc, s, rot, rng):
    bm = bmesh.new()
    for k in range(3):
        x, y = (k - 1) * s * 0.75, rng.uniform(-0.25, 0.25) * s
        h = s * rng.uniform(1.0, 1.7)
        add_cyl(bm, (x, y, 0), (x, y, h * 0.3), s * 0.06, 8, 1)
        for q in range(3):
            ret = bmesh.ops.create_cone(bm, cap_ends=True, segments=10, radius1=s * (0.38 - 0.08 * q), radius2=0.0,
                                        depth=h * 0.45, matrix=Matrix.Translation((x, y, h * (0.45 + 0.2 * q))))
            for f in faces_of(ret["verts"]):
                f.material_index = 0
    return _obj("motif_trees", bm, [mats["leaf"], mats["wood"]], coll, loc, rot)


def motif_butterflies(coll, mats, info, s, rng, count):
    """Butterflies on fine curling wires around the top of the object."""
    rim_r, rim_z = info["rim"]
    for i in range(count):
        a = i / count * math.tau + rng.uniform(-0.3, 0.3)
        p0 = Vector((rim_r * 0.9 * math.cos(a), rim_r * 0.9 * math.sin(a), rim_z))
        p1 = p0 + Vector((math.cos(a), math.sin(a), 0)) * s * 2.5 + Vector((0, 0, s * rng.uniform(0.8, 2.5)))
        bm = bmesh.new()
        add_tube(bm, [p0, (p0 + p1) / 2 + Vector((0, 0, s * 0.6)), p1], 0.0009, 5, 0)
        for side in (-1, 1):
            add_sphere(bm, p1 + Vector((side * s * 0.45, 0, s * 0.2)), s * 0.45, 1, 10, 6, scale=(1, 0.12, 0.8))
            add_sphere(bm, p1 + Vector((side * s * 0.35, 0, -s * 0.3)), s * 0.3, 1, 10, 6, scale=(1, 0.12, 0.8))
        ob = new_mesh_object(f"motif_butterfly_{i}", bm, [mats["thread"], mats["hang"]["butterfly"]], coll)
    return ob


def motif_inside_flowers(coll, mats, info, s, rng):
    """Flowers growing inside a cage or a globe (as in a drawing of a birdcage full of flowers)."""
    rad, z = info["radius_at"](0.05)
    bm = bmesh.new()
    for k in range(7):
        a, rr = rng.uniform(0, math.tau), rad * rng.uniform(0.1, 0.6)
        base = Vector((rr * math.cos(a), rr * math.sin(a), z))
        tipz = s * rng.uniform(0.8, 1.8)
        add_tube(bm, [base, base + Vector((0, 0, tipz))], s * 0.03, 6, 1)
        for p in range(5):
            pa = p / 5 * math.tau
            add_sphere(bm, base + Vector((math.cos(pa) * s * 0.18, math.sin(pa) * s * 0.18, tipz)), s * 0.15, 0, 8, 6,
                       scale=(1, 1, 0.4))
        add_sphere(bm, base + Vector((s * 0.15, 0, tipz * 0.5)), s * 0.14, 1, 8, 6, scale=(1.4, 0.3, 0.6))
    return _obj("motif_inside_flowers", bm, [mats["hang"]["flower"], mats["leaf"]], coll)


def place_motifs(coll, mats, r, info, rng, pr, z_plinth):
    s = r["size"]
    top = info["top"]
    rim_r, rim_z = info["rim"]
    ground_spots = [(0.62, -0.6), (-0.66, -0.5), (-0.55, 0.62), (0.7, 0.45)]
    gi = 0
    for m in r.get("motifs", []):
        kind, count = m["kind"], m.get("count", 1)
        if kind == "bird":
            for i in range(count):
                a = -math.pi / 2 + (i - (count - 1) / 2) * 1.1 + rng.uniform(-0.15, 0.15)
                loc = (rim_r * 0.98 * math.cos(a), rim_r * 0.98 * math.sin(a), rim_z)
                motif_bird(coll, mats, loc, a + math.pi / 2 + rng.choice([0, math.pi]), s * 0.12, rng, i)
        elif kind == "flower":
            motif_flower(coll, mats, top, s * 0.22, rng, count)
        elif kind == "branch":
            motif_branch(coll, mats, top, s * 0.2, rng)
        elif kind == "moon":
            motif_moon(coll, mats, top, s * 0.16)
        elif kind == "cloud":
            motif_cloud(coll, mats, top, s * 0.24, rng)
        elif kind == "flame":
            for i in range(count + 1):
                a = i / (count + 1) * math.tau + 0.3
                motif_candle(coll, mats, (rim_r * 0.8 * math.cos(a), rim_r * 0.8 * math.sin(a), rim_z), s * 0.14, i)
        elif kind == "clock":
            rad, z = info["radius_at"](0.3)
            motif_clock(coll, mats, (0, -rad * 1.04, z), 0.0, max(0.03, min(rad * 0.65, s * 0.18)))
        elif kind == "window":
            motif_windows(coll, mats, info["radius_at"], s * 0.09)
        elif kind == "spiral":
            motif_spiral(coll, mats, info["radius_at"], s * 0.1)
        elif kind == "umbrella":
            motif_umbrella(coll, mats, top, s * 0.3)
        elif kind == "sun":
            motif_sun(coll, mats, top, s * 0.18)
        elif kind == "butterfly":
            motif_butterflies(coll, mats, info, s * 0.05, rng, max(3, count + 2))
        elif kind == "inside_flowers":
            motif_inside_flowers(coll, mats, info, s * 0.2, rng)
        elif kind == "inside_bird":
            part_inside_bird(coll, mats, info, s * 0.12, rng)
        elif kind == "inside_candle":
            part_inside_candle(coll, mats, info, s * 0.12, rng)
        elif kind == "vine":
            part_vine(coll, mats, info["radius_at"], s * 0.12, rng)
        elif kind == "wreath":
            rim_r, rim_z = info["rim"]
            part_wreath(coll, mats, (0, 0, rim_z), rim_r * 1.05, rng)
        elif kind in PARTS and PARTS[kind][1] != "ground":
            fn, slot, k = PARTS[kind]
            big = 1.35 if m.get("from_drawing") else 1.0          # elements read in the drawing are shown larger
            if slot == "top":
                fn(coll, mats, top, s * k * big, rng)
            elif slot == "rim":
                rim_r, rim_z = info["rim"]
                n = 4 + count * 2
                for i in range(n):
                    a = i / n * math.tau
                    fn(coll, mats, (rim_r * math.cos(a), rim_r * math.sin(a), rim_z), s * k * big, rng, a + math.pi / 2)
            elif slot == "surface":
                rad, z = info["radius_at"](0.35)
                fn(coll, mats, (0, -rad * 1.03, z - s * k * 0.4), s * k * big, rng, 0.0)
        elif m["slot"] == "ground":
            gx, gy = ground_spots[gi % len(ground_spots)]
            gi += 1
            loc = (gx * pr, gy * pr * 0.9, z_plinth)
            rot = math.atan2(-gy, -gx) + math.pi / 2
            if kind == "boat":
                motif_boat(coll, mats, loc, s * 0.24, rot)
            elif kind == "house":
                for i in range(count):
                    d = Vector((math.cos(rot), math.sin(rot), 0)) * (i - (count - 1) / 2) * s * 0.26
                    motif_house(coll, mats, (loc[0] + d.x, loc[1] + d.y, loc[2]), s * 0.19, rot, rng, i)
            elif kind == "mountains":
                motif_mountains(coll, mats, loc, s * 0.22, rot, rng)
            elif kind == "mushroom":
                motif_mushrooms(coll, mats, loc, s * 0.16, rot, rng)
            elif kind == "trees":
                motif_trees(coll, mats, loc, s * 0.18, rot, rng)
            elif kind in PARTS:
                fn, slot, k = PARTS[kind]
                fn(coll, mats, loc, s * k * (1.3 if m.get("from_drawing") else 1.0), rng, rot)
            elif kind == "figure":
                for i in range(count):
                    d = Vector((math.cos(rot), math.sin(rot), 0)) * (i - (count - 1) / 2) * s * 0.2
                    motif_figure(coll, mats, (loc[0] + d.x, loc[1] + d.y, loc[2]), s * 0.2,
                                 math.atan2(-loc[1], -loc[0]) - math.pi / 2, i)


# ---------------------------------------------------------------- scene
# ================================================================ PARTS LIBRARY (more elements)
# Every part is built around `loc` (its base), scale `s`, turned by `rot` around Z.

def _ring(bm, rad, z, r_tube, mi, n=48, tilt=None):
    pts = [(rad * math.cos(a), rad * math.sin(a), 0) for a in [j / n * math.tau for j in range(n)]]
    if tilt:
        m = tilt
        pts = [tuple(m @ Vector(p)) for p in pts]
    pts = [(x, y, z + zz) for x, y, zz in pts]
    add_tube(bm, pts, r_tube, 6, mi, closed=True)


def _extrude_outline(bm, pts2d, depth, mi, plane="XZ"):
    vs = [bm.verts.new((x, 0, z) if plane == "XZ" else (x, z, 0)) for x, z in pts2d]
    f = bm.faces.new(vs)
    ext = bmesh.ops.extrude_face_region(bm, geom=[f])
    nv = [e for e in ext["geom"] if isinstance(e, bmesh.types.BMVert)]
    bmesh.ops.translate(bm, verts=nv, vec=(0, depth, 0) if plane == "XZ" else (0, 0, depth))
    for fc in faces_of(vs + nv):
        fc.material_index = mi
    bmesh.ops.recalc_face_normals(bm, faces=list(faces_of(vs + nv)))


def _star_pts(s, n=5, inner=0.45):
    return [((s if i % 2 == 0 else s * inner) * math.cos(math.pi / 2 + i * math.pi / n),
             (s if i % 2 == 0 else s * inner) * math.sin(math.pi / 2 + i * math.pi / n)) for i in range(2 * n)]


def _heart_pts(s, n=40):
    out = []
    for k in range(n):
        t = k / n * math.tau
        x = 16 * math.sin(t) ** 3
        z = 13 * math.cos(t) - 5 * math.cos(2 * t) - 2 * math.cos(3 * t) - math.cos(4 * t)
        out.append((x / 17 * s, z / 17 * s))
    return out


def _bev(ob, w, seg=3):
    b = ob.modifiers.new("bevel", "BEVEL")
    b.width = w
    b.segments = seg
    return ob


# ---------------- top
def part_crown(coll, mats, loc, s, rng, rot=0.0):
    bm = bmesh.new()
    add_cyl(bm, (0, 0, 0), (0, 0, s * 0.35), s * 0.5, 32, 0)
    for k in range(7):
        a = k / 7 * math.tau
        p = Vector((s * 0.48 * math.cos(a), s * 0.48 * math.sin(a), s * 0.35))
        ret = bmesh.ops.create_cone(bm, cap_ends=True, segments=8, radius1=s * 0.12, radius2=0.0, depth=s * 0.45,
                                    matrix=Matrix.Translation(p + Vector((0, 0, s * 0.22))))
        for f in faces_of(ret["verts"]):
            f.material_index = 0
        add_sphere(bm, p + Vector((0, 0, s * 0.5)), s * 0.07, 1, 10, 6)
    return _obj("part_crown", bm, [mats["brass"], mats["accent"]], coll, loc, rot)


def part_finial(coll, mats, loc, s, rng, rot=0.0):
    bm = bmesh.new()
    z = 0
    for k, (r_, h) in enumerate([(0.18, 0.15), (0.32, 0.3), (0.12, 0.2), (0.22, 0.25), (0.08, 0.3)]):
        if k % 2:
            add_sphere(bm, (0, 0, z + h * s / 2), r_ * s, k % 2, 16, 10)
        else:
            add_cyl(bm, (0, 0, z), (0, 0, z + h * s), r_ * s, 16, 0)
        z += h * s
    ret = bmesh.ops.create_cone(bm, cap_ends=True, segments=12, radius1=s * 0.07, radius2=0.0, depth=s * 0.6,
                                matrix=Matrix.Translation((0, 0, z + s * 0.3)))
    for f in faces_of(ret["verts"]):
        f.material_index = 0
    return _obj("part_finial", bm, [mats["brass"], mats["accent"]], coll, loc, rot)


def part_star_top(coll, mats, loc, s, rng, rot=0.0):
    bm = bmesh.new()
    _extrude_outline(bm, [(x, z + s * 1.5) for x, z in _star_pts(s * 0.7)], s * 0.18, 0)
    add_cyl(bm, (0, 0, 0), (0, 0, s * 0.85), s * 0.03, 6, 1)
    return _bev(_obj("part_star_top", bm, [mats["moon"], mats["brass"]], coll, loc, rot, smooth=False), s * 0.05)


def part_heart(coll, mats, loc, s, rng, rot=0.0):
    bm = bmesh.new()
    _extrude_outline(bm, [(x, z + s * 1.2) for x, z in _heart_pts(s * 0.6)], s * 0.22, 0)
    add_cyl(bm, (0, 0, 0), (0, 0, s * 0.7), s * 0.03, 6, 1)
    return _bev(_obj("part_heart", bm, [mats["accent"], mats["brass"]], coll, loc, rot, smooth=False), s * 0.08, 4)


def part_armillary(coll, mats, loc, s, rng, rot=0.0):
    bm = bmesh.new()
    c = s * 0.9
    for k, ang in enumerate((0, 60, 120)):
        _ring(bm, s * 0.6, c, s * 0.025, 0, tilt=Matrix.Rotation(math.radians(ang), 3, "Z") @
              Matrix.Rotation(math.radians(70), 3, "X"))
    _ring(bm, s * 0.65, c, s * 0.03, 0)
    add_sphere(bm, (0, 0, c), s * 0.18, 1, 16, 10)
    add_cyl(bm, (0, 0, 0), (0, 0, c - s * 0.6), s * 0.04, 8, 0)
    return _obj("part_armillary", bm, [mats["brass"], mats["glow"]], coll, loc, rot)


def part_windmill(coll, mats, loc, s, rng, rot=0.0):
    bm = bmesh.new()
    ret = bmesh.ops.create_cone(bm, cap_ends=True, segments=8, radius1=s * 0.3, radius2=s * 0.18, depth=s,
                                matrix=Matrix.Translation((0, 0, s * 0.5)))
    for f in faces_of(ret["verts"]):
        f.material_index = 0
    ret = bmesh.ops.create_cone(bm, cap_ends=True, segments=8, radius1=s * 0.24, radius2=0.0, depth=s * 0.3,
                                matrix=Matrix.Translation((0, 0, s * 1.15)))
    for f in faces_of(ret["verts"]):
        f.material_index = 1
    hub = Vector((0, -s * 0.24, s * 0.85))
    for k in range(4):
        a = k / 4 * math.tau + 0.3
        tip = hub + Vector((math.cos(a), 0, math.sin(a))) * s * 0.75
        m = Matrix.Translation((hub + tip) / 2) @ Matrix.Rotation(-a, 4, "Y") @ Matrix.Diagonal((s * 0.72, s * 0.02, s * 0.16, 1))
        ret = bmesh.ops.create_cube(bm, size=1.0, matrix=m)
        for f in faces_of(ret["verts"]):
            f.material_index = 2
    return _obj("part_windmill", bm, [mats["white"], mats["accent"], mats["wood"]], coll, loc, rot, smooth=False)


def part_egg(coll, mats, loc, s, rng, rot=0.0):
    bm = bmesh.new()
    rings = [(s * 0.42 * math.sin(math.pi * t) ** 0.9 * (1 - 0.18 * t), s * (0.3 + 1.1 * t)) for t in [k / 24 for k in range(25)]]
    lathe(bm, rings, 32, 0)
    _ring(bm, s * 0.43, s * 0.8, s * 0.03, 1)
    add_cyl(bm, (0, 0, 0), (0, 0, s * 0.32), s * 0.12, 16, 1)
    add_cyl(bm, (0, 0, 0), (0, 0, s * 0.05), s * 0.25, 24, 1)
    return _obj("part_egg", bm, [mats["accent"], mats["brass"]], coll, loc, rot)


def part_lotus(coll, mats, loc, s, rng, rot=0.0):
    bm = bmesh.new()
    for layer, (n, tilt, r_) in enumerate([(8, 0.9, 0.5), (8, 0.55, 0.38), (6, 0.25, 0.25)]):
        for k in range(n):
            a = k / n * math.tau + layer * 0.3
            c = Vector((math.cos(a), math.sin(a), 0)) * s * r_ * 0.7 + Vector((0, 0, s * (0.2 + 0.08 * layer)))
            vs = add_sphere(bm, (0, 0, 0), s * 0.22, 0, 10, 6, scale=(0.5, 0.18, 1.2))
            m = Matrix.Translation(c) @ Matrix.Rotation(a - math.pi / 2, 4, "Z") @ Matrix.Rotation(tilt, 4, "X")
            for v in vs:
                v.co = m @ v.co
    add_sphere(bm, (0, 0, s * 0.3), s * 0.12, 1, 12, 8)
    return _obj("part_lotus", bm, [mats["hang"]["flower"], mats["glow"]], coll, loc, rot)


# ---------------- rim (placed several times around the shoulder)
def part_scroll(coll, mats, loc, s, rng, rot=0.0):
    """Ornate filigree curl."""
    bm = bmesh.new()
    pts = []
    for k in range(40):
        t = k / 39 * 2.6 * math.pi
        rr = s * 0.5 * math.exp(-0.25 * t)
        pts.append((rr * math.cos(t) + s * 0.5, 0, rr * math.sin(t) + s * 0.5))
    add_tube(bm, [(0, 0, 0)] + pts, s * 0.035, 6, 0)
    return _obj("part_scroll", bm, [mats["brass"]], coll, loc, rot)


def part_wreath(coll, mats, loc, s, rng, rot=0.0):
    bm = bmesh.new()
    n = 36
    for k in range(n):
        a = k / n * math.tau
        c = Vector((math.cos(a), math.sin(a), 0)) * s
        vs = add_sphere(bm, (0, 0, 0), s * 0.11, 0, 8, 6, scale=(1.3, 0.35, 0.6))
        m = Matrix.Translation(c) @ Matrix.Rotation(a + rng.uniform(-0.4, 0.4), 4, "Z") @ Matrix.Rotation(rng.uniform(-0.5, 0.5), 4, "X")
        for v in vs:
            v.co = m @ v.co
        if k % 6 == 0:
            add_sphere(bm, c * 1.02 + Vector((0, 0, s * 0.06)), s * 0.05, 1, 8, 6)
    return _obj("part_wreath", bm, [mats["leaf"], mats["accent"]], coll, loc, rot)


def part_note(coll, mats, loc, s, rng, rot=0.0):
    bm = bmesh.new()
    add_cyl(bm, (0, 0, 0), (0, 0, s * 0.9), 0.0009, 5, 2)
    add_sphere(bm, (0, 0, s * 0.95), s * 0.14, 0, 12, 8, scale=(1.3, 0.5, 0.9))
    add_cyl(bm, (s * 0.16, 0, s * 0.95), (s * 0.16, 0, s * 1.5), s * 0.025, 6, 0)
    add_tube(bm, [(s * 0.16, 0, s * 1.5), (s * 0.3, 0, s * 1.35), (s * 0.34, 0, s * 1.2)], s * 0.03, 6, 0)
    return _obj("part_note", bm, [mats["dark"], mats["brass"], mats["thread"]], coll, loc, rot)


def part_feather(coll, mats, loc, s, rng, rot=0.0):
    bm = bmesh.new()
    add_cyl(bm, (0, 0, 0), (0, 0, s * 1.3), s * 0.015, 6, 1)
    for k in range(14):
        z = s * (0.25 + 1.0 * k / 13)
        w = s * 0.22 * math.sin(math.pi * k / 13) + s * 0.03
        for side in (-1, 1):
            add_sphere(bm, (side * w * 0.6, 0, z), w * 0.6, 0, 6, 4, scale=(1.0, 0.12, 0.35))
    ob = _obj("part_feather", bm, [mats["white"], mats["brass"]], coll, loc, rot)
    ob.rotation_euler.x = rng.uniform(-0.35, 0.35)
    return ob


# ---------------- surface (on the body, facing the viewer)
def part_gears(coll, mats, loc, s, rng, rot=0.0):
    bm = bmesh.new()
    for k, (dx, dz, r_) in enumerate([(0, 0, 0.5), (0.62, 0.42, 0.3), (-0.5, 0.5, 0.22)]):
        c = Vector((dx * s, 0, dz * s))
        rotm = Matrix.Rotation(math.pi / 2, 4, "X")
        ret = bmesh.ops.create_cone(bm, cap_ends=True, segments=32, radius1=r_ * s, radius2=r_ * s, depth=s * 0.08,
                                    matrix=Matrix.Translation(c) @ rotm)
        for f in faces_of(ret["verts"]):
            f.material_index = 0
        nt = int(8 + 20 * r_)
        for t in range(nt):
            a = t / nt * math.tau
            m = Matrix.Translation(c + Vector((math.cos(a), 0, math.sin(a))) * r_ * s * 1.08) @ \
                Matrix.Rotation(-a, 4, "Y") @ Matrix.Diagonal((r_ * s * 0.18, s * 0.08, r_ * s * 0.14, 1))
            ret = bmesh.ops.create_cube(bm, size=1.0, matrix=m)
            for f in faces_of(ret["verts"]):
                f.material_index = 0
        add_cyl(bm, c - Vector((0, s * 0.06, 0)), c + Vector((0, s * 0.06, 0)), r_ * s * 0.2, 12, 1)
    return _obj("part_gears", bm, [mats["brass"], mats["dark"]], coll, loc, rot, smooth=False)


def part_vine(coll, mats, radius_at, s, rng):
    bm = bmesh.new()
    pts = []
    for k in range(90):
        t = 0.05 + 0.85 * k / 89
        rad, z = radius_at(t)
        a = -math.pi / 2 + math.sin(t * 9) * 0.9 + t * 2.2
        pts.append(Vector((rad * 1.04 * math.cos(a), rad * 1.04 * math.sin(a), z)))
    add_tube(bm, pts, s * 0.03, 6, 1)
    for k in range(3, 90, 5):
        vs = add_sphere(bm, (0, 0, 0), s * 0.16, 0, 8, 6, scale=(1.3, 0.3, 0.7))
        m = Matrix.Translation(pts[k] * 1.03) @ Matrix.Rotation(rng.uniform(0, math.tau), 4, "Z")
        for v in vs:
            v.co = m @ v.co
    return _obj("part_vine", bm, [mats["leaf"], mats["wood"]], coll)


def part_door(coll, mats, loc, s, rng, rot=0.0):
    bm = bmesh.new()
    pts = [(-s * 0.3, 0), (s * 0.3, 0)] + [(s * 0.3 * math.cos(a), s * 0.6 + s * 0.3 * math.sin(a)) for a in
                                            [k / 12 * math.pi for k in range(13)]]
    _extrude_outline(bm, pts, s * 0.05, 0)
    add_sphere(bm, (s * 0.18, -s * 0.03, s * 0.4), s * 0.04, 1, 8, 6)
    ret = bmesh.ops.create_circle(bm, cap_ends=True, segments=20, radius=s * 0.12,
                                  matrix=Matrix.Translation((0, -0.002, s * 0.68)) @ Matrix.Rotation(math.pi / 2, 4, "X"))
    for f in faces_of(ret["verts"]):
        f.material_index = 2
    return _obj("part_door", bm, [mats["wood"], mats["brass"], mats["glow"]], coll, loc, rot, smooth=False)


# ---------------- ground (on the plinth)
def part_bridge(coll, mats, loc, s, rng, rot=0.0):
    bm = bmesh.new()
    arc = [(-s + 2 * s * u, 0, s * 0.45 * math.sin(math.pi * u)) for u in [k / 16 for k in range(17)]]
    for y in (-s * 0.22, s * 0.22):
        add_tube(bm, [(x, y, z) for x, y0, z in arc], s * 0.05, 6, 0)
        add_tube(bm, [(x, y, z + s * 0.22) for x, y0, z in arc[2:-2]], s * 0.025, 6, 0)
        for x, y0, z in arc[2:-2:2]:
            add_cyl(bm, (x, y, z), (x, y, z + s * 0.22), s * 0.02, 6, 0)
    for k in range(17):
        x, y0, z = arc[k]
        m = Matrix.Translation((x, 0, z)) @ Matrix.Diagonal((s * 0.1, s * 0.46, s * 0.03, 1))
        ret = bmesh.ops.create_cube(bm, size=1.0, matrix=m)
        for f in faces_of(ret["verts"]):
            f.material_index = 0
    ret = bmesh.ops.create_cone(bm, cap_ends=True, segments=32, radius1=s * 0.9, radius2=s * 0.9, depth=s * 0.02,
                                matrix=Matrix.Diagonal((1.0, 0.5, 1, 1)))
    for f in faces_of(ret["verts"]):
        f.material_index = 1
    return _obj("part_bridge", bm, [mats["accent"], mats["water"]], coll, loc, rot, smooth=False)


def part_fence(coll, mats, loc, s, rng, rot=0.0):
    bm = bmesh.new()
    n = 9
    pts = [(-s + 2 * s * k / (n - 1), s * 0.25 * math.sin(k / (n - 1) * math.pi), 0) for k in range(n)]
    for x, y, z in pts:
        add_cyl(bm, (x, y, 0), (x, y, s * 0.5), s * 0.035, 6, 0)
        ret = bmesh.ops.create_cone(bm, cap_ends=True, segments=4, radius1=s * 0.05, radius2=0, depth=s * 0.1,
                                    matrix=Matrix.Translation((x, y, s * 0.55)))
        for f in faces_of(ret["verts"]):
            f.material_index = 0
    for h in (0.15, 0.38):
        add_tube(bm, [(x, y, s * h) for x, y, z in pts], s * 0.02, 6, 0)
    return _obj("part_fence", bm, [mats["white"]], coll, loc, rot, smooth=False)


def part_stairs(coll, mats, loc, s, rng, rot=0.0):
    bm = bmesh.new()
    for k in range(7):
        a = k * 0.45
        m = Matrix.Rotation(a, 4, "Z") @ Matrix.Translation((s * 0.45, 0, s * 0.12 * k + s * 0.04)) @ \
            Matrix.Diagonal((s * 0.5, s * 0.18, s * 0.06, 1))
        ret = bmesh.ops.create_cube(bm, size=1.0, matrix=m)
        for f in faces_of(ret["verts"]):
            f.material_index = 0
    add_cyl(bm, (0, 0, 0), (0, 0, s * 0.95), s * 0.06, 12, 1)
    return _obj("part_stairs", bm, [mats["white"], mats["brass"]], coll, loc, rot, smooth=False)


def part_rocks(coll, mats, loc, s, rng, rot=0.0):
    bm = bmesh.new()
    for k in range(6):
        c = Vector((rng.uniform(-1, 1) * s * 0.7, rng.uniform(-1, 1) * s * 0.4, 0))
        r_ = s * rng.uniform(0.15, 0.35)
        ret = bmesh.ops.create_icosphere(bm, subdivisions=2, radius=r_, matrix=Matrix.Translation(c + Vector((0, 0, r_ * 0.5))))
        for v in ret["verts"]:
            v.co.z = max(v.co.z * 0.6, 0)
            v.co += Vector((rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1))) * r_ * 0.08
        for f in faces_of(ret["verts"]):
            f.material_index = 0
    return _obj("part_rocks", bm, [mats["stone"]], coll, loc, rot)


def part_lilypads(coll, mats, loc, s, rng, rot=0.0):
    bm = bmesh.new()
    ret = bmesh.ops.create_cone(bm, cap_ends=True, segments=40, radius1=s, radius2=s, depth=s * 0.02,
                                matrix=Matrix.Translation((0, 0, s * 0.01)) @ Matrix.Diagonal((1, 0.7, 1, 1)))
    for f in faces_of(ret["verts"]):
        f.material_index = 1
    for k in range(5):
        c = Vector((rng.uniform(-0.7, 0.7) * s, rng.uniform(-0.4, 0.4) * s, s * 0.03))
        ret = bmesh.ops.create_cone(bm, cap_ends=True, segments=20, radius1=s * 0.22, radius2=s * 0.22, depth=s * 0.015,
                                    matrix=Matrix.Translation(c))
        for f in faces_of(ret["verts"]):
            f.material_index = 0
    add_sphere(bm, (0, 0, s * 0.12), s * 0.12, 2, 12, 8, scale=(1, 1, 0.7))
    return _obj("part_lilypads", bm, [mats["leaf"], mats["water"], mats["hang"]["flower"]], coll, loc, rot)


def part_books(coll, mats, loc, s, rng, rot=0.0):
    bm = bmesh.new()
    z = 0
    for k in range(4):
        h = s * rng.uniform(0.12, 0.2)
        m = Matrix.Translation((rng.uniform(-0.05, 0.05) * s, 0, z + h / 2)) @ Matrix.Rotation(rng.uniform(-0.3, 0.3), 4, "Z") @ \
            Matrix.Diagonal((s * 0.8, s * 0.55, h, 1))
        ret = bmesh.ops.create_cube(bm, size=1.0, matrix=m)
        for f in faces_of(ret["verts"]):
            f.material_index = k % 3
        z += h
    return _obj("part_books", bm, [mats["accent"], mats["wood"], mats["white"]], coll, loc, rot, smooth=False)


def part_teacup(coll, mats, loc, s, rng, rot=0.0):
    bm = bmesh.new()
    rings = [(s * (0.2 + 0.25 * (t ** 0.6)), s * (0.05 + 0.45 * t)) for t in [k / 12 for k in range(13)]]
    lathe(bm, rings, 32, 0, cap_top=False)
    add_cyl(bm, (0, 0, 0), (0, 0, s * 0.04), s * 0.6, 32, 0)
    add_tube(bm, [(s * 0.4, 0, s * 0.4), (s * 0.62, 0, s * 0.35), (s * 0.6, 0, s * 0.18), (s * 0.38, 0, s * 0.15)], s * 0.04, 6, 1)
    ob = _obj("part_teacup", bm, [mats["white"], mats["brass"]], coll, loc, rot)
    sol = ob.modifiers.new("thick", "SOLIDIFY")
    sol.thickness = s * 0.03
    return ob


def part_anchor(coll, mats, loc, s, rng, rot=0.0):
    bm = bmesh.new()
    add_cyl(bm, (0, 0, s * 0.15), (0, 0, s * 1.2), s * 0.05, 10, 0)
    _ring(bm, s * 0.13, s * 1.33, s * 0.035, 0, tilt=Matrix.Rotation(math.pi / 2, 3, "X"))
    add_cyl(bm, (-s * 0.3, 0, s * 1.0), (s * 0.3, 0, s * 1.0), s * 0.04, 8, 0)
    arc = [(s * 0.5 * math.sin(a), 0, s * 0.5 - s * 0.5 * math.cos(a) * 0.8) for a in [(-1 + 2 * k / 16) * math.pi * 0.42 for k in range(17)]]
    add_tube(bm, arc, s * 0.05, 8, 0)
    for side in (-1, 1):
        ret = bmesh.ops.create_cone(bm, cap_ends=True, segments=4, radius1=s * 0.12, radius2=0, depth=s * 0.22,
                                    matrix=Matrix.Translation(arc[0 if side < 0 else -1]) @ Matrix.Rotation(side * 0.6, 4, "Y"))
        for f in faces_of(ret["verts"]):
            f.material_index = 0
    return _obj("part_anchor", bm, [mats["dark"]], coll, loc, rot)


def part_shells(coll, mats, loc, s, rng, rot=0.0):
    bm = bmesh.new()
    for k in range(3):
        c = Vector(((k - 1) * s * 0.6, rng.uniform(-0.2, 0.2) * s, 0))
        n = 60
        for q in range(n):
            t = q / n
            rr = s * 0.3 * (1 - t) ** 1.2
            a = t * 3.5 * math.tau
            p = c + Vector((rr * math.cos(a), rr * math.sin(a), s * 0.5 * t + rr * 0.6))
            add_sphere(bm, p, rr * 0.55 + s * 0.01, 0, 8, 6)
    return _obj("part_shells", bm, [mats["white"]], coll, loc, rot)


def part_violin(coll, mats, loc, s, rng, rot=0.0):
    bm = bmesh.new()
    add_sphere(bm, (0, 0, s * 0.45), s * 0.3, 0, 20, 10, scale=(1.0, 0.3, 1.0))
    add_sphere(bm, (0, 0, s * 0.85), s * 0.23, 0, 20, 10, scale=(1.0, 0.3, 1.0))
    add_cyl(bm, (0, 0, s * 0.95), (0, 0, s * 1.55), s * 0.04, 8, 1)
    pts = [(s * 0.08 * math.cos(a), 0, s * 1.6 + s * 0.08 * math.sin(a)) for a in [k / 12 * math.tau * 1.2 for k in range(13)]]
    add_tube(bm, pts, s * 0.025, 6, 1)
    for x in (-0.03, -0.01, 0.01, 0.03):
        add_cyl(bm, (x * s, -s * 0.1, s * 0.3), (x * s, -s * 0.05, s * 1.5), 0.0006, 4, 2)
    ob = _obj("part_violin", bm, [mats["wood"], mats["dark"], mats["thread"]], coll, loc, rot)
    ob.rotation_euler.y = 0.3
    return ob


def part_hourglass(coll, mats, loc, s, rng, rot=0.0):
    bm = bmesh.new()
    rings = [(s * (0.05 + 0.3 * abs(math.sin(math.pi * t - math.pi / 2)) ** 0.7), s * (0.1 + 0.9 * t)) for t in [k / 20 for k in range(21)]]
    lathe(bm, rings, 24, 0)
    for z in (0.04, 1.04):
        add_cyl(bm, (0, 0, s * (z - 0.04)), (0, 0, s * (z + 0.04)), s * 0.42, 24, 1)
    for k in range(3):
        a = k / 3 * math.tau
        add_cyl(bm, (s * 0.36 * math.cos(a), s * 0.36 * math.sin(a), 0), (s * 0.36 * math.cos(a), s * 0.36 * math.sin(a), s * 1.05), s * 0.025, 6, 1)
    ret = bmesh.ops.create_cone(bm, cap_ends=True, segments=16, radius1=s * 0.22, radius2=0, depth=s * 0.2,
                                matrix=Matrix.Translation((0, 0, s * 0.2)))
    for f in faces_of(ret["verts"]):
        f.material_index = 2
    return _obj("part_hourglass", bm, [mats["water"], mats["wood"], mats["accent"]], coll, loc, rot)


def part_key(coll, mats, loc, s, rng, rot=0.0):
    bm = bmesh.new()
    _ring(bm, s * 0.25, s * 0.06, s * 0.05, 0)
    add_cyl(bm, (s * 0.28, 0, s * 0.06), (s * 1.2, 0, s * 0.06), s * 0.05, 8, 0)
    for k, w in enumerate((0.18, 0.12, 0.2)):
        m = Matrix.Translation((s * (0.95 + 0.1 * k), -s * w / 2 - s * 0.04, s * 0.06)) @ Matrix.Diagonal((s * 0.07, s * w, s * 0.07, 1))
        ret = bmesh.ops.create_cube(bm, size=1.0, matrix=m)
        for f in faces_of(ret["verts"]):
            f.material_index = 0
    return _obj("part_key", bm, [mats["brass"]], coll, loc, rot)


def part_crystals(coll, mats, loc, s, rng, rot=0.0):
    bm = bmesh.new()
    for k in range(9):
        h = s * rng.uniform(0.5, 1.3)
        r_ = s * rng.uniform(0.07, 0.14)
        tilt = Matrix.Rotation(rng.uniform(-0.5, 0.5), 4, "X") @ Matrix.Rotation(rng.uniform(-0.5, 0.5), 4, "Y")
        base = Matrix.Translation((rng.uniform(-0.25, 0.25) * s, rng.uniform(-0.2, 0.2) * s, 0)) @ tilt
        ret = bmesh.ops.create_cone(bm, cap_ends=True, segments=6, radius1=r_, radius2=r_, depth=h,
                                    matrix=base @ Matrix.Translation((0, 0, h / 2)))
        ret2 = bmesh.ops.create_cone(bm, cap_ends=True, segments=6, radius1=r_, radius2=0, depth=r_ * 2.5,
                                     matrix=base @ Matrix.Translation((0, 0, h + r_ * 1.25)))
        for f in faces_of(ret["verts"] + ret2["verts"]):
            f.material_index = 0
    return _obj("part_crystals", bm, [mats["hang"]["shard"]], coll, loc, rot, smooth=False)


def part_lighthouse(coll, mats, loc, s, rng, rot=0.0):
    bm = bmesh.new()
    n = 5
    for k in range(n):
        z0_, z1_ = s * 1.2 * k / n, s * 1.2 * (k + 1) / n
        r0, r1 = s * (0.3 - 0.12 * k / n), s * (0.3 - 0.12 * (k + 1) / n)
        ret = bmesh.ops.create_cone(bm, cap_ends=True, segments=20, radius1=r0, radius2=r1, depth=z1_ - z0_,
                                    matrix=Matrix.Translation((0, 0, (z0_ + z1_) / 2)))
        for f in faces_of(ret["verts"]):
            f.material_index = k % 2
    add_cyl(bm, (0, 0, s * 1.2), (0, 0, s * 1.4), s * 0.14, 16, 2)
    ret = bmesh.ops.create_cone(bm, cap_ends=True, segments=16, radius1=s * 0.2, radius2=0, depth=s * 0.2,
                                matrix=Matrix.Translation((0, 0, s * 1.5)))
    for f in faces_of(ret["verts"]):
        f.material_index = 1
    return _obj("part_lighthouse", bm, [mats["white"], mats["accent"], mats["glow"]], coll, loc, rot)


def part_fountain(coll, mats, loc, s, rng, rot=0.0):
    bm = bmesh.new()
    rings = [(s * 0.7, 0), (s * 0.75, s * 0.2), (s * 0.65, s * 0.2), (s * 0.6, s * 0.08)]
    lathe(bm, rings, 32, 0)
    add_cyl(bm, (0, 0, 0), (0, 0, s * 0.7), s * 0.08, 12, 0)
    add_cyl(bm, (0, 0, s * 0.7), (0, 0, s * 0.75), s * 0.3, 24, 0)
    ret = bmesh.ops.create_cone(bm, cap_ends=True, segments=32, radius1=s * 0.62, radius2=s * 0.62, depth=s * 0.02,
                                matrix=Matrix.Translation((0, 0, s * 0.15)))
    for f in faces_of(ret["verts"]):
        f.material_index = 1
    for k in range(10):
        a = k / 10 * math.tau
        pts = [(s * 0.3 * u * math.cos(a), s * 0.3 * u * math.sin(a), s * 0.75 + s * 0.35 * math.sin(math.pi * u) - s * 0.5 * u * u) for u in [q / 8 for q in range(9)]]
        add_tube(bm, pts, s * 0.015, 5, 1)
    return _obj("part_fountain", bm, [mats["stone"], mats["water"]], coll, loc, rot)


# ---------------- inside (in a cage or a globe)
def part_inside_bird(coll, mats, info, s, rng):
    rad, z = info["radius_at"](0.35)
    bm = bmesh.new()
    add_cyl(bm, (-rad * 0.8, 0, z), (rad * 0.8, 0, z), s * 0.03, 8, 1)
    ob = new_mesh_object("part_inside_perch", bm, [mats["brass"], mats["wood"]], coll)
    motif_bird(coll, mats, (0, 0, z), 0.0, s * 0.9, rng, 9)
    return ob


def part_inside_candle(coll, mats, info, s, rng):
    rad, z = info["radius_at"](0.05)
    return motif_candle(coll, mats, (0, 0, z), s * 1.2, 9)


# ---------------- extra hanging minis
def _mini_heart(bm, s, rng, mi):
    _extrude_outline(bm, [(x, z - s * 0.6) for x, z in _heart_pts(s * 0.5)], s * 0.2, mi)
    return 0.0


def _mini_note(bm, s, rng, mi):
    add_sphere(bm, (0, 0, -s * 0.9), s * 0.25, mi, 10, 6, scale=(1.3, 0.5, 0.9))
    add_cyl(bm, (s * 0.28, 0, -s * 0.9), (s * 0.28, 0, -s * 0.1), s * 0.05, 6, mi)
    return 0.0


def _mini_feather(bm, s, rng, mi):
    for k in range(10):
        z = -s * (0.1 + 1.2 * k / 9)
        w = s * 0.25 * math.sin(math.pi * k / 9) + s * 0.04
        for side in (-1, 1):
            add_sphere(bm, (side * w * 0.6, 0, z), w * 0.6, mi, 6, 4, scale=(1.0, 0.12, 0.35))
    return 0.0


def _mini_moon(bm, s, rng, mi):
    pts = [(s * 0.5 * math.cos(a), s * 0.5 * math.sin(a) - s * 0.6) for a in [(-0.5 + k / 23) * math.pi for k in range(24)]]
    pts += [(s * 0.3 * math.cos(a) - s * 0.15, s * 0.42 * math.sin(a) - s * 0.6) for a in [(0.5 - k / 23) * math.pi for k in range(24)]]
    _extrude_outline(bm, pts[:-1], s * 0.15, mi)
    return 0.0


def _mini_prism(bm, s, rng, mi):
    ret = bmesh.ops.create_cone(bm, cap_ends=True, segments=6, radius1=s * 0.25, radius2=s * 0.25, depth=s * 0.8,
                                matrix=Matrix.Translation((0, 0, -s * 0.6)))
    ret2 = bmesh.ops.create_cone(bm, cap_ends=True, segments=6, radius1=s * 0.25, radius2=0, depth=s * 0.4,
                                 matrix=Matrix.Translation((0, 0, -s * 1.2)) @ Matrix.Rotation(math.pi, 4, "X"))
    for f in faces_of(ret["verts"] + ret2["verts"]):
        f.material_index = mi
    return s * 0.2


def _mini_key(bm, s, rng, mi):
    _ring(bm, s * 0.2, -s * 0.25, s * 0.05, mi, tilt=Matrix.Rotation(math.pi / 2, 3, "X"))
    add_cyl(bm, (0, 0, -s * 0.45), (0, 0, -s * 1.3), s * 0.05, 6, mi)
    for k in range(2):
        add_cyl(bm, (0, 0, -s * (1.1 + 0.15 * k)), (s * 0.2, 0, -s * (1.1 + 0.15 * k)), s * 0.05, 6, mi)
    return 0.0


MINI.update({"heart": _mini_heart, "note": _mini_note, "feather": _mini_feather, "moon": _mini_moon,
             "prism": _mini_prism, "key": _mini_key})


# ---------------- new bodies
def body_lantern_box(coll, mats, r, rng, z0, W, H):
    """A hexagonal lantern: metal frame, glass panes, a roof and a ring (lanterns on chains)."""
    f = profile_fn(r)
    pend = r.get("mount") == "pendant"
    zb = z0 + (0.0 if pend else H * 0.15)
    if not pend:
        stem(coll, mats, z0, zb, W * 0.2)
    h = H * 0.55
    n = 6
    rings = []
    for k in range(9):
        t = k / 8
        rings.append((W / 2 * (0.55 + 0.35 * f(t)) * (0.85 + 0.15 * math.sin(math.pi * t)), zb + t * h))
    frame = bmesh.new()
    for j in range(n):
        a = j / n * math.tau
        add_tube(frame, [(rr * math.cos(a), rr * math.sin(a), z) for rr, z in rings], 0.0035, 6, 0)
    for k in (0, 4, 8):
        rr, z = rings[k]
        add_tube(frame, [(rr * math.cos(j / n * math.tau), rr * math.sin(j / n * math.tau), z) for j in range(n)], 0.004, 6, 0, closed=True)
    roof_r = rings[-1][0] * 1.25
    ret = bmesh.ops.create_cone(frame, cap_ends=True, segments=n, radius1=roof_r, radius2=roof_r * 0.15, depth=H * 0.14,
                                matrix=Matrix.Translation((0, 0, rings[-1][1] + H * 0.07)))
    for fc in faces_of(ret["verts"]):
        fc.material_index = 0
    top = rings[-1][1] + H * 0.14
    _ring(frame, 0.02, top + 0.02, 0.004, 0, tilt=Matrix.Rotation(math.pi / 2, 3, "X"))
    add_cyl(frame, (0, 0, zb - 0.01), (0, 0, zb + 0.004), rings[0][0] * 1.08, n, 0)
    metal = make_material("som_lantern_metal", _mix3(r["palette"]["plinth"], (0.2, 0.17, 0.14), 0.4), metallic=0.8, rough=0.35)
    new_mesh_object("body", frame, [metal], coll, smooth=False)
    glass = bmesh.new()
    lathe(glass, [(rr * 0.97, z) for rr, z in rings], n, 0)
    new_mesh_object("panes", glass, [make_material("som_panes", r["palette"]["body"], rough=0.15, transmission=0.85,
                                                   emission=r.get("light_srgb", [1, .8, .6]), emit_strength=0.35)], coll, smooth=False)
    bm = bmesh.new()
    add_sphere(bm, (0, 0, zb + h * 0.4), W * 0.07, 0)
    new_mesh_object("bulb", bm, [mats["glow"]], coll)
    attach = ring_attach(rng, r["hang_count"], rings[0][0] * 1.08, zb - 0.01, 0.05)
    return {"top": Vector((0, 0, top + 0.04)), "rim": (roof_r * 0.8, rings[-1][1]), "attach": attach,
            "light": Vector((0, 0, zb + h * 0.4)), "height": top + 0.04, "radius_at": _radius_at(rings),
            "max_len": max(0.03, zb - z0 - 0.03) if not pend else 9}


def body_armillary(coll, mats, r, rng, z0, W, H):
    """Rings around a glowing sphere on a turned column (armillary sphere, gyroscope clock)."""
    f = profile_fn(r)
    col_h = H * 0.35
    bm = bmesh.new()
    prof = [(W * (0.12 + 0.1 * f(t)) * (1.4 if t < 0.1 else 1), z0 + col_h * t) for t in [k / 10 for k in range(11)]]
    lathe(bm, prof, 24, 1)
    c = z0 + col_h + W * 0.45
    R = W * 0.45
    _ring(bm, R, c, 0.005, 0)
    _ring(bm, R, c, 0.005, 0, tilt=Matrix.Rotation(math.pi / 2, 3, "X"))
    _ring(bm, R * 0.92, c, 0.004, 0, tilt=Matrix.Rotation(math.radians(66), 3, "Y"))
    _ring(bm, R * 0.85, c, 0.004, 0, tilt=Matrix.Rotation(math.radians(-40), 3, "X") @ Matrix.Rotation(0.6, 3, "Z"))
    add_cyl(bm, (0, 0, c - R * 1.05), (0, 0, c + R * 1.15), 0.004, 8, 0)
    add_sphere(bm, (0, 0, c + R * 1.18), 0.012, 0, 12, 8)
    new_mesh_object("body", bm, [mats["brass"], mats["body"]], coll)
    bm2 = bmesh.new()
    add_sphere(bm2, (0, 0, c), R * 0.32, 0, 24, 16)
    new_mesh_object("core", bm2, [mats["glow"]], coll)
    attach = ring_attach(rng, r["hang_count"], R, c, 0.05)
    rings = [(W * 0.15, z0 + col_h * 0.5), (R, c), (R * 0.4, c + R)]
    return {"top": Vector((0, 0, c + R * 1.2)), "rim": (R * 0.7, c + R * 0.7), "attach": attach,
            "light": Vector((0, 0, c)), "height": c + R * 1.2, "radius_at": _radius_at(rings),
            "max_len": max(0.03, c - z0 - 0.06), "outside_light": True}


def body_bell_column(coll, mats, r, rng, z0, W, H):
    """A turned column with tiers of arms; many bells hang from every tier."""
    f = profile_fn(r)
    bm = bmesh.new()
    prof = [(W * (0.06 + 0.12 * f(t)), z0 + H * t) for t in [k / 24 for k in range(25)]]
    lathe(bm, prof, 24, 0)
    tiers = max(3, min(6, int(r.get("tiers", 3)) + 2))
    arms = []
    for k in range(tiers):
        z = z0 + H * (0.35 + 0.6 * k / (tiers - 1))
        L = W * 0.5 * (1 - 0.6 * k / tiers)
        na = 6
        for j in range(na):
            a = j / na * math.tau + k * 0.5
            p = (L * math.cos(a), L * math.sin(a), z)
            add_tube(bm, [(0, 0, z - 0.01), (L * 0.6 * math.cos(a), L * 0.6 * math.sin(a), z + 0.012), p], 0.003, 6, 1)
            arms.append(Vector(p))
    add_sphere(bm, (0, 0, z0 + H + 0.015), 0.018, 1, 12, 8)
    new_mesh_object("body", bm, [mats["body"], mats["brass"]], coll)
    attach = (arms * (r["hang_count"] // len(arms) + 1))[:max(r["hang_count"], len(arms))]
    attach = [a + Vector((rng.uniform(-1, 1), rng.uniform(-1, 1), 0)) * 0.006 for a in attach]
    return {"top": Vector((0, 0, z0 + H + 0.03)), "rim": (W * 0.2, z0 + H), "attach": attach,
            "light": Vector((0, 0, z0 + H * 0.6)), "height": z0 + H + 0.03, "radius_at": _radius_at(prof),
            "max_len": H * 0.3, "outside_light": True}


def body_jellyfish(coll, mats, r, rng, z0, W, H):
    """A translucent bell with long trailing tentacles."""
    f = profile_fn(r)
    pend = r.get("mount") == "pendant"
    zb = z0 + (0.0 if pend else H * 0.55)
    if not pend:
        stem(coll, mats, z0, zb + H * 0.1, W * 0.2)
    rings = []
    for k in range(20):
        t = k / 19
        rings.append((W / 2 * math.cos(t * math.pi / 2) ** 0.7 * (0.85 + 0.15 * f(t)) * (1 + 0.06 * math.sin(t * 20)), zb + H * 0.35 * t))
    bm = bmesh.new()
    lathe(bm, rings, 48, 0, ribs=max(8, r.get("ribs", 10)), rib_amp=0.04, cap_bottom=False)
    ob = new_mesh_object("body", bm, [mats["body"]], coll)
    sol = ob.modifiers.new("thick", "SOLIDIFY")
    sol.thickness = 0.004
    bm2 = bmesh.new()
    for k in range(8):                                        # frilly oral arms
        a = k / 8 * math.tau
        pts = [(W * 0.08 * math.cos(a + u * 2), W * 0.08 * math.sin(a + u * 2), zb - H * 0.3 * u) for u in [q / 12 for q in range(13)]]
        add_tube(bm2, pts, 0.004, 6, 0)
    new_mesh_object("arms", bm2, [mats["hang"]["strand"]], coll)
    bm3 = bmesh.new()
    add_sphere(bm3, (0, 0, zb + H * 0.1), W * 0.09, 0)
    new_mesh_object("bulb", bm3, [mats["glow"]], coll)
    attach = ring_attach(rng, r["hang_count"], rings[0][0] * 0.95, zb, 0.04)
    return {"top": Vector((0, 0, zb + H * 0.35)), "rim": (rings[10][0], rings[10][1]), "attach": attach,
            "light": Vector((0, 0, zb + H * 0.1)), "height": zb + H * 0.35, "radius_at": _radius_at(rings),
            "max_len": max(0.03, zb - z0 - 0.04) if not pend else 9}


BODIES.update({"lantern_box": body_lantern_box, "armillary": body_armillary, "bell_column": body_bell_column,
               "jellyfish": body_jellyfish})
PENDANT_OK.update({"lantern_box", "jellyfish"})

# name -> (function, where it goes, size factor)
PARTS = {
    "crown": (part_crown, "top", 0.22), "finial": (part_finial, "top", 0.2), "star_top": (part_star_top, "top", 0.22),
    "heart": (part_heart, "top", 0.22), "armillary": (part_armillary, "top", 0.25), "windmill": (part_windmill, "top", 0.25),
    "egg": (part_egg, "top", 0.2), "lotus": (part_lotus, "top", 0.3),
    "scroll": (part_scroll, "rim", 0.14), "note": (part_note, "rim", 0.14), "feather": (part_feather, "rim", 0.14),
    "gears": (part_gears, "surface", 0.22), "door": (part_door, "surface", 0.3),
    "bridge": (part_bridge, "ground", 0.25), "fence": (part_fence, "ground", 0.25), "stairs": (part_stairs, "ground", 0.25),
    "rocks": (part_rocks, "ground", 0.25), "lilypads": (part_lilypads, "ground", 0.28), "books": (part_books, "ground", 0.25),
    "teacup": (part_teacup, "ground", 0.25), "anchor": (part_anchor, "ground", 0.25), "shells": (part_shells, "ground", 0.22),
    "violin": (part_violin, "ground", 0.35), "hourglass": (part_hourglass, "ground", 0.3), "key": (part_key, "ground", 0.3),
    "crystals": (part_crystals, "ground", 0.3), "lighthouse": (part_lighthouse, "ground", 0.3),
    "fountain": (part_fountain, "ground", 0.3),
}


def setup_world(scene, r):
    w = scene.world or bpy.data.worlds.new("som_world")
    scene.world = w
    w.use_nodes = True
    nt = w.node_tree
    bg = nt.nodes.get("Background")
    bgc = srgb_to_linear(r["palette"]["background"])
    bg.inputs["Color"].default_value = (*bgc, 1)
    bg.inputs["Strength"].default_value = 1.6
    out = nt.nodes.get("World Output")
    for l in list(out.inputs["Volume"].links):      # no infinite world volume: it hides the background
        nt.links.remove(l)
    w.color = (0.93, 0.93, 0.91)     # Workbench background for the three views


def add_light(coll, name, kind, loc, energy, color, size=0.05, rot=None):
    ld = bpy.data.lights.new(name, kind)
    ld.energy = energy
    ld.color = color
    if kind == "AREA":
        ld.size = size
    else:
        ld.shadow_soft_size = size
    ob = bpy.data.objects.new(name, ld)
    ob.location = loc
    if rot:
        ob.rotation_euler = rot
    coll.objects.link(ob)
    return ob


def look_at(ob, target):
    d = Vector(target) - ob.location
    ob.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()


def dust(coll, mats, rng, radius, zc, n=260):
    bm = bmesh.new()
    for i in range(n):
        p = Vector((rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 1))).normalized()
        p *= radius * rng.random() ** 0.5
        p.z = p.z * 0.8 + zc
        ret = bmesh.ops.create_icosphere(bm, subdivisions=1, radius=rng.uniform(0.0006, 0.0016),
                                         matrix=Matrix.Translation(p))
    m = make_material("som_dust", (1, 0.95, 0.85), emission=(1, 0.92, 0.8), emit_strength=3.0)
    return new_mesh_object("atmo_dust", bm, [m], coll)


def haze_box(coll, r, size, zc):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((0, 0, zc)) @ Matrix.Diagonal((size * 2, size * 2, size * 1.4, 1)))
    m = bpy.data.materials.new("som_haze")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.remove(nt.nodes.get("Principled BSDF"))
    vol = nt.nodes.new("ShaderNodeVolumePrincipled")
    vol.inputs["Density"].default_value = 0.15 + 0.6 * r.get("haze", 0.4)
    vol.inputs["Color"].default_value = (*srgb_to_linear(r["palette"]["background"]), 1)
    nt.links.new(vol.outputs["Volume"], nt.nodes.get("Material Output").inputs["Volume"])
    ob = new_mesh_object("atmo_haze", bm, [m], coll, smooth=False)
    ob.display_type = "BOUNDS"
    return ob



def _bbox(objs):
    lo = Vector((1e9, 1e9, 1e9))
    hi = Vector((-1e9, -1e9, -1e9))
    for ob in objs:
        if ob.type != "MESH":
            continue
        for c in ob.bound_box:
            w = ob.matrix_world @ Vector(c)
            lo = Vector(map(min, lo, w))
            hi = Vector(map(max, hi, w))
    return lo, hi


OLD_NAMES = {"lantern": "lampshade"}


def _sat(c, k=1.3):
    import colorsys
    h, s_, v = colorsys.rgb_to_hsv(*[max(0.0, min(1.0, x)) for x in c[:3]])
    return colorsys.hsv_to_rgb(h, min(1.0, s_ * k), min(0.95, max(0.12, v)))


def paint_body(oc, mats, r, z0):
    """Paint every object that uses the body material with a gradient of colours (bottom -> top).
    The colours are a colour attribute, so they also travel in the GLB to the website."""
    cols = r.get("draw_colours") or r.get("form_colours")
    if not cols:
        return
    cols = [_sat(c) for c in cols]
    body = mats["body"]
    users = [o for o in oc.objects if o.type == "MESH" and any(sl.material == body for sl in o.material_slots)]
    if not users:
        return
    dg = bpy.context.evaluated_depsgraph_get()
    for o in users:                                    # apply modifiers so the colours sit on the final surface
        me = bpy.data.meshes.new_from_object(o.evaluated_get(dg))
        old = o.data
        o.modifiers.clear()
        o.data = me
        if old.users == 0:
            bpy.data.meshes.remove(old)
    zs = []
    for o in users:
        mw = o.matrix_world
        zs += [(mw @ v.co).z for v in o.data.vertices]
    if not zs:
        return
    lo, hi = min(zs), max(zs)
    n = len(cols)
    for o in users:
        mw = o.matrix_world
        attr = o.data.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
        vals = []
        for v in o.data.vertices:
            t = ((mw @ v.co).z - lo) / max(hi - lo, 1e-6) * (n - 1)
            i = min(n - 2, int(t))
            u = t - i
            c = [cols[i][k] * (1 - u) + cols[i + 1][k] * u for k in range(3)]
            vals += [*srgb_to_linear(c), 1.0]
        attr.data.foreach_set("color", vals)
        o.data.color_attributes.active_color = attr
    nt = body.node_tree
    b = nt.nodes.get("Principled BSDF")
    vc = nt.nodes.new("ShaderNodeVertexColor")
    vc.layer_name = "Col"
    nt.links.new(vc.outputs["Color"], b.inputs["Base Color"])
    for name, cap in (("Transmission Weight", 0.25), ("Transmission", 0.25)):
        if name in b.inputs and b.inputs[name].default_value > cap:
            b.inputs[name].default_value = cap
    if "Emission Strength" in b.inputs:
        b.inputs["Emission Strength"].default_value = min(b.inputs["Emission Strength"].default_value, 0.15)
    avg = [sum(c[k] for c in cols) / n for k in range(3)]
    body.diffuse_color = (*srgb_to_linear(avg), 1)


# ---------------------------------------------------------------- SCENE: rebuild the drawing thing by thing
# Every separate thing the drawing reader found is built where it is in the drawing, as big as it is
# there, with its own outline and its own colours. Things that hang on a thread in the drawing hang on
# a thread here (no lamp pole); things that stand on the ground stand on a plinth.
def _new_since(coll, before):
    return [o for o in coll.objects if o.name not in before]


def _fit(objs, cx, zb, cy, w, h, stretch=True):
    """Scale a group of objects (built at the origin) into a box: centre x, bottom z, depth y, width, height."""
    if not objs:
        return
    bpy.context.view_layer.update()
    lo, hi = _bbox(objs)
    bw, bh = max(hi.x - lo.x, 1e-6), max(hi.z - lo.z, 1e-6)
    k = min(h / bh, 1.15 * w / bw)
    sx = max(0.75, min(1.8, w / (bw * k))) if stretch else 1.0   # stretch sideways towards the drawing's width
    for o in objs:
        if o.parent is None:
            o.location = Vector((o.location.x * k * sx, o.location.y * k * sx, o.location.z * k))
            o.scale = Vector((o.scale.x * k * sx, o.scale.y * k * sx, o.scale.z * k))
    bpy.context.view_layer.update()
    lo, hi = _bbox(objs)
    d = Vector((cx - (lo.x + hi.x) / 2, cy - (lo.y + hi.y) / 2, zb - lo.z))
    for o in objs:
        if o.parent is None:
            o.location += d
    bpy.context.view_layer.update()


def _outline_solid(coll, mats, outline, rng):
    """A thing the machine has no model for: its outline from the drawing, as a solid with rounded edges."""
    pts = [(u, v) for u, v in outline]
    area = sum(pts[i][0] * pts[i - 1][1] - pts[i - 1][0] * pts[i][1] for i in range(len(pts)))
    if area < 0:
        pts = pts[::-1]
    bm = bmesh.new()
    try:
        _extrude_outline(bm, pts, 0.45, 0)
    except Exception:
        bm.free()
        bm = bmesh.new()
        add_sphere(bm, (0, 0, 0.5), 0.5, 0, 24, 14)
    bmesh.ops.translate(bm, verts=list(bm.verts), vec=(0, -0.225, 0))
    ob = new_mesh_object("thing_outline", bm, [mats["body"]], coll, smooth=False)
    _bev(ob, 0.06, 4)
    sub = ob.modifiers.new("smooth", "SUBSURF")
    sub.levels = 1
    return ob


def _lathe_solid(coll, mats, profile):
    """A round thing: its outline from the drawing turned on a potter's wheel."""
    bm = bmesh.new()
    n = len(profile)
    rings = [(max(0.02, 0.5 * profile[i]), i / (n - 1)) for i in range(n)]
    lathe(bm, rings, 40, 0)
    return new_mesh_object("thing_turned", bm, [mats["body"]], coll)


# ---------------------------------------------------------------- BRIEF: build a thing from its modelling brief
# (brief.py writes it: bands measured from the drawing + shape, material, colour, ornament from a model that sees)
def _hex(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))


PBR_CACHE = {}


def pbr(kind, colour):
    """A real material for each kind: metals reflect, porcelain is glazed, glass lets light through."""
    key = (kind, colour)
    if key in PBR_CACHE and PBR_CACHE[key].name in bpy.data.materials:
        return PBR_CACHE[key]
    c = _hex(colour)
    m = bpy.data.materials.new(f"som_pbr_{kind}")
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes.get("Principled BSDF")

    def setc(col):
        b.inputs["Base Color"].default_value = (*srgb_to_linear(col), 1)
        m.diffuse_color = (*srgb_to_linear(col), 1)

    def bump(scale=60.0, strength=0.08, detail=6.0):
        n = nt.nodes.new("ShaderNodeTexNoise")
        n.inputs["Scale"].default_value = scale
        n.inputs["Detail"].default_value = detail
        bp = nt.nodes.new("ShaderNodeBump")
        bp.inputs["Strength"].default_value = strength
        nt.links.new(n.outputs["Fac"], bp.inputs["Height"])
        nt.links.new(bp.outputs["Normal"], b.inputs["Normal"])

    metals = {"gold": (1.0, 0.78, 0.36), "brass": (0.9, 0.7, 0.38), "silver": (0.93, 0.93, 0.95),
              "bronze": (0.72, 0.45, 0.25)}
    if kind in metals:
        base = _mix3(metals[kind], c, 0.25)
        setc(base)
        b.inputs["Metallic"].default_value = 1.0
        b.inputs["Roughness"].default_value = 0.2 if kind != "bronze" else 0.35
        bump(120, 0.04)
    elif kind in ("porcelain", "ceramic", "enamel", "lacquer", "plastic", "wax"):
        setc(c)
        b.inputs["Roughness"].default_value = {"porcelain": 0.18, "ceramic": 0.3, "enamel": 0.15,
                                               "lacquer": 0.12, "plastic": 0.25, "wax": 0.45}[kind]
        _set_input(b, ["Coat Weight", "Clearcoat"], 0.9 if kind in ("porcelain", "enamel", "lacquer") else 0.3)
        _set_input(b, ["Coat Roughness", "Clearcoat Roughness"], 0.04)
        _set_input(b, ["Subsurface Weight", "Subsurface"], 0.12 if kind in ("porcelain", "wax") else 0.0)
    elif kind in ("glass", "crystal", "water"):
        setc(_mix3(c, (1, 1, 1), 0.6))
        b.inputs["Roughness"].default_value = 0.02
        _set_input(b, ["Transmission Weight", "Transmission"], 1.0)
        _set_input(b, ["IOR"], 1.52 if kind != "water" else 1.33)
        m.diffuse_color = (*srgb_to_linear(c), 0.4)
    elif kind in ("wood",):
        setc(c)
        w = nt.nodes.new("ShaderNodeTexWave")
        w.inputs["Scale"].default_value = 6.0
        w.inputs["Distortion"].default_value = 6.0
        bp = nt.nodes.new("ShaderNodeBump")
        bp.inputs["Strength"].default_value = 0.12
        nt.links.new(w.outputs["Fac"], bp.inputs["Height"])
        nt.links.new(bp.outputs["Normal"], b.inputs["Normal"])
        b.inputs["Roughness"].default_value = 0.45
        _set_input(b, ["Coat Weight", "Clearcoat"], 0.3)
    elif kind in ("marble", "stone"):
        setc(c)
        b.inputs["Roughness"].default_value = 0.2 if kind == "marble" else 0.7
        _set_input(b, ["Coat Weight", "Clearcoat"], 0.5 if kind == "marble" else 0.0)
        bump(8, 0.05, 12)
    elif kind in ("fabric", "feather"):
        setc(c)
        b.inputs["Roughness"].default_value = 0.85
        _set_input(b, ["Sheen Weight", "Sheen"], 0.8)
    elif kind == "leather":
        setc(c)
        b.inputs["Roughness"].default_value = 0.5
        bump(200, 0.15)
    elif kind in ("leaf", "petal", "paper"):
        setc(c)
        b.inputs["Roughness"].default_value = 0.5 if kind != "paper" else 0.8
        _set_input(b, ["Subsurface Weight", "Subsurface"], 0.25 if kind != "paper" else 0.05)
    else:
        setc(c)
        b.inputs["Roughness"].default_value = 0.4
    m.metallic = b.inputs["Metallic"].default_value
    m.roughness = b.inputs["Roughness"].default_value
    PBR_CACHE[key] = m
    return m


def _band_rings(band, aspect_scale=1.0):
    prof = band["profile"]
    n = len(prof)
    z0, z1 = band["z0"], band["z1"]
    return [(max(0.004, prof[i]) * aspect_scale, z0 + (z1 - z0) * i / max(1, n - 1)) for i in range(n)]


def _paint_material(colour, kind, crop, band):
    """A painted band: the drawn picture of that band on the front (only for painted ornament)."""
    m = pbr(kind, colour).copy()
    m.name = "som_pbr_painted"
    nt = m.node_tree
    b = nt.nodes.get("Principled BSDF")
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(crop, check_existing=True)
    tex.extension = "EXTEND"
    nt.links.new(tex.outputs["Color"], b.inputs["Base Color"])
    return m


def _front_uv(ob, crop_size, brief):
    """UV = where each point is in the drawn crop (front projection), only used by painted bands."""
    me = ob.data
    uv = me.uv_layers.new(name="UVMap")
    asp = brief["aspect"]
    bx0, bx1, by0, by1 = brief.get("crop_box") or (0, 1, 0, 1)
    for loop in me.loops:
        v = me.vertices[loop.vertex_index].co
        u = bx0 + (0.5 + v.x / max(asp, 1e-6)) * (bx1 - bx0)
        yb = by1 - v.z * (by1 - by0)                 # image row (from the top) of this height
        uv.data[loop.index].uv = (u, 1.0 - yb)


def build_band(coll, band, brief, crop, rng):
    shape, kind, detail = band["shape"], band["material"], band["detail"]
    mat = pbr(kind, band["colour"])
    if detail == "painted" and crop and os.path.exists(crop):
        mat = _paint_material(band["colour"], kind, crop, band)
    if shape in ("box", "panel", "arch", "frame"):       # flat-sided things: a calm outline
        p = list(band["profile"])
        for _ in range(3):
            p = [(p[max(0, i - 1)] + 2 * p[i] + p[min(len(p) - 1, i + 1)]) / 4 for i in range(len(p))]
        band = dict(band, profile=p)
    rings = _band_rings(band)
    z0, z1 = band["z0"], band["z1"]
    h = z1 - z0
    wmax = max(r for r, _ in rings)
    cx = band.get("centre_x", 0.0)
    depth = band.get("depth", 1.0)
    bm = bmesh.new()
    smooth, bevel = True, 0.0
    if shape == "turned":
        ribs, amp = (24, 0.035) if detail == "ribbed" else (16, -0.045) if detail == "fluted" else (0, 0.0)
        segs = 8 if detail == "faceted" else 96
        lathe(bm, rings, segs, 0, ribs=ribs, rib_amp=amp)
        smooth = detail != "faceted"
    elif shape in ("box", "panel", "arch", "frame"):
        d = depth if shape == "box" else 0.12
        if shape == "box":                      # a square section that follows the drawn outline row by row
            lathe(bm, [(r * math.sqrt(2), z) for r, z in rings], 4, 0)
            bmesh.ops.rotate(bm, verts=list(bm.verts), cent=(0, 0, 0), matrix=Matrix.Rotation(math.pi / 4, 3, "Z"))
            for v in bm.verts:
                v.co.y *= d
        else:
            pts = [(-wmax, z0), (wmax, z0), (wmax, z1 - (wmax if shape == "arch" else 0))]
            if shape == "arch":
                pts += [(wmax * math.cos(a), z1 - wmax + wmax * math.sin(a)) for a in
                        [k / 16 * math.pi for k in range(1, 16)]]
            pts += [(-wmax, z1 - (wmax if shape == "arch" else 0))]
            _extrude_outline(bm, pts, wmax * 2 * d, 0)
            bmesh.ops.translate(bm, verts=list(bm.verts), vec=(0, -wmax * d, 0))
        smooth, bevel = False, min(0.012, wmax * 0.06, h * 0.2)
    elif shape in ("sphere", "dome"):
        vs = add_sphere(bm, (0, 0, 0), 1.0, 0, 48, 24)
        for v in vs:
            if shape == "dome" and v.co.z < 0:
                v.co.z = 0
            v.co.x *= wmax
            v.co.y *= wmax * depth
            v.co.z = z0 + (v.co.z if shape == "dome" else (v.co.z + 1) / 2) * h
    elif shape in ("disc", "cylinder"):            # round: follow the drawn outline, keep crisp rims
        ribs, amp = (24, 0.035) if detail == "ribbed" else (16, -0.045) if detail == "fluted" else (0, 0.0)
        lathe(bm, rings, 96, 0, ribs=ribs, rib_amp=amp)
        bevel = min(0.006, h * 0.15)
    elif shape == "ring":
        _ring(bm, wmax * 0.85, (z0 + z1) / 2, max(0.004, h / 2), 0, n=96)
    elif shape == "cone":
        ret = bmesh.ops.create_cone(bm, cap_ends=True, segments=64, radius1=wmax, radius2=wmax * 0.05, depth=h,
                                    matrix=Matrix.Translation((0, 0, z0 + h / 2)))
        for f in faces_of(ret["verts"]):
            f.material_index = 0
    elif shape == "cage":
        n = 16
        for k in range(n):
            a = k / n * math.tau
            add_tube(bm, [(r * math.cos(a), r * math.sin(a), z) for r, z in rings[::2]], max(0.002, wmax * 0.012), 6, 0)
        for r, z in (rings[0], rings[len(rings) // 2], rings[-1]):
            _ring(bm, r, z, max(0.003, wmax * 0.02), 0)
    else:
        lathe(bm, rings, 64, 0)
    if shape not in ("box", "panel", "arch", "frame", "sphere", "dome") and depth < 0.95:
        for v in bm.verts:
            v.co.y *= depth
    bmesh.ops.translate(bm, verts=list(bm.verts), vec=(cx, 0, 0))
    ob = new_mesh_object(f"band_{band['band']}_{shape}", bm, [mat], coll, smooth=smooth)
    if bevel:
        bv = ob.modifiers.new("bevel", "BEVEL")
        bv.width = bevel
        bv.segments = 3
        bv.limit_method = "ANGLE"
    if detail == "carved":
        sub = ob.modifiers.new("sub", "SUBSURF")
        sub.levels = 2
        sub.render_levels = 2
        tx = bpy.data.textures.new("som_carve", "CLOUDS")
        tx.noise_scale = 0.03
        dp = ob.modifiers.new("carve", "DISPLACE")
        dp.texture = tx
        dp.strength = wmax * 0.05
        dp.mid_level = 0.5
    if detail == "painted":
        _front_uv(ob, None, brief)
    # edges and ornament bands
    ed = bmesh.new()
    gold = pbr("gold", "#d8b060")
    if detail in ("gilded_edges", "beaded", "carved", "painted"):
        for r, z in (rings[0], rings[-1]):
            if detail == "beaded":
                nb = max(12, int(r * 2 * math.pi / 0.012))
                for k in range(nb):
                    a = k / nb * math.tau
                    add_sphere(ed, (cx + r * 1.02 * math.cos(a), r * 1.02 * math.sin(a) * depth, z),
                               max(0.003, min(0.008, h * 0.06)), 0, 8, 6)
            elif r > 0.01:
                tube = max(0.003, min(0.01, h * 0.05))
                pts = [(cx + r * 1.01 * math.cos(a), r * 1.01 * math.sin(a) * depth, z)
                       for a in [j / 96 * math.tau for j in range(96)]]
                if shape in ("box", "panel", "arch", "frame"):
                    w2, d2 = r, r * (depth if shape == "box" else 0.12)
                    pts = [(cx - w2, -d2, z), (cx + w2, -d2, z), (cx + w2, d2, z), (cx - w2, d2, z)]
                add_tube(ed, pts, tube, 8, 0, closed=True)
    if detail == "studded":
        for r, z in rings[2::max(3, len(rings) // 5)]:
            for k in range(12):
                a = k / 12 * math.tau
                add_sphere(ed, (cx + r * 1.01 * math.cos(a), r * 1.01 * math.sin(a) * depth, z), 0.006, 0, 8, 6)
    if len(ed.verts):
        new_mesh_object(f"band_{band['band']}_trim", ed, [gold], coll)
    else:
        ed.free()
    return ob


def _rose(bm, s, rng, mi_petal, mi_leaf):
    """A rose: rings of cupped petals around a bud, two leaves."""
    for ring, (n, rad, tilt, sc) in enumerate(((5, 0.55, 0.9, 0.42), (4, 0.33, 0.6, 0.36), (3, 0.14, 0.25, 0.3))):
        for k in range(n):
            a = k / n * math.tau + ring * 0.6 + rng.uniform(-0.2, 0.2)
            vs = add_sphere(bm, (0, 0, 0), s * sc, mi_petal, 12, 8, scale=(1.0, 0.35, 0.85))
            m = (Matrix.Translation((s * rad * math.cos(a), s * rad * math.sin(a), s * 0.15 * ring)) @
                 Matrix.Rotation(a + math.pi / 2, 4, "Z") @ Matrix.Rotation(tilt, 4, "X"))
            for v in vs:
                v.co = m @ v.co
    add_sphere(bm, (0, 0, s * 0.35), s * 0.16, mi_petal, 10, 8)
    for side in (-1, 1):
        vs = add_sphere(bm, (0, 0, 0), s * 0.5, mi_leaf, 10, 6, scale=(0.4, 0.08, 1.0))
        m = Matrix.Translation((side * s * 0.75, 0, -s * 0.2)) @ Matrix.Rotation(side * 1.1, 4, "Y")
        for v in vs:
            v.co = m @ v.co


def build_attachment(coll, mats, att, brief, rng, i):
    """One attachment (or a few), placed where the brief says, in its own material."""
    kind, size, count = att["kind"], att["size"], att["count"]
    mat = pbr(att["material"], att["colour"])
    asp = brief["aspect"]
    X, Z = att["x"] * asp, att["z"]
    # how far the body reaches out at that height (front)
    rad, dep = 0.1, 1.0
    for b in brief["bands"]:
        if b["z0"] - 1e-6 <= Z <= b["z1"] + 1e-6:
            prof = b["profile"]
            t = (Z - b["z0"]) / max(b["z1"] - b["z0"], 1e-6)
            rad = prof[min(len(prof) - 1, int(t * (len(prof) - 1)))]
            dep = b.get("depth", 1.0) if b["shape"] in ("box", "turned") else 0.12
    spots = []
    if att["side"] == "around":
        for k in range(count):
            a = -math.pi / 2 + k / count * math.tau
            spots.append(((rad + size * 0.25) * math.cos(a), (rad + size * 0.25) * math.sin(a) * dep, Z, a))
    else:
        xs = [X] if att["side"] == "front" else [X, -X]
        for k in range(count):
            for x in xs:
                jx = (k - (count - 1) / 2) * size * 0.8 if count > 1 else 0.0
                jz = rng.uniform(-0.4, 0.4) * size if count > 2 else 0.0
                y = -max(0.0, (rad ** 2 - min(rad, abs(x + jx)) ** 2)) ** 0.5 * dep - size * 0.15
                spots.append((x + jx, y, Z + jz, -math.pi / 2))
    leaf = pbr("leaf", "#4f7a3c")
    out = []
    for j, (x, y, z, a) in enumerate(spots[:24]):
        before = {o.name for o in coll.objects}
        s = 0.1
        o = Vector((0, 0, 0))
        if kind in ("flower", "rose"):
            bm = bmesh.new()
            _rose(bm, s, rng, 0, 1)
            new_mesh_object(f"att_{i}_{j}_rose", bm, [mat, leaf], coll)
        elif kind in ("leaf", "leaves"):
            bm = bmesh.new()
            for k in range(3):
                vs = add_sphere(bm, (0, 0, 0), s, 0, 12, 8, scale=(0.38, 0.07, 1.0))
                m = Matrix.Rotation((k - 1) * 0.6, 4, "Y") @ Matrix.Translation((0, 0, s))
                for v in vs:
                    v.co = m @ v.co
            new_mesh_object(f"att_{i}_{j}_leaves", bm, [mat], coll)
        elif kind in ("ball", "drop"):
            bm = bmesh.new()
            vs = add_sphere(bm, (0, 0, s), s, 0, 32, 20)
            if kind == "drop":
                for v in vs:
                    if v.co.z > s:
                        k = (v.co.z - s) / s
                        v.co.x *= 1 - 0.8 * k
                        v.co.y *= 1 - 0.8 * k
                        v.co.z = s + (v.co.z - s) * 1.8
            new_mesh_object(f"att_{i}_{j}_{kind}", bm, [mat], coll)
        elif kind == "handle":
            bm = bmesh.new()
            pts = [(0, -s * 0.6 * math.sin(u), s * math.cos(u)) for u in [k / 24 * math.pi for k in range(25)]]
            add_tube(bm, pts, s * 0.08, 10, 0)
            new_mesh_object(f"att_{i}_{j}_handle", bm, [mat], coll)
        elif kind in ("clock_face", "medallion"):
            if kind == "clock_face":
                motif_clock(coll, mats, o, 0.0, s)
            else:
                bm = bmesh.new()
                ret = bmesh.ops.create_cone(bm, cap_ends=True, segments=64, radius1=s, radius2=s, depth=s * 0.12,
                                            matrix=Matrix.Rotation(math.pi / 2, 4, "X"))
                _ring(bm, s, 0, s * 0.08, 0, n=64, tilt=Matrix.Rotation(math.pi / 2, 4, "X"))
                new_mesh_object(f"att_{i}_{j}_medallion", bm, [mat], coll)
        elif kind == "bead_string":
            hanging_item(f"att_{i}_{j}_beads", coll, Vector((0, 0, s * 3)), s * 3, "bead", s * 0.15, mats, rng, strand=True)
        elif kind in ("bell", "star", "crystal") and kind != "crystal":
            bm = bmesh.new()
            element(bm, kind, s, rng, 0)
            new_mesh_object(f"att_{i}_{j}_{kind}", bm, [mat], coll)
        elif kind == "tassel":
            bm = bmesh.new()
            add_sphere(bm, (0, 0, s * 1.6), s * 0.25, 0, 12, 8)
            for k in range(14):
                aa = k / 14 * math.tau
                add_cyl(bm, (s * 0.12 * math.cos(aa), s * 0.12 * math.sin(aa), s * 1.5),
                        (s * 0.3 * math.cos(aa), s * 0.3 * math.sin(aa), 0), s * 0.025, 5, 0)
            new_mesh_object(f"att_{i}_{j}_tassel", bm, [mat], coll)
        elif kind == "spike":
            bm = bmesh.new()
            bmesh.ops.create_cone(bm, cap_ends=True, segments=16, radius1=s * 0.25, radius2=0, depth=s * 2,
                                  matrix=Matrix.Translation((0, 0, s)))
            new_mesh_object(f"att_{i}_{j}_spike", bm, [mat], coll)
        elif kind == "column":
            bm = bmesh.new()
            add_cyl(bm, (0, 0, s * 0.15), (0, 0, s * 1.85), s * 0.18, 32, 0)
            add_cyl(bm, (0, 0, 0), (0, 0, s * 0.15), s * 0.28, 32, 0)
            add_cyl(bm, (0, 0, s * 1.85), (0, 0, s * 2), s * 0.28, 32, 0)
            new_mesh_object(f"att_{i}_{j}_column", bm, [mat], coll)
        elif kind == "wheel":
            bm = bmesh.new()
            _ring(bm, s, s, s * 0.08, 0, n=64, tilt=Matrix.Rotation(math.pi / 2, 4, "X"))
            for k in range(8):
                aa = k / 8 * math.tau
                add_cyl(bm, (0, 0, s), (s * math.cos(aa), 0, s + s * math.sin(aa)), s * 0.04, 6, 0)
            new_mesh_object(f"att_{i}_{j}_wheel", bm, [mat], coll)
        elif kind == "ribbon":
            bm = bmesh.new()
            pts = [(s * math.sin(u * 3) * 0.3, 0, -s * u) for u in [k / 20 * 2 for k in range(21)]]
            add_tube(bm, pts, s * 0.05, 6, 0)
            new_mesh_object(f"att_{i}_{j}_ribbon", bm, [mat], coll)
        elif kind == "window":
            bm = bmesh.new()
            _extrude_outline(bm, [(-s * 0.5, 0), (s * 0.5, 0), (s * 0.5, s), (-s * 0.5, s)], s * 0.05, 0)
            new_mesh_object(f"att_{i}_{j}_window", bm, [mats["glow"]], coll, smooth=False)
        else:
            fn = {"finial": part_finial, "scroll": part_scroll, "shell": part_shells, "feather": part_feather,
                  "heart": part_heart, "crystal": part_crystals, "door": part_door, "key": part_key,
                  "book": part_books, "crown": part_crown}.get(kind)
            if fn:
                fn(coll, mats, o, s, rng, 0.0)
            elif kind == "bird":
                motif_bird(coll, mats, o, 0.0, s, rng, j)
            elif kind == "branch":
                motif_branch(coll, mats, o, s, rng)
            elif kind == "candle":
                motif_candle(coll, mats, o, s, j)
            elif kind == "figure":
                motif_figure(coll, mats, o, s, 0.0, j)
            else:
                bm = bmesh.new()
                add_sphere(bm, (0, 0, s), s, 0, 24, 16)
                new_mesh_object(f"att_{i}_{j}_{kind}", bm, [mat], coll)
        objs = _new_since(coll, before)
        gold_m = pbr("gold", "#d8b060")
        for ob in objs:                         # the brief's material; metal stays gold, lights and dark details stay
            for sl in ob.material_slots:
                nm = sl.material.name if sl.material else ""
                if any(t in nm for t in ("glow", "flame", "moon", "dark", "pbr_")):
                    continue
                sl.material = gold_m if ("brass" in nm or "thread" in nm) else mat
        _fit(objs, x, z - size / 2, y, size * 1.2, size, stretch=False)
        for ob in objs:
            ob.rotation_euler.z += a + math.pi / 2 if att["side"] == "around" else 0.0
        out += objs
    return out


def build_brief(coll, mats, brief, rng, crop=None):
    """The whole thing from its brief, 1 unit tall, standing on z = 0, centred."""
    for band in brief["bands"]:
        build_band(coll, band, brief, crop, rng)
    for i, att in enumerate(brief.get("attachments", [])):
        build_attachment(coll, mats, att, brief, rng, i)


def studio_reflections(scene):
    """Metals and glazes need something to reflect: a soft studio around the object that the
    camera itself does not see (the background stays as it was)."""
    w = scene.world
    nt = w.node_tree
    out = nt.nodes.get("World Output")
    bg = nt.nodes.get("Background")
    if not bg or nt.nodes.get("som_studio"):
        return
    grad = nt.nodes.new("ShaderNodeTexGradient")
    grad.name = "som_studio"
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Generated"], sep.inputs[0])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.05, 0.045, 0.04, 1)
    ramp.color_ramp.elements[1].color = (1.0, 0.96, 0.9, 1)
    nt.links.new(sep.outputs["Z"], ramp.inputs["Fac"])
    studio = nt.nodes.new("ShaderNodeBackground")
    studio.inputs["Strength"].default_value = 1.4
    nt.links.new(ramp.outputs["Color"], studio.inputs["Color"])
    lp = nt.nodes.new("ShaderNodeLightPath")
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Camera Ray"], mix.inputs["Fac"])
    nt.links.new(studio.outputs["Background"], mix.inputs[1])
    nt.links.new(bg.outputs["Background"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])


def recon_material():
    m = bpy.data.materials.get("som_recon")
    if m is None:
        m = bpy.data.materials.new("som_recon")
        m.use_nodes = True
        nt = m.node_tree
        b = nt.nodes.get("Principled BSDF")
        vc = nt.nodes.new("ShaderNodeVertexColor")
        vc.layer_name = "Col"
        nt.links.new(vc.outputs["Color"], b.inputs["Base Color"])
        b.inputs["Roughness"].default_value = 0.38
        _set_input(b, ["Coat Weight", "Clearcoat"], 0.35)
        _set_input(b, ["Coat Roughness", "Clearcoat Roughness"], 0.08)
        at = nt.nodes.new("ShaderNodeAttribute")          # gilded parts: metal (read from the colours)
        at.attribute_name = "Metal"
        nt.links.new(at.outputs["Fac"], b.inputs["Metallic"])
        rr = nt.nodes.new("ShaderNodeMapRange")
        rr.inputs["To Min"].default_value = 0.38
        rr.inputs["To Max"].default_value = 0.22
        nt.links.new(at.outputs["Fac"], rr.inputs["Value"])
        nt.links.new(rr.outputs["Result"], b.inputs["Roughness"])
    return m


def recon_object(coll, npz_path, name="thing_3d"):
    """A thing reconstructed from the drawing (reconstruct.py): its mesh and its colours."""
    import numpy as np
    z = np.load(npz_path)
    V, F, C = z["verts"], z["faces"], z["cols"]
    tex = str(z["texture"]) if "texture" in z.files else None
    if tex and os.path.exists(tex) and "tex_verts" in z.files:     # the baked texture (sharp patterns)
        V, F, C = z["tex_verts"], z["tex_faces"], z["tex_metal_src"]
        UV = z["tex_uvs"]
    else:
        tex, UV = None, None
    me = bpy.data.meshes.new(name)                       # fast: arrays straight into the mesh
    nv, nf = len(V), len(F)
    me.vertices.add(nv)
    me.vertices.foreach_set("co", V.astype(np.float32).ravel())
    me.loops.add(nf * 3)
    me.loops.foreach_set("vertex_index", F.astype(np.int32).ravel())
    me.polygons.add(nf)
    me.polygons.foreach_set("loop_start", np.arange(0, nf * 3, 3, dtype=np.int32))
    try:
        me.polygons.foreach_set("loop_total", np.full(nf, 3, dtype=np.int32))
    except Exception:
        pass                                             # newer Blender works it out from loop_start
    me.update(calc_edges=True)
    me.validate()
    attr = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
    lin = np.where(C <= 0.04045, C / 12.92, ((C + 0.055) / 1.055) ** 2.4)
    attr.data.foreach_set("color", np.hstack([lin, np.ones((len(C), 1))]).astype(np.float32).ravel())
    me.color_attributes.active_color = attr
    mx, mn = C.max(1), C.min(1)
    sat = (mx - mn) / np.maximum(mx, 1e-6)
    metal = ((C[:, 0] >= C[:, 1]) & (C[:, 1] >= C[:, 2]) & (sat > 0.35) & (mx > 0.45)).astype(np.float32)
    ma = me.attributes.new("Metal", "FLOAT", "POINT")
    ma.data.foreach_set("value", metal)
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    mat = recon_material()
    if UV is not None:
        uvl = me.uv_layers.new(name="UVMap")
        vi = np.zeros(len(me.loops), dtype=np.int32)
        me.loops.foreach_get("vertex_index", vi)
        uvl.data.foreach_set("uv", UV[vi].astype(np.float32).ravel())
        mat = recon_material().copy()
        mat.name = "som_recon_tex"
        nt = mat.node_tree
        b = nt.nodes.get("Principled BSDF")
        it = nt.nodes.new("ShaderNodeTexImage")
        it.image = bpy.data.images.load(tex, check_existing=False)
        nt.links.new(it.outputs["Color"], b.inputs["Base Color"])
        mr = tex[:-4] + "_mr.png"                # which parts are metal / glazed / matt (G = roughness, B = metal)
        if os.path.exists(mr):
            im2 = nt.nodes.new("ShaderNodeTexImage")
            im2.image = bpy.data.images.load(mr, check_existing=False)
            im2.image.colorspace_settings.name = "Non-Color"
            sp = nt.nodes.new("ShaderNodeSeparateColor")
            nt.links.new(im2.outputs["Color"], sp.inputs["Color"])
            nt.links.new(sp.outputs["Green"], b.inputs["Roughness"])
            nt.links.new(sp.outputs["Blue"], b.inputs["Metallic"])
            _set_input(b, ["Coat Weight", "Clearcoat"], 0.0)
    me.materials.append(mat)
    ob = bpy.data.objects.new(name, me)
    coll.objects.link(ob)
    return ob


def _make_thing(coll, mats, r, it, rng, i):
    """Build one thing at the origin, return what kind was built."""
    if it.get("glb") and os.path.exists(it["glb"]):          # a finished textured model (Meshy)
        try:
            before_all = set(bpy.data.objects)
            bpy.ops.import_scene.gltf(filepath=it["glb"])
            new = [o for o in bpy.data.objects if o not in before_all]
            for o in new:
                for c in list(o.users_collection):
                    c.objects.unlink(o)
                coll.objects.link(o)
                o.select_set(False)
                if o.type == "MESH":
                    o.name = f"thing_{i}_meshy_{o.name}"[:60]
            if any(o.type == "MESH" for o in new):
                return "generated by Meshy from the drawing", None
        except Exception as e:
            print("the Meshy model could not be imported, using the next best:", e)
    if it.get("brief") and os.path.exists(it["brief"]):
        try:
            import json as _json
            br = _json.load(open(it["brief"], encoding="utf-8"))
            build_brief(coll, mats, br, rng, it.get("crop"))
            return "built from its modelling brief", None
        except Exception as e:
            print("brief build failed, using the library:", e)
    if it.get("mesh") and os.path.exists(it["mesh"]):
        try:
            recon_object(coll, it["mesh"], f"thing_{i}_3d")
            return "reconstructed from the drawing", None
        except Exception as e:
            print("reconstructed mesh failed, using the library:", e)
    kind = it.get("kind") or "generic"
    o = Vector((0, 0, 0))
    s = 0.1
    if kind in BODIES:
        ri = dict(r, profile=it.get("profile") or r.get("profile"),
                  aspect=max(0.4, min(2.5, it["h"] / max(it["w"], 1e-6))),
                  hang_count=min(int(r.get("hang_count", 12)), 14))
        info = BODIES[kind](coll, mats, ri, rng, 0.0, 0.3, 0.3 * ri["aspect"])
        return kind, info
    if kind in PARTS:
        PARTS[kind][0](coll, mats, o, s, rng, 0.0)
    elif kind == "bird":
        motif_bird(coll, mats, o, 0.0, s, rng, i)
    elif kind == "flower":
        motif_flower(coll, mats, o, s, rng, 3)
    elif kind == "branch":
        motif_branch(coll, mats, o, s, rng)
    elif kind == "moon":
        motif_moon(coll, mats, o, s)
    elif kind == "boat":
        motif_boat(coll, mats, o, s, 0.0)
    elif kind == "mountains":
        motif_mountains(coll, mats, o, s, 0.0, rng)
    elif kind == "figure":
        motif_figure(coll, mats, o, s, 0.0, i)
    elif kind == "candle":
        motif_candle(coll, mats, o, s, i)
    elif kind == "clock":
        motif_clock(coll, mats, o, 0.0, s)
    elif kind == "umbrella":
        motif_umbrella(coll, mats, o, s)
    elif kind == "sun":
        motif_sun(coll, mats, o, s)
    elif kind == "mushroom":
        motif_mushrooms(coll, mats, o, s, 0.0, rng)
    elif kind == "trees":
        motif_trees(coll, mats, o, s, 0.0, rng)
    elif kind in ("fish", "butterfly"):
        bm = bmesh.new()
        MINI[kind](bm, s, rng, 0)
        new_mesh_object(f"thing_{kind}", bm, [mats["hang"][kind]], coll)
    elif it.get("sym", 0) > 0.82 and it.get("rect", 1) < 0.85:
        _lathe_solid(coll, mats, it.get("profile") or [0.5] * 12)
        kind = "turned outline"
    elif len(it.get("outline") or []) >= 3:
        _outline_solid(coll, mats, it["outline"], rng)
        kind = "outline"
    else:
        _lathe_solid(coll, mats, it.get("profile") or [0.5] * 12)
        kind = "turned outline"
    return kind, None


PAINTABLE = ("body", "accent", "white", "paper", "leaf", "marble", "stone")


def paint_thing(objs, cols, mats, cache):
    """Paint one thing with its own colours from the drawing, bottom -> top (a colour attribute)."""
    if not cols:
        return
    cols = [_sat(c, 1.15) for c in cols]
    paintable = {mats[k].name: k for k in PAINTABLE if k in mats}
    for k in ("bird", "fish", "butterfly", "flower", "house", "cloud"):
        paintable[mats["hang"][k].name] = "hang_" + k
    users = [o for o in objs if o.type == "MESH" and any(sl.material and sl.material.name in paintable
                                                          for sl in o.material_slots)]
    if not users:
        return
    dg = bpy.context.evaluated_depsgraph_get()
    for o in users:
        me = bpy.data.meshes.new_from_object(o.evaluated_get(dg))
        o.modifiers.clear()
        o.data = me
    zs = [(o.matrix_world @ v.co).z for o in users for v in o.data.vertices]
    if not zs:
        return
    lo, hi = min(zs), max(zs)
    n = len(cols)
    for o in users:
        mw = o.matrix_world
        attr = o.data.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
        vals = []
        for v in o.data.vertices:
            t = ((mw @ v.co).z - lo) / max(hi - lo, 1e-6) * (n - 1)
            j = min(n - 2, int(t)) if n > 1 else 0
            u = t - j
            c = cols[j] if n == 1 else [cols[j][q] * (1 - u) + cols[j + 1][q] * u for q in range(3)]
            vals += [*srgb_to_linear(c), 1.0]
        attr.data.foreach_set("color", vals)
        o.data.color_attributes.active_color = attr
        for sl in o.material_slots:
            m = sl.material
            if not m or m.name not in paintable:
                continue
            pm = cache.get(m.name)
            if pm is None:
                pm = m.copy()
                pm.name = m.name + "_painted"
                nt = pm.node_tree
                b = nt.nodes.get("Principled BSDF")
                vc = nt.nodes.new("ShaderNodeVertexColor")
                vc.layer_name = "Col"
                nt.links.new(vc.outputs["Color"], b.inputs["Base Color"])
                for name in ("Transmission Weight", "Transmission"):
                    if name in b.inputs:
                        b.inputs[name].default_value = min(b.inputs[name].default_value, 0.2)
                b.inputs["Metallic"].default_value = min(b.inputs["Metallic"].default_value, 0.2)
                b.inputs["Roughness"].default_value = max(b.inputs["Roughness"].default_value, 0.38)
                if "Emission Strength" in b.inputs:
                    b.inputs["Emission Strength"].default_value = min(b.inputs["Emission Strength"].default_value, 0.12)
                avg = [sum(c[q] for c in cols) / n for q in range(3)]
                pm.diffuse_color = (*srgb_to_linear(avg), 1)
                cache[m.name] = pm
            sl.material = pm


def build_scene(oc, mats, r, rng):
    """The drawing, thing by thing. Returns an info dict like a body does."""
    items = r["scene"]
    s = r["size"]
    U = s * 2.4                                    # the whole drawing is U wide in the world
    standing = [it for it in items if not it.get("hangs")]
    ground_y = max((it["y1"] for it in standing), default=max(it["y1"] for it in items))
    z_ground = 0.0
    main = items[0]
    # a plinth only when the main thing itself stands on the ground and is wide enough to need one;
    # it sits under the main thing and is as wide as its foot. Hanging scenes and small standing bits get none.
    if (not main.get("hangs") and abs(main["y1"] - ground_y) < 0.03 and main.get("area", 0) > 0.05
            and r.get("plinth_wanted", True)):
        foot = (main["x1"] - main["x0"]) * U
        pr = max(0.08, foot * 0.62)
        before = {o.name for o in oc.objects}
        _, z_ground = plinth(oc, mats, r.get("plinth", "round"), pr, rng)
        for o in _new_since(oc, before):
            o.location.x += ((main["x1"] + main["x0"]) / 2 - 0.5) * U
    z_top = z_ground + ground_y * U                  # the top edge of the drawing
    main_info, built, cache = None, [], {}
    for i, it in enumerate(items):
        w, h = (it["x1"] - it["x0"]) * U, (it["y1"] - it["y0"]) * U
        it = dict(it, w=w, h=h)
        cx = ((it["x0"] + it["x1"]) / 2 - 0.5) * U
        zb = z_ground + (ground_y - it["y1"]) * U
        cy = 0.0 if i == 0 else (0.18 if i % 2 else -0.14) * U * min(1.0, 0.4 + it.get("area", 0.05) * 6)
        before = {o.name for o in oc.objects}
        kind, info = _make_thing(oc, mats, r, it, rng, i)
        if i == 0 and info is not None:          # the main body keeps its hanging things and surface details
            lo_, hi_ = r.get("hang_len", [0.03, 0.15])
            lengths = r.get("hang_lengths") or []
            mix = r.get("hang_mix") or [r.get("hang_shape", "drop")]
            hs = r.get("hang_size", 0.016)
            if r.get("strands") or kind in ("chandelier", "cluster", "jellyfish", "bell_column"):
                for j, p in enumerate(info["attach"]):
                    L = lo_ + (hi_ - lo_) * (lengths[j % len(lengths)] if lengths else rng.random())
                    L = min(L, info.get("max_len", 9), max(0.015, p.z - hs * 3 - 0.01))
                    sh = mix[j % len(mix)]
                    hanging_item(f"hang_{j:02d}", oc, p, L, sh, hs * (2.4 if sh in MINI else 1.0), mats, rng,
                                 strand=bool(r.get("strands")) and sh in ("bead", "drop", "shard", "star"))
            rm = dict(r, motifs=[m for m in r.get("motifs", []) if m["slot"] in ("surface", "inside", "rim")])
            place_motifs(oc, mats, rm, info, rng, 0.3, 0.0)
        objs = _new_since(oc, before)
        if kind in ("reconstructed from the drawing", "built from its modelling brief",
                    "generated by Meshy from the drawing"):   # keep its proportions
            _fit(objs, cx, zb, cy, w * 1.02, h)
        else:
            _fit(objs, cx, zb, cy, w, h)
            paint_thing(objs, it.get("row_colours"), mats, cache)
        if it.get("hangs"):                       # the thread from the drawing, up to the top edge
            bpy.context.view_layer.update()
            lo, hi = _bbox(objs)
            bm = bmesh.new()
            add_cyl(bm, ((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, hi.z - 0.002), ((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, z_top),
                    0.0011, 6, 0)
            new_mesh_object(f"thread_{i}", bm, [mats["dark"]], oc)
        bpy.context.view_layer.update()
        lo_g, hi_g = _bbox(objs)
        grp = list(objs) + [o for o in oc.objects if o.name.startswith(f"thread_{i}")]
        piv = bpy.data.objects.new(("hang_%d" if it.get("hangs") else "rock_%d") % i, None)
        oc.objects.link(piv)
        piv.location = (((lo_g.x + hi_g.x) / 2, (lo_g.y + hi_g.y) / 2, z_top) if it.get("hangs")
                        else ((lo_g.x + hi_g.x) / 2, (lo_g.y + hi_g.y) / 2, lo_g.z))
        bpy.context.view_layer.update()
        for o in grp:
            if o.parent is None:
                mw = o.matrix_world.copy()
                o.parent = piv
                o.matrix_world = mw
        if i == 0:
            bpy.context.view_layer.update()
            lo, hi = _bbox(objs)
            main_info = {"light": Vector(((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, (lo.z + hi.z) / 2)),
                         "height": hi.z, "outside_light": True}
        built.append(kind)
    bpy.context.view_layer.update()
    lo, hi = _bbox(list(oc.objects))
    main_info["height"] = hi.z
    main_info["built"] = built
    main_info["z_top"] = z_top
    return main_info


def build(r, scene_name="Sound Object Machine", live=False):
    """Build the object described by recipe `r` into a scene. Returns info dict."""
    rng = random.Random(int(r.get("seed", 1)))
    import time as _time
    _t0, _marks = _time.time(), []
    scene = bpy.data.scenes.get(scene_name) or bpy.data.scenes.new(scene_name)
    if live:
        wins = [bpy.context.window] if bpy.context.window else list(bpy.context.window_manager.windows)
        for win in wins:
            win.scene = scene
    oc = get_coll(scene, OBJ_COLL)
    ac = get_coll(scene, ATMO_COLL)
    clear_coll(oc)
    clear_coll(ac)
    for m in list(bpy.data.materials):          # tidy materials from earlier builds
        if m.name.startswith("som_") and m.users == 0:
            bpy.data.materials.remove(m)
    r = dict(r, picture=None)                   # no printed pictures on the model: shapes and colours only
    mats = build_materials(r)
    s = r["size"]
    W, H = s, s * r.get("aspect", 1.0)
    arch = OLD_NAMES.get(r.get("archetype"), r.get("archetype"))
    if arch not in BODIES:
        arch = "vessel"
    scene_mode = bool(r.get("scene"))
    codex_blend = r.get("codex_blend") if r.get("codex_blend") and os.path.exists(r.get("codex_blend")) else None
    scene_mode = scene_mode or bool(codex_blend)
    pend = r.get("mount") == "pendant" and arch in PENDANT_OK and not scene_mode
    r["mount"] = "pendant" if pend else "stand"
    has_ground = any(m.get("slot") == "ground" for m in r.get("motifs", []))
    pr = max(W * 0.62, 0.2) * (1.45 if has_ground else 1.0)

    info = None
    if codex_blend:                             # modelled by Codex in the open Blender, from the pictures
        try:
            with bpy.data.libraries.load(codex_blend, link=False) as (src, dst):
                dst.objects = list(src.objects)
            got = [ob for ob in dst.objects if ob is not None]
            for ob in got:
                oc.objects.link(ob)
            bpy.context.view_layer.update()
            if any(ob.type == "MESH" for ob in got):
                lo_c, hi_c = _bbox(got)
                info = {"light": (lo_c + hi_c) / 2, "height": hi_c.z, "outside_light": True,
                        "built": ["modelled by Codex from the drawing and its views"]}
        except Exception as e:
            print("codex model could not be loaded:", e)
    if info is not None:
        pass
    elif r.get("scene"):                        # the drawing, thing by thing
        info = build_scene(oc, mats, r, rng)
    else:
        _, z0 = plinth(oc, mats, r.get("plinth", "round"), pr, rng)
        lo, hi = r.get("hang_len", [0.03, 0.15])
        if r.get("strands"):                       # a curtain of strings (read from the drawing): longer threads
            lo, hi = hi * 0.8, hi * 2.2
        zb = z0
        if pend:                                   # hanging from an arched brass stand, like the drawing
            zb = z0 + hi + 0.06
        info = BODIES[arch](oc, mats, r, rng, zb, W, H)
        if pend:
            top = info["top"]
            za = top.z + 0.1 + 0.04 * H
            px = -pr * 0.88
            bm = bmesh.new()
            add_cyl(bm, (px, 0, z0), (px, 0, za), 0.007, 12, 0)
            add_cyl(bm, (px, 0, z0), (px, 0, z0 + 0.012), 0.035, 24, 0)
            arc = [(px + (0 - px) * u, 0, za + 0.05 * math.sin(math.pi * u)) for u in [k / 12 for k in range(13)]]
            add_tube(bm, arc, 0.005, 8, 0)
            new_mesh_object("stand", bm, [mats["brass"]], oc)
            bm2 = bmesh.new()                                    # chain links
            for k in range(int((za - top.z) / 0.012)):
                zz = za - 0.006 - k * 0.012
                m = Matrix.Translation((0, 0, zz)) @ Matrix.Rotation((k % 2) * math.pi / 2, 4, "Z") @ \
                    Matrix.Rotation(math.pi / 2, 4, "X")
                pts = [(0.0045 * math.cos(a), 0, 0.0045 * math.sin(a) * 1.5) for a in [j / 10 * math.tau for j in range(10)]]
                add_tube(bm2, [tuple(m @ Vector(q)) for q in pts], 0.0012, 5, 0, closed=True)
            new_mesh_object("chain", bm2, [mats["brass"]], oc)

        # hanging items: the rhythm of the sound sets each length; the drawing can add its own elements
        lengths = r.get("hang_lengths") or []
        shape = r.get("hang_shape", "drop")
        extra = r.get("hang_extra")
        mix = r.get("hang_mix") or []
        hs = r.get("hang_size", 0.016)
        for i, p in enumerate(info["attach"]):
            L = lo + (hi - lo) * lengths[i % len(lengths)] if lengths else rng.uniform(lo, hi)
            L = min(L, info.get("max_len", 9), max(0.015, p.z - z0 - hs * 3 - 0.01))
            if mix:
                sh = mix[i % len(mix)]
            else:
                sh = extra if (extra and i % 3 == 2) else shape
            size = hs * rng.uniform(0.85, 1.15) * (1.0 if sh not in MINI else 2.4)
            hanging_item(f"hang_{i:02d}", oc, p, L, sh, size, mats, rng,
                         strand=bool(r.get("strands")) and sh in ("bead", "drop", "shard", "star"))

        # figurative motifs from the images and the drawing
        place_motifs(oc, mats, r, info, rng, pr, z0)

        # colour: the drawing's colours from bottom to top, painted on the body
        paint_body(oc, mats, r, z0)

        # optional SAM 3D ornament
        orn = r.get("ornament_glb")
        if orn and os.path.exists(orn):
            try:
                before = set(bpy.data.objects)
                bpy.ops.import_scene.gltf(filepath=orn)
                new = [o for o in bpy.data.objects if o not in before]
                for o in new:
                    for c in list(o.users_collection):
                        c.objects.unlink(o)
                    oc.objects.link(o)
                meshes = [o for o in new if o.type == "MESH"]
                if meshes:
                    bpy.context.view_layer.update()
                    blo, bhi = _bbox(meshes)
                    k = (s * 0.3) / max(max(bhi - blo), 1e-6)
                    for o in [o for o in new if o.parent is None]:
                        o.scale = o.scale * k
                        o.location = (o.location - (blo + bhi) / 2) * k
                        o.location.z += (bhi.z - blo.z) * k / 2 + z0
                        o.location.x += pr * 0.62
                        o.location.y -= pr * 0.3
                        o.name = "ornament_" + o.name
            except Exception as e:  # never block the build
                print("ornament import failed:", e)

    _marks.append(("objects", _time.time() - _t0))
    # atmosphere
    bpy.context.view_layer.update()
    blo, bhi = _bbox([o for o in oc.objects if not (scene_mode and o.name.startswith("thread_"))])
    Ht = max(bhi.z, info["height"]) if not scene_mode else bhi.z
    span = max(Ht, bhi.x - blo.x, bhi.y - blo.y)
    setup_world(scene, r)
    if scene_mode:
        studio_reflections(scene)
    lc = tuple(srgb_to_linear(r.get("light_srgb", [1, 0.8, 0.6])))
    if scene_mode:                              # a near-white light, so the drawing's colours stay true
        lc = tuple(0.3 * c + 0.7 for c in lc)
    add_light(ac, "key_inner", "POINT", info["light"], r.get("light_energy", 40), lc, 0.03)
    k_out = (1.0 if info.get("outside_light") else 0.55) * (0.5 if r.get("draw_colours") and not scene_mode else 1.0)
    add_light(ac, "key_warm", "AREA", (0.5 * span, -1.1 * span, 0.9 * Ht), (30 * span * span + 8) * k_out, lc,
              size=0.6 * span, rot=(math.radians(55), 0, math.radians(25)))
    add_light(ac, "rim", "AREA", (-0.9 * Ht, 1.3 * Ht, 1.3 * Ht), 60 * Ht * Ht + 20, (0.75, 0.82, 1.0),
              size=1.0 * Ht, rot=(math.radians(-55), 0, math.radians(-35)))
    add_light(ac, "fill", "AREA", (1.4 * Ht, -1.6 * Ht, 0.9 * Ht), 25 * Ht * Ht + 6, (1.0, 0.92, 0.85),
              size=1.2 * Ht, rot=(math.radians(60), 0, math.radians(40)))
    haze_box(ac, r, span * 1.6, Ht * 0.5)
    dust(ac, mats, rng, span * 1.1, Ht * 0.55, n=int(90 + 120 * r.get("haze", 0.4)))
    cam_d = bpy.data.cameras.new("hero_cam")
    cam_d.lens = 50
    cam = bpy.data.objects.new("hero_cam", cam_d)
    ac.objects.link(cam)
    target = Vector((0, 0, Ht * 0.47))
    cam.location = Vector((span * 1.1, -span * 2.6, Ht * 0.62))
    if scene_mode:                              # almost the view of the drawing, a little from the side
        target = (blo + bhi) / 2
        # far enough that the whole thing fits the frame, in height and in width
        vfov = 2 * math.atan(18.0 / cam_d.lens * 9 / 16)          # sensor 36 mm, 16:9 frame
        hfov = 2 * math.atan(18.0 / cam_d.lens)
        need = max((bhi.z - blo.z) / 2 / math.tan(vfov / 2), (bhi.x - blo.x) / 2 / math.tan(hfov / 2))
        dist = need * 1.25 + (bhi.y - blo.y) / 2
        dirv = Vector((0.22, -1.0, 0.12)).normalized()
        cam.location = target + dirv * dist
    look_at(cam, target)
    scene.camera = cam

    _marks.append(("atmosphere", _time.time() - _t0))
    if live:                                    # how long each part took (helps when the live build is slow)
        try:
            first = next((t.get("mesh") or t.get("crop") for t in (r.get("scene") or []) if t.get("mesh") or t.get("crop")), None)
            if first:
                with open(os.path.join(os.path.dirname(os.path.dirname(first)), "live_build_log.txt"), "w") as fh:
                    fh.write("\n".join(f"{k}: {v:.1f} s" for k, v in _marks))
        except Exception:
            pass
    if live:
        try:
            for win in bpy.context.window_manager.windows:
                win.scene = scene
                for area in win.screen.areas:
                    if area.type == "VIEW_3D":
                        area.spaces.active.shading.type = "MATERIAL"
                        region = next((rg for rg in area.regions if rg.type == "WINDOW"), None)
                        if region is not None:
                            with bpy.context.temp_override(window=win, area=area, region=region, scene=scene):
                                bpy.ops.view3d.view_all(center=False)
        except Exception as e:
            print("view update skipped:", e)
    return {"height": round(Ht, 3), "radius": round(pr, 3), "objects": len(oc.objects), "body": arch,
            "motifs": [m["kind"] for m in r.get("motifs", [])], "things": info.get("built", [])}


# ---------------------------------------------------------------- render (background)
def _enable_gpu(scene):
    scene.cycles.device = "CPU"
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for kind in ("METAL", "OPTIX", "CUDA", "HIP"):
            try:
                prefs.compute_device_type = kind
                prefs.get_devices()
                devs = [d for d in prefs.devices if d.type == kind]
                if devs:
                    for d in prefs.devices:
                        d.use = d.type == kind
                    scene.cycles.device = "GPU"
                    return kind
            except Exception:
                continue
    except Exception:
        pass
    return "CPU"


def render_all(scene_name, out_dir, samples=48, hero_res=(1280, 720), view_res=900):
    scene = bpy.data.scenes[scene_name]
    os.makedirs(out_dir, exist_ok=True)
    results = {}
    # hero
    scene.render.engine = "CYCLES"
    results["device"] = _enable_gpu(scene)
    scene.cycles.samples = samples
    try:
        scene.cycles.use_denoising = True
    except Exception:
        pass
    scene.render.resolution_x, scene.render.resolution_y = hero_res
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    try:
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.look = "AgX - Medium High Contrast"
        scene.view_settings.exposure = -0.25
    except Exception:
        pass
    scene.render.filepath = os.path.join(out_dir, "hero.png")
    bpy.ops.render.render(write_still=True, scene=scene.name)
    results["hero"] = scene.render.filepath

    # three orthographic views (Workbench, like technical drawings)
    oc = bpy.data.collections[OBJ_COLL]
    atmo = [o for o in (bpy.data.objects.get("atmo_dust"), bpy.data.objects.get("atmo_haze")) if o]
    for o in atmo:
        o.hide_render = True
    mins = Vector((1e9, 1e9, 1e9))
    maxs = Vector((-1e9, -1e9, -1e9))
    dg = bpy.context.evaluated_depsgraph_get()
    plinths = [o for o in oc.all_objects if o.name.startswith("plinth")]
    for o in plinths:                           # the drawing sheet shows the object itself, not its plinth
        o.hide_render = True
    for ob in oc.all_objects:
        if ob.type != "MESH" or ob.name.startswith("plinth"):
            continue
        for c in ob.evaluated_get(dg).bound_box:
            w = ob.matrix_world @ Vector(c)
            mins = Vector(map(min, mins, w))
            maxs = Vector(map(max, maxs, w))
    ctr = (mins + maxs) / 2
    size = max(maxs - mins) * 1.18
    scene.render.engine = "BLENDER_WORKBENCH"
    sh = scene.display.shading
    sh.light = "STUDIO"
    sh.color_type = "TEXTURE"                   # textures where there are, material colours elsewhere
    sh.show_object_outline = True
    sh.object_outline_color = (0.12, 0.1, 0.14)
    sh.show_cavity = True
    try:
        sh.cavity_type = "BOTH"
    except Exception:
        pass
    scene.view_settings.view_transform = "Standard"
    try:
        scene.view_settings.look = "None"
    except Exception:
        pass
    scene.render.resolution_x = scene.render.resolution_y = view_res
    cd = bpy.data.cameras.new("ortho_cam")
    cd.type = "ORTHO"
    cd.ortho_scale = size
    cam = bpy.data.objects.new("ortho_cam", cd)
    bpy.data.collections[ATMO_COLL].objects.link(cam)
    scene.camera = cam
    far = size * 4
    # one model, four orthographic cameras with the same scale and the same centre:
    # the three standard views agree with each other and with the 3D file by construction
    views = {"front": ((ctr.x, ctr.y - far, ctr.z), (math.radians(90), 0, 0)),
             "side": ((ctr.x + far, ctr.y, ctr.z), (math.radians(90), 0, math.radians(90))),
             "top": ((ctr.x, ctr.y, ctr.z + far), (0, 0, 0)),
             "iso": ((ctr.x + far * 0.5774, ctr.y - far * 0.5774, ctr.z + far * 0.5774),
                     (math.radians(54.736), 0, math.radians(45)))}
    cd.clip_end = far * 3
    for name, (loc, rot) in views.items():
        cam.location = loc
        cam.rotation_euler = rot
        scene.render.filepath = os.path.join(out_dir, f"{name}.png")
        bpy.ops.render.render(write_still=True, scene=scene.name)
        results[name] = scene.render.filepath
    # a second pass: the geometry alone in white, so the edges and creases can be drawn as lines
    sh.color_type = "SINGLE"
    sh.single_color = (1, 1, 1)
    sh.light = "FLAT"
    try:
        sh.cavity_ridge_factor = 2.5
        sh.cavity_valley_factor = 2.5
        sh.curvature_ridge_factor = 2.0
        sh.curvature_valley_factor = 2.0
    except Exception:
        pass
    for name, (loc, rot) in views.items():
        cam.location = loc
        cam.rotation_euler = rot
        scene.render.filepath = os.path.join(out_dir, f"{name}_lines.png")
        bpy.ops.render.render(write_still=True, scene=scene.name)
    for o in atmo + plinths:
        o.hide_render = False
    scene.camera = bpy.data.objects.get("hero_cam")

    # GLB for the web viewer (the scene must be the current one)
    for ob in scene.objects:
        try:
            ob.select_set(ob.name in oc.all_objects)
        except Exception:
            pass
    glb = os.path.join(out_dir, "object.glb")
    bpy.ops.export_scene.gltf(filepath=glb, export_format="GLB", use_selection=True,
                              export_apply=True)
    results["glb"] = glb
    return results
