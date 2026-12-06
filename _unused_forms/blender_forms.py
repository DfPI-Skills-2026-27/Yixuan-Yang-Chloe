"""
Sound Object Machine — THE FORM LIBRARY (runs inside Blender, in the namespace of blender_builder.py).

12 generators build the 126 main bodies listed in machine/forms_catalog.py.
Every body stands directly on the plinth (no lamp poles). Its outline is reshaped by
the concept drawing (recipe["draw_profile"]) and lightly by the sound (recipe["profile"]).
"""
import math
import random

import bmesh
import bpy
from mathutils import Matrix, Vector

TAU = math.tau


# ---------------------------------------------------------------- profiles (t: 0 bottom ... 1 top -> radius 0..1)
def _cos_curve(pts):
    pts = sorted(pts)

    def f(t):
        t = max(0.0, min(1.0, t))
        for (t0, v0), (t1, v1) in zip(pts[:-1], pts[1:]):
            if t <= t1:
                u = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)
                return v0 + (v1 - v0) * (1 - math.cos(math.pi * u)) / 2
        return pts[-1][1]
    return f


PROFILES = {
    "baluster": [(0, .45), (.06, .5), (.12, .32), (.4, 1), (.7, .75), (.85, .35), (.95, .4), (1, .45)],
    "gourd": [(0, .5), (.05, .75), (.25, 1), (.45, .45), (.62, .7), (.8, .55), (.93, .2), (1, .18)],
    "egg": [(0, .05), (.03, .5), (.15, .85), (.4, 1), (.7, .85), (.9, .5), (1, 0)],
    "onion": [(0, .3), (.1, .7), (.35, 1), (.6, .7), (.8, .3), (.93, .08), (1, 0)],
    "bell": [(0, 1), (.08, .9), (.25, .62), (.6, .5), (.85, .42), (.95, .25), (1, 0)],
    "cone": [(0, 1), (1, .02)],
    "hourglass": [(0, .9), (.1, .95), (.5, .18), (.9, .95), (1, .9)],
    "spindle": [(0, .25), (.08, .3), (.5, 1), (.95, .1), (1, 0)],
    "urn": [(0, .35), (.08, .4), (.15, .3), (.3, .7), (.55, 1), (.75, .9), (.88, .45), (1, .55)],
    "bottle": [(0, .8), (.1, 1), (.45, 1), (.6, .7), (.72, .25), (.95, .22), (1, .28)],
    "bowl": [(0, .35), (.1, .45), (.25, .8), (.6, 1), (1, 1)],
    "mushroom": [(0, .3), (.5, .28), (.55, 1), (.7, .95), (.85, .6), (1, 0)],
    "teardrop": [(0, .05), (.03, .6), (.3, 1), (.6, .6), (.85, .2), (1, 0)],
    "pear": [(0, .3), (.05, .7), (.25, 1), (.5, .8), (.7, .45), (.85, .4), (.95, .2), (1, 0)],
    "beads3": [(0, .3), (.03, .8), (.15, 1), (.3, .7), (.33, .35), (.36, .7), (.5, .9), (.64, .6), (.67, .3),
               (.7, .6), (.82, .7), (.95, .4), (1, 0)],
    "trumpet": [(0, .15), (.4, .18), (.7, .35), (.9, .75), (1, 1)],
    "goblet": [(0, .6), (.05, .6), (.08, .12), (.45, .1), (.5, .4), (.7, .85), (1, 1)],
    "amphora": [(0, .15), (.05, .25), (.4, 1), (.7, .8), (.82, .3), (.95, .28), (1, .4)],
    "jar": [(0, .8), (.1, .95), (.4, 1), (.75, .95), (.88, .55), (1, .6)],
    "tulip": [(0, .2), (.15, .5), (.5, 1), (.85, .8), (1, .95)],
    "beehive": [(0, 1), (.15, .98), (.4, .85), (.65, .65), (.85, .38), (1, 0)],
    "acorn": [(0, .05), (.05, .5), (.3, .95), (.5, 1), (.55, 1.08), (.75, 1), (.9, .6), (.97, .15), (1, .1)],
    "barrel": [(0, .75), (.5, 1), (1, .75)],
    "obelisk": [(0, 1), (.88, .62), (1, 0)],
    "column": [(0, 1), (.08, 1), (.1, .72), (.88, .64), (.9, .95), (1, .95)],
    "squash": [(k / 20, math.sin(math.pi * (0.04 + 0.92 * k / 20)) ** 0.7) for k in range(21)],
    "candlestick": [(0, 1), (.05, .95), (.1, .3), (.2, .2), (.3, .45), (.35, .2), (.75, .15), (.8, .4), (.85, .3),
                    (1, .28)],
    "spire": [(0, .5), (.2, .45), (.25, .6), (.3, .35), (1, 0)],
    "sphere": [(k / 20, max(0.02, math.sin(math.pi * k / 20))) for k in range(21)],
    "dome": [(k / 20, math.cos(math.pi / 2 * k / 20)) for k in range(21)],
    "cagedome": [(0, 1), (.5, 1)] + [(.5 + .5 * k / 10, max(0.02, math.cos(math.pi / 2 * k / 10))) for k in range(1, 11)],
    "tornado": [(0, .15), (.3, .3), (1, 1)],
    "taper": [(0, 1), (1, .4)],
}


def _list_fn(vals):
    n = len(vals)

    def f(t):
        x = max(0.0, min(1.0, t)) * (n - 1)
        i = min(n - 2, int(x))
        u = x - i
        return vals[i] * (1 - u) + vals[i + 1] * u
    return f


def form_profile(r, name, m=None):
    """The form's own profile, reshaped by the drawing's outline and lightly by the sound."""
    base = _cos_curve(PROFILES[name]) if isinstance(name, str) else name
    draw, snd = r.get("draw_profile"), r.get("profile")
    m = r.get("draw_mix", 0.45) if m is None else m
    fd = _list_fn(draw) if draw else None
    fs = _list_fn(snd) if snd else None

    def raw(t):
        v = max(0.0, base(t))
        if fd:
            v = v ** (1 - m) * (0.12 + 0.88 * fd(t)) ** m
        if fs:
            v *= 0.93 + 0.14 * fs(t)
        return v
    mx = max(raw(k / 60) for k in range(61)) or 1.0
    return lambda t: raw(t) / mx


def width_mod(r, m=0.35):
    """For flat / built forms: how much wider or narrower the drawing is at height t."""
    draw = r.get("draw_profile")
    if not draw:
        return lambda t: 1.0
    fd = _list_fn(draw)
    mean = sum(draw) / len(draw) or 1.0
    return lambda t: (1 - m) + m * min(1.8, (0.15 + fd(t)) / (0.15 + mean))


# ---------------------------------------------------------------- helpers
class _Ctx:
    pass


def _ctx(coll, mats, r, rng, z0, W, H):
    c = _Ctx()
    c.coll, c.mats, c.r, c.rng, c.z0, c.W, c.H = coll, mats, r, rng, z0, W, H
    pal = r["palette"]
    glow = r.get("light_srgb", [1, .8, .6])
    cache = {}

    def m(kind):
        if kind in mats and kind != "hang":
            return mats[kind]
        if kind not in cache:
            if kind == "metal":
                cache[kind] = make_material("som_f_metal", _mix3(pal["body"], (0.85, 0.66, 0.36), 0.4), metallic=0.85,
                                            rough=0.3)
            elif kind == "glass":
                cache[kind] = make_material("som_f_glass", pal["body"], rough=0.08, transmission=1.0, ior=1.45,
                                            emission=glow, emit_strength=0.12)
            elif kind == "petal":
                cache[kind] = make_material("som_f_petal", _mix3(pal["body"], (1, 1, 1), 0.25), rough=0.5,
                                            transmission=0.35, emission=glow, emit_strength=0.4)
            else:
                cache[kind] = mats["body"]
        return cache[kind]
    c.m = m
    return c


def _mesh(c, name, bm, kinds, smooth=True, loc=(0, 0, 0)):
    return new_mesh_object(name, bm, [c.m(k) for k in kinds], c.coll, smooth=smooth, location=loc)


def _remesh(ob, vox, it=10):
    rm = ob.modifiers.new("remesh", "REMESH")
    rm.mode = "VOXEL"
    rm.voxel_size = vox
    rm.use_smooth_shade = True
    sm = ob.modifiers.new("smooth", "SMOOTH")
    sm.factor = 1.0
    sm.iterations = it
    return ob


def _xf(verts, m):
    for v in verts:
        v.co = m @ v.co


def _lathe2(bm, rings, segs, mi=0, ribs=0, amp=0.0, twist=0.0, bands=0, band_amp=0.0, cap_b=True, cap_t=True):
    grid = []
    n = len(rings)
    for k, (rad, z) in enumerate(rings):
        t = k / max(1, n - 1)
        bf = 1 + band_amp * math.cos(bands * t * TAU) if bands else 1.0
        row = []
        for j in range(segs):
            a = j / segs * TAU + twist * t
            rr = rad * bf * (1 + amp * math.cos(ribs * a)) if ribs else rad * bf
            row.append(bm.verts.new((rr * math.cos(a), rr * math.sin(a), z)))
        grid.append(row)
    faces = []
    for k in range(n - 1):
        for j in range(segs):
            j2 = (j + 1) % segs
            faces.append(bm.faces.new((grid[k][j], grid[k][j2], grid[k + 1][j2], grid[k + 1][j])))
    if cap_b:
        faces.append(bm.faces.new(list(reversed(grid[0]))))
    if cap_t:
        faces.append(bm.faces.new(grid[-1]))
    for f in faces:
        f.material_index = mi
    bmesh.ops.recalc_face_normals(bm, faces=faces)
    return grid


def _rings_from(c, f, z0=None, n=56, frac=0.96):
    z0 = c.z0 if z0 is None else z0
    return [(max(0.002, c.W / 2 * f(k / (n - 1))), z0 + c.H * frac * k / (n - 1)) for k in range(n)]


def _foot(c, f):
    """A small foot under forms that would stand on a point."""
    if f(0) >= 0.25:
        return c.z0
    bm = bmesh.new()
    add_cyl(bm, (0, 0, c.z0), (0, 0, c.z0 + c.H * 0.05), c.W * 0.16, 32, 0)
    _mesh(c, "foot", bm, ["brass"])
    return c.z0 + c.H * 0.035


# ---------------------------------------------------------------- 1. turned solids
def g_lathe(c, p, segs=64, ribs=0, amp=0.0, twist=0.0, bands=0, band_amp=0.0, open=False):
    f = form_profile(c.r, p)
    z0 = _foot(c, f)
    rings = _rings_from(c, f, z0)
    bm = bmesh.new()
    _lathe2(bm, rings, segs, 0, ribs, amp, twist, bands, band_amp, cap_t=not open)
    ob = _mesh(c, "body", bm, ["body"], smooth=segs > 12)
    if open:
        sol = ob.modifiers.new("thick", "SOLIDIFY")
        sol.thickness = c.W * 0.02
        bm2 = bmesh.new()
        add_sphere(bm2, (0, 0, rings[-1][1] - c.H * 0.12), min(rings[-1][0] * 0.5, c.W * 0.12), 0, 16, 10)
        _mesh(c, "inner_glow", bm2, ["glow"])
    return rings


# ---------------------------------------------------------------- 2. wire frames
def g_wire(c, p, mode="vertical", n=12):
    f = form_profile(c.r, p)
    rows = 40
    rings = _rings_from(c, f, c.z0 + 0.006, rows, 0.95)
    tube = 0.0026 * max(1.0, c.W / 0.35)
    bm = bmesh.new()
    if mode == "coil":
        pts = []
        turns = 9
        for k in range(turns * 32):
            t = k / (turns * 32 - 1)
            rad, z = rings[min(rows - 1, int(t * (rows - 1)))]
            a = t * turns * TAU
            pts.append((rad * math.cos(a), rad * math.sin(a), z))
        add_tube(bm, pts, tube * 2.2, 8, 0)
    else:
        for i in range(n):
            a0 = i / n * TAU
            for sign in ((1, -1) if mode == "lattice" else (1,)):
                tw = 0.0 if mode in ("vertical", "rings") else sign * math.pi * 0.9
                pts = [(rad * math.cos(a0 + tw * k / (rows - 1)), rad * math.sin(a0 + tw * k / (rows - 1)), z)
                       for k, (rad, z) in enumerate(rings)]
                add_tube(bm, pts, tube, 6, 0)
        idx = range(0, rows, 3) if mode == "rings" else (0, rows // 3, 2 * rows // 3)
        for k in idx:
            rad, z = rings[k]
            if rad > 0.01:
                add_tube(bm, [(rad * math.cos(a), rad * math.sin(a), z) for a in [j / 48 * TAU for j in range(48)]],
                         tube * 1.2, 6, 0, closed=True)
    add_cyl(bm, (0, 0, c.z0), (0, 0, c.z0 + 0.006), rings[0][0] * 1.03, 48, 0)
    _mesh(c, "body", bm, ["metal"])
    mid = max(rings, key=lambda q: q[0])
    bm2 = bmesh.new()
    add_sphere(bm2, (0, 0, mid[1]), min(mid[0] * 0.3, c.W * 0.1), 0, 20, 12)
    _mesh(c, "core", bm2, ["glow"])
    return rings


# ---------------------------------------------------------------- 3. stacked tiers
def g_tiers(c, kind):
    f = form_profile(c.r, "taper")
    n = max(3, min(6, int(c.r.get("tiers", 3)) + 1))
    W, H, z = c.W, c.H, c.z0
    bm = bmesh.new()
    rng = c.rng
    rings = []
    if kind == "pagoda":
        th = H * 0.85 / n
        for k in range(n):
            R = W / 2 * f((k + .5) / n)
            add_cyl(bm, (0, 0, z), (0, 0, z + th * .55), R * .62, 8, 0)
            roof = [(R * (1.15 - .9 * u), z + th * .55 + th * .42 * u ** .7 - th * .1 * (1 - u) ** 3) for u in
                    [q / 7 for q in range(8)]]
            lathe(bm, roof, 8, 1)
            rings.append((R * .62, z + th * .3))
            z += th
        add_cyl(bm, (0, 0, z), (0, 0, z + H * .1), W * .015, 8, 1)
        _mesh(c, "body", bm, ["body", "accent"], smooth=False)
    elif kind in ("cake", "ziggurat", "boxes", "cubes"):
        th = H / n
        for k in range(n):
            R = W / 2 * f((k + .5) / n)
            if kind == "cake":
                add_cyl(bm, (0, 0, z), (0, 0, z + th * .92), R, 48, k % 2)
                for j in range(int(18 * R / (W / 2)) + 8):
                    a = j / (int(18 * R / (W / 2)) + 8) * TAU
                    add_sphere(bm, (R * math.cos(a), R * math.sin(a), z + th * .92), th * .09, 1, 8, 6)
            else:
                rot = {"ziggurat": 0, "boxes": k * .35, "cubes": k * math.pi / 4}[kind]
                h = th * (.5 if kind == "ziggurat" else .92)
                s = R * (1.6 if kind != "cubes" else 1.25)
                m = Matrix.Translation((0, 0, z + h / 2)) @ Matrix.Rotation(rot, 4, "Z") @ Matrix.Diagonal((s, s, h, 1))
                if kind == "cubes":
                    m = m @ Matrix.Rotation(.25 * (1 if k % 2 else -1), 4, "X")
                ret = bmesh.ops.create_cube(bm, size=1.0, matrix=m)
                for fc in faces_of(ret["verts"]):
                    fc.material_index = k % 2
                if kind == "ziggurat":
                    th2 = th
                    z += h
                    rings.append((R, z - h / 2))
                    continue
            rings.append((R, z + th / 2))
            z += th
        if kind == "ziggurat":
            add_cyl(bm, (0, 0, z), (0, 0, z + H * .25), W * .1, 4, 1)
        ob = _mesh(c, "body", bm, ["body", "accent"], smooth=kind == "cake")
        if kind != "cake":
            ob.modifiers.new("bevel", "BEVEL").width = W * .01
    elif kind == "stupa":
        base = [(W / 2 * f(0) * math.cos(math.pi / 2 * q / 12), z + H * .38 * math.sin(math.pi / 2 * q / 12)) for q in
                range(13)]
        lathe(bm, base, 48, 0)
        zz = z + H * .38
        for k in range(7):
            R = W * .16 * (1 - k / 9)
            _ring(bm, R, zz, R * .28, 1)
            zz += R * .5
        ret = bmesh.ops.create_cone(bm, cap_ends=True, segments=16, radius1=W * .05, radius2=0, depth=H * .18,
                                    matrix=Matrix.Translation((0, 0, zz + H * .09)))
        for fc in faces_of(ret["verts"]):
            fc.material_index = 1
        _mesh(c, "body", bm, ["body", "brass"])
        rings = [(r_, z_) for r_, z_ in base]
    elif kind == "spheres":
        for k in range(n):
            R = W / 2 * f((k + .5) / n) * (.95 if k == 0 else .85)
            add_sphere(bm, (rng.uniform(-.02, .02) * W, 0, z + R), R, k % 2, 32, 20)
            rings.append((R, z + R))
            z += R * 1.85
        _mesh(c, "body", bm, ["body", "accent"])
    elif kind == "cairn":
        for k in range(n + 1):
            R = W / 2 * f((k + .5) / (n + 1)) * rng.uniform(.75, 1.0)
            h = R * rng.uniform(.45, .6)
            vs = add_sphere(bm, (0, 0, 0), 1.0, 0, 24, 12)
            for v in vs:
                v.co = Vector((v.co.x * R, v.co.y * R * rng.uniform(.8, 1), v.co.z * h / 2))
                v.co += Vector((rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1))) * R * .02
            _xf(vs, Matrix.Translation((rng.uniform(-.06, .06) * W, rng.uniform(-.05, .05) * W, z + h / 2)) @
                Matrix.Rotation(rng.uniform(-.12, .12), 4, "Y"))
            rings.append((R, z + h / 2))
            z += h * .9
        _mesh(c, "body", bm, ["stone"])
    return rings


# ---------------------------------------------------------------- 4. clusters of soft blobs
def g_blobs(c, kind, merge=True):
    W, H, z0, rng = c.W, c.H, c.z0, c.rng
    f = form_profile(c.r, "barrel")
    balls = []
    if kind == "cumulus":
        for i in range(13):
            t = i / 12
            rad = W * (.12 + .16 * f(t)) * (1.15 - abs(t - .5))
            balls.append(((t - .5) * W * .85, rng.uniform(-.12, .12) * W, z0 + rad * .85 + rng.uniform(0, .08) * H, rad))
        balls.append((0, 0, z0 + H * .5, W * .26))
    elif kind == "pyramid":
        layers = 5
        for L in range(layers):
            k = layers - L
            rad = W / (2 * layers) * 1.05
            for i in range(k):
                for j in range(k):
                    x = (i - (k - 1) / 2) * rad * 2
                    y = (j - (k - 1) / 2) * rad * 2
                    balls.append((x, y, z0 + rad + L * rad * 1.45 * (H / W), rad * (.9 + .2 * f(L / layers))))
    elif kind == "coral":
        for i in range(26):
            t = rng.random()
            rad = W * rng.uniform(.06, .14) * (.6 + .6 * f(t))
            balls.append((rng.gauss(0, .16) * W * f(t), rng.gauss(0, .16) * W * f(t), z0 + rad + t * (H - 2 * rad), rad))
    elif kind == "ring":
        R0 = min(W, H) * .38
        for i in range(16):
            a = i / 16 * TAU
            rad = R0 * (.22 + .1 * math.sin(a * 3))
            balls.append((R0 * math.cos(a), 0, z0 + R0 + rad + R0 * math.sin(a), rad))
    elif kind == "column":
        k = 9
        for i in range(k):
            t = i / (k - 1)
            rad = W * (.18 + .2 * f(t))
            for q in range(3):
                balls.append((rng.uniform(-.1, .1) * W, rng.uniform(-.1, .1) * W, z0 + rad * .8 + t * (H - rad * 1.6),
                              rad * rng.uniform(.7, 1)))
    elif kind == "fluffy":
        for i in range(40):
            d = Vector((rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 1))).normalized()
            rad = W * rng.uniform(.08, .13)
            balls.append((d.x * W * .38, d.y * W * .38, z0 + H * .5 + d.z * H * .38, rad))
    elif kind == "arch":
        for i in range(18):
            u = i / 17
            a = math.pi * u
            rad = W * (.09 + .06 * f(u))
            balls.append((-math.cos(a) * W * .42, rng.uniform(-.05, .05) * W, z0 + rad + math.sin(a) * (H - 2 * rad), rad))
    elif kind == "tower":
        z = z0
        while z < z0 + H * .95:
            t = (z - z0) / H
            rad = W * rng.uniform(.12, .22) * (.6 + .5 * f(t))
            balls.append((rng.uniform(-.12, .12) * W, rng.uniform(-.08, .08) * W, z + rad, rad))
            z += rad * 1.5
    bm = bmesh.new()
    for x, y, z, rad in balls:
        add_sphere(bm, (x, y, z), rad, 0, 20, 12)
    kinds = ["body"]
    ob = _mesh(c, "body", bm, kinds)
    if merge:
        _remesh(ob, W / 60, 12)
    lo = min(b[2] - b[3] for b in balls)
    if lo > z0 + 0.002:
        ob.location.z -= lo - z0
    hi = max(b[2] + b[3] for b in balls)
    return [(W * .4, z0 + (hi - z0) * t) for t in (.15, .5, .85)]


# ---------------------------------------------------------------- 5. branching
def g_branch(c, kind):
    W, H, z0, rng = c.W, c.H, c.z0, c.rng
    bm = bmesh.new()
    bml = bmesh.new()
    tips = []
    planar = kind in ("coral", "antler", "candelabra")

    def grow(p, d, L, depth, rad, droop=False):
        q = p + d * L
        mid = (p + q) / 2 + Vector((rng.uniform(-1, 1), 0 if planar else rng.uniform(-1, 1), 0)) * L * .12
        add_tube(bm, [p, mid, q], rad, 8, 0)
        if depth == 0:
            tips.append((q, d))
            return
        kids = 2 + (depth >= 2 and kind in ("tree", "winter"))
        for k in range(kids):
            if planar:
                ang = (k - (kids - 1) / 2) * .7 + rng.uniform(-.15, .15)
                base = math.atan2(d.x, d.z)
                nd = Vector((math.sin(base + ang), 0, math.cos(base + ang)))
            else:
                nd = (d + Vector((rng.uniform(-.9, .9), rng.uniform(-.9, .9), rng.uniform(-.05, .4)))).normalized()
            if droop and depth == 1:
                nd = Vector((nd.x, nd.y, -abs(nd.z) - .4)).normalized()
            grow(q, nd, L * .7, depth - 1, rad * .66, droop)

    if kind in ("tree", "winter", "coral"):
        depth = {"tree": 3, "winter": 4, "coral": 4}[kind]
        grow(Vector((0, 0, z0)), Vector((0, 0, 1)), H * (.36 if kind != "coral" else .28), depth,
             W * (.045 if kind != "coral" else .03))
        if kind == "tree":
            for q, d in tips:
                for j in range(3):
                    cc = q + Vector((rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-.3, 1))) * W * .07
                    add_sphere(bml, cc, W * .09, 0, 12, 8, scale=(1.2, 1.2, .85))
        elif kind == "coral":
            for q, d in tips:
                add_sphere(bml, q, W * .025, 0, 10, 6)
    elif kind == "antler":
        for side in (-1, 1):
            p = Vector((side * W * .08, 0, z0))
            pts = [p]
            for k in range(1, 9):
                t = k / 8
                pts.append(Vector((side * (W * .08 + W * .38 * math.sin(t * 1.3)), 0, z0 + H * .95 * t)))
            add_tube(bm, pts, W * .035, 8, 0)
            for k in (3, 5, 7):
                q = pts[k]
                add_tube(bm, [q, q + Vector((-side * W * .12, 0, H * .2))], W * .022, 8, 0)
                tips.append((q + Vector((-side * W * .12, 0, H * .2)), Vector((0, 0, 1))))
        add_sphere(bm, (0, 0, z0 + W * .06), W * .12, 0, 16, 10, scale=(1.4, 1, .6))
    elif kind == "candelabra":
        add_tube(bm, [(0, 0, z0), (0, 0, z0 + H * .75)], W * .035, 12, 0)
        add_cyl(bm, (0, 0, z0), (0, 0, z0 + H * .04), W * .22, 32, 0)
        for lvl, (zz, L) in enumerate([(.3, .42), (.5, .28)]):
            for side in (-1, 1):
                pts = [(0, 0, z0 + H * zz)] + [(side * W * L * math.sin(u * math.pi / 2), 0,
                                                 z0 + H * zz + H * .25 * (1 - math.cos(u * math.pi / 2)))
                                                for u in [q / 8 for q in range(1, 9)]]
                add_tube(bm, pts, W * .022, 8, 0)
                tips.append((Vector(pts[-1]), Vector((0, 0, 1))))
        tips.append((Vector((0, 0, z0 + H * .75)), Vector((0, 0, 1))))
        for q, d in tips:
            add_cyl(bml, q, q + Vector((0, 0, H * .14)), W * .03, 12, 0)
            vs = add_sphere(bml, (0, 0, 0), W * .025, 1, 10, 8)
            for v in vs:
                if v.co.z > 0:
                    v.co.x *= .5
                    v.co.y *= .5
                    v.co.z *= 2.2
            _xf(vs, Matrix.Translation(q + Vector((0, 0, H * .17))))
    elif kind == "bolt":
        zig = [(0, 0), (.25, .3), (-.1, .42), (.3, .7), (0, .78), (.15, 1)]
        pts = [Vector((x * W, 0, z0 + z * H)) for x, z in zig]
        add_tube(bm, pts, W * .07, 8, 0)
    elif kind == "willow":
        add_tube(bm, [(0, 0, z0), (W * .05, 0, z0 + H * .4), (0, 0, z0 + H * .7)], W * .05, 10, 0)
        for k in range(12):
            a = k / 12 * TAU
            top = Vector((0, 0, z0 + H * .7))
            crest = top + Vector((math.cos(a) * W * .3, math.sin(a) * W * .3, H * .2))
            hang = [crest + Vector((math.cos(a) * W * .04 * u, math.sin(a) * W * .04 * u, -H * .62 * u)) for u in
                    [q / 6 for q in range(7)]]
            add_tube(bm, [top, top + (crest - top) * .5 + Vector((0, 0, H * .08)), crest], W * .012, 6, 0)
            add_tube(bm, hang, W * .006, 5, 0)
            for p in hang[1::1]:
                add_sphere(bml, p, W * .022, 0, 8, 6, scale=(.6, .6, 1.3))
    elif kind == "bonsai":
        pts = [Vector((W * .2 * math.sin(t * 4), 0, z0 + H * .6 * t)) for t in [q / 10 for q in range(11)]]
        add_tube(bm, pts, W * .06, 10, 0)
        add_cyl(bm, (0, 0, z0), (0, 0, z0 + H * .1), W * .35, 24, 1)
        for k, (dx, dz) in enumerate([(-.35, .75), (.3, .62), (.05, .9)]):
            q = Vector((dx * W, 0, z0 + dz * H))
            add_tube(bm, [pts[6 + k], q], W * .025, 8, 0)
            add_sphere(bml, q + Vector((0, 0, W * .03)), W * .2, 0, 20, 10, scale=(1.2, 1, .35))
    _mesh(c, "body", bm, ["wood" if kind in ("tree", "willow", "bonsai") else "body", "stone"])
    if bml.verts:
        _mesh(c, "leaves", bml, ["leaf" if kind in ("tree", "willow", "bonsai") else ("white" if kind == "candelabra" else "accent"),
                                 "glow"])
    else:
        bml.free()
    return None


# ---------------------------------------------------------------- 6. crystals and polyhedra
def g_poly(c, kind):
    W, H, z0, rng = c.W, c.H, c.z0, c.rng
    bm = bmesh.new()
    if kind in ("icosa", "geodesic", "star", "frame"):
        sub = {"icosa": 0, "geodesic": 1, "star": 1, "frame": 0}[kind]
        tmp = bmesh.new()
        bmesh.ops.create_icosphere(tmp, subdivisions=sub, radius=1.0)
        if kind == "star":
            for v in tmp.verts:
                if len(v.link_edges) == 5:
                    v.co *= 1.9
        sc = Vector((W / 2, W / 2, H / 2))
        if kind in ("geodesic", "frame"):
            for e in tmp.edges:
                a, b = [Vector((p.x * sc.x, p.y * sc.y, p.z * sc.z + z0 + H / 2)) for p in (e.verts[0].co, e.verts[1].co)]
                add_cyl(bm, a, b, W * .012, 6, 0)
            for v in tmp.verts:
                add_sphere(bm, (v.co.x * sc.x, v.co.y * sc.y, v.co.z * sc.z + z0 + H / 2), W * .022, 0, 8, 6)
            tmp.free()
            _mesh(c, "body", bm, ["metal"])
            bm2 = bmesh.new()
            add_sphere(bm2, (0, 0, z0 + H / 2), W * .2, 0, 24, 16)
            _mesh(c, "core", bm2, ["glow"])
            return None
        k = 1.0 / (1.9 if kind == "star" else 1.0)
        for v in tmp.verts:
            v.co = Vector((v.co.x * sc.x * k, v.co.y * sc.y * k, v.co.z * sc.z * k + z0 + H / 2 * k))
        tmp.to_mesh(me := bpy.data.meshes.new("poly"))
        tmp.free()
        ob = bpy.data.objects.new("body", me)
        me.materials.append(c.m("body"))
        c.coll.objects.link(ob)
        return None
    if kind == "crystals":
        part_crystals(c.coll, c.mats, (0, 0, z0), H * .75, rng)
        return None
    if kind in ("gem", "cube", "octa"):
        if kind == "gem":
            ret = bmesh.ops.create_cone(bm, cap_ends=True, segments=8, radius1=W * .08, radius2=W / 2, depth=H * .55,
                                        matrix=Matrix.Translation((0, 0, z0 + H * .3)))
            ret2 = bmesh.ops.create_cone(bm, cap_ends=True, segments=8, radius1=W / 2, radius2=W * .3, depth=H * .25,
                                         matrix=Matrix.Translation((0, 0, z0 + H * .7)))
        elif kind == "cube":
            s = min(W, H) * .58
            m = Matrix.Translation((0, 0, z0 + s * .866 + H * .02)) @ Matrix.Rotation(math.radians(45), 4, "Z") @ \
                Matrix.Rotation(math.atan(1 / math.sqrt(2)), 4, "X") @ Matrix.Rotation(math.radians(45), 4, "Y")
            bmesh.ops.create_cube(bm, size=s, matrix=m)
        else:
            for sgn in (1, -1):
                bmesh.ops.create_cone(bm, cap_ends=True, segments=4, radius1=W / 2, radius2=0, depth=H / 2,
                                      matrix=Matrix.Translation((0, 0, z0 + H / 2 + sgn * H / 4)) @
                                      Matrix.Rotation(0 if sgn > 0 else math.pi, 4, "X"))
        ob = _mesh(c, "body", bm, ["body"], smooth=False)
        bm3 = bmesh.new()
        _ring(bm3, W * .14, z0 + H * .025, W * .02, 0)
        _mesh(c, "cradle", bm3, ["brass"])
        return None


# ---------------------------------------------------------------- 7. thick standing outlines
def _norm(pts):
    xs, zs = [p[0] for p in pts], [p[1] for p in pts]
    x0, x1, z0, z1 = min(xs), max(xs), min(zs), max(zs)
    return [((x - (x0 + x1) / 2) / (x1 - x0), (z - z0) / (z1 - z0)) for x, z in pts]


def _arc(cx, cz, r, a0, a1, n=12):
    return [(cx + r * math.cos(a0 + (a1 - a0) * k / n), cz + r * math.sin(a0 + (a1 - a0) * k / n)) for k in range(n + 1)]


def _outline(kind):
    if kind == "heart":
        return _heart_pts(1.0)
    if kind == "star":
        return _star_pts(1.0, 5, .45)
    if kind == "crescent":
        return _arc(0, 0, 1, -math.pi / 2, math.pi / 2, 24) + _arc(-.35, 0, .78, math.pi / 2 - .15, -math.pi / 2 + .15, 24)[1:-1]
    if kind == "leaf":
        right = [(.5 * math.sin(math.pi * t) ** .8 * (1 - .25 * t), t) for t in [k / 16 for k in range(17)]]
        return right + [(-x, z) for x, z in reversed(right[1:-1])]
    if kind == "house":
        return [(-.5, 0), (.5, 0), (.5, .6), (0, 1), (-.5, .6)]
    if kind == "keyhole":
        return [(-.32, 0), (.32, 0), (.14, .5)] + _arc(0, .7, .3, -math.radians(62), math.radians(242), 24)[0:] + [(-.14, .5)]
    if kind == "gothic":
        return [(-.5, 0), (.5, 0), (.5, .55)] + _arc(-.5, .55, 1.0, 0, math.radians(58), 10)[1:] + \
            _arc(.5, .55, 1.0, math.radians(122), math.pi, 10)[1:-1]
    if kind == "cloud":
        pts = [(-1.0, 0), (1.0, 0)]
        for cx, cz, r, a0, a1 in [(.75, .32, .32, -1.4, 1.9), (.3, .55, .45, .3, 2.5), (-.25, .5, .42, .5, 2.7),
                                  (-.72, .3, .3, 1.2, 4.6)]:
            pts += _arc(cx, cz, r, a0, a1, 8)
        return pts
    if kind == "drop":
        return [(math.sin(a) * .5 * (1 - math.cos(a)) / 2 ** .3, -math.cos(a) * .5 + .5) for a in
                [k / 32 * TAU for k in range(32)]]
    if kind == "fish":
        body = _arc(0, 0, 1.0, math.radians(30), math.radians(330), 24)
        return [(x * 1.0, z * .55) for x, z in body] + [(1.05, -.2), (1.5, -.6), (1.4, 0), (1.5, .6), (1.05, .2)]
    if kind == "bird":
        return [(-.9, .1), (-.4, -.05), (.3, -.1), (.7, .1), (.85, .35), (1.15, .38), (.85, .5), (.7, .7),
                (.45, .62), (.2, .45), (-.3, .5), (-.6, .4), (-1.1, .55), (-.95, .3)]
    if kind == "note":
        head = [(x - .25, z * .75) for x, z in _arc(0, 0, .3, math.radians(10), math.radians(350), 18)]
        return head + [(.05, .05), (.05, 1.0), (.4, .75), (.42, .55), (.12, .72), (.12, .05)][::-1][::-1]
    if kind == "flame":
        right = [(.42 * math.sin(math.pi * t) ** .6 * (1 - t) ** .3 + .08 * math.sin(t * 6), t) for t in
                 [k / 20 for k in range(21)]]
        return right + [(-x * .85 + .05 * math.sin(z * 7), z) for x, z in reversed(right[1:-1])]
    if kind == "bell":
        right = [(.5 * (1 - .55 * t ** .7) * (1 if t > .08 else 1.05), t) for t in [k / 16 for k in range(17)]]
        right[-1] = (.08, 1.0)
        return right + [(-x, z) for x, z in reversed(right)]
    if kind == "key":
        bow = _arc(0, .78, .22, math.radians(-60), math.radians(240), 24)
        return [(-.06, 0), (.18, 0), (.18, .06), (.06, .06), (.06, .12), (.16, .12), (.16, .18), (.06, .18),
                (.06, .58)] + bow[::-1][::-1] + [(-.06, .58)]
    return _arc(0, 0, 1, 0, TAU, 32)[:-1]


def g_outline(c, kind):
    W, H, z0 = c.W, c.H, c.z0
    wm = width_mod(c.r)
    pts = _norm(_outline(kind))
    pts = [(x * W * wm(z), z0 + z * H) for x, z in pts]
    clean = [pts[0]]
    for p in pts[1:]:
        if abs(p[0] - clean[-1][0]) + abs(p[1] - clean[-1][1]) > 1e-4:
            clean.append(p)
    if abs(clean[0][0] - clean[-1][0]) + abs(clean[0][1] - clean[-1][1]) < 1e-4:
        clean.pop()
    depth = min(W, H) * .32
    bm = bmesh.new()
    _extrude_outline(bm, clean, depth, 0)
    bmesh.ops.translate(bm, verts=list(bm.verts), vec=(0, -depth / 2, 0))
    ob = _mesh(c, "body", bm, ["body"], smooth=True)
    bev = ob.modifiers.new("bevel", "BEVEL")
    bev.width = depth * .42
    bev.segments = 6
    bev.limit_method = "ANGLE"
    sub = ob.modifiers.new("sub", "SUBSURF")
    sub.levels = 1
    return None


# ---------------------------------------------------------------- 8. spirals and shells
def g_spiral(c, kind):
    W, H, z0, rng = c.W, c.H, c.z0, c.rng
    bm = bmesh.new()
    if kind in ("nautilus", "conch"):
        n = 70
        for q in range(n):
            t = q / (n - 1)
            if kind == "nautilus":
                a = t * 2.6 * TAU
                rr = W * .45 * math.exp(-.28 * (2.6 * TAU - a) / 2)
                ctr = (rr * math.cos(a), 0, z0 + H * .5 + rr * math.sin(a))
                rad = rr * .55 + W * .01
            else:
                a = t * 4 * TAU
                rr = W * .32 * (1 - t) ** 1.1
                ctr = (rr * math.cos(a), rr * math.sin(a), z0 + H * .12 + H * .8 * t)
                rad = W * .26 * (1 - t) ** 1.2 + W * .02
            add_sphere(bm, ctr, rad, 0, 14, 10)
        ob = _mesh(c, "body", bm, ["body"])
        _remesh(ob, W / 70, 8)
        return None
    if kind == "ramp":
        turns, n = 3, 120
        verts = []
        for k in range(n):
            t = k / (n - 1)
            a = t * turns * TAU
            z = z0 + H * .9 * t
            for rr in (W * .15, W * .48):
                verts.append(bm.verts.new((rr * math.cos(a), rr * math.sin(a), z)))
        for k in range(n - 1):
            bm.faces.new((verts[2 * k], verts[2 * k + 1], verts[2 * k + 3], verts[2 * k + 2]))
        ob = _mesh(c, "body", bm, ["metal"])
        ob.modifiers.new("thick", "SOLIDIFY").thickness = W * .03
        return None
    if kind == "dna":
        for ph in (0, math.pi):
            pts = [(W * .35 * math.cos(t * 2.5 * TAU + ph), W * .35 * math.sin(t * 2.5 * TAU + ph), z0 + W * .05 + H * .9 * t)
                   for t in [k / 60 for k in range(61)]]
            add_tube(bm, pts, W * .05, 10, 0)
        for k in range(0, 61, 4):
            t = k / 60
            p0 = Vector((W * .35 * math.cos(t * 2.5 * TAU), W * .35 * math.sin(t * 2.5 * TAU), z0 + W * .05 + H * .9 * t))
            p1 = Vector((-p0.x, -p0.y, p0.z))
            add_cyl(bm, p0, p1, W * .018, 6, 1)
            add_sphere(bm, (p0 + p1) / 2, W * .04, 1, 10, 6)
        _mesh(c, "body", bm, ["body", "glow"])
        return None
    if kind == "band":
        n = 60
        verts = []
        for k in range(n):
            t = k / (n - 1)
            a = t * math.pi * 1.5
            half = W * .45 * (.7 + .3 * math.sin(math.pi * t))
            z = z0 + H * t
            for s in (-1, 1):
                verts.append(bm.verts.new((s * half * math.cos(a), s * half * math.sin(a), z)))
        for k in range(n - 1):
            bm.faces.new((verts[2 * k], verts[2 * k + 1], verts[2 * k + 3], verts[2 * k + 2]))
        ob = _mesh(c, "body", bm, ["metal"])
        ob.modifiers.new("thick", "SOLIDIFY").thickness = W * .04
        return None
    if kind == "stair":
        steps = 18
        for k in range(steps):
            a = k / steps * 1.6 * TAU
            z = z0 + H * .9 * k / steps
            m = Matrix.Rotation(a, 4, "Z") @ Matrix.Translation((W * .28, 0, z + H * .02)) @ Matrix.Diagonal((W * .36, W * .13, H * .03, 1))
            ret = bmesh.ops.create_cube(bm, size=1.0, matrix=m)
            for f in faces_of(ret["verts"]):
                f.material_index = 0
        for rr in (W * .1, W * .47):
            pts = [(rr * math.cos(t * 1.6 * TAU), rr * math.sin(t * 1.6 * TAU), z0 + H * .9 * t + H * .02 + H * .12 * (rr > W * .2))
                   for t in [k / 80 for k in range(81)]]
            add_tube(bm, pts, W * .012, 6, 1)
        for k in range(0, steps, 2):
            a = k / steps * 1.6 * TAU
            z = z0 + H * .9 * k / steps + H * .035
            add_cyl(bm, (W * .47 * math.cos(a), W * .47 * math.sin(a), z), (W * .47 * math.cos(a), W * .47 * math.sin(a), z + H * .12),
                    W * .008, 6, 1)
        _mesh(c, "body", bm, ["body", "brass"], smooth=False)
        return None


# ---------------------------------------------------------------- 9. rings
def g_rings(c, kind):
    W, H, z0, rng = c.W, c.H, c.z0, c.rng
    bm = bmesh.new()
    vert = Matrix.Rotation(math.pi / 2, 3, "X")
    if kind == "torus":
        R = min(W, H) * .4
        _ring(bm, R, z0 + R * 1.25, R * .25, 0, 64, tilt=vert)
        ret = bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((0, 0, z0 + R * .06)) @ Matrix.Diagonal((R * .8, R * .5, R * .12, 1)))
        for f in faces_of(ret["verts"]):
            f.material_index = 1
        _mesh(c, "body", bm, ["body", "brass"])
    elif kind == "gyro":
        R = min(W, H) * .46
        cz = z0 + R * 1.08
        for k, (ax, ang) in enumerate([("X", 90), ("Y", 90), ("X", 30), ("Y", -50)]):
            _ring(bm, R * (1 - .1 * k), cz, R * .04, 0, 64, tilt=Matrix.Rotation(math.radians(ang), 3, ax))
        add_cyl(bm, (0, 0, z0), (0, 0, cz - R), R * .05, 12, 0)
        add_cyl(bm, (0, 0, z0), (0, 0, z0 + R * .06), R * .35, 24, 0)
        _mesh(c, "body", bm, ["metal"])
        bm2 = bmesh.new()
        add_sphere(bm2, (0, 0, cz), R * .3, 0, 24, 16)
        _mesh(c, "core", bm2, ["glow"])
    elif kind == "chain":
        n = 4
        L = H / n * 1.25
        for k in range(n):
            m = Matrix.Rotation(math.pi / 2 if k % 2 else 0, 3, "Z") @ vert @ Matrix.Diagonal((W * .28, L * .5, 1))
            pts = [(math.cos(a), math.sin(a), 0) for a in [j / 48 * TAU for j in range(48)]]
            pts = [tuple(m @ Vector(p)) for p in pts]
            zc = z0 + L * .5 + k * L * .72
            add_tube(bm, [(x, y, z + zc) for x, y, z in pts], W * .06, 8, 0, closed=True)
        _mesh(c, "body", bm, ["metal"])
    elif kind == "stack":
        f = form_profile(c.r, "taper")
        z = z0
        k = 0
        while z < z0 + H * .9:
            R = W / 2 * f((z - z0) / H) * .82
            r_t = R * .28
            _ring(bm, R, z + r_t, r_t, k % 2, 48)
            z += r_t * 1.9
            k += 1
        _mesh(c, "body", bm, ["body", "accent"])
    elif kind == "crown":
        n = 8
        R = W * .42
        for k in range(n):
            a = k / n * TAU
            m = Matrix.Rotation(a + math.pi / 2, 3, "Z") @ vert
            rr = H * .42
            pts = [tuple(m @ Vector((rr * math.cos(q), rr * math.sin(q), 0))) for q in [j / 32 * TAU for j in range(32)]]
            add_tube(bm, [(x + R * math.cos(a), y + R * math.sin(a), z + z0 + rr + H * .05) for x, y, z in pts], W * .02, 6, 0,
                     closed=True)
        _ring(bm, R, z0 + H * .05, W * .03, 0)
        _mesh(c, "body", bm, ["metal"])
        bm2 = bmesh.new()
        add_sphere(bm2, (0, 0, z0 + H * .45), W * .14, 0, 20, 12)
        _mesh(c, "core", bm2, ["glow"])
    elif kind == "gate":
        R = min(W, H) * .44
        cz = z0 + R * 1.12
        _ring(bm, R, cz, R * .16, 0, 64, tilt=vert)
        ret = bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((0, 0, z0 + R * .06)) @ Matrix.Diagonal((R * 1.4, R * .5, R * .12, 1)))
        for f in faces_of(ret["verts"]):
            f.material_index = 0
        for a in (0, math.pi / 2, math.pi, 3 * math.pi / 2):
            add_cyl(bm, (R * .82 * math.cos(a), 0, cz + R * .82 * math.sin(a)), (R * .3 * math.cos(a), 0, cz + R * .3 * math.sin(a)),
                    R * .012, 6, 1)
        _mesh(c, "body", bm, ["body", "thread"])
        bm2 = bmesh.new()
        add_sphere(bm2, (0, 0, cz), R * .3, 0, 24, 16)
        _mesh(c, "core", bm2, ["moon"])
    return None


# ---------------------------------------------------------------- 10. radial: flowers, urchins, fans
def g_radial(c, kind):
    W, H, z0, rng = c.W, c.H, c.z0, c.rng
    bm = bmesh.new()
    if kind == "lotus":
        part_lotus(c.coll, c.mats, (0, 0, z0 - W * .12), W * 1.0, rng)
        return None
    if kind == "tulip":
        for k in range(6):
            a = k / 6 * TAU
            vs = add_sphere(bm, (0, 0, 0), 1.0, 0, 16, 12, scale=(W * .2, W * .06, H * .42))
            _xf(vs, Matrix.Translation((W * .14 * math.cos(a), W * .14 * math.sin(a), z0 + H * .55)) @
                Matrix.Rotation(a - math.pi / 2, 4, "Z") @ Matrix.Rotation(-.22 if k % 2 else -.12, 4, "X"))
        for side in (-1, 1):
            vs = add_sphere(bm, (0, 0, 0), 1.0, 1, 12, 8, scale=(W * .08, W * .03, H * .3))
            _xf(vs, Matrix.Translation((side * W * .22, 0, z0 + H * .22)) @ Matrix.Rotation(side * .5, 4, "Y"))
        _mesh(c, "body", bm, ["petal", "leaf"])
        return None
    if kind == "sunflower":
        add_tube(bm, [(0, 0, z0), (W * .04, 0, z0 + H * .4), (0, 0, z0 + H * .66)], W * .045, 10, 1)
        for side in (-1, 1):
            vs = add_sphere(bm, (0, 0, 0), 1.0, 1, 12, 8, scale=(W * .2, W * .04, W * .08))
            _xf(vs, Matrix.Translation((side * W * .18, 0, z0 + H * .3)) @ Matrix.Rotation(side * -.4, 4, "Y"))
        cz = z0 + H * .75
        rot = Matrix.Rotation(math.pi / 2, 4, "X")
        ret = bmesh.ops.create_cone(bm, cap_ends=True, segments=40, radius1=W * .22, radius2=W * .22, depth=W * .08,
                                    matrix=Matrix.Translation((0, 0, cz)) @ rot)
        for f in faces_of(ret["verts"]):
            f.material_index = 2
        for k in range(22):
            a = k / 22 * TAU
            vs = add_sphere(bm, (0, 0, 0), 1.0, 0, 10, 6, scale=(W * .12, W * .025, W * .05))
            _xf(vs, Matrix.Translation((W * .32 * math.cos(a), 0, cz + W * .32 * math.sin(a))) @ Matrix.Rotation(-a, 4, "Y"))
        _mesh(c, "body", bm, ["petal", "leaf", "wood"])
        return None
    if kind in ("urchin", "dandelion"):
        cz = z0 + H * (.5 if kind == "urchin" else .62)
        R = min(W, H) * (.32 if kind == "urchin" else .14)
        add_sphere(bm, (0, 0, cz), R, 0, 24, 16)
        n = 140 if kind == "urchin" else 160
        for k in range(n):
            y = 1 - 2 * (k + .5) / n
            rr = math.sqrt(1 - y * y)
            a = k * 2.39996
            d = Vector((rr * math.cos(a), rr * math.sin(a), y))
            if kind == "urchin":
                L = R * (.6 + .5 * rng.random())
                ret = bmesh.ops.create_cone(bm, cap_ends=True, segments=6, radius1=R * .06, radius2=0, depth=L,
                                            matrix=Matrix.Translation(Vector((0, 0, cz)) + d * (R + L / 2)) @
                                            d.to_track_quat("Z", "Y").to_matrix().to_4x4())
                for f in faces_of(ret["verts"]):
                    f.material_index = 0
            else:
                p1 = Vector((0, 0, cz)) + d * W * .4
                add_cyl(bm, Vector((0, 0, cz)) + d * R, p1, W * .0025, 4, 1)
                add_sphere(bm, p1, W * .014, 1, 6, 4)
        if kind == "dandelion":
            add_tube(bm, [(0, 0, z0), (W * .05, 0, cz - H * .3), (0, 0, cz - R)], W * .02, 8, 0)
            add_cyl(bm, (0, 0, z0), (0, 0, z0 + H * .03), W * .2, 24, 0)
        _mesh(c, "body", bm, ["body" if kind == "urchin" else "leaf", "white"])
        return None
    if kind == "sunburst":
        cz = z0 + H * .55
        rot = Matrix.Rotation(math.pi / 2, 4, "X")
        ret = bmesh.ops.create_cone(bm, cap_ends=True, segments=40, radius1=W * .18, radius2=W * .18, depth=W * .06,
                                    matrix=Matrix.Translation((0, 0, cz)) @ rot)
        for f in faces_of(ret["verts"]):
            f.material_index = 1
        for k in range(24):
            a = k / 24 * TAU
            L = W * (.42 if k % 2 else .3)
            add_cyl(bm, (W * .2 * math.cos(a), 0, cz + W * .2 * math.sin(a)), (L * math.cos(a), 0, cz + L * math.sin(a)),
                    W * .015, 6, 0)
        add_cyl(bm, (0, 0, z0), (0, 0, cz - W * .18), W * .025, 8, 0)
        add_cyl(bm, (0, 0, z0), (0, 0, z0 + H * .04), W * .2, 24, 0)
        _mesh(c, "body", bm, ["metal", "glow"])
        return None
    if kind == "fan":
        n = 15
        pivot = Vector((0, 0, z0 + H * .05))
        verts = []
        for k in range(n * 2 + 1):
            a = math.pi * (.1 + .8 * k / (n * 2))
            rr = W * .55 * (1 if k % 2 == 0 else .97)
            y = W * .025 * (1 if k % 2 else -1)
            verts.append(bm.verts.new(pivot + Vector((-math.cos(a) * rr, y, math.sin(a) * rr * H / W * 1.5))))
            verts.append(bm.verts.new(pivot + Vector((-math.cos(a) * rr * .35, y * .3, math.sin(a) * rr * .35 * H / W * 1.5))))
        for k in range(n * 2):
            f = bm.faces.new((verts[2 * k + 1], verts[2 * k], verts[2 * k + 2], verts[2 * k + 3]))
            f.material_index = 0
        for k in range(0, n * 2 + 1, 2):
            a = math.pi * (.1 + .8 * k / (n * 2))
            add_cyl(bm, pivot, pivot + Vector((-math.cos(a) * W * .58, 0, math.sin(a) * W * .58 * H / W * 1.5)), W * .006, 5, 1)
        add_sphere(bm, pivot, W * .03, 1, 10, 6)
        _mesh(c, "body", bm, ["petal", "wood"], smooth=False)
        return None
    if kind in ("pinecone", "artichoke"):
        f = form_profile(c.r, "egg")
        n = 120 if kind == "pinecone" else 60
        for k in range(n):
            t = .05 + .9 * k / n
            a = k * 2.39996
            rad = W / 2 * f(t)
            pos = Vector((rad * math.cos(a), rad * math.sin(a), z0 + H * .05 + H * .9 * t))
            sz = W * (.11 if kind == "pinecone" else .2) * (.5 + .5 * f(t))
            vs = add_sphere(bm, (0, 0, 0), 1.0, 0, 10, 6, scale=(sz * .55, sz * .18, sz * .8))
            _xf(vs, Matrix.Translation(pos) @ Matrix.Rotation(a + math.pi / 2, 4, "Z") @
                Matrix.Rotation(.9 if kind == "pinecone" else -.35, 4, "X"))
        rings = _rings_from(c, lambda t: f(t) * .85, c.z0 + H * .05, 30, .9)
        _lathe2(bm, rings, 24, 0)
        _mesh(c, "body", bm, ["body" if kind == "artichoke" else "wood"])
        return None


# ---------------------------------------------------------------- 11. architecture
def g_arch(c, kind):
    W, H, z0, rng, r = c.W, c.H, c.z0, c.rng, c.r
    wm = width_mod(r)
    if kind == "house":
        rr = dict(r, hang_count=0)
        body_house(c.coll, c.mats, rr, rng, z0, W, H)
        return None
    if kind == "lighthouse":
        part_lighthouse(c.coll, c.mats, (0, 0, z0), H / 1.55, rng)
        return None
    if kind == "windmill":
        part_windmill(c.coll, c.mats, (0, 0, z0), H / 1.3, rng)
        return None
    if kind == "bridge":
        part_bridge(c.coll, c.mats, (0, 0, z0), W * .55, rng)
        return None
    bm = bmesh.new()
    if kind == "temple":
        add_cyl(bm, (0, 0, z0), (0, 0, z0 + H * .04), W * .5, 48, 0)
        add_cyl(bm, (0, 0, z0 + H * .04), (0, 0, z0 + H * .08), W * .45, 48, 0)
        for k in range(10):
            a = k / 10 * TAU
            add_cyl(bm, (W * .38 * math.cos(a), W * .38 * math.sin(a), z0 + H * .08),
                    (W * .38 * math.cos(a), W * .38 * math.sin(a), z0 + H * .55), W * .03 * wm(.3), 12, 0)
        add_cyl(bm, (0, 0, z0 + H * .55), (0, 0, z0 + H * .62), W * .46, 48, 0)
        dome = [(W * .42 * math.cos(math.pi / 2 * q / 12), z0 + H * .62 + H * .3 * math.sin(math.pi / 2 * q / 12)) for q in range(13)]
        lathe(bm, dome, 48, 1)
        add_sphere(bm, (0, 0, z0 + H * .95), W * .035, 2, 12, 8)
        _mesh(c, "body", bm, ["body", "accent", "brass"])
        bm2 = bmesh.new()
        add_sphere(bm2, (0, 0, z0 + H * .3), W * .12, 0, 20, 12)
        _mesh(c, "core", bm2, ["glow"])
        return None
    if kind == "gate":
        for side in (-1, 1):
            m = Matrix.Translation((side * W * .38, 0, z0 + H * .3)) @ Matrix.Diagonal((W * .16, W * .2, H * .6, 1))
            ret = bmesh.ops.create_cube(bm, size=1.0, matrix=m)
            for f in faces_of(ret["verts"]):
                f.material_index = 0
            ret = bmesh.ops.create_cone(bm, cap_ends=True, segments=4, radius1=W * .1, radius2=0, depth=H * .2,
                                        matrix=Matrix.Translation((side * W * .38, 0, z0 + H * .7)))
            for f in faces_of(ret["verts"]):
                f.material_index = 1
        arc = _arc(-W * .3, z0 + H * .6, W * .6, 0, math.radians(56), 10) + _arc(W * .3, z0 + H * .6, W * .6, math.radians(124), math.pi, 10)[1:]
        add_tube(bm, [(x, 0, z) for x, z in arc], W * .06, 8, 0)
        door = [(-W * .3, z0), (W * .3, z0), (W * .3, z0 + H * .6)] + arc[::-1][1:-1] + [(-W * .3, z0 + H * .6)]
        _mesh(c, "body", bm, ["body", "accent"], smooth=False)
        bm2 = bmesh.new()
        _extrude_outline(bm2, door, W * .02, 0)
        _mesh(c, "door_glow", bm2, ["glow"], smooth=False)
        return None
    if kind == "castle":
        R = W * .32
        add_cyl(bm, (0, 0, z0), (0, 0, z0 + H * .78), R * wm(.4), 32, 0)
        add_cyl(bm, (0, 0, z0 + H * .78), (0, 0, z0 + H * .84), R * 1.18, 32, 0)
        for k in range(12):
            a = k / 12 * TAU
            m = Matrix.Translation((R * 1.1 * math.cos(a), R * 1.1 * math.sin(a), z0 + H * .88)) @ Matrix.Rotation(a, 4, "Z") @ \
                Matrix.Diagonal((R * .2, R * .28, H * .08, 1))
            ret = bmesh.ops.create_cube(bm, size=1.0, matrix=m)
            for f in faces_of(ret["verts"]):
                f.material_index = 0
        add_cyl(bm, (0, 0, z0 + H * .84), (0, 0, z0 + H * 1.05), W * .008, 6, 1)
        _mesh(c, "body", bm, ["body", "brass"], smooth=False)
        motif_windows(c.coll, c.mats, lambda t: (R * 1.0, z0 + H * (.15 + .6 * t)), W * .12, 5)
        return None
    if kind == "minaret":
        f = form_profile(r, "column", .3)
        rings = [(W * .16 * f(k / 30), z0 + H * .62 * k / 30) for k in range(31)]
        _lathe2(bm, rings, 16, 0)
        add_cyl(bm, (0, 0, z0 + H * .5), (0, 0, z0 + H * .53), W * .3, 24, 1)
        _ring(bm, W * .29, z0 + H * .58, W * .01, 1)
        onion = [(W * .2 * _cos_curve(PROFILES["onion"])(t), z0 + H * .62 + H * .3 * t) for t in [k / 20 for k in range(21)]]
        lathe(bm, onion, 24, 2)
        add_cyl(bm, (0, 0, z0 + H * .92), (0, 0, z0 + H), W * .01, 6, 1)
        _mesh(c, "body", bm, ["body", "brass", "accent"])
        return None


# ---------------------------------------------------------------- 12. creatures
def g_creature(c, kind):
    W, H, z0, rng = c.W, c.H, c.z0, c.rng
    bm = bmesh.new()
    if kind == "bird":
        motif_bird(c.coll, c.mats, (0, 0, z0), 0.0, min(W * .55, H * .5), rng, 0)
        return None
    if kind == "owl":
        f = form_profile(c.r, "egg", .3)
        _lathe2(bm, _rings_from(c, f, z0, 30, .9), 32, 0)
        for side in (-1, 1):
            rot = Matrix.Rotation(math.pi / 2, 4, "X")
            for rr, mi, dy in ((W * .16, 1, 0), (W * .07, 2, -W * .02)):
                ret = bmesh.ops.create_cone(bm, cap_ends=True, segments=24, radius1=rr, radius2=rr, depth=W * .03,
                                            matrix=Matrix.Translation((side * W * .15, -W * .4 + dy, z0 + H * .68)) @ rot)
                for fc in faces_of(ret["verts"]):
                    fc.material_index = mi
            ret = bmesh.ops.create_cone(bm, cap_ends=True, segments=6, radius1=W * .07, radius2=0, depth=H * .14,
                                        matrix=Matrix.Translation((side * W * .2, 0, z0 + H * .9)) @ Matrix.Rotation(side * -.3, 4, "Y"))
            for fc in faces_of(ret["verts"]):
                fc.material_index = 0
            vs = add_sphere(bm, (0, 0, 0), 1.0, 3, 12, 8, scale=(W * .08, W * .2, H * .28))
            _xf(vs, Matrix.Translation((side * W * .4, 0, z0 + H * .42)))
        ret = bmesh.ops.create_cone(bm, cap_ends=True, segments=6, radius1=W * .04, radius2=0, depth=W * .1,
                                    matrix=Matrix.Translation((0, -W * .44, z0 + H * .58)) @ Matrix.Rotation(math.pi / 2 + .4, 4, "X"))
        for fc in faces_of(ret["verts"]):
            fc.material_index = 4
        _mesh(c, "body", bm, ["body", "white", "dark", "accent", "brass"])
        return None
    if kind in ("fish", "whale"):
        long_ = W * (.5 if kind == "fish" else .55)
        tall = H * (.42 if kind == "fish" else .38)
        add_sphere(bm, (0, 0, z0 + tall * .95), 1.0, 0, 32, 20, scale=(long_, W * (.16 if kind == "fish" else .26), tall))
        if kind == "fish":
            tail = [(long_ * .85, z0 + tall), (long_ * 1.35, z0 + tall * 1.7), (long_ * 1.2, z0 + tall), (long_ * 1.35, z0 + tall * .3)]
            fin = [(-long_ * .2, z0 + tall * 1.8), (long_ * .3, z0 + tall * 1.85), (long_ * .1, z0 + tall * 2.4)]
        else:
            tail = [(long_ * .85, z0 + tall), (long_ * 1.2, z0 + tall * 1.6), (long_ * 1.5, z0 + tall * 2.0),
                    (long_ * 1.25, z0 + tall * 1.45), (long_ * 1.0, z0 + tall * 1.2)]
            fin = [(-long_ * .1, z0 + tall * .5), (long_ * .1, z0 + tall * .45), (0, z0 + tall * .1)]
        for pts in (tail, fin):
            _extrude_outline(bm, pts, W * .04, 1)
        add_sphere(bm, (-long_ * .7, -W * .12, z0 + tall * 1.15), W * .035, 2, 10, 6)
        ob = _mesh(c, "body", bm, ["body", "accent", "dark"])
        bpy.context.view_layer.update()
        return None
    if kind == "snail":
        add_sphere(bm, (0, 0, z0 + H * .12), 1.0, 1, 24, 12, scale=(W * .55, W * .16, H * .13))
        for side in (-1, 1):
            add_tube(bm, [(-W * .45, side * W * .05, z0 + H * .2), (-W * .55, side * W * .08, z0 + H * .45)], W * .015, 6, 1)
            add_sphere(bm, (-W * .55, side * W * .08, z0 + H * .47), W * .03, 2, 8, 6)
        n = 60
        for q in range(n):
            t = q / (n - 1)
            a = t * 2.4 * TAU
            rr = W * .3 * math.exp(-.3 * (2.4 * TAU - a) / 2)
            add_sphere(bm, (W * .08 + rr * math.cos(a), 0, z0 + H * .55 + rr * math.sin(a)), rr * .55 + W * .01, 0, 12, 8)
        ob = _mesh(c, "body", bm, ["body", "accent", "dark"])
        _remesh(ob, W / 70, 6)
        return None
    if kind == "jellyfish":
        zb = z0 + H * .5
        bell = [(W / 2 * math.cos(t * math.pi / 2) ** .7 * (1 + .05 * math.sin(t * 22)), zb + H * .45 * t) for t in [k / 20 for k in range(21)]]
        _lathe2(bm, bell, 48, 0, ribs=10, amp=.04, cap_b=False)
        ob = _mesh(c, "body", bm, ["body"])
        ob.modifiers.new("thick", "SOLIDIFY").thickness = W * .01
        bm2 = bmesh.new()
        for k in range(10):
            a = k / 10 * TAU
            pts = [(W * (.42 - .1 * u) * math.cos(a + .6 * math.sin(u * 5)), W * (.42 - .1 * u) * math.sin(a + .6 * math.sin(u * 5)),
                    zb - (zb - z0) * u) for u in [q / 14 for q in range(15)]]
            add_tube(bm2, pts, W * .014, 6, 0)
        _mesh(c, "tentacles", bm2, ["glass"])
        bm3 = bmesh.new()
        add_sphere(bm3, (0, 0, zb + H * .12), W * .14, 0, 20, 12)
        _mesh(c, "core", bm3, ["glow"])
        return None


# ---------------------------------------------------------------- 13. forms taken from the collected images
def _voxel_mesh(occ, sx, sy, sz, ox, oy, oz):
    """Outer faces of a voxel grid occ[x, y, z] as quads (numpy only, works inside Blender)."""
    import numpy as np
    nx, ny, nz = occ.shape
    pad = np.pad(occ, 1)
    quads = []
    dirs = [(0, 1, [(1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)]), (0, -1, [(0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)]),
            (1, 1, [(0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0)]), (1, -1, [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)]),
            (2, 1, [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]), (2, -1, [(0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0)])]
    for axis, step, corners in dirs:
        nb = np.roll(pad, -step, axis=axis)[1:-1, 1:-1, 1:-1]
        cells = np.argwhere(occ & ~nb)
        if len(cells):
            quads.append(cells[:, None, :] + np.array(corners)[None, :, :])
    q = np.concatenate(quads).reshape(-1, 3).astype(float)
    q[:, 0] = q[:, 0] * sx + ox
    q[:, 1] = q[:, 1] * sy + oy
    q[:, 2] = q[:, 2] * sz + oz
    me = bpy.data.meshes.new("voxels")
    me.from_pydata(q.tolist(), [], np.arange(len(q)).reshape(-1, 4).tolist())
    me.update()
    return me


def g_met(c, mode="turn", profile=None, mask=None):
    """A body whose outline comes from one picture of the dataset (machine/forms_from_images.py)."""
    import numpy as np
    W, H, z0 = c.W, c.H, c.z0
    if mode == "turn" or not mask:
        f = form_profile(c.r, _list_fn([max(0.02, v) for v in profile]), 0.3)
        z1 = _foot(c, f)
        rings = _rings_from(c, f, z1, 64)
        bm = bmesh.new()
        _lathe2(bm, rings, 72, 0, ribs=int(c.r.get("ribs", 0)) if c.r.get("ribbed") else 0, amp=0.03)
        _mesh(c, "body", bm, ["body"])
        return rings
    M = np.array([[ch == "1" for ch in row] for row in mask])[::-1].T        # M[x, z], z up
    nx, nz = M.shape
    ny = 36
    width = M.sum(axis=0) / nx                                              # width of every row (0..1)
    wm = width_mod(c.r)
    ys = (np.arange(ny) + 0.5) / ny - 0.5
    occ = np.zeros((nx, ny, nz), bool)
    for z in range(nz):
        half = 0.5 * min(1.0, 0.55 * width[z] / max(width.max(), 1e-6) + 0.15) * wm(z / nz)
        occ[:, :, z] = M[:, z][:, None] & (np.abs(ys)[None, :] <= half * 0.75)
    D = W * 0.75
    me = _voxel_mesh(occ, W / nx, D / ny, H / nz, -W / 2, -D / 2, z0)
    me.materials.append(c.m("body"))
    ob = bpy.data.objects.new("body", me)
    c.coll.objects.link(ob)
    _remesh(ob, max(W, H) / 70, 14)
    rows = [(W * 0.5 * float(width[min(nz - 1, int(t * nz))]) * 0.9, z0 + H * t) for t in [k / 16 for k in range(17)]]
    return rows


GENS = {"met": g_met, "lathe": g_lathe, "wire": g_wire, "tiers": g_tiers, "blobs": g_blobs, "branch": g_branch, "poly": g_poly,
        "outline": g_outline, "spiral": g_spiral, "rings": g_rings, "radial": g_radial, "arch": g_arch,
        "creature": g_creature}


def body_form(coll, mats, r, rng, z0, W, H):
    """Build the chosen form, then describe it for the rest of the builder (hanging, motifs, lights)."""
    spec = r.get("form_spec") or {"gen": "lathe", "args": {"p": "baluster"}}
    before = set(coll.objects)
    c = _ctx(coll, mats, r, rng, z0, W, H)
    rings = GENS[spec["gen"]](c, **spec.get("args", {}))
    new = [o for o in coll.objects if o not in before]
    bpy.context.view_layer.update()
    lo, hi = _bbox(new) if new else (Vector((-W / 2, -W / 2, z0)), Vector((W / 2, W / 2, z0 + H)))
    if lo.z < z0 - 0.001:                                  # nothing sinks into the plinth
        for o in new:
            o.location.z += z0 - lo.z
        bpy.context.view_layer.update()
        lo, hi = _bbox(new)
    top = hi.z
    h = max(0.05, top - z0)
    w = max(hi.x - lo.x, hi.y - lo.y)
    if not rings:
        rings = [(w * .42, z0 + h * t) for t in (.08, .3, .5, .7, .92)]
    ra = _radius_at(rings)
    up = [q for q in rings if q[1] > z0 + h * .45] or rings
    att_r, att_z = max(up, key=lambda q: q[0])
    info = {"top": Vector((0, 0, top)), "rim": ra(.88), "attach": [], "light": Vector((0, -w * .2, z0 + h * .55)),
            "height": top, "radius_at": ra, "max_len": max(0.03, att_z - z0 - 0.04), "outside_light": True,
            "width": w, "depth": hi.y - lo.y, "lathe": bool(spec.get("lathe"))}
    # the sound's rhythm: a ring of studs, one per onset, as big as the sound is loud at that moment
    onsets = (r.get("onsets") or [])[:28]
    if spec.get("lathe") and onsets:
        prof = _list_fn(r.get("profile") or [.5, .5])
        rad, z = ra(.5)
        bm = bmesh.new()
        for t in onsets:
            a = -math.pi / 2 + t * TAU
            add_sphere(bm, (rad * 1.01 * math.cos(a), rad * 1.01 * math.sin(a), z), W * (.008 + .014 * prof(t)), 0, 10, 6)
        new_mesh_object("rhythm_studs", bm, [mats["brass"]], coll)
    # hanging things only when the drawing shows them: a brass hoop carries them
    if r.get("hang_enabled"):
        R = att_r * 1.08
        bm = bmesh.new()
        add_tube(bm, [(R * math.cos(a), R * math.sin(a), att_z) for a in [j / 64 * TAU for j in range(64)]], .0025, 6, 0, closed=True)
        new_mesh_object("hang_hoop", bm, [mats["brass"]], coll)
        info["attach"] = ring_attach(rng, r["hang_count"], R, att_z - 0.002, 0.05)
    return info


BODIES["form"] = body_form
