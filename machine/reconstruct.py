"""
MY RECONSTRUCTION SCRIPT — the drawing  ->  detailed views  ->  3D models with the drawing's colours.

Every separate thing of the drawing (drawing_reader.layout cuts it out) is rebuilt in 3D:

  1. VIEWS   Zero123++ (local, free) draws six detailed views of the main thing around it
             (front-left, side, back...). This is the "three views, detailed" step: it shows what the
             thing looks like from the sides and the back, and it gives the colours and patterns there.
  2. SHAPE   TripoSR (local, free, MIT licence) turns the cut-out thing into a 3D mesh.
  3. COLOUR  my projection: every point of the mesh takes its colour from the picture that sees it best —
             the drawing itself for the front (its patterns stay sharp), the detailed views for the
             sides and the back, TripoSR's own colour where no picture sees it.

The result is saved as .npz (vertices, faces, colours); blender_builder places it in the scene.
Models download once from Hugging Face: TripoSR about 1.7 GB, Zero123++ about 3.5 GB.
"""
import os
import sys
import types
from pathlib import Path

import numpy as np
from PIL import Image

_TSR = None
_Z123 = None


def _device():
    import torch
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


def _stubs():
    """TripoSR imports rembg and torchmcubes; the machine cuts things out itself and uses
    scikit-image for marching cubes, so neither has to be installed."""
    if "rembg" not in sys.modules:
        sys.modules["rembg"] = types.ModuleType("rembg")
    try:
        import imageio  # noqa: F401
    except ImportError:
        sys.modules["imageio"] = types.ModuleType("imageio")
    if "torchmcubes" not in sys.modules:
        m = types.ModuleType("torchmcubes")

        def marching_cubes(vol, level):
            import torch
            from skimage import measure
            v = vol.detach().float().cpu().numpy()
            if not (v.min() < level < v.max()):
                return torch.zeros((0, 3)), torch.zeros((0, 3), dtype=torch.long)
            verts, faces, _, _ = measure.marching_cubes(v, level)
            verts = np.ascontiguousarray(verts[:, ::-1])        # the order torchmcubes uses
            return torch.from_numpy(verts.astype(np.float32)), torch.from_numpy(faces.astype(np.int64))
        m.marching_cubes = marching_cubes
        sys.modules["torchmcubes"] = m


def _new_vit_name(k):
    """TripoSR was saved with an older `transformers`; newer versions renamed the ViT layers."""
    import re
    k = re.sub(r"\.encoder\.layer\.(\d+)\.", r".layers.\1.", k)
    for a, b in ((".attention.attention.query.", ".attention.q_proj."), (".attention.attention.key.", ".attention.k_proj."),
                 (".attention.attention.value.", ".attention.v_proj."), (".attention.output.dense.", ".attention.o_proj."),
                 (".intermediate.dense.", ".mlp.fc1.")):
        k = k.replace(a, b)
    return re.sub(r"(\.layers\.\d+)\.output\.dense\.", r"\1.mlp.fc2.", k)


def _tsr_from_pretrained(model_id):
    import torch
    from huggingface_hub import hf_hub_download
    from omegaconf import OmegaConf
    from tsr.system import TSR
    if os.path.isdir(model_id):
        cfg_path, w_path = os.path.join(model_id, "config.yaml"), os.path.join(model_id, "model.ckpt")
    else:
        cfg_path = hf_hub_download(repo_id=model_id, filename="config.yaml")
        w_path = hf_hub_download(repo_id=model_id, filename="model.ckpt")
    cfg = OmegaConf.load(cfg_path)
    OmegaConf.resolve(cfg)
    model = TSR(cfg)
    try:
        ckpt = torch.load(w_path, map_location="cpu", weights_only=True)
    except TypeError:
        ckpt = torch.load(w_path, map_location="cpu")
    want = set(model.state_dict().keys())
    fixed = {}
    for k, v in ckpt.items():
        if k not in want:
            k2 = _new_vit_name(k)
            if k2 in want:
                k = k2
        fixed[k] = v
    missing, unexpected = model.load_state_dict(fixed, strict=False)
    if missing:
        raise RuntimeError(f"TripoSR weights do not fit ({len(missing)} missing, e.g. {missing[:3]}; "
                           f"unexpected e.g. {list(unexpected)[:3]})")
    return model


def load_tsr(model_id="stabilityai/TripoSR"):
    global _TSR
    if _TSR is None:
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        _stubs()
        root = Path(__file__).resolve().parent.parent
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        model = _tsr_from_pretrained(model_id)
        model.renderer.set_chunk_size(8192)
        dev = _device()
        try:
            model.to(dev)
        except Exception:
            dev = "cpu"
            model.to(dev)
        _TSR = (model, dev)
    return _TSR


def load_zero123(model_id="sudo-ai/zero123plus-v1.2"):
    global _Z123
    if _Z123 is None:
        import torch
        from diffusers import DiffusionPipeline, EulerAncestralDiscreteScheduler
        pipe = DiffusionPipeline.from_pretrained(model_id, custom_pipeline="sudo-ai/zero123plus-pipeline",
                                                 torch_dtype=torch.float32, trust_remote_code=True)
        pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config,
                                                                     timestep_spacing="trailing")
        _Z123 = pipe.to(_device())
    return _Z123


# ------------------------------------------------------------------ helpers
def _square(rgba, ratio=0.85, size=512, bg=0.5):
    """The thing centred on a square grey background (how TripoSR and Zero123++ like it)."""
    a = np.asarray(rgba.convert("RGBA")).astype(np.float32) / 255
    ys, xs = np.where(a[..., 3] > 0.5)
    a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = a.shape[:2]
    S = int(max(h, w) / ratio)
    out = np.full((S, S, 4), 0.0, np.float32)
    out[(S - h) // 2:(S - h) // 2 + h, (S - w) // 2:(S - w) // 2 + w] = a
    rgb = out[..., :3] * out[..., 3:] + bg * (1 - out[..., 3:])
    return Image.fromarray((rgb * 255).astype(np.uint8)).resize((size, size), Image.LANCZOS)


def _fg_box(mask):
    ys, xs = np.where(mask)
    return xs.min(), xs.max(), ys.min(), ys.max()


def _project(V, right, up):
    return V @ right, V @ up


def _zbuffer_visible(pu, pv, depth, G=200, eps=0.02):
    """Which points are not hidden behind others (seen along `depth`, small = near)."""
    u = (pu - pu.min()) / max(np.ptp(pu), 1e-9)
    v = (pv - pv.min()) / max(np.ptp(pv), 1e-9)
    iu = np.clip((u * (G - 1)).astype(int), 0, G - 1)
    iv = np.clip((v * (G - 1)).astype(int), 0, G - 1)
    cell = iv * G + iu
    zb = np.full(G * G, np.inf)
    np.minimum.at(zb, cell, depth)
    # a point is visible if it is near the front surface of its cell or a neighbour cell
    zb2 = zb.reshape(G, G)
    from scipy import ndimage
    zb2 = ndimage.minimum_filter(np.where(np.isinf(zb2), 1e9, zb2), size=3)
    return depth <= zb2.reshape(-1)[cell] + eps * max(np.ptp(depth), 1e-9)


def _sample(img, mask, pu, pv):
    """Colour of each point from a picture whose object fills `mask` (projection aligned by the boxes)."""
    x0, x1, y0, y1 = _fg_box(mask)
    u = (pu - pu.min()) / max(np.ptp(pu), 1e-9)
    v = (pv - pv.min()) / max(np.ptp(pv), 1e-9)
    px = np.clip((x0 + u * (x1 - x0)).astype(int), 0, img.shape[1] - 1)
    py = np.clip((y1 - v * (y1 - y0)).astype(int), 0, img.shape[0] - 1)
    return img[py, px, :3], mask[py, px]


def _cam(az_deg, el_deg, sign):
    """Our frame: the drawing is seen from -y, z up. Azimuth turns the camera around z."""
    a, e = np.radians(az_deg) * sign, np.radians(el_deg)
    d = np.array([np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e)])   # object -> camera
    right = np.cross(-d, [0, 0, 1.0])
    right /= np.linalg.norm(right) + 1e-9
    up = np.cross(right, -d)
    return d, right, up


# Zero123++ v1.2: six views, 2 columns x 3 rows, 320 px each
Z123_VIEWS = [(30, 20), (90, -10), (150, 20), (210, -10), (270, 20), (330, -10)]


def split_views(grid):
    g = np.asarray(grid.convert("RGB")).astype(np.float32) / 255
    h, w = g.shape[0] // 3, g.shape[1] // 2
    out = []
    for k in range(6):
        r, c = divmod(k, 2)
        v = g[r * h:(r + 1) * h, c * w:(c + 1) * w]
        mask = np.abs(v - np.median(np.concatenate([v[0], v[-1], v[:, 0], v[:, -1]]), axis=0)).max(axis=2) > 0.08
        from scipy import ndimage
        mask = ndimage.binary_opening(mask, iterations=1)
        mask = ndimage.binary_fill_holes(mask)
        out.append((v, mask))
    return out


def _silhouette_iou(V, right, up, mask, G=64):
    pu, pv = _project(V, right, up)
    u = (pu - pu.min()) / max(np.ptp(pu), 1e-9)
    v = (pv - pv.min()) / max(np.ptp(pv), 1e-9)
    sil = np.zeros((G, G), bool)
    sil[np.clip(((1 - v) * (G - 1)).astype(int), 0, G - 1), np.clip((u * (G - 1)).astype(int), 0, G - 1)] = True
    from scipy import ndimage
    sil = ndimage.binary_closing(sil, iterations=2)
    x0, x1, y0, y1 = _fg_box(mask)
    m = np.asarray(Image.fromarray(mask[y0:y1 + 1, x0:x1 + 1].astype(np.uint8) * 255).resize((G, G))) > 127
    return (sil & m).sum() / max(1, (sil | m).sum())


# ------------------------------------------------------------------ the steps
def detailed_views(rgba, out_png, seed=0, model_id="sudo-ai/zero123plus-v1.2", steps=30):
    """Step 1: six detailed views of the thing (Zero123++)."""
    import torch
    pipe = load_zero123(model_id)
    cond = _square(rgba, 0.8, 320, bg=1.0)
    g = torch.Generator("cpu").manual_seed(int(seed) % (2 ** 31))
    try:
        img = pipe(cond, num_inference_steps=steps, generator=g).images[0]
    except TypeError:
        img = pipe(cond, num_inference_steps=steps).images[0]
    img.save(out_png)
    return out_png


def reconstruct(rgba_path, out_npz, views_png=None, model_id="stabilityai/TripoSR", resolution=320,
                sym=0.0, stands=False, input_view=-1):
    """Steps 2 and 3: TripoSR mesh, then colours projected from the drawing and the views.
    input_view = 0..5: TripoSR is shown that one of the six views instead of the flat front picture
    (a view from an angle shows the front, a side and the top at once, so depth is seen, not guessed);
    the model is then turned back so that its front faces the drawing. -1 = the front picture."""
    import torch
    import trimesh
    model, dev = load_tsr(model_id)
    rgba = Image.open(rgba_path).convert("RGBA")
    img, pose = _square(rgba, 0.85, 512), None
    if input_view is not None and input_view >= 0 and views_png and os.path.exists(views_png):
        try:
            vimg, vmask = split_views(Image.open(views_png))[int(input_view)]
            if vmask.sum() > 400:
                va = np.dstack([(vimg * 255).astype(np.uint8), (vmask * 255).astype(np.uint8)])
                img = _square(Image.fromarray(va, "RGBA"), 0.85, 512)
                pose = Z123_VIEWS[int(input_view)]
        except Exception as e:
            print("view as input skipped:", type(e).__name__, e)
    with torch.no_grad():
        try:
            codes = model([img], device=dev)
        except Exception:
            model.to("cpu")
            dev = "cpu"
            codes = model([img], device="cpu")
        mesh = None
        for res in dict.fromkeys((resolution, 256)):          # finer grid first; the usual one if memory runs out
            try:
                mesh = model.extract_mesh(codes, True, resolution=res)[0]
                break
            except Exception as e:
                print(f"mesh at resolution {res} failed:", type(e).__name__)
        if mesh is None:
            model.to("cpu")
            mesh = model.extract_mesh(model([img], device="cpu"), True, resolution=256)[0]
    return colourise(mesh, rgba, out_npz, views_png, sym=sym, stands=stands, pose=pose)


def depth_profile(views, n=128):
    """How deep the thing is at each height (bottom -> top), as a fraction of its height, measured in the
    two side views (azimuth 90 and 270 degrees). Generous on purpose: the deeper of the two views, and the
    deepest row nearby, so a thin wide part (a dish, a plate, a brim) keeps its full depth."""
    from scipy import ndimage
    profs = []
    for k in (1, 4):
        img, mask = views[k]
        if mask.sum() < 200:
            continue
        x0, x1, y0, y1 = _fg_box(mask)
        H = max(1, y1 - y0)
        rows = np.linspace(y1, y0, n).astype(int)
        profs.append(np.array([mask[r].sum() for r in rows], float) / H)
    if not profs:
        return None
    d = np.max(profs, axis=0)
    d = ndimage.maximum_filter1d(d, size=max(3, n // 16))      # +-3% of the height: views are a little tilted
    return np.maximum(ndimage.gaussian_filter1d(d, 1.0), 0.03)


def depth_from_views(V, views):
    """Only what clearly contradicts the side views is changed: a lump that sticks out further than the
    views show at that height (TripoSR guessing the back wrongly) is pressed back. Nothing is flattened
    or stretched: whatever lies inside the depth the views show stays exactly as it is.
    (V: height 1, z up, front = -y)"""
    d = depth_profile(views)
    if d is None:
        return V
    V = V.copy()
    n = len(d)
    zi = np.clip((V[:, 2] * (n - 1)).round().astype(int), 0, n - 1)
    c = np.median(V[:, 1])                                   # the middle plane of the body
    half = np.maximum(d[zi] / 2 * 1.25, 0.04)                # a quarter more than the views show: generous
    t = (V[:, 1] - c) / half
    a = np.abs(t)
    t = np.where(a > 1.0, np.sign(t) * (1.0 + 0.2 * np.tanh((a - 1.0) / 0.2)), t)
    V[:, 1] = c + t * half
    return V


def _normalise(V):
    V = V.copy()
    V[:, 0] -= (V[:, 0].max() + V[:, 0].min()) / 2
    V[:, 1] -= (V[:, 1].max() + V[:, 1].min()) / 2
    V[:, 2] -= V[:, 2].min()
    return V / max(V[:, 2].max(), 1e-6)


def colourise(mesh, rgba, out_npz, views_png=None, sym=0.0, stands=False, pose=None):
    """Orient TripoSR's mesh like the drawing, refine it, and give it the drawing's colours."""
    import trimesh
    # keep the main pieces (floating crumbs go)
    parts = mesh.split(only_watertight=False)
    if len(parts) > 1:
        parts = sorted(parts, key=lambda m: -len(m.faces))
        keep = [p for p in parts if len(p.faces) > 0.04 * len(parts[0].faces)]
        mesh = trimesh.util.concatenate(keep)
    if mesh.volume < 0:
        mesh.invert()
    # smooth away the little steps of marching cubes, without shrinking the shape (Taubin)
    try:
        trimesh.smoothing.filter_taubin(mesh, lamb=0.5, nu=0.53, iterations=12)
    except Exception:
        pass
    # TripoSR: input camera at +x, z up, image right = +y  ->  ours: camera at -y, image right = +x
    V = np.asarray(mesh.vertices)
    V = np.stack([V[:, 1], -V[:, 0], V[:, 2]], axis=1)
    turn = None
    if pose is not None:                # TripoSR saw a view from an angle: turn the model back to the drawing's front
        fmask = np.asarray(rgba)[..., 3] > 127
        best = None
        for sg in (1, -1):              # which way Zero123++ turns: the one whose front matches the drawing
            d, right, up = _cam(pose[0], pose[1], sg)
            Vt = _normalise(V[:, :1] * right[None, :] - V[:, 1:2] * d[None, :] + V[:, 2:3] * up[None, :])
            sc = _silhouette_iou(Vt, np.array([1.0, 0, 0]), np.array([0, 0, 1.0]), fmask)
            if best is None or sc > best[0]:
                best = (sc, sg, Vt)
        turn, V = best[1], best[2]
        print(f"model turned back from view {pose}: front matches the drawing {best[0]:.2f}")
    V = _normalise(V)
    # the six views know how deep the thing is at every height: TripoSR's guess of the back is held to that
    if views_png and os.path.exists(views_png):
        try:
            V = depth_from_views(V, split_views(Image.open(views_png)))
            V[:, 1] -= (V[:, 1].max() + V[:, 1].min()) / 2
        except Exception as e:
            print("depth from the views skipped:", type(e).__name__, e)
    mesh = trimesh.Trimesh(V, mesh.faces, vertex_colors=mesh.visual.vertex_colors, process=False)
    try:
        trimesh.smoothing.filter_taubin(mesh, lamb=0.5, nu=0.53, iterations=10)
    except Exception:
        pass
    if sym >= 0.9:                    # the drawn thing is mirror-symmetric: the model is made exactly symmetric
        try:                          # every point moves half-way to the mirror image of its opposite point
            from scipy.spatial import cKDTree
            vv = np.asarray(mesh.vertices).copy()
            for _ in range(2):
                mir = vv * np.array([-1.0, 1.0, 1.0])
                dist, idx = cKDTree(vv).query(mir)
                near = dist < 0.08
                vv[near] = 0.5 * (vv[near] + (vv[idx] * np.array([-1.0, 1.0, 1.0]))[near])
            mesh = trimesh.Trimesh(vv, mesh.faces, vertex_colors=mesh.visual.vertex_colors, process=False)
        except Exception as e:
            print("symmetry skipped:", type(e).__name__, e)
    if stands:                        # a standing thing gets a flat base
        vv = np.asarray(mesh.vertices).copy()
        vv[vv[:, 2] < 0.012, 2] = 0.0
        mesh = trimesh.Trimesh(vv, mesh.faces, vertex_colors=mesh.visual.vertex_colors, process=False)
    if len(mesh.faces) > 60000:                              # the texture carries the detail: a lighter mesh
        try:
            from scipy.spatial import cKDTree
            old_v, old_c = np.asarray(mesh.vertices), mesh.visual.vertex_colors.copy()
            mesh = mesh.simplify_quadric_decimation(face_count=60000)
            mesh = trimesh.Trimesh(mesh.vertices, mesh.faces,
                                   vertex_colors=old_c[cKDTree(old_v).query(mesh.vertices)[1]], process=False)
        except Exception as e:
            print("decimation skipped:", e)
    if len(mesh.vertices) < 12000:                        # finer mesh = sharper colours (only for small meshes)
        base_c = mesh.visual.vertex_colors[:, :3].astype(np.float32) / 255
        v2, f2 = trimesh.remesh.subdivide(mesh.vertices, mesh.faces)
        # colours of the new points: TripoSR colour of the nearest old point
        from scipy.spatial import cKDTree
        idx = cKDTree(mesh.vertices).query(v2)[1]
        mesh = trimesh.Trimesh(v2, f2, process=False)
        base = base_c[idx]
    else:
        base = mesh.visual.vertex_colors[:, :3].astype(np.float32) / 255
    V, N = np.asarray(mesh.vertices), np.asarray(mesh.vertex_normals)

    # the pictures that can colour it: the drawing (front, sharpest) and the six detailed views
    a = np.asarray(rgba).astype(np.float32) / 255
    sources = [(_cam(0, 0, 1), a[..., :3], a[..., 3] > 0.5, 2, 3.0)]
    if views_png and os.path.exists(views_png):
        views = split_views(Image.open(views_png))
        sign = 1                                               # which way Zero123++ turns
        try:
            if turn is not None:
                raise StopIteration
            v90, m90 = views[1]
            ip = _silhouette_iou(V, *_cam(90, -10, 1)[1:], m90)
            im = _silhouette_iou(V, *_cam(90, -10, -1)[1:], m90)
            sign = 1 if ip >= im else -1
        except StopIteration:
            sign = turn
        except Exception:
            pass
        for (az, el), (vimg, vmask) in zip(Z123_VIEWS, views):
            if vmask.sum() >= 50:
                sources.append((_cam(az, el, sign), vimg, vmask, 4, 1.0))
    C = _colours_at(V, N, V, sources, base)
    mx, mn = C.max(1), C.min(1)                                  # gilded parts: warm, saturated, bright -> metal
    sat = (mx - mn) / np.maximum(mx, 1e-6)
    metal = ((C[:, 0] >= C[:, 1]) & (C[:, 1] >= C[:, 2]) & (sat > 0.35) & (mx > 0.45)).astype(np.float32)
    out = dict(verts=V.astype(np.float32), faces=np.asarray(mesh.faces, np.int32),
               cols=np.clip(C, 0, 1).astype(np.float32), metal=metal)
    tex = None
    try:                                                         # a real texture: sharp patterns
        tex = str(Path(out_npz).with_name(Path(out_npz).stem + "_tex.png"))   # never the cut-out picture itself
        out.update(bake_texture(V, np.asarray(mesh.faces), N, sources, C, tex))
        out["texture"] = np.array(tex)
    except Exception as e:
        print("texture bake skipped:", type(e).__name__, e)
        tex = None
    np.savez_compressed(out_npz, **out)
    return {"verts": int(len(V)), "faces": int(len(mesh.faces)), "views": bool(views_png), "texture": bool(tex)}


def _colours_at(P, Nrm, ref, sources, fallback, sharp=1.0):
    """Colour of each point from the picture that sees it most squarely (soft choice, so seams stay calm)."""
    acc = fallback * 0.02
    wsum = np.full(len(P), 0.02)
    for (d, right, up), img, mask, power, mult in sources:
        pu_r, pv_r = ref @ right, ref @ up                       # the shape's extent seen from this side
        pu, pv = P @ right, P @ up
        # visible: not behind another part of the shape (depth buffer on the reference points)
        G = 256
        u = (pu - pu_r.min()) / max(np.ptp(pu_r), 1e-9)
        v = (pv - pv_r.min()) / max(np.ptp(pv_r), 1e-9)
        ur = (pu_r - pu_r.min()) / max(np.ptp(pu_r), 1e-9)
        vr = (pv_r - pv_r.min()) / max(np.ptp(pv_r), 1e-9)
        dr, dp = -(ref @ d), -(P @ d)
        cr = np.clip((vr * (G - 1)).astype(int), 0, G - 1) * G + np.clip((ur * (G - 1)).astype(int), 0, G - 1)
        zb = np.full(G * G, np.inf)
        np.minimum.at(zb, cr, dr)
        from scipy import ndimage
        zb = ndimage.minimum_filter(np.where(np.isinf(zb), 1e9, zb).reshape(G, G), size=3).ravel()
        cp = np.clip((v * (G - 1)).astype(int), 0, G - 1) * G + np.clip((u * (G - 1)).astype(int), 0, G - 1)
        vis = dp <= zb[cp] + 0.02 * max(np.ptp(dr), 1e-9)
        x0, x1, y0, y1 = _fg_box(mask)
        px = np.clip((x0 + u * (x1 - x0)).astype(int), 0, img.shape[1] - 1)
        py = np.clip((y1 - v * (y1 - y0)).astype(int), 0, img.shape[0] - 1)
        w = np.clip(Nrm @ d, 0, 1) ** (power * sharp) * vis * mask[py, px] * mult
        acc += img[py, px, :3] * w[:, None]
        wsum += w
    return acc / wsum[:, None]


def bake_texture(V, F, N, sources, vcols, out_png, T=2048):
    """UV-unwrap the mesh (xatlas) and paint a texture from the pictures, texel by texel."""
    import xatlas
    vmap, idx, uvs = xatlas.parametrize(V.astype(np.float32), F.astype(np.uint32))
    V2, N2, C2 = V[vmap], N[vmap], vcols[vmap]
    F2 = idx.astype(np.int64)
    # which triangle covers each texel (an id map drawn with PIL)
    from PIL import ImageDraw
    idm = Image.new("RGB", (T, T), (0, 0, 0))
    dr = ImageDraw.Draw(idm)
    tuv = uvs[F2] * (T - 1)
    for k, tri in enumerate(tuv):
        n = k + 1
        dr.polygon([(tri[0][0], T - 1 - tri[0][1]), (tri[1][0], T - 1 - tri[1][1]), (tri[2][0], T - 1 - tri[2][1])],
                   fill=(n & 255, (n >> 8) & 255, (n >> 16) & 255))
    ida = np.asarray(idm).astype(np.int64)
    fid = ida[..., 0] + (ida[..., 1] << 8) + (ida[..., 2] << 16) - 1
    ys, xs = np.where(fid >= 0)
    f = fid[ys, xs]
    # barycentric coordinates of each texel in its triangle
    p = np.stack([xs, T - 1 - ys], 1).astype(np.float64)
    A, B, Cc = tuv[f, 0], tuv[f, 1], tuv[f, 2]
    v0, v1, v2 = B - A, Cc - A, p - A
    d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
    d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
    den = d00 * d11 - d01 * d01
    den[np.abs(den) < 1e-12] = 1e-12
    bv = (d11 * d20 - d01 * d21) / den
    bw = (d00 * d21 - d01 * d20) / den
    bu = 1 - bv - bw
    bary = np.clip(np.stack([bu, bv, bw], 1), 0, 1)
    bary /= bary.sum(1, keepdims=True)
    tri = F2[f]
    P = (V2[tri] * bary[..., None]).sum(1)
    Nn = (N2[tri] * bary[..., None]).sum(1)
    Nn /= np.linalg.norm(Nn, axis=1, keepdims=True) + 1e-9
    fb = (C2[tri] * bary[..., None]).sum(1)
    col = _colours_at(P, Nn, V, sources, fb, sharp=2.0)
    tex = np.zeros((T, T, 3), np.float32)
    tex[ys, xs] = col
    filled = np.zeros((T, T), bool)
    filled[ys, xs] = True
    from scipy import ndimage                                     # pad the islands so seams do not show
    ind = ndimage.distance_transform_edt(~filled, return_distances=False, return_indices=True)
    tex = tex[ind[0], ind[1]]
    Image.fromarray((np.clip(tex, 0, 1) * 255).astype(np.uint8)).save(out_png)
    # the material of every texel, from how it is drawn: gilded metal / glazed (porcelain, enamel) / matt
    mx, mn = tex.max(2), tex.min(2)
    sat = (mx - mn) / np.maximum(mx, 1e-6)
    warm = (tex[..., 0] >= tex[..., 1]) & (tex[..., 1] >= tex[..., 2])
    metal = ndimage.median_filter((warm & (sat > 0.38) & (mx > 0.5)).astype(np.float32), size=9)
    glazed = ndimage.median_filter(((sat < 0.22) & (mx > 0.6)).astype(np.float32), size=9)
    rough = np.clip(0.55 - 0.3 * glazed - 0.27 * metal, 0.18, 0.7)
    mr = np.zeros((T, T, 3), np.float32)
    mr[..., 1], mr[..., 2] = rough, metal
    Image.fromarray((mr * 255).astype(np.uint8)).save(out_png[:-4] + "_mr.png")
    return {"tex_verts": V2.astype(np.float32), "tex_faces": F2.astype(np.int32), "tex_uvs": uvs.astype(np.float32),
            "tex_metal_src": C2.astype(np.float32)}


def preview(npz_path, out_png, size=320):
    """A quick picture of the reconstructed thing (front, points coloured), for the website."""
    z = np.load(npz_path)
    V, C = z["verts"], z["cols"]
    order = np.argsort(-V[:, 1])                          # far first, near last
    u = (V[:, 0] - V[:, 0].min()) / max(np.ptp(V[:, 0]), 1e-9)
    v = (V[:, 2] - V[:, 2].min()) / max(np.ptp(V[:, 2]), 1e-9)
    s = max(np.ptp(V[:, 0]), np.ptp(V[:, 2]))
    k = 0.85 * size / max(s, 1e-9)
    cx = size / 2 + (u - 0.5) * np.ptp(V[:, 0]) * k
    cy = size / 2 - (v - 0.5) * np.ptp(V[:, 2]) * k
    img = np.full((size, size, 3), 0.93, np.float32)
    xi, yi = np.clip(cx.astype(int), 0, size - 1), np.clip(cy.astype(int), 0, size - 1)
    for dx in (0, 1):
        for dy in (0, 1):
            img[np.clip(yi[order] + dy, 0, size - 1), np.clip(xi[order] + dx, 0, size - 1)] = C[order]
    Image.fromarray((img * 255).astype(np.uint8)).save(out_png)
    return out_png


def turned(rgba_path, out_npz, segments=256):
    """A symmetric thing (a vase, a tiered lamp, a fountain...): turned on a potter's wheel from the
    drawing's own outline, row by row, so the outline is exactly the drawn one and stays crisp.
    Colours: the drawing wrapped around it, each point takes the drawn colour at its place."""
    from scipy import ndimage
    a = np.asarray(Image.open(rgba_path).convert("RGBA")).astype(np.float32) / 255
    m = a[..., 3] > 0.5
    ys, xs = np.where(m)
    y0, y1 = ys.min(), ys.max()
    cx = (xs.min() + xs.max()) / 2
    rows = np.arange(y1, y0 - 1, -1)                        # bottom -> top
    half = np.array([m[y].sum() / 2.0 for y in rows])      # area-true half width of each row
    half = ndimage.median_filter(half, size=3)
    H = float(y1 - y0)
    n = len(rows)
    segs = segments
    phi = np.linspace(0, 2 * np.pi, segs, endpoint=False)
    R = half[:, None] / H                                   # height 1
    Z = (np.arange(n) / max(1, n - 1))[:, None].repeat(segs, 1)
    X = R * np.cos(phi)[None, :]
    Y = R * np.sin(phi)[None, :]
    V = np.stack([X, Y, Z], -1).reshape(-1, 3)
    # colours: the drawn colour at x = centre + r cos(phi) in the same row (front and, mirrored, back)
    px = np.clip((cx + (half[:, None] * np.cos(phi)[None, :])).round().astype(int), 0, a.shape[1] - 1)
    py = rows[:, None].repeat(segs, 1)
    C = a[py, px, :3]
    inside = m[py, px]
    if (~inside).any():                                     # outside the drawn shape: nearest drawn colour
        idx = ndimage.distance_transform_edt(~m, return_distances=False, return_indices=True)
        C = np.where(inside[..., None], C, a[idx[0][py, px], idx[1][py, px], :3])
    C = C.reshape(-1, 3)
    F = []
    for i in range(n - 1):
        for j in range(segs):
            p, q = i * segs + j, i * segs + (j + 1) % segs
            F += [(p, q, q + segs), (p, q + segs, p + segs)]
    # caps
    V = np.vstack([V, [[0, 0, 0], [0, 0, 1]]])
    C = np.vstack([C, C[:segs].mean(0), C[-segs:].mean(0)])
    b, t = len(V) - 2, len(V) - 1
    for j in range(segs):
        F += [(b, (j + 1) % segs, j), (t, (n - 1) * segs + j, (n - 1) * segs + (j + 1) % segs)]
    np.savez_compressed(out_npz, verts=V.astype(np.float32), faces=np.asarray(F, np.int32),
                        cols=np.clip(C, 0, 1).astype(np.float32))
    return {"verts": int(len(V)), "faces": len(F), "views": False, "how": "turned from the drawn outline"}


# ------------------------------------------------------------------ 3D from the detailed views (visual hull)
def _view_masks(rgba, views_png):
    """The silhouettes and pictures: the drawing (front) + the six detailed views."""
    a = np.asarray(rgba.convert("RGBA")).astype(np.float32) / 255
    out = [((0, 0), a[..., :3], a[..., 3] > 0.5)]
    for (az, el), (img, mask) in zip(Z123_VIEWS, split_views(Image.open(views_png))):
        if mask.sum() > 200:
            out.append(((az, el), img, mask))
    return out


def _carve(views, sign, N=128, passes=2):
    """Start from a block of little cubes and cut away every cube that falls outside a silhouette,
    seen from every view (orthographic, each view's silhouette fitted to the shape seen that way)."""
    g = (np.arange(N) + 0.5) / N - 0.5
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    P = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    # the front silhouette sets the proportions of the block
    fm = views[0][2]
    x0, x1, y0, y1 = _fg_box(fm)
    asp = (x1 - x0 + 1) / (y1 - y0 + 1)
    P = P * np.array([asp if asp > 1 else 1, max(asp, 1), 1 if asp > 1 else 1 / asp])[None, :] / max(asp, 1, 1 / asp)
    occ = np.ones(len(P), bool)
    for _ in range(passes):
        for (az, el), img, mask in views:
            d, right, up = _cam(az, el, sign)
            pu, pv = P @ right, P @ up
            cu, cv = pu[occ], pv[occ]
            bx0, bx1, by0, by1 = _fg_box(mask)
            u = (pu - cu.min()) / max(np.ptp(cu), 1e-9)
            v = (pv - cv.min()) / max(np.ptp(cv), 1e-9)
            px = np.round(bx0 + u * (bx1 - bx0)).astype(int)
            py = np.round(by1 - v * (by1 - by0)).astype(int)
            ok = (px >= 0) & (px < mask.shape[1]) & (py >= 0) & (py < mask.shape[0])
            inside = np.zeros(len(P), bool)
            from scipy import ndimage
            m2 = ndimage.binary_dilation(mask, iterations=2)
            inside[ok] = m2[py[ok], px[ok]]
            occ &= inside
    return occ.reshape(N, N, N), P.reshape(N, N, N, 3)


def _consistency(occ, P, views, sign):
    score = 0.0
    Pf = P.reshape(-1, 3)[occ.ravel()]
    for (az, el), img, mask in views:
        d, right, up = _cam(az, el, sign)
        score += _silhouette_iou(Pf, right, up, mask)
    return score


def from_views(rgba_path, views_png, out_npz, N=176):
    """The thing in 3D from the drawing and its six detailed views: carve, smooth, colour."""
    import trimesh
    from scipy import ndimage
    from skimage import measure
    rgba = Image.open(rgba_path).convert("RGBA")
    views = _view_masks(rgba, views_png)
    best = None
    for sign in (1, -1):                                       # which way Zero123++ turned
        occ, P = _carve(views, sign, N)
        sc = _consistency(occ, P, views, sign)
        if best is None or sc > best[0]:
            best = (sc, sign, occ, P)
    _, sign, occ, P = best
    occ = ndimage.binary_opening(occ, iterations=1)
    lab, n = ndimage.label(occ)
    if n > 1:
        sizes = ndimage.sum(occ, lab, range(1, n + 1))
        occ = np.isin(lab, [i + 1 for i, s in enumerate(sizes) if s > 0.02 * sizes.max()])
    field = ndimage.gaussian_filter(occ.astype(np.float32), 1.0)
    verts, faces, _, _ = measure.marching_cubes(np.pad(field, 2), 0.5)
    verts -= 2
    scale = (P[-1, -1, -1] - P[0, 0, 0]) / (N - 1)
    V = P[0, 0, 0] + verts * scale
    mesh = trimesh.Trimesh(V, faces[:, ::-1], process=True)
    if mesh.volume < 0:
        mesh.invert()
    trimesh.smoothing.filter_taubin(mesh, lamb=0.5, nu=0.53, iterations=15)
    V = np.asarray(mesh.vertices)
    V[:, 0] -= (V[:, 0].max() + V[:, 0].min()) / 2
    V[:, 1] -= (V[:, 1].max() + V[:, 1].min()) / 2
    V[:, 2] -= V[:, 2].min()
    V /= max(V[:, 2].max(), 1e-6)
    mesh = trimesh.Trimesh(V, mesh.faces, process=False)
    V, N_ = np.asarray(mesh.vertices), np.asarray(mesh.vertex_normals)
    # colours: each point from the picture that sees it most squarely (the drawing for the front)
    acc = np.zeros((len(V), 3))
    wsum = np.full(len(V), 1e-6)
    for k, ((az, el), img, mask) in enumerate(views):
        d, right, up = _cam(az, el, sign)
        pu, pv = V @ right, V @ up
        vis = _zbuffer_visible(pu, pv, -(V @ d), G=256)
        col, inside = _sample(img, mask, pu, pv)
        w = np.clip(N_ @ d, 0, 1) ** 6 * vis * inside * (2.5 if k == 0 else 1.0)
        acc += col * w[:, None]
        wsum += w
    C = acc / wsum[:, None]
    seen = wsum > 1e-3
    if (~seen).any() and seen.any():                           # points no picture sees: nearest seen colour
        from scipy.spatial import cKDTree
        idx = cKDTree(V[seen]).query(V[~seen])[1]
        C[~seen] = C[seen][idx]
    # where it looks like gilded metal (warm, saturated, bright): metal
    mx, mn = C.max(1), C.min(1)
    sat = (mx - mn) / np.maximum(mx, 1e-6)
    hue_ok = (C[:, 0] >= C[:, 1]) & (C[:, 1] >= C[:, 2])
    metal = (hue_ok & (sat > 0.35) & (mx > 0.45)).astype(np.float32)
    np.savez_compressed(out_npz, verts=V.astype(np.float32), faces=np.asarray(mesh.faces, np.int32),
                        cols=np.clip(C, 0, 1).astype(np.float32), metal=metal)
    return {"verts": int(len(V)), "faces": int(len(mesh.faces)), "views": True, "sign": sign,
            "how": "carved from the drawing and six detailed views"}


# perspective cameras of Zero123++ v1.2 (field of view 30 degrees, all six views share one scale)
def _persp_cam(az, el, radius, sign):
    a, e = np.radians(az) * sign, np.radians(el)
    pos = radius * np.array([np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e)])
    fwd = -pos / np.linalg.norm(pos)
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    return pos, fwd, right, up


def _project_persp(P, cam, size, fov=30.0):
    pos, fwd, right, up = cam
    q = P - pos
    depth = q @ fwd
    t = np.tan(np.radians(fov / 2))
    x = (q @ right) / (depth * t)
    y = (q @ up) / (depth * t)
    px = (x * 0.5 + 0.5) * size[1]
    py = (0.5 - y * 0.5) * size[0]
    return px, py, depth


def _carve_persp(views, radius, sign, N=96, extent=0.6, need=2):
    g = (np.arange(N) + 0.5) / N * 2 * extent - extent
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    P = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    outside = np.zeros(len(P), np.int16)
    from scipy import ndimage
    for (az, el), img, mask in views:
        cam = _persp_cam(az, el, radius, sign)
        px, py, _ = _project_persp(P, cam, mask.shape)
        ix, iy = np.round(px).astype(int), np.round(py).astype(int)
        ok = (ix >= 0) & (ix < mask.shape[1]) & (iy >= 0) & (iy < mask.shape[0])
        m2 = ndimage.binary_dilation(mask, iterations=1)
        ins = np.zeros(len(P), bool)
        ins[ok] = m2[iy[ok], ix[ok]]
        outside += ~ins
    occ = outside < need                      # cut only where at least `need` views agree it is empty
    return occ.reshape(N, N, N), P.reshape(N, N, N, 3)


def _score_persp(occ, P, views, radius, sign):
    Pf = P.reshape(-1, 3)[occ.ravel()]
    if len(Pf) < 50:
        return 0.0
    s = 0.0
    for (az, el), img, mask in views:
        px, py, _ = _project_persp(Pf, _persp_cam(az, el, radius, sign), mask.shape)
        sil = np.zeros(mask.shape, bool)
        ix, iy = np.clip(np.round(px).astype(int), 0, mask.shape[1] - 1), np.clip(np.round(py).astype(int), 0, mask.shape[0] - 1)
        sil[iy, ix] = True
        from scipy import ndimage
        sil = ndimage.binary_closing(sil, iterations=2)
        s += (sil & mask).sum() / max(1, (sil | mask).sum())
    return s / len(views)


def from_views3d(rgba_path, views_png, out_npz, N=176):
    """3D from the six detailed views (one shared perspective camera), coloured from them and the drawing."""
    import trimesh
    from scipy import ndimage
    from skimage import measure
    rgba = Image.open(rgba_path).convert("RGBA")
    vv = _view_masks(rgba, views_png)
    six = vv[1:]
    best = None
    for radius in (2.5, 3.2, 4.0, 5.0):
        for sign in (1, -1):
            occ, P = _carve_persp(six, radius, sign, N=64)
            sc = _score_persp(occ, P, six, radius, sign)
            if best is None or sc > best[0]:
                best = (sc, radius, sign)
    _, radius, sign = best
    occ, P = _carve_persp(six, radius, sign, N=N)
    lab, n = ndimage.label(occ)
    if n > 1:
        sizes = ndimage.sum(occ, lab, range(1, n + 1))
        occ = np.isin(lab, [i + 1 for i, s in enumerate(sizes) if s > 0.03 * sizes.max()])
    field = ndimage.gaussian_filter(occ.astype(np.float32), 1.2)
    verts, faces, _, _ = measure.marching_cubes(np.pad(field, 2), 0.5)
    verts -= 2
    step = (P[-1, -1, -1] - P[0, 0, 0]) / (N - 1)
    Vw = P[0, 0, 0] + verts * step                       # world coordinates (for the cameras)
    mesh = trimesh.Trimesh(Vw, faces[:, ::-1], process=True)
    if mesh.volume < 0:
        mesh.invert()
    trimesh.smoothing.filter_taubin(mesh, lamb=0.5, nu=0.53, iterations=10)
    Vw, Nw = np.asarray(mesh.vertices), np.asarray(mesh.vertex_normals)
    acc = np.zeros((len(Vw), 3))
    wsum = np.full(len(Vw), 1e-6)
    for (az, el), img, mask in six:
        cam = _persp_cam(az, el, radius, sign)
        px, py, depth = _project_persp(Vw, cam, mask.shape)
        ix = np.clip(np.round(px).astype(int), 0, mask.shape[1] - 1)
        iy = np.clip(np.round(py).astype(int), 0, mask.shape[0] - 1)
        G = mask.shape[0]
        zb = np.full((G, mask.shape[1]), np.inf)
        np.minimum.at(zb, (iy, ix), depth)
        zb = ndimage.minimum_filter(np.where(np.isinf(zb), 1e9, zb), size=3)
        vis = depth <= zb[iy, ix] + 0.02
        facing = np.clip(-(Nw @ cam[1]), 0, 1)
        w = facing ** 4 * vis * mask[iy, ix]
        acc += img[iy, ix, :3] * w[:, None]
        wsum += w
    C = acc / wsum[:, None]
    seen = wsum > 1e-3
    if (~seen).any() and seen.any():
        from scipy.spatial import cKDTree
        C[~seen] = C[seen][cKDTree(Vw[seen]).query(Vw[~seen])[1]]
    V = Vw.copy()
    V[:, 0] -= (V[:, 0].max() + V[:, 0].min()) / 2
    V[:, 1] -= (V[:, 1].max() + V[:, 1].min()) / 2
    V[:, 2] -= V[:, 2].min()
    V /= max(V[:, 2].max(), 1e-6)
    mx, mn = C.max(1), C.min(1)
    sat = (mx - mn) / np.maximum(mx, 1e-6)
    metal = ((C[:, 0] >= C[:, 1]) & (C[:, 1] >= C[:, 2]) & (sat > 0.35) & (mx > 0.45)).astype(np.float32)
    np.savez_compressed(out_npz, verts=V.astype(np.float32), faces=np.asarray(mesh.faces, np.int32),
                        cols=np.clip(C, 0, 1).astype(np.float32), metal=metal)
    return {"verts": int(len(V)), "faces": int(len(mesh.faces)), "views": True, "radius": radius, "sign": sign,
            "score": round(best[0], 3), "how": "carved from six detailed views"}
