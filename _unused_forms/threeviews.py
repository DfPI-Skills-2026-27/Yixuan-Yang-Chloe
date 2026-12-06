"""
MY THREE-VIEW SCRIPT — pictures + sound  ->  front, side and top drawings  ->  a carved 3D volume.

Like a designer who draws an object in three views before building it:

  FRONT VIEW  the first chosen picture, redrawn as a single sculptural object
              (Stable Diffusion img2img, keeps its shapes and colours), then cut out
  SIDE VIEW   the second picture (or the first one, redrawn from the side), cut out
  TOP VIEW    the sound itself: its loudness envelope wrapped around a circle,
              with a notch for every onset (the plan of the object)
  + the loudness envelope also swells and pinches the front and side outlines
    from the bottom to the top.

The three outlines are extruded through a box of voxels and intersected
("visual hull", the way a sculptor cuts a block from three drawings).
Blender turns the voxels into a smooth mesh and paints it with the three views.
"""
import math
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

N = 110           # voxels along the longest side


# ------------------------------------------------------------------ cut-outs
def _border_colour(a):
    edge = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    return np.median(edge, axis=0)


def _otsu(x):
    hist, edges = np.histogram(x, bins=64)
    w = np.cumsum(hist)
    m = np.cumsum(hist * (edges[:-1] + edges[1:]) / 2)
    tot_w, tot_m = w[-1], m[-1]
    best, thr = -1, edges[32]
    for i in range(1, 63):
        w0, w1 = w[i], tot_w - w[i]
        if w0 == 0 or w1 == 0:
            continue
        mu0, mu1 = m[i] / w0, (tot_m - m[i]) / w1
        v = w0 * w1 * (mu0 - mu1) ** 2
        if v > best:
            best, thr = v, edges[i + 1]
    return thr


def _background(a):
    """Background as a smooth plane fitted to the border pixels (handles studio gradients)."""
    h, w, _ = a.shape
    yy, xx = np.mgrid[0:h, 0:w]
    border = np.zeros((h, w), bool)
    k = max(2, h // 40)
    border[:k], border[-k:], border[:, :k], border[:, -k:] = True, True, True, True
    A = np.stack([xx[border], yy[border], np.ones(border.sum())], 1).astype(float)
    bg = np.zeros_like(a)
    for c in range(3):
        coef, *_ = np.linalg.lstsq(A, a[..., c][border], rcond=None)
        bg[..., c] = coef[0] * xx + coef[1] * yy + coef[2]
    return bg


def _largest(m):
    from scipy import ndimage
    lab, n = ndimage.label(m)
    if n == 0:
        return m
    sizes = ndimage.sum(m, lab, range(1, n + 1))
    return lab == (int(np.argmax(sizes)) + 1)


def silhouette(img, size=256, report=None):
    """Cut the main shape out of a picture: what differs from the background,
    the largest connected piece, holes filled. A flat picture (a painting, a print)
    has no outline of its own, so its darkest / strongest forms are used instead."""
    from scipy import ndimage
    im = ImageOps.contain(img.convert("RGB"), (size - 8, size - 8))
    a0 = np.asarray(im, float)
    pad = Image.new("RGB", (size, size), tuple(int(v) for v in _border_colour(a0)))
    pad.paste(im, ((size - im.width) // 2, (size - im.height) // 2))
    a = np.asarray(pad.filter(ImageFilter.GaussianBlur(1.5)), float)
    try:                                   # GrabCut (OpenCV, installed with Ultralytics): object vs background
        import cv2
        gm = np.zeros((size, size), np.uint8)
        bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        r = int(size * 0.05)
        cv2.grabCut(np.ascontiguousarray(a[..., ::-1].astype(np.uint8)), gm, (r, r, size - 2 * r, size - 2 * r),
                    bgd, fgd, 5, cv2.GC_INIT_WITH_RECT)
        m = (gm == cv2.GC_FGD) | (gm == cv2.GC_PR_FGD)
    except Exception:
        d = np.linalg.norm(a - _background(a), axis=2)
        m = d > max(22.0, _otsu(d) * 0.8)
    m = ndimage.binary_opening(ndimage.binary_closing(m, iterations=3), iterations=2)
    m = ndimage.binary_fill_holes(_largest(m))
    ys, xs = np.where(m)
    if len(xs):
        bh, bw = int(ys.max() - ys.min()) + 1, int(xs.max() - xs.min()) + 1
        if m[ys.min():ys.max() + 1, xs.min():xs.max() + 1].mean() > 0.85 and bh * bw > 0.45 * im.width * im.height:
            # a flat picture: take its forms
            y0, y1, x0, x1 = ys.min() + 4, ys.max() - 4, xs.min() + 4, xs.max() - 4
            lum = a[y0:y1, x0:x1].mean(axis=2)
            t = _otsu(lum)
            dark = lum < t
            fig = dark if dark.mean() < 0.5 else ~dark
            fig = ndimage.binary_opening(ndimage.binary_closing(fig, iterations=4), iterations=3)
            fig = ndimage.binary_fill_holes(_largest(fig))
            m = np.zeros_like(m)
            m[y0:y1, x0:x1] = fig
            if report is not None:
                report["flat"] = True
    return m


def _ok(m):
    f = m.mean() if m.size else 0
    return 0.04 < f < 0.9


def ellipse_mask(size=256, rx=0.32, ry=0.42):
    yy, xx = np.mgrid[0:size, 0:size]
    return ((xx - size / 2) / (rx * size)) ** 2 + ((yy - size / 2) / (ry * size)) ** 2 <= 1


def crop_to(m):
    ys, xs = np.where(m)
    if len(xs) == 0:
        return m
    return m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


# ------------------------------------------------------------------ the sound's views
def _interp(profile, t):
    x = np.clip(t, 0, 1) * (len(profile) - 1)
    return np.interp(x, np.arange(len(profile)), profile)


def plan_from_sound(profile, onsets, size=256):
    """Top view: the loudness envelope wrapped around a circle (time runs clockwise),
    every onset cuts a small notch. Quiet sounds give round plans, rhythmic ones star-like."""
    yy, xx = np.mgrid[0:size, 0:size]
    ang = (np.arctan2(yy - size / 2, xx - size / 2) / (2 * math.pi)) % 1.0
    rad = np.hypot(xx - size / 2, yy - size / 2) / (size / 2)
    r = 0.62 + 0.36 * _interp(profile, ang)
    for t in onsets:
        dang = np.minimum(abs(ang - t), 1 - abs(ang - t))
        r = r - 0.1 * np.exp(-(dang / 0.012) ** 2)
    m = rad <= r
    from scipy import ndimage
    return ndimage.binary_opening(m, iterations=2)


def swell(mask, profile, amount=0.25):
    """Let the loudness envelope swell and pinch an outline from bottom (t=0) to top (t=1)."""
    p = np.asarray(profile, float)
    if len(p) >= 5:
        p = np.convolve(np.pad(p, 2, mode="edge"), np.ones(5) / 5, mode="valid")
    profile = list(p)
    m = crop_to(mask)
    h, w = m.shape
    out = np.zeros_like(m)
    cx = w / 2
    for row in range(h):
        t = 1 - row / max(1, h - 1)
        k = (1 - amount) + amount * 2 * float(_interp(profile, t))
        xs = np.arange(w)
        src = cx + (xs - cx) / max(k, 0.2)
        src = np.clip(np.round(src).astype(int), 0, w - 1)
        out[row] = m[row, src] & (abs(xs - cx) / max(k, 0.2) <= w / 2)
    return out


# ------------------------------------------------------------------ drawing the views
def _prepare(img, size=512):
    im = ImageOps.contain(img.convert("RGB"), (int(size * 0.86), int(size * 0.86)))
    bg = Image.new("RGB", (size, size), (246, 244, 240))
    bg.paste(im, ((size - im.width) // 2, (size - im.height) // 2))
    return bg


def redraw(img, prompt, seed, strength, model_id):
    """Stable Diffusion img2img: keeps the picture's shapes and colours, turns it into an object."""
    from machine import imagegen
    return imagegen.image_to_image(_prepare(img), prompt, model_id, seed=seed, strength=strength)


def cutout(img, mask, size=512):
    """Colour picture with the background made transparent (for painting the model)."""
    im = ImageOps.contain(img.convert("RGB"), (size, size))
    canvas = Image.new("RGB", (size, size), (246, 244, 240))
    canvas.paste(im, ((size - im.width) // 2, (size - im.height) // 2))
    m = Image.fromarray((mask * 255).astype("uint8")).resize((size, size))
    canvas.putalpha(m)
    return canvas


def draw_views(sound, images, recipe, prompt, out_dir, images_dir, sound_path=None, drawing_path=None,
               use_sd=True, model_id="stabilityai/sd-turbo", log=print):
    """Makes front / side / top drawings and their outlines. Returns a dict for the recipe."""
    out_dir = str(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    seed = int(recipe.get("seed", 1))
    srcs = []
    for im in images[:2]:
        p = os.path.join(images_dir, im["file"])
        if os.path.exists(p):
            srcs.append((Image.open(p).convert("RGB"), im.get("title", "")))
    if not srcs:
        srcs = [(Image.new("RGB", (512, 512), (200, 190, 180)), "")]
    front_src, front_title = srcs[0]
    side_src, side_title = srcs[1] if len(srcs) > 1 else (ImageOps.mirror(srcs[0][0]), srcs[0][1])

    methods = {}
    views = {}
    crops = {}
    for name, src, title in (("front", front_src, front_title), ("side", side_src, side_title)):
        pic, mask, how = None, None, ""
        if use_sd:
            try:
                rep = {}
                silhouette(src, report=rep)          # a flat picture (painting, print) needs a stronger redrawing
                p = (f"{prompt}, inspired by {title}, one single sculptural object, {name} view, "
                     f"whole object visible, centred, plain white background, soft studio light")
                pic = redraw(src, p, seed + (0 if name == "front" else 7), 0.78 if rep.get("flat") else 0.55, model_id)
                mask = silhouette(pic)
                how = "Stable Diffusion redrawing of the picture, cut out"
                if not _ok(mask):
                    pic, mask = None, None
            except Exception as e:
                log(f"{name}: Stable Diffusion not used ({type(e).__name__}: {str(e)[:120]})")
                pic, mask = None, None
        if mask is None:
            mask = silhouette(src)
            pic = _prepare(src)
            how = "outline cut from the picture"
            if not _ok(mask):
                mask = ellipse_mask()
                how = "picture had no clear outline: an oval"
        raw = mask
        mask = swell(mask, recipe.get("profile", [0.5] * 8), 0.16)
        methods[name] = how
        views[name] = (pic, mask)
        crops[name] = _crop_pic(pic, raw)

    top_mask = plan_from_sound(recipe.get("profile", [0.5] * 8), recipe.get("onsets", []))
    top_pic = None
    if drawing_path and os.path.exists(drawing_path):
        top_pic = Image.open(drawing_path).convert("RGB")
    else:
        top_pic = Image.new("RGB", (512, 512), (246, 244, 240))
    views["top"] = (top_pic, top_mask)
    methods["top"] = "the sound: loudness wrapped around a circle, notches at the onsets"

    # save: colour drawings, outlines, the atlas used to paint the model, and a sheet
    files = {}
    atlas = Image.new("RGB", (1536, 512), (246, 244, 240))
    crops["top"] = views["top"][0].convert("RGB")
    for i, name in enumerate(("front", "side", "top")):
        pic, mask = views[name]
        m = crop_to(mask) if name != "top" else mask
        mi = Image.fromarray((m * 255).astype("uint8"))
        mi.save(os.path.join(out_dir, f"outline_{name}.png"))
        pic.convert("RGB").resize((512, 512)).save(os.path.join(out_dir, f"view_{name}.png"))
        atlas.paste(crops[name].resize((512, 512)), (i * 512, 0))   # the part of the drawing inside the outline
        files[name] = os.path.join(out_dir, f"view_{name}.png")
    atlas.save(os.path.join(out_dir, "atlas.png"))
    sheet = Image.new("RGB", (3 * 260 + 40, 2 * 260 + 70), (238, 237, 233))
    d = ImageDraw.Draw(sheet)
    for i, name in enumerate(("front", "side", "top")):
        pic, mask = views[name]
        sheet.paste(pic.convert("RGB").resize((250, 250)), (10 + i * 270, 10))
        m = crop_to(mask) if name != "top" else mask
        mi = ImageOps.contain(Image.fromarray((~m * 255).astype("uint8")).convert("RGB"), (250, 250))
        box = Image.new("RGB", (250, 250), (255, 255, 255))
        box.paste(mi, ((250 - mi.width) // 2, 250 - mi.height if name != "top" else (250 - mi.height) // 2))
        sheet.paste(box, (10 + i * 270, 270))
        d.text((14 + i * 270, 530), name.upper(), fill=(60, 50, 70))
    sheet.save(os.path.join(out_dir, "views2d.png"))

    occ = carve(views["front"][1], views["side"][1], top_mask)
    np.save(os.path.join(out_dir, "volume.npy"), occ.astype(np.uint8))
    return {"volume": os.path.join(out_dir, "volume.npy"), "atlas": os.path.join(out_dir, "atlas.png"),
            "sheet": os.path.join(out_dir, "views2d.png"), "shape": list(occ.shape), "methods": methods,
            "fill": round(float(occ.mean()), 3)}


def _crop_pic(pic, mask, size=256):
    """The part of a 512 px drawing that lies inside the bounding box of its 256 px outline."""
    ys, xs = np.where(mask)
    pic = pic.convert("RGB").resize((512, 512))
    if len(xs) == 0:
        return pic
    k = 512 / (size - 8)                    # silhouette() works on a 248 px copy with a 4 px border
    box = [max(0, (xs.min() - 4) * k), max(0, (ys.min() - 4) * k),
           min(512, (xs.max() - 3) * k), min(512, (ys.max() - 3) * k)]
    if box[2] - box[0] < 8 or box[3] - box[1] < 8:
        return pic
    return pic.crop(tuple(int(v) for v in box))


# ------------------------------------------------------------------ carving
def _fit(mask, rows, cols, bottom=True):
    """Resize an outline into rows x cols, keeping it upright and standing on the bottom row."""
    m = crop_to(mask)
    im = Image.fromarray((m * 255).astype("uint8")).resize((cols, rows), Image.BILINEAR)
    return np.asarray(im) > 127


def _runs(row):
    """Start and end of every filled run in a row of an outline."""
    d = np.diff(np.concatenate([[0], row.astype(int), [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def carve(front, side, top, n=N):
    """Loft the object: at every height, the plan of the sound (top view) is stretched to the
    width of the front outline and the depth of the side outline at that height. Several runs
    in a row (a bird's head and tail, the legs of a cage) give several branches.
    Grid order: [x, y, z] with z up. Proportions come from the front and side drawings."""
    from scipy import ndimage
    f, s = crop_to(front), crop_to(side)
    fh, fw = f.shape
    sh, sw = s.shape
    hz = float(np.clip(fh / max(fw, 1), 0.6, 2.2))          # height / width of the front view
    dy = float(np.clip((sw / max(sh, 1)) * hz, 0.5, 1.6))     # depth / width from the side view
    scale = n / max(1.0, hz, dy)
    nx, ny, nz = int(round(scale)), int(round(dy * scale)), int(round(hz * scale))
    F = _fit(f, nz, nx)[::-1]          # [z, x], row 0 = bottom
    S = _fit(s, nz, ny)[::-1]          # [z, y]
    T = crop_to(top)
    th, tw = T.shape
    occ = np.zeros((nx, ny, nz), bool)
    xs, ys = np.arange(nx) + 0.5, np.arange(ny) + 0.5
    for z in range(nz):
        fr, sr = _runs(F[z]), _runs(S[z])
        if not fr or not sr:
            continue
        for x0, x1 in fr:
            for y0, y1 in sr:
                u = (xs[x0:x1] - x0) / max(x1 - x0, 1)            # 0..1 across the run
                v = (ys[y0:y1] - y0) / max(y1 - y0, 1)
                ti = np.clip((v * th).astype(int), 0, th - 1)
                tj = np.clip((u * tw).astype(int), 0, tw - 1)
                occ[x0:x1, y0:y1, z] |= T[ti][:, tj].T
    occ = np.pad(occ, 3)
    occ = ndimage.gaussian_filter(occ.astype(float), (1.3, 1.3, 2.2)) > 0.5   # soften the steps
    lab, k = ndimage.label(occ)
    if k > 1:                                                 # keep the main piece
        sizes = ndimage.sum(occ, lab, range(1, k + 1))
        occ = lab == (int(np.argmax(sizes)) + 1)
    idx = np.argwhere(occ)
    if len(idx):                                              # stand on the ground, nothing floats
        lo, hi = idx.min(axis=0), idx.max(axis=0) + 1
        occ = occ[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    return occ


def explain(views, images, base_explain):
    """The translate step's explanation, rewritten for the carved object."""
    keep = [x for x in base_explain if x.startswith(("Loudness", "Brightness", "Palette", "Variation"))]
    t0 = images[0].get("title", "picture 1")[:50] if images else "picture 1"
    t1 = images[1].get("title", "")[:50] if len(images) > 1 else t0 + " (seen from the side)"
    sx, sy, sz = views["shape"]
    return [f"Front view: {t0} -> {views['methods']['front']}",
            f"Side view: {t1} -> {views['methods']['side']}",
            f"Top view: {views['methods']['top']}",
            "The loudness envelope swells and pinches the outlines from bottom to top",
            f"Lofted volume: {sx} x {sy} x {sz} voxels ({views['fill'] * 100:.0f}% full), smoothed in Blender, "
            f"painted with the three views"] + keep
