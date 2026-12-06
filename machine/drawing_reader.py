"""
MY DRAWING READER — the concept image (Stable Diffusion) -> what the 3D object should keep.

The drawing is often richer than the first recipe: a birdcage full of flowers, clouds with
little houses hanging under them, a chandelier of bead strings, a swarm of glass shards.
Before building, the machine reads the drawing in two ways:

  CLIP (zero-shot)       which object it is (cage, cloud, chandelier, tower, vase...) and
                         which elements are in it (flowers, houses, stars, beads, crystals...)
  my pixel measurements  - does it hang from above (a chain) or stand on the table?
                         - are there many vertical strings?
                         - is it one mass or a swarm of separate pieces?
                         - its outline, row by row (the silhouette of the body)
                         - its colours

machine/translate.py (follow_drawing) then changes the recipe so the model keeps them.
"""
import numpy as np
from PIL import Image, ImageFilter

BODY_PROMPTS = {
    "cage": "a birdcage", "cloud": "a fluffy cloud", "chandelier": "a chandelier with hanging strings of beads",
    "pendant": "a lantern hanging from a chain", "tower": "a tall tower", "vessel": "a ceramic vase",
    "lampshade": "a lampshade", "orb": "a glass globe", "pagoda": "a pagoda with curved roofs",
    "balloon": "a hot air balloon", "tree": "a small tree", "house": "a little house",
    "cluster": "many small objects floating in the air", "lantern_box": "a metal lantern with glass panels",
    "armillary": "an armillary sphere with golden rings", "bell_column": "a column hung with many bells",
    "jellyfish": "a glowing jellyfish",
}
ELEMENT_PROMPTS = {
    "flower": "flowers", "branch": "leaves and branches", "bird": "birds", "stars": "stars",
    "moon": "a crescent moon", "cloud": "clouds", "house": "little houses", "boat": "a boat",
    "mountains": "mountains", "figure": "a small figure of a person", "flame": "candles with flames",
    "clock": "a clock face", "window": "glowing windows", "spiral": "a spiral", "bell": "bells",
    "beads": "strings of glass beads", "crystals": "crystal shards and triangles", "drops": "water drops",
    "butterfly": "butterflies", "fish": "fish", "lanterns": "small paper lanterns", "umbrella": "an umbrella",
    "mushroom": "mushrooms", "sun": "a sun", "trees": "trees", "chain": "a metal chain",
    "crown": "a crown", "finial": "an ornate spire finial", "star_top": "a big star", "heart": "a heart shape",
    "armillary": "golden rings around a sphere", "windmill": "a windmill", "egg": "an egg", "lotus": "a lotus flower",
    "scroll": "ornate golden filigree scrolls", "note": "musical notes", "feather": "feathers",
    "wreath": "a wreath of leaves", "gears": "clockwork gears", "door": "a small arched door", "vine": "climbing vines",
    "bridge": "a bridge", "fence": "a fence", "stairs": "stairs", "rocks": "rocks", "lilypads": "a pond with lily pads",
    "books": "books", "teacup": "a teacup", "anchor": "an anchor", "shells": "seashells", "violin": "a violin",
    "hourglass": "an hourglass", "key": "a key", "lighthouse": "a lighthouse", "fountain": "a fountain",
}


# ------------------------------------------------------------------ CLIP
def clip_scores(image_path, clip):
    """Zero-shot: how much the drawing looks like each body and each element.
    clip = (model, processor, device) from machine/clip_tools.load_clip."""
    from machine import clip_tools
    img = clip_tools.image_embeddings(*clip, [str(image_path)])[0]

    def rank(prompts):
        names = list(prompts)
        txt = clip_tools.text_embeddings(*clip, [f"a picture of {prompts[n]}" for n in names])
        s = txt @ img
        z = (s - s.mean()) / (s.std() + 1e-6)              # how much each one stands out
        return {n: round(float(v), 3) for n, v in zip(names, z)}
    return rank(BODY_PROMPTS), rank(ELEMENT_PROMPTS)


# ------------------------------------------------------------------ pixels
def _colour_key(a):
    """Stable Diffusion draws on a plain (often softly shaded) background: model the background as a
    smooth colour gradient fitted to the border, then everything that differs from it is the object."""
    from scipy import ndimage
    H, W = a.shape[:2]
    g = a.astype(np.float64)
    b = max(3, H // 64)
    yy, xx = np.mgrid[0:H, 0:W] / max(H, W)
    border = np.zeros((H, W), bool)
    border[:b], border[-b:], border[:, :b], border[:, -b:] = True, True, True, True
    X = np.stack([np.ones(H * W), xx.ravel(), yy.ravel(), xx.ravel() ** 2, yy.ravel() ** 2, (xx * yy).ravel()], 1)
    Xb = X[border.ravel()]
    bg = np.zeros_like(g)
    res = []
    for c in range(3):
        coef, *_ = np.linalg.lstsq(Xb, g[..., c].ravel()[border.ravel()], rcond=None)
        bg[..., c] = (X @ coef).reshape(H, W)
        res.append(np.std(g[..., c][border] - bg[..., c][border]))
    noise = float(np.mean(res))
    dist = np.linalg.norm(g - bg, axis=2)
    m = dist > max(18.0, 4.0 * noise)
    # shadows: darker than the background but the same colour -> not the object
    lum, blum = g.mean(axis=2), bg.mean(axis=2)
    chroma = np.linalg.norm(g / (lum[..., None] + 1) - bg / (blum[..., None] + 1), axis=2)
    tex = ndimage.generic_gradient_magnitude(ndimage.gaussian_filter(lum, 1.0), ndimage.sobel)
    smooth = ndimage.uniform_filter(tex, 7) < 14                        # glass and objects have edges, shadows do not
    shadow = (lum < blum - 4) & (lum > 0.45 * blum) & (chroma < 0.045) & smooth
    m &= ~shadow
    m = ndimage.binary_opening(m, iterations=1)
    m = ndimage.binary_closing(m, iterations=max(2, H // 128))
    m = ndimage.binary_fill_holes(m)
    return m, noise


def _mask(img, size=256):
    """Object vs background: a colour key against the plain background when the background is plain,
    otherwise GrabCut (OpenCV is installed with Ultralytics)."""
    from scipy import ndimage
    a = np.asarray(img.convert("RGB").resize((size, size)), np.uint8)
    m, noise = _colour_key(a)
    if noise < 9 and 0.01 < m.mean() < 0.85:
        return m, a
    try:
        import cv2
        cv2.setRNGSeed(0)                      # GrabCut starts from random clusters: the same drawing always gives the same reading
        gm = np.zeros((size, size), np.uint8)
        bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        r = int(size * 0.03)
        cv2.grabCut(np.ascontiguousarray(a[..., ::-1]), gm, (r, r, size - 2 * r, size - 2 * r), bgd, fgd, 4,
                    cv2.GC_INIT_WITH_RECT)
        m = (gm == cv2.GC_FGD) | (gm == cv2.GC_PR_FGD)
    except Exception:
        pass
    return ndimage.binary_opening(m, iterations=1), a


def structure(image_path):
    from scipy import ndimage
    img = Image.open(image_path).convert("RGB")
    m, a = _mask(img)
    H, W = m.shape
    lab, n = ndimage.label(m)
    sizes = ndimage.sum(m, lab, range(1, n + 1)) if n else np.array([0])
    big = int(np.argmax(sizes)) + 1 if n else 0
    main = lab == big if n else m
    pieces = int((sizes > H * W * 0.0015).sum())
    main_share = float(sizes.max() / max(1, m.sum())) if n else 1.0

    # outline of the main mass, bottom (0) to top (1)
    rows = np.where(main.any(axis=1))[0]
    widths = main.sum(axis=1).astype(float)
    if len(rows):
        y0, y1 = int(rows.min()), int(rows.max())
        w = widths[y0:y1 + 1][::-1]
        w = np.convolve(w, np.ones(5) / 5, mode="same")
        prof = np.interp(np.linspace(0, len(w) - 1, 24), np.arange(len(w)), w)
        prof = (prof - prof.min()) / (prof.max() - prof.min() + 1e-6)
        bbox = (int(rows.min()), int(rows.max()), int(np.where(main.any(axis=0))[0].min()),
                int(np.where(main.any(axis=0))[0].max()))
    else:
        prof, bbox = np.full(24, 0.5), (0, H - 1, 0, W - 1)

    gray = np.asarray(img.convert("L").resize((W, H)), float)
    gx = np.abs(np.diff(gray, axis=1))
    # hanging: a thin chain or string runs from the top edge down to the mass
    cx0, cx1 = bbox[2] + (bbox[3] - bbox[2]) // 4, bbox[3] - (bbox[3] - bbox[2]) // 4
    above = gx[: max(1, bbox[0]), max(0, cx0):max(cx0 + 1, cx1)] > 18
    if above.shape[0] > 3:                                  # one continuous vertical line (±1 px)
        col = ndimage.maximum_filter1d(above.astype(float), size=3, axis=1).mean(axis=0)
        hangs = bool(bbox[0] > H * 0.06 and col.max() > 0.8)
    else:
        hangs = False
    # solidity: one compact mass (1) or a swarm with gaps (low)
    filled = ndimage.binary_fill_holes(main)
    ys, xs = np.where(filled)
    hull_area = (ys.max() - ys.min() + 1) * (xs.max() - xs.min() + 1) if len(xs) else 1
    solidity = float(main.sum() / hull_area)
    # standing: the mass sits on the bottom with a wide base
    bottom_w = main[int(H * 0.9):].sum(axis=1).max() / W if main[int(H * 0.9):].any() else 0
    stands = bool(bottom_w > 0.25)

    # vertical strings: long vertical edges in many columns
    edge = gx > 22
    run = ndimage.uniform_filter1d(edge.astype(float), size=int(H * 0.25), axis=0)
    strands = float((run.max(axis=0) > 0.6).mean())

    # colours of the object (not the background)
    fg = a[m] if m.sum() > 200 else a.reshape(-1, 3)
    q = Image.fromarray(fg.reshape(-1, 1, 3).astype(np.uint8)).quantize(5, method=Image.Quantize.MEDIANCUT)
    pal = q.getpalette()[:15]
    counts = sorted(q.getcolors(), reverse=True)
    colours = [[round(pal[i * 3 + c] / 255, 3) for c in range(3)] for _, i in counts[:5]]

    # colours of the object from bottom to top (8 bands), used to paint the 3D body
    row_colours = []
    if len(rows):
        for k in range(8):
            r0 = int(y0 + (y1 - y0) * (1 - (k + 1) / 8))
            r1 = int(y0 + (y1 - y0) * (1 - k / 8)) + 1
            px = a[r0:r1][main[r0:r1]]
            if len(px) > 20:
                row_colours.append([round(float(v) / 255, 3) for v in np.median(px, axis=0)])
        if len(row_colours) < 8:
            row_colours = []
    return {"row_colours": row_colours, "hangs": hangs, "stands": stands, "strands": round(strands, 3), "pieces": pieces,
            "scatter": round(1 - main_share, 3), "solidity": round(solidity, 3), "profile": [round(float(v), 3) for v in prof],
            "fill": round(float(main.sum() / (H * W)), 3), "colours": colours,
            "aspect": round((bbox[1] - bbox[0] + 1) / max(1, bbox[3] - bbox[2] + 1), 3)}


def read(image_path, clip=None, crop_dir=None):
    """Everything the machine reads in the drawing."""
    out = {"structure": structure(image_path), "bodies": {}, "elements": {}}
    if clip is not None:
        try:
            out["bodies"], out["elements"] = clip_scores(image_path, clip)
        except Exception as e:
            out["clip_error"] = f"{type(e).__name__}: {e}"[:200]
    try:
        out["layout"] = layout(image_path, clip, crop_dir=crop_dir)
    except Exception as e:
        out["layout"] = []
        out["layout_error"] = f"{type(e).__name__}: {e}"[:200]
    return out


# ------------------------------------------------------------------ layout: every separate thing in the drawing
# what a single thing in the drawing can be -> what the 3D builder makes for it
KIND_PROMPTS = {
    # bodies (the detailed builder)
    "vessel": "a vase", "lampshade": "a lampshade", "cage": "a birdcage", "tower": "a tower",
    "cloud": "a cloud", "orb": "a glass ball", "chandelier": "a chandelier", "pagoda": "a pagoda",
    "balloon": "a hot air balloon", "tree": "a tree", "house": "a house", "lantern_box": "a lantern",
    "armillary": "an armillary sphere", "bell_column": "a bell", "jellyfish": "a jellyfish",
    # figures and parts
    "bird": "a bird", "flower": "a bunch of flowers", "branch": "a branch with leaves", "moon": "a crescent moon",
    "boat": "a boat", "mountains": "mountains", "figure": "a person", "candle": "a candle", "clock": "a clock",
    "umbrella": "an umbrella", "sun": "a sun", "mushroom": "a mushroom", "star_top": "a star", "heart": "a heart",
    "crown": "a crown", "windmill": "a windmill", "egg": "an egg", "lotus": "a lotus flower", "note": "a musical note",
    "feather": "a feather", "gears": "gears", "books": "books", "teacup": "a teacup", "anchor": "an anchor",
    "shells": "a seashell", "violin": "a violin", "hourglass": "an hourglass", "key": "a key",
    "crystals": "crystals", "lighthouse": "a lighthouse", "fountain": "a fountain", "rocks": "rocks",
    "fish": "a fish", "butterfly": "a butterfly",
}


def _thread_above(gx, x0, x1, y0):
    """A thin vertical line runs from the top edge down to this thing."""
    from scipy import ndimage
    if y0 < 6:
        return False
    band = gx[:y0, max(0, x0):max(x0 + 1, x1)] > 18
    col = ndimage.maximum_filter1d(band.astype(float), size=3, axis=1).mean(axis=0)
    return bool(col.max() > 0.75)


def layout(image_path, clip=None, max_items=8, crop_dir=None):
    """Every separate thing in the drawing: where it is, how big, its outline, its colours,
    whether it hangs on a thread, and (CLIP) what it is."""
    import os
    import tempfile
    from scipy import ndimage
    img = Image.open(image_path).convert("RGB")
    m, a = _mask(img)
    H, W = m.shape
    solid = ndimage.binary_opening(m, structure=np.ones((3, 3)), iterations=2)   # threads disappear
    solid = ndimage.binary_closing(solid, structure=np.ones((3, 3)), iterations=1)
    lab, n = ndimage.label(solid)
    if not n:
        return []
    sizes = ndimage.sum(solid, lab, range(1, n + 1))
    order = [i + 1 for i in np.argsort(-sizes) if sizes[i] > H * W * 0.004][:max_items]
    gray = np.asarray(img.convert("L").resize((W, H)), float)
    gx = np.abs(np.diff(gray, axis=1))
    big = np.asarray(img.resize((512, 512)))
    fine = _mask(img, 512)[0] if crop_dir else None
    items, crops = [], []
    tmp = tempfile.mkdtemp()
    for k, lb in enumerate(order):
        mk = ndimage.binary_fill_holes(lab == lb)
        ys, xs = np.where(mk)
        y0, y1, x0, x1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
        h, w = y1 - y0 + 1, x1 - x0 + 1
        sub = mk[y0:y1 + 1, x0:x1 + 1]
        widths = sub.sum(axis=1)[::-1].astype(float)                       # bottom -> top
        prof = np.interp(np.linspace(0, len(widths) - 1, 24), np.arange(len(widths)), widths) / max(1, widths.max())
        rect = float(sub.sum() / (h * w))
        sym = float((sub & sub[:, ::-1]).sum() / max(1, (sub | sub[:, ::-1]).sum()))
        # outline polygon (normalised: u = -0.5..0.5 of the width, v = 0 bottom .. 1 top)
        outline = []
        try:
            import cv2
            cs, _ = cv2.findContours(sub.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            c = max(cs, key=cv2.contourArea)
            c = cv2.approxPolyDP(c, 0.008 * cv2.arcLength(c, True), True)[:, 0, :]
            if len(c) >= 3:
                outline = [[round(float(px) / w - 0.5, 4), round(1 - float(py) / h, 4)] for px, py in c[:80]]
        except Exception:
            pass
        rows = []
        for b in range(8):
            r0 = int(y0 + h * (1 - (b + 1) / 8))
            r1 = int(y0 + h * (1 - b / 8)) + 1
            px = a[r0:r1][mk[r0:r1]]
            if len(px) > 4:
                rows.append([round(float(v) / 255, 3) for v in np.median(px, axis=0)])
        while rows and len(rows) < 8:
            rows.append(rows[-1])
        items.append({"x0": round(x0 / W, 4), "x1": round((x1 + 1) / W, 4), "y0": round(y0 / H, 4),
                      "y1": round((y1 + 1) / H, 4), "area": round(float(sub.sum()) / (H * W), 4),
                      "hangs": _thread_above(gx, x0, x1 + 1, y0), "profile": [round(float(v), 3) for v in prof],
                      "outline": outline, "rect": round(rect, 3), "sym": round(sym, 3), "row_colours": rows,
                      "label": None, "label_z": 0.0})
        s = 512 / W
        pad = int(0.08 * max(h, w) * s)
        crop = Image.fromarray(big[max(0, int(y0 * s) - pad):int((y1 + 1) * s) + pad,
                                   max(0, int(x0 * s) - pad):int((x1 + 1) * s) + pad])
        p = os.path.join(tmp, f"item_{k}.png")
        crop.save(p)
        crops.append(p)
        if crop_dir:                                   # the thing alone (transparent background), for 3D
            os.makedirs(crop_dir, exist_ok=True)
            region = np.asarray(Image.fromarray((ndimage.binary_dilation(mk, iterations=3) * 255).astype(np.uint8))
                                .resize((512, 512), Image.NEAREST)) > 127
            m512 = fine & region
            if m512.sum() < 0.5 * mk.sum() * 4:                # the fine mask lost it: use the coarse one
                m512 = np.asarray(Image.fromarray((mk * 255).astype(np.uint8)).resize((512, 512), Image.BILINEAR)) > 127
            Y0, Y1 = max(0, int(y0 * s) - pad), min(512, int((y1 + 1) * s) + pad)
            X0, X1 = max(0, int(x0 * s) - pad), min(512, int((x1 + 1) * s) + pad)
            rgba = np.dstack([big[Y0:Y1, X0:X1], (m512[Y0:Y1, X0:X1] * 255).astype(np.uint8)])
            cp = os.path.join(str(crop_dir), f"thing_{k}.png")
            Image.fromarray(rgba, "RGBA").save(cp)
            items[-1]["crop"] = cp
    if clip is not None and items:
        from machine import clip_tools
        names = list(KIND_PROMPTS)
        txt = clip_tools.text_embeddings(*clip, [f"a picture of {KIND_PROMPTS[x]}" for x in names])
        ims = clip_tools.image_embeddings(*clip, crops)
        for it, e in zip(items, ims):
            s_ = txt @ e
            z = (s_ - s_.mean()) / (s_.std() + 1e-6)
            best = int(np.argmax(z))
            it["label"], it["label_z"] = names[best], round(float(z[best]), 2)
    return items
