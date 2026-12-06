"""
MY MODEL-IMAGE SCRIPT — between the drawing and the 3D model.

Image-to-3D models are sensitive to the picture they are given. The drawing is made to look good;
this step makes a second picture that is made to be MODELLED:

  1. ANALYSE  CLIP compares the cut-out main thing with a list of common real objects and says what
              it is closest to (a mantel clock, a castle, a lantern...). That name is the target.
  2. REDRAW   Stable Diffusion (image-to-image, a small change only) redraws the cut-out as a clean
              model picture of that object: one object, plain background, even light, no threads,
              no shadows, clear structure. The design of the drawing is kept.
  3. CUT OUT  the model picture is cut out again; the six views and the 3D model are made from it.

If the redraw drifts too far from the drawing (its outline no longer matches), the original cut-out is used.
"""
import numpy as np
from PIL import Image

REAL_OBJECTS = [
    "mantel clock", "wall clock", "alarm clock", "pocket watch", "lantern", "table lamp", "chandelier", "candlestick",
    "vase", "teapot", "jar", "bottle", "bowl", "cup", "urn", "basket", "bell", "music box", "birdcage", "fountain",
    "castle", "tower", "lighthouse", "windmill", "house", "temple", "pagoda", "bridge", "gate", "well", "tent",
    "floating island with a castle", "rock", "mountain", "tree", "bouquet of flowers", "mushroom", "sea shell",
    "bird", "fish", "butterfly", "horse", "statue", "mask", "crown", "helmet", "hat", "shoe", "umbrella", "fan",
    "chair", "table", "cabinet", "chest", "folding screen", "mirror", "picture frame", "stack of books", "globe",
    "violin", "drum", "trumpet", "harp", "gramophone", "radio", "telephone", "typewriter", "camera",
    "boat", "ship", "carriage", "train", "bicycle", "hot air balloon", "kite", "machine", "engine", "robot",
]


def analyse(crop_path, clip, top=3):
    """What common real object is this? CLIP zero-shot, returns [(name, z-score), ...]."""
    from machine import clip_tools
    rgba = Image.open(crop_path).convert("RGBA")
    bg = Image.new("RGBA", rgba.size, (235, 235, 235, 255))
    bg.alpha_composite(rgba)
    tmp = str(crop_path)[:-4] + "_on_grey.png"
    bg.convert("RGB").save(tmp)
    txt = clip_tools.text_embeddings(*clip, [f"a photo of a {w}" for w in REAL_OBJECTS])
    img = clip_tools.image_embeddings(*clip, [tmp])[0]
    s = txt @ img
    z = (s - s.mean()) / (s.std() + 1e-6)
    order = np.argsort(-z)[:top]
    return [(REAL_OBJECTS[i], round(float(z[i]), 2)) for i in order]


def _canvas(rgba, size=512, fill=0.82, bg=(232, 232, 230)):
    """The cut-out alone, centred on a plain light background (threads and shadows are already gone)."""
    a = np.asarray(rgba)
    ys, xs = np.where(a[..., 3] > 127)
    cut = rgba.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    k = fill * size / max(cut.size)
    cut = cut.resize((max(1, int(cut.width * k)), max(1, int(cut.height * k))), Image.LANCZOS)
    canvas = Image.new("RGBA", (size, size), (*bg, 255))
    canvas.alpha_composite(cut, ((size - cut.width) // 2, (size - cut.height) // 2))
    m = Image.new("L", (size, size), 0)
    m.paste(cut.split()[3], ((size - cut.width) // 2, (size - cut.height) // 2))
    return canvas.convert("RGB"), np.asarray(m) > 127


def make(crop_path, out_png, name, materials, sd_model, seed=0, freedom=0.4):
    """Redraw the cut-out as a clean model picture and cut it out again.
    Returns (path of the new RGBA cut-out, how well its outline still matches the drawing 0..1)."""
    from machine import imagegen, drawing_reader
    rgba = Image.open(crop_path).convert("RGBA")
    canvas, m0 = _canvas(rgba)
    base = str(out_png)[:-4]
    canvas.save(base + "_input.png")
    prompt = (f"a clean 3D model of a {name}, front view, {materials}, product render, even soft studio light, "
              f"no shadow, no strings, no wires, sharp edges, clear solid structure")
    imagegen.sketch_to_image(prompt, "", base + "_input.png", base + "_redrawn.png", sd_model, seed, freedom)
    red = Image.open(base + "_redrawn.png").convert("RGB").resize((512, 512))
    m1, _ = drawing_reader._mask(red, 512)
    from scipy import ndimage
    lab, n = ndimage.label(m1)                               # the biggest piece only
    if n > 1:
        sizes = ndimage.sum(m1, lab, range(1, n + 1))
        m1 = np.isin(lab, [i + 1 for i, s in enumerate(sizes) if s > 0.05 * sizes.max()])
    iou = float((m0 & m1).sum() / max(1, (m0 | m1).sum()))
    out = np.dstack([np.asarray(red), (m1 * 255).astype(np.uint8)])
    Image.fromarray(out, "RGBA").save(out_png)
    return str(out_png), round(iou, 2)
