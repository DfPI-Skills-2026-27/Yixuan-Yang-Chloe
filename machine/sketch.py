"""
MY SKETCH SCRIPT — the chosen pictures + the sound  ->  a rough sketch for Stable Diffusion.

Before Stable Diffusion draws, the machine makes a sketch from the data itself, so the
drawing visibly comes from them:

  the SOUND gives the SHAPE   the loudness over time (the envelope, bottom = start of the sound,
                              top = end) becomes the width of a silhouette, like a vase turned
                              on a potter's wheel; every onset (a hit, a bark, a tick) becomes
                              a thin ring; a loud sound makes a tall object, a quiet one a small one;
                              a dense sound becomes a swarm of pieces, a bright one hangs from a chain
  the PICTURES give the SKIN  the silhouette is filled with the chosen pictures, one band each,
                              the best-matching picture at the bottom, so their colours,
                              materials and patterns are in the sketch

Stable Diffusion (image-to-image) then redraws the sketch as one object, guided by the
agent's text. How much it may change the sketch also comes from the sound:
a steady sound keeps the sketch, a sound that changes a lot gives the drawing more freedom.
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

SIZE = 512


def _crop_square(img, w, h):
    s = max(w / img.width, h / img.height)
    img = img.resize((int(img.width * s) + 1, int(img.height * s) + 1))
    l, t = (img.width - w) // 2, (img.height - h) // 2
    return img.crop((l, t, l + w, t + h))


def make_sketch(recipe, sound, images, images_dir, out_path):
    """Write the sketch and return what it was made from (for the explanation)."""
    env = list(recipe.get("profile") or [0.5] * 24)
    n = sound.get("norm", {})
    feats = sound.get("features", {})
    duration = max(float(feats.get("duration", 5.0)), 0.1)
    onsets = [t / duration for t in feats.get("onset_times", [])][:24]

    # height from how loud the sound is, width from its loudness over time
    height = int(SIZE * (0.5 + 0.35 * float(n.get("loudness", 0.5))))
    top = (SIZE - height) // 2 + 10
    bottom = top + height
    half = [SIZE * (0.07 + 0.30 * e) for e in env]

    # how the sound is laid out decides the composition
    loud, dens = float(n.get("loudness", 0.5)), float(n.get("density", 0.5))
    bright = float(n.get("brightness", 0.5))
    if dens > 0.66:
        layout = "swarm"            # many separate hits -> many separate pieces
    elif bright > 0.6:
        layout = "hanging"          # a bright, high sound -> hangs from above
    else:
        layout = "standing"         # a low or continuous sound -> stands on the table
    if layout != "standing":        # pieces and hanging things sit higher and smaller
        height = int(height * 0.7)
        top = 70 if layout == "hanging" else (SIZE - height) // 2
        bottom = top + height
        half = [w * 0.85 for w in half]


    bg = tuple(int(v * 255) for v in recipe["palette"].get("background", (0.92, 0.9, 0.86)))
    bg = tuple(int(0.35 * c + 0.65 * 235) for c in bg)                 # light, plain background
    canvas = Image.new("RGB", (SIZE, SIZE), bg)

    # the skin: one band per picture, bottom to top
    pics = []
    for im in images[:4]:
        try:
            pics.append(Image.open(images_dir / im["file"]).convert("RGB"))
        except Exception:
            pass
    skin = Image.new("RGB", (SIZE, SIZE), bg)
    if pics:
        bands = len(pics)
        for k, p in enumerate(pics):
            y1 = SIZE if k == 0 else bottom - int(height * k / bands)
            y0 = 0 if k == bands - 1 else bottom - int(height * (k + 1) / bands)
            skin.paste(_crop_square(p, SIZE, max(1, y1 - y0)), (0, y0))

    def silhouette(cx, bot, hgt, widths):
        pr, pl = [], []
        for i, w in enumerate(widths):
            y = bot - hgt * i / (len(widths) - 1)
            pr.append((cx + w, y))
            pl.append((cx - w, y))
        return pr + pl[::-1]

    mask = Image.new("L", (SIZE, SIZE), 0)
    md = ImageDraw.Draw(mask)
    md.polygon(silhouette(SIZE / 2, bottom, height, half), fill=255)
    d = ImageDraw.Draw(canvas)
    line_col = tuple(max(0, c - 90) for c in bg)
    if layout == "hanging":         # the chain from the top edge
        d.line((SIZE / 2, 0, SIZE / 2, top), fill=line_col, width=3)
    if layout == "swarm":           # one small piece per onset, around the main one:
        rng = np.random.default_rng(int(recipe.get("seed", 0)) % (2 ** 32))   # fixed by the seed
        for j, t in enumerate(onsets[:14]):
            ang = t * 2 * np.pi * 1.618 + j
            rad = SIZE * (0.26 + 0.12 * rng.random())
            cx, cy = SIZE / 2 + rad * np.cos(ang), (top + bottom) / 2 + rad * 0.8 * np.sin(ang)
            r_ = SIZE * (0.03 + 0.05 * env[min(len(env) - 1, int(t * (len(env) - 1)))])
            d.line((cx, 0, cx, cy - r_), fill=line_col, width=1)      # each hangs on a thread
            md.ellipse((cx - r_, cy - r_ * 1.3, cx + r_, cy + r_ * 1.3), fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(2))
    canvas.paste(skin, (0, 0), mask)

    # the rhythm: a ring at every onset
    d = ImageDraw.Draw(canvas)
    ring = tuple(int(v * 255) for v in recipe["palette"].get("accent", (0.7, 0.55, 0.3)))
    for t in onsets[:8]:
        y = bottom - height * t
        i = min(len(half) - 1, max(0, int(round(t * (len(half) - 1)))))
        d.line((SIZE / 2 - half[i], y, SIZE / 2 + half[i], y), fill=ring, width=2)
    if layout == "standing":        # a small shadow so it reads as standing on a table
        d.ellipse((SIZE / 2 - half[0] * 1.1, bottom - 6, SIZE / 2 + half[0] * 1.1, bottom + 8),
                  outline=tuple(max(0, c - 40) for c in bg), width=2)
    canvas.save(out_path)

    freedom = round(0.5 + 0.2 * float(n.get("variation", 0.5)), 2)
    why = {"swarm": f"{len(onsets)} separate hits -> a swarm of pieces on threads",
           "hanging": "a bright sound -> it hangs from a chain",
           "standing": "a low or continuous sound -> it stands on the table"}[layout]
    lines = [f"Sketch -> composition: {why}",
             f"Sketch -> shape: the loudness of the sound over {duration:.1f} s, bottom = start, top = end",
             f"Sketch -> rings: {len(onsets)} onsets of the sound",
             f"Sketch -> skin: {len(pics)} chosen pictures, one band each, bottom to top",
             f"Stable Diffusion may change {int(freedom * 100)}% of the sketch (how much the sound changes)"]
    return freedom, lines
