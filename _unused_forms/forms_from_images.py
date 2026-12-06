"""
MY FORM-LIBRARY SCRIPT — the collected images  ->  100+ main bodies for the 3D objects.

For every picture of the Met dataset:
  1. cut the object out of its background (OpenCV GrabCut);
  2. drop pictures that are not one object (paintings, prints, landscapes, rooms);
  3. measure the outline: width row by row, height / width, how symmetric it is;
  4. symmetric objects (vases, lamps, bells, bottles...) are TURNED: the half outline is spun
     around like on a potter's wheel; the others (birds, figures, clocks...) are CARVED:
     the outline is cut through a block from the front and, narrower, from the side;
  5. its colours, bottom to top.
The result, som_data/analysis/forms_from_images.json, is the form library the drawing chooses from.
"""
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


def _grabcut(img, size=240):
    import cv2
    from scipy import ndimage
    im = ImageOps.contain(img.convert("RGB"), (size - 12, size - 12))
    a0 = np.asarray(im)
    edge = np.concatenate([a0[0], a0[-1], a0[:, 0], a0[:, -1]])
    pad = Image.new("RGB", (size, size), tuple(int(v) for v in np.median(edge, axis=0)))
    ox, oy = (size - im.width) // 2, (size - im.height) // 2
    pad.paste(im, (ox, oy))
    a = np.asarray(pad)
    gm = np.zeros((size, size), np.uint8)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(np.ascontiguousarray(a[..., ::-1]), gm, (ox + 2, oy + 2, im.width - 4, im.height - 4), bgd, fgd, 5,
                cv2.GC_INIT_WITH_RECT)
    m = (gm == cv2.GC_FGD) | (gm == cv2.GC_PR_FGD)
    m = ndimage.binary_opening(ndimage.binary_closing(m, iterations=2), iterations=2)
    lab, n = ndimage.label(m)
    if n == 0:
        return None, a, (ox, oy, im.width, im.height), 0.0
    sizes = ndimage.sum(m, lab, range(1, n + 1))
    main = lab == int(np.argmax(sizes)) + 1
    share = float(sizes.max() / sizes.sum())
    return ndimage.binary_fill_holes(main), a, (ox, oy, im.width, im.height), share


def analyse(path):
    img = Image.open(path)
    m, a, (ox, oy, w, h), share = _grabcut(img)
    if m is None:
        return None
    ys, xs = np.where(m)
    if len(xs) < 300:
        return None
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    crop = m[y0:y1 + 1, x0:x1 + 1]
    fill_pic = m.sum() / (w * h)
    touches = sum([y0 <= oy + 3, y1 >= oy + h - 4, x0 <= ox + 3, x1 >= ox + w - 4])
    solidity = crop.mean()
    mir = crop[:, ::-1]
    sym = (crop & mir).sum() / max(1, (crop | mir).sum())
    H, Wd = crop.shape
    # quality: one clean object, not the whole picture
    ok = share > 0.85 and 0.05 < fill_pic < 0.7 and touches <= 1 and 0.3 < solidity < 0.86 and H > 40 and Wd > 25
    rows = np.linspace(0, H - 1, 48).astype(int)[::-1]          # bottom -> top
    cx = (Wd - 1) / 2
    half = []
    for rr in rows:
        cols = np.where(crop[rr])[0]
        half.append(0.0 if len(cols) == 0 else max(abs(cols.min() - cx), abs(cols.max() - cx)) / (Wd / 2))
    half = np.convolve(np.pad(half, 2, mode="edge"), np.ones(5) / 5, mode="valid")
    small = np.asarray(Image.fromarray(crop.astype(np.uint8) * 255).resize((64, 64), Image.BILINEAR)) > 127
    # colours, bottom to top, inside the outline
    rgb = a[y0:y1 + 1, x0:x1 + 1].astype(float) / 255
    bands = []
    for k in range(8):
        r0, r1 = int(H * (1 - (k + 1) / 8)), int(H * (1 - k / 8))
        px = rgb[r0:r1][crop[r0:r1]]
        bands.append([round(float(v), 3) for v in (np.median(px, axis=0) if len(px) else rgb.reshape(-1, 3).mean(0))])
    return {"ok": bool(ok), "symmetry": round(float(sym), 3), "aspect": round(H / Wd, 3), "solidity": round(float(solidity), 3),
            "profile": [round(float(v), 3) for v in half], "mask": ["".join("1" if b else "0" for b in row) for row in small],
            "colours": bands,
            # a lively outline scores higher than a box or a disc
            "quality": round(float(np.std(half) * 2 + (1 - solidity) + 0.3 * sym - 0.5 * touches), 3)}


def build_library(images, images_dir, out_path, minimum=100, log=print):
    found = []
    for im in images:
        p = Path(images_dir) / im["file"]
        if not p.exists():
            continue
        try:
            res = analyse(p)
        except Exception as e:
            log(f"skip {im['id']}: {type(e).__name__}")
            continue
        if res:
            res.update(image_id=im["id"], title=im.get("title", ""), query=im.get("query", ""),
                       medium=im.get("medium", ""))
            found.append(res)
    good = [f for f in found if f["ok"]]
    if len(good) < minimum:                       # not enough clean cut-outs: take the next best ones
        rest = sorted([f for f in found if not f["ok"]], key=lambda f: -f["quality"])
        good += rest[:minimum - len(good)]
    lib = []
    for f in sorted(good, key=lambda f: -f["quality"])[:max(minimum, 130)]:
        mode = "turn" if f["symmetry"] >= 0.8 else "carve"
        slug = re.sub(r"[^a-z0-9]+", "_", f["title"].lower()).strip("_")[:28] or "object"
        f["name"] = f"{slug}_{f['image_id'].split('_')[-1]}"
        f["mode"] = mode
        lib.append(f)
    Path(out_path).write_text(json.dumps(lib), encoding="utf-8")
    log(f"{len(lib)} forms from {len(images)} pictures ({sum(f['mode'] == 'turn' for f in lib)} turned, "
        f"{sum(f['mode'] == 'carve' for f in lib)} carved)")
    return lib
