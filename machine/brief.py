"""
MY MODELLING-BRIEF SCRIPT — the drawing + the detailed views  ->  a modelling brief for Blender.

Instead of guessing a 3D surface from pixels, the machine first WRITES DOWN how the thing is built,
the way a modeller would before opening Blender:

  1. my measurements cut the drawn thing into horizontal BANDS (where its outline gets narrower or wider)
     and measure each band exactly: height, width, outline row by row, how round or square it is;
  2. a model that can see (local Ollama vision model, or Codex if you switch it on) looks at the drawing
     and the detailed views and fills in, for every band: its shape, its MATERIAL (gold, porcelain, glass,
     wood...), its colour and its ornament, and lists the things attached to it (flowers, handles,
     a clock face, balls, leaves...) with where they sit;
  3. blender_builder.build_brief builds every band and attachment as clean geometry (turned on the
     drawn outline, bevelled boxes, curves...) with real materials, not a printed picture.

The brief is plain JSON, saved next to the object, so you can read and edit it.
"""
import base64
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

MATERIALS = ["gold", "brass", "silver", "bronze", "porcelain", "ceramic", "glass", "crystal", "wood", "marble",
             "stone", "fabric", "leather", "paper", "enamel", "lacquer", "plastic", "leaf", "petal", "feather",
             "wax", "water"]
SHAPES = ["turned", "box", "sphere", "dome", "disc", "ring", "cylinder", "cone", "arch", "panel", "cage", "frame"]
ATTACH = ["flower", "rose", "leaf", "leaves", "branch", "ball", "handle", "clock_face", "finial", "scroll", "shell",
          "bird", "feather", "bead_string", "tassel", "bell", "star", "heart", "crystal", "candle", "figure", "window",
          "door", "column", "wheel", "key", "book", "drop", "spike", "ribbon", "medallion", "crown"]
DETAILS = ["plain", "ribbed", "fluted", "beaded", "carved", "painted", "gilded_edges", "faceted", "woven", "studded"]


# ------------------------------------------------------------------ 1. my measurements
def bands(rgba_path, max_bands=7):
    """Cut the drawn thing into horizontal bands where its outline changes."""
    from scipy import ndimage
    a = np.asarray(Image.open(rgba_path).convert("RGBA"))
    m = a[..., 3] > 127
    ys, xs = np.where(m)
    y0, y1 = ys.min(), ys.max()
    x0, x1 = xs.min(), xs.max()
    H, W = y1 - y0 + 1, x1 - x0 + 1
    rows = np.arange(y1, y0 - 1, -1)                                   # bottom -> top
    width = np.array([m[y].sum() for y in rows], float)
    left = np.array([(np.where(m[y])[0].min() if m[y].any() else 0) for y in rows], float)
    right = np.array([(np.where(m[y])[0].max() if m[y].any() else 0) for y in rows], float)
    w_s = ndimage.gaussian_filter1d(width, max(1, H / 120))
    # cut where the outline has a neck (narrower than above and below) or steps in or out
    win = max(3, int(H * 0.08))
    cand = []
    for i in range(win, len(w_s) - win):
        lo_, hi_ = w_s[i - win:i].max(), w_s[i + 1:i + 1 + win].max()
        if w_s[i] == w_s[i - win:i + win + 1].min() and min(lo_, hi_) > 1.08 * w_s[i]:
            cand.append((min(lo_, hi_) / max(w_s[i], 1), i))
    step = np.abs(w_s[4:] - w_s[:-4])
    for i in range(len(step)):
        if step[i] > 0.05 * W and step[i] == step[max(0, i - win):i + win].max():
            cand.append((1 + step[i] / W * 4, i + 2))
    cuts = []
    for score, i in sorted(cand, reverse=True):
        if all(abs(i - c) > H * 0.05 for c in cuts) and H * 0.03 < i < H * 0.97:
            cuts.append(i)
        if len(cuts) >= max_bands - 1:
            break
    edges = [0] + sorted(cuts) + [len(rows)]
    out = []
    cx_all = (x0 + x1) / 2
    for k in range(len(edges) - 1):
        a_, b_ = edges[k], edges[k + 1]
        if b_ - a_ < 2:
            continue
        seg = m[rows[b_ - 1]:rows[a_] + 1, x0:x1 + 1]
        bw = (right[a_:b_].max() - left[a_:b_].min() + 1)
        fill = float(seg.sum() / max(1, seg.size * bw / W))
        sym = float((seg & seg[:, ::-1]).sum() / max(1, (seg | seg[:, ::-1]).sum()))
        prof = w_s[a_:b_] / max(1.0, H) / 2                             # half width, in units of the height
        idx = np.linspace(0, len(prof) - 1, min(48, len(prof))).astype(int)
        rgb = a[rows[b_ - 1]:rows[a_] + 1, x0:x1 + 1, :3][seg].astype(np.float32) / 255
        med = np.median(rgb, axis=0) if len(rgb) else np.array([0.8, 0.8, 0.8])
        import colorsys
        hh, ss, vv = colorsys.rgb_to_hsv(*med)
        pattern = float(rgb.std(axis=0).mean()) if len(rgb) > 20 else 0.0
        lum = a[rows[b_ - 1]:rows[a_] + 1, x0:x1 + 1, :3].astype(np.float32).mean(axis=2)
        tr = max(1, lum.shape[0] // 6)                                       # inside the band, away from its edges
        li, si = lum[tr:-tr], seg[tr:-tr]
        ok_ = si.sum() > 40
        gxe = np.abs(np.diff(li, axis=1))[si[:, 1:] & si[:, :-1]].mean() if ok_ else 0.0
        gye = np.abs(np.diff(li, axis=0))[si[1:] & si[:-1]].mean() if ok_ else 0.0
        stripes = bool(gxe > 1.3 * max(gye, 1e-3) and gxe > 4)            # vertical stripes: ribs or slats
        out.append({
            "band": len(out) + 1,
            "pixel_colour": "#%02x%02x%02x" % tuple(int(c * 255) for c in med),
            "pattern": round(pattern, 3), "stripes": stripes,
            "goldish": bool(0.07 < hh < 0.16 and ss > 0.45 and vv > 0.5 and pattern > 0.12),
            "z0": round(a_ / H, 3), "z1": round(b_ / H, 3),
            "width": round(bw / H, 3),
            "centre_x": round(((left[a_:b_].min() + right[a_:b_].max()) / 2 - cx_all) / H, 3),
            "profile": [round(float(v), 4) for v in prof[idx]],
            "squareness": round(float(min(1.0, fill)), 2), "symmetry": round(sym, 2),
        })
    Hc, Wc = m.shape
    return {"aspect": round(W / H, 3), "bands": out,
            "crop_box": [round(x0 / Wc, 4), round((x1 + 1) / Wc, 4), round(y0 / Hc, 4), round((y1 + 1) / Hc, 4)]}


def band_image(rgba_path, band, out_png):
    """The picture of one band only (on white), for the model that sees."""
    im = Image.open(rgba_path).convert("RGBA")
    W, H = im.size
    x0, x1, y0, y1 = band["_box"]
    bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
    bg.alpha_composite(im)
    hgt = y1 - y0
    top = int(y1 - band["z1"] * hgt) - 4
    bot = int(y1 - band["z0"] * hgt) + 4
    crop = bg.crop((max(0, int(x0) - 6), max(0, top), min(W, int(x1) + 6), min(H, bot))).convert("RGB")
    s = 336 / max(crop.size)
    crop = crop.resize((max(8, int(crop.width * s)), max(8, int(crop.height * s))))
    canvas = Image.new("RGB", (max(336, crop.width), max(112, crop.height)), (255, 255, 255))
    canvas.paste(crop, ((canvas.width - crop.width) // 2, (canvas.height - crop.height) // 2))
    canvas.save(out_png)
    return out_png


BAND_PROMPT = """The first picture is a whole object. The second picture is ONE horizontal part of it (band {n} of {total},
from {z0}% to {z1}% of its height). Look closely at that part only.
Answer JSON only: {{"material": one of {mats}, "shape": one of {shapes}, "detail": one of {details},
"what": a few words saying what this part is}}.
Choose the material by how it looks: shiny yellow metal = gold or brass, white glossy = porcelain, clear or see-through = glass,
grain = wood, woven or pleated = fabric or paper, painted pictures or patterns on it = detail "painted"."""


# ------------------------------------------------------------------ 2. the model that can see
def _prompt(meas, thing_name):
    lines = [f"- band {b['band']}: from {int(b['z0'] * 100)}% to {int(b['z1'] * 100)}% of the height, "
             f"width {b['width']:.2f} x height, symmetry {b['symmetry']:.2f}" for b in meas["bands"]]
    return f"""You are a 3D modeller. Look at the drawing of ONE object{(' (' + thing_name + ')') if thing_name else ''}
(and, if given, more views of it). My measurements cut it from bottom to top into these bands:
{chr(10).join(lines)}

Write a modelling brief as JSON only, with these keys:
"name": short English name of the object;
"bands": a list with one entry per band above (same order, bottom first), each with
   "shape": one of {SHAPES} ("turned" = round, like a vase made on a potter's wheel),
   "material": one of {MATERIALS},
   "colour": the main colour as "#rrggbb",
   "detail": one of {DETAILS},
   "depth": how deep it is front to back compared with its width, a number from 0.1 to 1.0;
"attachments": a list of things fixed on the object that are not round bands, each with
   "kind": one of {ATTACH},
   "material": one of {MATERIALS}, "colour": "#rrggbb",
   "x": horizontal place from -0.5 (left) to 0.5 (right), "z": height from 0 (bottom) to 1 (top),
   "size": size compared with the object's height (0.02 to 0.5),
   "count": how many (1 to 12), "side": "front", "both_sides" or "around".
Describe only what you can see. Use the real materials (gold for gilded parts, porcelain for white glazed parts, glass for clear parts)."""


def _ollama(images, prompt, url, model, seed=0, timeout=240):
    import requests
    tags = requests.get(f"{url}/api/tags", timeout=3).json().get("models", [])
    if not any(t["name"].split(":")[0] == model.split(":")[0] for t in tags):
        requests.post(f"{url}/api/pull", json={"model": model, "stream": False}, timeout=3600).raise_for_status()
    imgs = []
    for p in images:
        im = Image.open(p).convert("RGB")
        im.thumbnail((672, 672))
        f = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        im.save(f.name)
        imgs.append(base64.b64encode(open(f.name, "rb").read()).decode())
        os.unlink(f.name)
    r = requests.post(f"{url}/api/generate", timeout=timeout,
                      json={"model": model, "prompt": prompt, "images": imgs, "stream": False, "format": "json",
                            "options": {"temperature": 0.2, "seed": int(seed) % 2147483647, "num_ctx": 8192}})
    r.raise_for_status()
    return json.loads(r.json()["response"])


def find_codex():
    cands = [shutil.which("codex"), "/opt/homebrew/bin/codex", "/usr/local/bin/codex",
             str(Path.home() / ".npm-global/bin/codex"), str(Path.home() / ".local/bin/codex")]
    nvm = Path.home() / ".nvm/versions/node"
    if nvm.exists():
        cands += [str(p / "bin/codex") for p in sorted(nvm.iterdir(), reverse=True)]
    return next((c for c in cands if c and os.path.exists(c)), None)


def _codex(images, prompt, timeout=600):
    codex = find_codex()
    if not codex:
        raise RuntimeError("codex not found")
    out = tempfile.NamedTemporaryFile(suffix=".txt", delete=False).name
    cmd = [codex, "exec", "--skip-git-repo-check", "--output-last-message", out]
    for p in images:
        cmd += ["--image", str(p)]
    cmd.append(prompt + "\nAnswer with the JSON only. Do not use any tools.")
    env = dict(os.environ, PATH=os.environ.get("PATH", "") + ":" + str(Path(codex).parent))
    subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env, stdin=subprocess.DEVNULL)
    txt = open(out, encoding="utf-8").read()
    mt = re.search(r"\{.*\}", txt, re.S)
    if not mt:
        raise RuntimeError("codex gave no JSON: " + txt[:200])
    return json.loads(mt.group(0))


def _clean(raw, meas, colours):
    """Keep only what the builder understands; fill gaps with the measurements and drawn colours."""
    def pick(v, allowed, default):
        v = str(v or "").lower().strip().replace(" ", "_")
        return v if v in allowed else default

    def hexc(v, default):
        v = str(v or "")
        return v if re.fullmatch(r"#[0-9a-fA-F]{6}", v) else default

    def num(v, lo, hi, default):
        try:
            return float(min(hi, max(lo, float(v))))
        except Exception:
            return default

    rb = raw.get("bands") if isinstance(raw.get("bands"), list) else []
    out_b = []
    for i, b in enumerate(meas["bands"]):
        g = rb[i] if i < len(rb) and isinstance(rb[i], dict) else {}
        dc = colours[min(len(colours) - 1, int((b["z0"] + b["z1"]) / 2 * len(colours)))] if colours else [0.8, 0.8, 0.8]
        dhex = "#%02x%02x%02x" % tuple(int(c * 255) for c in dc)
        default_shape = "turned" if b["symmetry"] > 0.8 else "box"     # symmetric drawn things are mostly round
        hx = b.get("pixel_colour") or "#cccccc"
        rgb_ = [int(hx[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        light_plain = min(rgb_) > 0.72 and max(rgb_) - min(rgb_) < 0.12       # white and plain: glazed porcelain
        guess = "gold" if b.get("goldish") else "porcelain" if light_plain else "ceramic"
        mat = pick(g.get("material"), MATERIALS, guess)
        det = pick(g.get("detail"), DETAILS, "ribbed" if b.get("stripes") else "plain")
        if b.get("pattern", 0) > 0.06 and mat not in ("gold", "brass", "silver", "bronze", "glass", "crystal"):
            det = "painted"                     # a patterned band keeps its drawn pattern
        out_b.append(dict(b, shape=pick(g.get("shape"), SHAPES, default_shape), material=mat,
                          colour=b.get("pixel_colour") or hexc(g.get("colour"), dhex), detail=det,
                          what=str(g.get("what") or "")[:60],
                          depth=num(g.get("depth"), 0.1, 1.0, 1.0 if default_shape == "turned" else 0.6)))
    att = []
    for a in (raw.get("attachments") or [])[:14]:
        if not isinstance(a, dict):
            continue
        k = pick(a.get("kind"), ATTACH, None)
        if not k:
            continue
        att.append({"kind": k, "material": pick(a.get("material"), MATERIALS, "porcelain"),
                    "colour": hexc(a.get("colour"), "#d8c8a8"), "x": num(a.get("x"), -0.6, 0.6, 0.0),
                    "z": num(a.get("z"), 0, 1, 0.5), "size": num(a.get("size"), 0.02, 0.5, 0.12),
                    "count": int(num(a.get("count"), 1, 12, 1)),
                    "side": pick(a.get("side"), ["front", "both_sides", "around"], "front")})
    return {"name": str(raw.get("name") or "")[:60], "aspect": meas["aspect"], "crop_box": meas.get("crop_box"),
            "bands": out_b, "attachments": att}


def write_brief(rgba_path, out_json, views_png=None, thing_name="", colours=None, writer="ollama",
                ollama_url="http://localhost:11434", vision_model="qwen2.5vl:7b", seed=0):
    """The whole brief for one thing. writer = 'ollama' (local, free) or 'codex'."""
    meas = bands(rgba_path)
    images = [rgba_path] + ([views_png] if views_png and os.path.exists(views_png) else [])
    prompt = _prompt(meas, thing_name)
    raw, by = {}, "my measurements only"
    errors = []
    order = ["codex", "ollama"] if writer == "codex" else ["ollama"] if writer == "ollama" else []
    for w in order:
        try:
            raw = _codex(images, prompt) if w == "codex" else _ollama(images, prompt, ollama_url, vision_model, seed)
            by = "Codex" if w == "codex" else f"Ollama ({vision_model})"
            break
        except Exception as e:
            errors.append(f"{w}: {type(e).__name__}: {str(e)[:120]}")
    if isinstance(raw, dict) and by.startswith("Ollama"):        # a closer look at every band, one by one
        a = np.asarray(Image.open(rgba_path).convert("RGBA"))
        ys, xs = np.where(a[..., 3] > 127)
        box = (xs.min(), xs.max(), ys.min(), ys.max())
        rb = raw.get("bands") if isinstance(raw.get("bands"), list) else []
        rb = (rb + [{}] * len(meas["bands"]))[:len(meas["bands"])]
        for k, b in enumerate(meas["bands"]):
            try:
                bp = band_image(rgba_path, dict(b, _box=box), str(Path(out_json).with_name(f"band_{k + 1}.png")))
                ans = _ollama([rgba_path, bp], BAND_PROMPT.format(
                    n=k + 1, total=len(meas["bands"]), z0=int(b["z0"] * 100), z1=int(b["z1"] * 100),
                    mats=MATERIALS, shapes=SHAPES, details=DETAILS), ollama_url, vision_model, seed + k)
                if isinstance(ans, dict):
                    g = rb[k] if isinstance(rb[k], dict) else {}
                    rb[k] = dict(g, **{kk: v for kk, v in ans.items() if v})
            except Exception as e:
                errors.append(f"band {k + 1}: {type(e).__name__}")
        raw["bands"] = rb
    brief = _clean(raw if isinstance(raw, dict) else {}, meas, colours or [])
    brief["written_by"] = by
    if errors:
        brief["errors"] = errors
    Path(out_json).write_text(json.dumps(brief, indent=1), encoding="utf-8")
    return brief
