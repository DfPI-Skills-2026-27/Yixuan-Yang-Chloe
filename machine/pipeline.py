"""
The machine: one run turns one sound into one object, step by step.
Every step writes its result into the job, so the web page can show it.
Every finished object is saved in som_data/objects/ and becomes part of the
dataset (3D models, renders, drawings and texts), searchable in the interface.
"""
import hashlib
import json
import shutil
import re
import threading
import time
import traceback
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import csv

import config as C
from machine import agent, blender_bridge, translate

LOCK = threading.Lock()
JOBS = {}


# ------------------------------------------------------------------ data
def url(path):
    """Web address of a file inside som_data (served by server.py under /files)."""
    try:
        return "/files/" + Path(path).resolve().relative_to(C.DATA.resolve()).as_posix()
    except ValueError:
        return ""


class Catalogue:
    """Everything the notebook produced: the file library and the analysis."""

    def __init__(self):
        self.sounds, self.images, self.texts, self.emb = [], [], [], None
        self.clip = None
        self.clip_error = None
        self.reload()

    def reload(self):
        self.sounds = json.loads(C.SOUNDS_JSON.read_text(encoding="utf-8")) if C.SOUNDS_JSON.exists() else []
        self.images = json.loads(C.IMAGES_JSON.read_text(encoding="utf-8")) if C.IMAGES_JSON.exists() else []
        self.emb = np.load(C.IMAGE_EMB) if C.IMAGE_EMB.exists() else None
        self.texts = []
        if C.TEXTS_CSV.exists():
            with open(C.TEXTS_CSV, encoding="utf-8") as f:
                self.texts = list(csv.DictReader(f))
        for s in self.sounds:
            s["url"] = url(C.SOUNDS_DIR / s["file"])
            d = C.DRAWINGS_DIR / "sounds" / f"{s['id']}.png"
            s["drawing_url"] = url(d) if d.exists() else ""
        for im in self.images:
            im["url"] = url(C.IMAGES_DIR / im["file"])
        self.sound_by_id = {s["id"]: s for s in self.sounds}
        self.image_by_id = {im["id"]: im for im in self.images}
        self.image_row = {im["id"]: int(im.get("index", k)) for k, im in enumerate(self.images)}
        self._class_vecs = None

    def objects(self):
        out = []
        for p in sorted(C.OBJECTS_DIR.glob("*/record.json"), reverse=True):
            try:
                out.append(json.loads(p.read_text(encoding="utf-8")))
            except Exception:
                pass
        return out

    def library(self):
        """The file library as the website shows it."""
        def folder(path, exts):
            files = [p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in exts] if path.exists() else []
            return {"path": str(path.relative_to(C.ROOT)), "files": len(files),
                    "mb": round(sum(p.stat().st_size for p in files) / 1e6, 1)}
        extra = {}
        for name, rel_path in [("library_sheet", C.LIBRARY / "library_sheet.png"),
                               ("word_field", C.TEXTS_DIR / "word_field.png"),
                               ("clip_map", C.ANALYSIS / "clip_map.png"),
                               ("parts_library", C.LIBRARY / "parts_library.png")]:
            if rel_path.exists():
                extra[name] = url(rel_path)
        return {
            "folders": {
                "images": folder(C.IMAGES_DIR, {".jpg", ".jpeg", ".png", ".webp"}),
                "sounds": folder(C.SOUNDS_DIR, {".wav", ".flac", ".ogg", ".aiff", ".mp3"}),
                "texts": folder(C.TEXTS_DIR, {".csv", ".txt", ".png"}),
                "drawings": folder(C.DRAWINGS_DIR, {".png"}),
                "objects": folder(C.OBJECTS_DIR, {".glb"}),
            },
            "pictures": extra,
            "images": self.images, "sounds": self.sounds, "texts": self.texts,
            "objects": self.objects(),
        }

    # CLIP text encoder, loaded on first use (same checkpoint as the notebook)
    def text_vec(self, text):
        if self.emb is None:
            return None
        if self.clip is None and self.clip_error is None:
            try:
                from machine import clip_tools
                self.clip = clip_tools.load_clip(C.CLIP_DIR, C.CLIP_MODEL)
                self._tools = clip_tools
            except Exception as e:
                self.clip_error = str(e)
        if self.clip is None:
            return None
        return self._tools.text_embeddings(*self.clip, [text])[0]

    def text_vecs(self, texts):
        if self.text_vec("a picture") is None:
            return None
        return self._tools.text_embeddings(*self.clip, list(texts))

    def categories(self):
        """Sound families (ESC-50 groups) -> classes -> how many sounds."""
        groups = {}
        for s in self.sounds:
            g = groups.setdefault(s["group"], {})
            g.setdefault(s["category"], []).append(s)
        out = []
        for g in sorted(groups):
            classes = [{"name": c, "count": len(v), "drawing_url": v[0].get("drawing_url", "")}
                       for c, v in sorted(groups[g].items())]
            out.append({"name": g, "classes": classes})
        return out

    def class_vecs(self):
        """CLIP text vectors of every sound class: "a picture of rain", "a picture of a crow"..."""
        if self._class_vecs is None:
            names = sorted({s["category"] for s in self.sounds})
            vecs = self.text_vecs([f"a picture of {n}" for n in names])
            if vecs is None:
                return None, None
            self._class_vecs = (names, vecs)
        return self._class_vecs


def _words(q):
    return [w for w in re.split(r"[^a-z0-9]+", q.lower()) if len(w) > 1]


def _text_score(words, text):
    t = text.lower()
    return sum(1 for w in words if re.search(r"\b" + re.escape(w), t))


def search(cat, q, limit=24):
    words = _words(q)
    res = {"query": q, "sounds": [], "images": [], "texts": [], "objects": []}
    if not words:
        return res
    sc = []
    for s in cat.sounds:
        text = " ".join([s["category"], s["group"], s["file"]] + [l["name"] for l in s["labels"]])
        v = _text_score(words, text)
        if v:
            sc.append((v, s))
    res["sounds"] = [s for _, s in sorted(sc, key=lambda x: -x[0])[:limit]]
    # images: CLIP similarity + words in titles and tags
    vec = cat.text_vec("a picture of " + q)
    scores = np.zeros(len(cat.images))
    if vec is not None and cat.emb is not None:
        scores += cat.emb[[cat.image_row[im["id"]] for im in cat.images]] @ vec * 10
    for i, im in enumerate(cat.images):
        text = " ".join([im.get("title", ""), im.get("query", ""), im.get("medium", ""),
                         im.get("culture", ""), " ".join(im.get("tags", []))])
        scores[i] += _text_score(words, text) * 1.0
    order = np.argsort(-scores)[:limit]
    res["images"] = [dict(cat.images[i], score=round(float(scores[i]), 3)) for i in order if scores[i] > 0.5]
    res["clip"] = vec is not None
    res["texts"] = [t for t in cat.texts if _text_score(words, t.get("text", ""))][:limit * 2]
    for o in cat.objects():
        text = " ".join([o["text"]["name"], o["text"]["description"], o["sound"]["category"],
                         o["recipe"]["archetype"]] + [m["kind"] for m in o["recipe"].get("motifs", [])]
                        + [l["name"] for l in o["sound"]["labels"]])
        if _text_score(words, text):
            res["objects"].append(o)
    return res


def match_images(cat, sound, k=5):
    words = [sound["category"]] + [l["name"] for l in sound["labels"][:3]]
    q = "a picture of " + ", ".join(dict.fromkeys(words))
    vec = cat.text_vec(q)
    scores = np.zeros(len(cat.images))
    if vec is not None and cat.emb is not None:
        scores += cat.emb[[cat.image_row[im["id"]] for im in cat.images]] @ vec * 10
    ws = _words(" ".join(words))
    for i, im in enumerate(cat.images):
        scores[i] += _text_score(ws, " ".join([im.get("title", ""), im.get("query", "")] + im.get("tags", [])))
    if not scores.any():
        rng = np.random.default_rng(int(hashlib.md5(sound["id"].encode()).hexdigest()[:8], 16))
        scores = rng.random(len(cat.images))
    order = np.argsort(-scores)[:k]
    return [cat.images[i] for i in order], q


def search_images(cat, q, limit=24):
    """Workflow A, step 1: find pictures by meaning (CLIP) and by words in their titles and tags."""
    words = _words(q)
    if not words:
        return {"query": q, "images": [], "clip": False}
    vec = cat.text_vec("a picture of " + q)
    scores = np.zeros(len(cat.images))
    if vec is not None and cat.emb is not None:
        rows = [cat.image_row[im["id"]] for im in cat.images]
        scores += cat.emb[rows] @ vec * 10
    for i, im in enumerate(cat.images):
        text = " ".join([im.get("title", ""), im.get("query", ""), im.get("medium", ""),
                         " ".join(im.get("tags", [])), " ".join(im.get("yoloe_objects", []) or [])])
        scores[i] += _text_score(words, text) * 1.0
    order = np.argsort(-scores)[:limit]
    if vec is None:                                   # without CLIP only word matches count
        order = [i for i in order if scores[i] > 0]
    return {"query": q, "clip": vec is not None,
            "images": [dict(cat.images[i], score=round(float(scores[i]), 3)) for i in order]}


# related words, used when CLIP is not loaded
CLASS_WORDS = {"rain": "rain storm wet umbrella", "sea waves": "sea wave ocean beach boat ship harbour",
               "chirping birds": "bird birds garden tree flower", "crow": "crow bird black",
               "church bells": "church bell tower abbey", "clock tick": "clock watch time",
               "clock alarm": "clock bell", "crackling fire": "fire candle lamp flame",
               "wind": "wind cloud sky tree", "thunderstorm": "storm cloud thunder rain",
               "water drops": "water drop glass fountain", "pouring water": "water jug vase cup",
               "crickets": "night moon garden grass", "insects": "insect garden flower",
               "footsteps": "street walk path", "train": "train railway station",
               "door wood knock": "door house room", "door wood creaks": "door house room window"}


def sounds_for_images(cat, image_ids, q="", k=6):
    """Workflow A, step 2: which sounds do these pictures suggest?
    CLIP compares the chosen pictures with a sentence for every sound class."""
    ims = [cat.image_by_id[i] for i in image_ids if i in cat.image_by_id]
    if not ims:
        return {"sounds": [], "clip": False}
    names, vecs = cat.class_vecs()
    scores = {}
    clip_used = vecs is not None and cat.emb is not None
    if clip_used:
        E = cat.emb[[cat.image_row[im["id"]] for im in ims]]
        sims = (E @ vecs.T).mean(axis=0)
        for n, v in zip(names, sims):
            scores[n] = float(v)
        if q.strip():
            qv = cat.text_vec("a picture of " + q)
            if qv is not None:
                for n, v in zip(names, vecs @ qv):
                    scores[n] += 0.35 * float(v)
    else:
        names = sorted({s["category"] for s in cat.sounds})
        text = " ".join(" ".join([im.get("title", ""), im.get("query", ""), " ".join(im.get("tags", []))])
                        for im in ims) + " " + q
        for n in names:
            scores[n] = _text_score(_words(n + " " + CLASS_WORDS.get(n, "")), text) / 10
    best = sorted(scores, key=lambda n: -scores[n])[:k]
    out = []
    for n in best:
        takes = sorted([s for s in cat.sounds if s["category"] == n],
                       key=lambda s: -(s["labels"][0]["score"] if s["labels"] else 0))
        if not takes:
            continue
        out.append(dict(takes[0], score=round(scores[n], 3), takes=[t["id"] for t in takes],
                        reason=(f"CLIP: your pictures ↔ “{n}” {scores[n]:.3f}" if clip_used
                                else f"words in your pictures match “{n}”")))
    return {"sounds": out, "clip": clip_used}


def images_for_sound(cat, sound_id, k=8):
    """Workflow B, step 2: the pictures a sound finds (CLIP + words)."""
    sound = cat.sound_by_id[sound_id]
    images, q = match_images(cat, sound, k=k)
    return {"query": q, "clip": cat.clip is not None, "images": images}


# ------------------------------------------------------------------ pictures
def collage(images, palette, out):
    """My 2D collage: the matched images + the palette taken from them."""
    W, H = 1000, 640
    im = Image.new("RGB", (W, H), (24, 20, 34))
    d = ImageDraw.Draw(im)
    slots = [(20, 20, 470, 440), (510, 20, 980, 220), (510, 240, 735, 440), (755, 240, 980, 440),
             (20, 460, 470, 540)]
    for (x0, y0, x1, y1), meta in zip(slots[:4], images[:4]):
        try:
            src = Image.open(C.IMAGES_DIR / meta["file"]).convert("RGB")
        except Exception:
            continue
        w, h = x1 - x0, y1 - y0
        s = max(w / src.width, h / src.height)
        src = src.resize((int(src.width * s) + 1, int(src.height * s) + 1))
        l, t = (src.width - w) // 2, (src.height - h) // 2
        im.paste(src.crop((l, t, l + w, t + h)), (x0, y0))
    names = ["body", "accent", "plinth", "background"]
    for i, n in enumerate(names):
        c = tuple(int(v * 255) for v in palette[n])
        x = 20 + i * 245
        d.rectangle((x, 470, x + 225, 600), fill=c)
        d.text((x + 10, 608), n, fill=(230, 225, 240))
    im.save(out)


def views_sheet(out_dir):
    """The drawing sheet: front, side, top (+ isometric), all rendered from the one 3D model with
    orthographic cameras of the same scale, laid out so they line up:
    the top view sits exactly under the front view, the side view exactly beside it."""
    from PIL import ImageChops, ImageOps
    out_dir = Path(out_dir)
    ims = {}
    for v in ("front", "side", "top", "iso"):
        if not (out_dir / f"{v}.png").exists():
            continue
        im = Image.open(out_dir / f"{v}.png").convert("RGB")
        lp = out_dir / f"{v}_lines.png"
        if lp.exists():                         # edges and creases of the geometry, drawn over the colours
            ln = Image.open(lp).convert("L")
            bgv = max(1, ln.getpixel((2, 2)))               # the empty background of the line pass -> white
            ln = ln.point(lambda x: 255 if x >= bgv * 0.9 else int(255 * (0.35 + 0.65 * x / (bgv * 0.9))))
            im = ImageChops.multiply(im, Image.merge("RGB", (ln, ln, ln)))
        ims[v] = im
    w, h = ims["front"].size
    g, m, cap = 14, 26, 30
    sheet = Image.new("RGB", (2 * w + g + 2 * m, 2 * (h + cap) + g + 2 * m), (238, 237, 233))
    d = ImageDraw.Draw(sheet)
    pos = {"front": (m, m), "side": (m + w + g, m), "top": (m, m + h + cap + g), "iso": (m + w + g, m + h + cap + g)}
    names = {"front": "FRONT VIEW", "side": "SIDE VIEW (right)", "top": "TOP VIEW", "iso": "ISOMETRIC VIEW"}
    for v, (x, y) in pos.items():
        if v in ims:
            sheet.paste(ims[v], (x, y))
            d.rectangle((x, y, x + w - 1, y + h - 1), outline=(190, 186, 180))
            d.text((x + 6, y + h + 8), names[v], fill=(60, 50, 70))
    cx, cy = m + w // 2, m + h // 2             # centre lines: the views share one centre and one scale
    for x0, y0, x1, y1 in ((cx, m, cx, m + 2 * h + cap + g), (m, cy, m + 2 * w + g, cy)):
        for t in range(0, max(abs(x1 - x0), abs(y1 - y0)), 14):
            if x0 == x1:
                d.line((x0, y0 + t, x0, y0 + t + 6), fill=(150, 120, 120))
            else:
                d.line((x0 + t, y0, x0 + t + 6, y0), fill=(150, 120, 120))
    d.text((m, sheet.height - m + 4), "Orthographic projection - one 3D model, one scale - generated from object.glb's scene",
           fill=(120, 112, 125))
    sheet.save(out_dir / "views.png")


def save_record(out, sound, images, recipe, explain, text, concept=None):
    """Writes record.json: the object becomes part of the searchable archive."""
    out = Path(out)
    files = {k: rel(out / f) for k, f in [("hero", "hero.png"), ("front", "front.png"),
                                          ("side", "side.png"), ("top", "top.png"),
                                          ("views", "views.png"), ("glb", "object.glb"),
                                          ("blend", "object.blend"), ("collage", "collage.png")]}
    sound_url = sound.get("url") or url(C.SOUNDS_DIR / sound["file"])
    d = C.DRAWINGS_DIR / "sounds" / f"{sound['id']}.png"
    record = {"id": out.name, "created": time.strftime("%Y-%m-%d %H:%M"),
              "sound": {k: sound[k] for k in ("id", "file", "category", "group", "labels", "norm")},
              "images": [{"id": im["id"], "title": im["title"], "file": im["file"]} for im in images],
              "recipe": recipe, "explain": explain, "text": text,
              "files": dict(files, concept=concept, audio=sound_url, drawing=url(d) if d.exists() else "")}
    (out / "record.json").write_text(json.dumps(record, indent=1, ensure_ascii=False), encoding="utf-8")
    return record


# ------------------------------------------------------------------ job
def reconstruct_scene(recipe, out, job=None, max_things=4, clip=None, text=None):
    """Every thing of the drawing: detailed views (main thing), 3D mesh, colours from the drawing."""
    from machine import reconstruct
    recipe = dict(recipe)
    things = [dict(t) for t in recipe["scene"]]
    lines, previews, views_url, extra = [], [], "", {}
    tdir = out / "things"
    tdir.mkdir(exist_ok=True)
    for i, t in enumerate(things):
        if i >= max_things or not t.get("crop") or t.get("area", 0) < 0.006:
            lines.append(f"thing {i}: too small, built from the model library ({t.get('kind')})")
            continue
        mode = getattr(C, "RECON_MODE", "auto")
        if mode == "auto":     # symmetric things: built band by band on the drawn outline; others: TripoSR
            mode = "brief" if t.get("sym", 0) >= getattr(C, "TURNED_SYMMETRY", 0.86) else "mesh"
            lines.append(f"thing {i}: mirror symmetry {t.get('sym', 0):.2f} -> "
                         + ("built band by band on its drawn outline, with materials and its drawn patterns"
                            if mode == "brief" else "3D shape by TripoSR, colours from the drawing and the views"))
        if (mode == "brief" and t.get("sym", 1) < 0.7
                and float(t.get("label_z") or 0) >= 1.6 and i > 0):
            lines.append(f"thing {i}: a {t.get('label')} (CLIP {float(t['label_z']):.1f}), not a turned or built object "
                         f"- my detailed {t.get('label')} model")
            continue
        if mode == "brief":     # measure the bands, (optionally) look, build band by band
            from machine import brief as brief_mod
            views = None
            if i == 0 and getattr(C, "USE_DETAILED_VIEWS", True) and getattr(C, "BRIEF_WRITER", "none") != "none":
                try:
                    views = str(tdir / "views_0.png")
                    reconstruct.detailed_views(Image.open(t["crop"]), views, recipe.get("seed", 0),
                                               getattr(C, "ZERO123_MODEL", "sudo-ai/zero123plus-v1.2"))
                    views_url = rel(Path(views))
                    lines.append("main thing: six detailed views drawn around it (Zero123++)")
                except Exception as e:
                    traceback.print_exc()
                    views = None
                    lines.append(f"detailed views skipped ({type(e).__name__}: {str(e)[:80]})")
                if job is not None:
                    _step(job, "model3d", "running", dict(extra, views=views_url, lines=lines, previews=previews))
            bj = tdir / f"thing_{i}_brief.json"
            br = brief_mod.write_brief(t["crop"], str(bj), views, t.get("label") or "", t.get("row_colours"),
                                       getattr(C, "BRIEF_WRITER", "none"), C.OLLAMA_URL,
                                       getattr(C, "VISION_MODEL", "qwen2.5vl:7b"), recipe.get("seed", 0))
            t["brief"] = str(bj)
            mats = ", ".join(dict.fromkeys(f"{b['material']} {b['shape']}" for b in br["bands"]))
            atts = ", ".join(f"{a['count']} {a['kind']}" for a in br["attachments"])
            previews.append({"crop": rel(Path(t["crop"])), "text": f"{br.get('name') or 'thing'}: {mats}"
                             + (f" + {atts}" if atts else "")})
            lines.append(f"thing {i}: modelling brief written by {br['written_by']} - {len(br['bands'])} bands "
                         f"({mats}){'; attached: ' + atts if atts else ''}")
            for err in br.get("errors", []):
                lines.append("   " + err)
            if job is not None:
                _step(job, "model3d", "running", dict(extra, views=views_url, lines=lines, previews=previews))
            continue
        npz = tdir / f"thing_{i}.npz"
        if mode == "turned":   # symmetric: turned from its own outline
            info = reconstruct.turned(t["crop"], str(npz))
            reconstruct.preview(str(npz), str(tdir / f"thing_{i}_3d.png"))
            t["mesh"] = str(npz)
            previews.append({"crop": rel(Path(t["crop"])), "model": rel(tdir / f"thing_{i}_3d.png")})
            lines.append(f"thing {i}: symmetric (mirror {t['sym']:.2f}) - turned on a wheel from the drawn outline, "
                         f"row by row, with the drawn colours ({info['faces']} faces)")
            if job is not None:
                _step(job, "model3d", "running", dict(extra, views=views_url, lines=lines, previews=previews))
            continue
        # Meshy (optional, your own credits): the cut-out thing -> a finished textured model
        if getattr(C, "MODELLER", "triposr") == "meshy" and i < getattr(C, "MESHY_THINGS", 1):
            try:
                from machine import meshy
                key = meshy.api_key(C.ROOT)
                if not key:
                    raise RuntimeError("no Meshy key on this computer (meshy_key.txt)")
                lines.append(f"thing {i}: sent to Meshy (Image to 3D) ...")

                def _prog(st, pc, _i=i):
                    lines[-1] = f"thing {_i}: Meshy is modelling it ({str(st).lower().replace('_', ' ')}, {pc}%)"
                    if job is not None:
                        _step(job, "model3d", "running", dict(extra, views=views_url, lines=lines, previews=previews))
                glb = tdir / f"thing_{i}_meshy.glb"
                mi = meshy.generate(t["crop"], str(glb), key, C.DATA / "meshy_cache", getattr(C, "MESHY_OPTIONS", {}),
                                    getattr(C, "MESHY_TIMEOUT", 900), _prog)
                t["glb"] = str(glb)
                pv = {"crop": rel(Path(t["crop"])), "text": "Meshy model"}
                if mi.get("thumb"):
                    shutil.copy(mi["thumb"], tdir / f"thing_{i}_3d.png")
                    pv = {"crop": rel(Path(t["crop"])), "model": rel(tdir / f"thing_{i}_3d.png")}
                previews.append(pv)
                lines[-1] = (f"thing {i}: modelled by Meshy from the drawing's cut-out - "
                             + ("taken from the cache, no credits" if mi["cached"]
                                else f"{mi.get('credits')} credits, {mi.get('seconds')} s"))
                if job is not None:
                    _step(job, "model3d", "running", dict(extra, views=views_url, lines=lines, previews=previews))
                continue
            except Exception as e:
                traceback.print_exc()
                lines.append(f"thing {i}: Meshy not used ({type(e).__name__}: {str(e)[:160]}) - the local TripoSR model is made instead")
        # a small thing CLIP clearly recognises (a bird, a flower, a butterfly, a bell...) is modelled as what it is:
        # my detailed model of it, painted with its drawn colours, instead of a soft reconstructed lump
        if (i > 0 and float(t.get("label_z") or 0) >= getattr(C, "FIGURATIVE_CLIP", 1.6)
                and t.get("kind") == t.get("label") and t.get("label") not in translate.THING_BODIES):
            lines.append(f"thing {i}: CLIP recognises a {t['label']} ({float(t['label_z']):.1f}) -> "
                         f"modelled as a {t['label']}, in its drawn colours")
            previews.append({"crop": rel(Path(t["crop"])), "text": f"{t['label']} (my detailed model)"})
            continue
        src = t["crop"]                              # the picture the views and the 3D model are made from
        if i == 0 and getattr(C, "USE_MODEL_IMAGE", True):
            try:                                     # analyse -> redraw as a clean model picture -> cut out
                from machine import model_image
                guess = model_image.analyse(t["crop"], clip) if clip is not None else []
                what = guess[0][0] if guess and guess[0][1] >= 1.5 else (t.get("label") or "object")
                extra["what"] = what
                extra["guesses"] = [f"{n} ({z})" for n, z in guess]
                mp, iou = model_image.make(t["crop"], str(tdir / f"thing_{i}_model.png"), what, "true colours and materials",
                                           C.SD_MODEL, recipe.get("seed", 0), getattr(C, "MODEL_IMAGE_FREEDOM", 0.4))
                extra["model_input"] = rel(tdir / f"thing_{i}_model_input.png")
                extra["model_image"] = rel(Path(mp))
                if iou >= getattr(C, "MODEL_IMAGE_MIN_MATCH", 0.6):
                    src = mp
                    t["model_image"] = mp
                    lines.append(f"analysis: CLIP says the main thing is closest to a {what}; redrawn as a clean model "
                                 f"picture (outline still matches the drawing {int(iou * 100)}%) - views and 3D are made from it")
                else:
                    lines.append(f"analysis: closest to a {what}; the model picture drifted from the drawing "
                                 f"(match {int(iou * 100)}%), so the drawing's own cut-out is used")
            except Exception as e:
                traceback.print_exc()
                lines.append(f"model picture skipped ({type(e).__name__}: {str(e)[:80]}); the drawing's cut-out is used")
            if job is not None:
                _step(job, "model3d", "running", dict(extra, views=views_url, lines=lines, previews=previews))
        views = None
        if i == 0 and getattr(C, "USE_DETAILED_VIEWS", True):
            try:
                views = str(tdir / "views_0.png")
                reconstruct.detailed_views(Image.open(src), views, recipe.get("seed", 0),
                                           getattr(C, "ZERO123_MODEL", "sudo-ai/zero123plus-v1.2"))
                views_url = rel(Path(views))
                lines.append("main thing: six detailed views drawn around it (Zero123++)")
                if job is not None:
                    _step(job, "model3d", "running", dict(extra, views=views_url, lines=lines, previews=previews))
            except Exception as e:
                traceback.print_exc()
                views = None
                lines.append(f"detailed views skipped ({type(e).__name__}); colours from the drawing and TripoSR")
        info = reconstruct.reconstruct(src, str(npz), views,
                                       getattr(C, "TRIPOSR_MODEL", "stabilityai/TripoSR"),
                                       getattr(C, "RECON_RESOLUTION", 320),
                                       sym=float(t.get("sym") or 0), stands=not t.get("hangs"),
                                       input_view=getattr(C, "RECON_INPUT_VIEW", 0) if views else -1)
        if views and getattr(C, "RECON_INPUT_VIEW", 0) >= 0:
            az, el = reconstruct.Z123_VIEWS[getattr(C, "RECON_INPUT_VIEW", 0)]
            lines.append(f"thing {i}: TripoSR was shown the view from an angle (turned {az} degrees, {el:+d} degrees high), "
                         "which shows front, side and top at once; the model was then turned back to face the drawing")
        reconstruct.preview(str(npz), str(tdir / f"thing_{i}_3d.png"))
        t["mesh"] = str(npz)
        previews.append({"crop": rel(Path(t["crop"])), "model": rel(tdir / f"thing_{i}_3d.png")})
        where = t['why'].split(' at ')[-1].split(',')[0] if ' at ' in t.get('why', '') else ''
        lines.append(f"thing {i} ({where}): 3D mesh with {info['faces']} faces, "
                     f"coloured from the drawing{' and the views' if info['views'] else ''}")
        if job is not None:
            _step(job, "model3d", "running", dict(extra, views=views_url, lines=lines, previews=previews))
    recipe["scene"] = things
    return recipe, dict(extra, views=views_url, lines=lines, previews=previews)


def _step(job, key, status, data=None, error=None):
    st = job["steps"].setdefault(key, {})
    st["status"] = status
    if data is not None:
        st["data"] = data
    if error:
        st["error"] = error
    job["updated"] = time.time()


def rel(p):
    return url(p)


def run(cat, job):
    sound = cat.sound_by_id[job["sound_id"]]
    oid = time.strftime("obj_%Y%m%d_%H%M%S")
    out = C.OBJECTS_DIR / oid
    out.mkdir(parents=True, exist_ok=True)
    job["object_id"] = oid
    try:
        _step(job, "listen", "done", {"labels": sound["labels"], "features": sound["features"],
                                      "norm": sound["norm"], "category": sound["category"],
                                      "audio": sound["url"], "drawing": sound.get("drawing_url", "")})
        _step(job, "find", "running")
        chosen = [cat.image_by_id[i] for i in job.get("image_ids") or [] if i in cat.image_by_id]
        if chosen:
            images, q = chosen, "images chosen by you"
        else:
            images, q = match_images(cat, sound)
        recipe, explain = translate.make_recipe(sound, images, str(C.DATA), str(C.IMAGES_DIR))
        collage(images, recipe["palette"], out / "collage.png")
        _step(job, "find", "done", {"query": q, "clip": cat.clip is not None,
                                    "images": [{"id": im["id"], "title": im["title"],
                                                "url": im["url"],
                                                "tags": im.get("tags", [])} for im in images],
                                    "collage": rel(out / "collage.png")})
        _step(job, "translate", "done", {"recipe": recipe, "explain": explain})

        _step(job, "think", "running")
        text = agent.describe(sound, recipe, images, C.OLLAMA_URL, C.OLLAMA_MODEL)
        _step(job, "think", "done", text)

        concept = None
        if C.USE_IMAGE_GENERATION:
            _step(job, "draw", "running")
            try:
                from machine import imagegen
                words = "colours " + ", ".join(
                    "#%02x%02x%02x" % tuple(int(v * 255) for v in recipe["palette"][k]) for k in ("body", "accent"))
                prompt = text["image_prompt"]          # written from the pictures and the sound only
                # my sketch: the sound gives the shape, the chosen pictures give the skin
                from machine import sketch
                sketch_lines = []
                try:
                    freedom, sketch_lines = sketch.make_sketch(recipe, sound, images, C.IMAGES_DIR,
                                                               out / "sketch.png")
                    imagegen.sketch_to_image(prompt, words, out / "sketch.png", out / "concept.png",
                                             C.SD_MODEL, recipe["seed"], freedom)
                except Exception as e:
                    traceback.print_exc()
                    sketch_lines = [f"Sketch skipped ({type(e).__name__}); drawn from the text only"]
                    imagegen.concept_image(prompt, words, out / "concept.png",
                                           C.SD_MODEL, recipe["seed"])
                concept = rel(out / "concept.png")
                # read the drawing, so the 3D object keeps its shape, elements and colours
                reading_lines = []
                form_pic = ""
                try:
                    from machine import drawing_reader
                    if cat.clip is None:
                        cat.text_vec("a picture")                # loads CLIP once
                    reading = drawing_reader.read(out / "concept.png", cat.clip, crop_dir=out / "things")
                    recipe, reading_lines = translate.follow_drawing(recipe, reading, sound, images)
                    explain = explain + reading_lines
                    _step(job, "translate", "done", {"recipe": recipe, "explain": explain})
                except Exception as e:
                    traceback.print_exc()
                    reading_lines = [f"The drawing could not be read ({type(e).__name__}); the first recipe is kept"]
                _step(job, "draw", "done", {"image": concept, "prompt": prompt, "reading": reading_lines,
                                            "sketch": rel(out / "sketch.png") if (out / "sketch.png").exists() else "",
                                            "sketch_lines": sketch_lines, "form_pic": form_pic})
            except Exception as e:
                _step(job, "draw", "skipped", error=f"{type(e).__name__}: {e}"[:400])
        else:
            _step(job, "draw", "skipped", error="Image generation is switched off in config.py")

        # the drawing -> detailed views -> 3D shapes with the drawing's colours (my reconstruction script)
        if recipe.get("scene") and getattr(C, "USE_RECONSTRUCTION", True):
            _step(job, "model3d", "running")
            try:
                recipe, info3d = reconstruct_scene(recipe, out, job, clip=cat.clip, text=text)
                _step(job, "model3d", "done", info3d)
            except Exception as e:
                traceback.print_exc()
                _step(job, "model3d", "skipped", error=f"{type(e).__name__}: {e}"[:500] +
                      " | the things are built from the model library instead")
        # the modelling data pack: everything the Draw step made, saved together
        codex_note = None
        try:
            from machine import codex_modeller
            codex_modeller.pack(out, recipe, text, sound, images)
            if getattr(C, "MODELLER", "triposr") == "codex" and recipe.get("scene"):
                _step(job, "build", "running", {"note": "Codex is looking at the drawing and the views and "
                                                        "modelling in your Blender (this takes a few minutes)"})
                ci = codex_modeller.model(out, recipe, text, sound, images, C.CODEX_CONFIG,
                                          getattr(C, "CODEX_TIMEOUT", 900), getattr(C, "CODEX_ROUNDS", 2),
                                          getattr(C, "CODEX_ARGS", ()))
                recipe = dict(recipe, codex_blend=ci["blend"])
                codex_note = f"modelled by Codex from the pictures ({ci['meshes']} mesh objects). " + ci["codex_said"]
        except Exception as e:
            traceback.print_exc()
            codex_note = f"Codex modelling failed ({type(e).__name__}: {str(e)[:200]}) - the TripoSR model is used"
        (out / "recipe.json").write_text(json.dumps(recipe, indent=1), encoding="utf-8")
        if C.USE_LIVE_BLENDER:
            _step(job, "build", "running")
            try:
                info = blender_bridge.build_live(recipe, C.CODEX_CONFIG)
                if codex_note:
                    info = dict(info, note=codex_note)
                _step(job, "build", "done", info)
            except Exception as e:
                _step(job, "build", "skipped", error=f"{type(e).__name__}: {e}"[:600])
        else:
            _step(job, "build", "skipped", error="Live Blender is switched off in config.py")

        _step(job, "render", "running")
        recipe_r = dict(recipe, samples=C.RENDER_SAMPLES)
        (out / "recipe_render.json").write_text(json.dumps(recipe_r), encoding="utf-8")
        blender_bridge.render(out / "recipe_render.json", out, C.BLENDER_APP,
                              log_path=out / "render_log.txt")
        if C.USE_LIVE_BLENDER and job["steps"].get("build", {}).get("status") != "done":
            try:                                            # the live build failed: load the finished model instead
                info = blender_bridge.load_into_blender(out / "object.blend", C.CODEX_CONFIG)
                _step(job, "build", "done", dict(info, note="loaded the rendered model into your open Blender"))
            except Exception as e:
                st = job["steps"].get("build", {})
                _step(job, "build", "skipped", error=(st.get("error", "") + f" | loading the model also failed: "
                                                      f"{type(e).__name__}: {e}")[:700])
        views_sheet(out)
        files = {k: rel(out / f) for k, f in [("hero", "hero.png"), ("front", "front.png"),
                                              ("side", "side.png"), ("top", "top.png"),
                                              ("views", "views.png"), ("glb", "object.glb"),
                                              ("blend", "object.blend")]}
        _step(job, "render", "done", files)
        record = save_record(out, sound, images, recipe, explain, text, concept)
        (out / "job.json").write_text(json.dumps({k: v.get("status") for k, v in job["steps"].items()} |
                                                 {"build_error": job["steps"].get("build", {}).get("error")}, indent=1),
                                      encoding="utf-8")
        # everything every step showed, kept with the object: the archive can show the whole process again
        try:
            (out / "steps.json").write_text(json.dumps(job["steps"], ensure_ascii=False, default=str), encoding="utf-8")
        except Exception:
            traceback.print_exc()
        job["record"] = record
        job["status"] = "done"
    except Exception as e:
        traceback.print_exc()
        job["status"] = "error"
        job["error"] = f"{type(e).__name__}: {e}"[-1500:]
        for st in job["steps"].values():
            if st.get("status") == "running":
                st["status"] = "error"


def start(cat, sound_id, image_ids=None):
    if sound_id not in cat.sound_by_id:
        raise KeyError("unknown sound")
    if not LOCK.acquire(blocking=False):
        raise RuntimeError("The machine is busy with another object. Wait a moment.")
    jid = f"job_{int(time.time() * 1000)}"
    job = {"id": jid, "sound_id": sound_id, "image_ids": list(image_ids or [])[:6],
           "status": "running", "steps": {}, "updated": time.time()}
    JOBS[jid] = job

    def worker():
        try:
            run(cat, job)
        finally:
            LOCK.release()
    threading.Thread(target=worker, daemon=True).start()
    return job
