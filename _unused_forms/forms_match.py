"""
MY FORM MATCHER — which body from the form library (built from the collected images) fits the drawing?

The form library (som_data/analysis/forms_from_images.json) has one body per clean object
picture of the dataset. For the concept drawing, every form gets three scores (as z-scores):
  1. CLIP image : the drawing  <->  the dataset picture the form was cut from
  2. silhouette : the drawing's outline (row widths, height/width, solidity)  <->  the form's outline
  3. your choice: forms cut from the pictures you chose get a bonus
One of the best few is drawn by lot (seeded by the sound and pictures); forms used in the
last objects count a little less, so the archive stays varied.
"""
import json
from pathlib import Path

import numpy as np


def load_library(path):
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else []


def _z(v):
    v = np.asarray(v, float)
    return (v - v.mean()) / (v.std() + 1e-6)


def silhouette_scores(structure, lib):
    prof = np.asarray(structure.get("profile") or [0.5] * 24, float)
    asp = float(structure.get("aspect") or 1.0)
    sol = float(structure.get("solidity") or 0.7)
    out = []
    for f in lib:
        fp = np.interp(np.linspace(0, 1, len(prof)), np.linspace(0, 1, len(f["profile"])), f["profile"])
        fp = (fp - fp.min()) / (fp.max() - fp.min() + 1e-6)
        d = np.abs(prof - fp).mean() + 0.5 * abs(np.log(max(asp, .2)) - np.log(max(f["aspect"], .2))) \
            + 0.6 * abs(sol - f["solidity"])
        out.append(-d)
    return np.asarray(out)


def choose(reading, drawing_path, lib, clip=None, image_vec=None, chosen_ids=(), seed=0, recent=(), top=4):
    """image_vec(image_id) -> CLIP embedding of a dataset picture (or None).
    Returns (form, ranking, method)."""
    if not lib:
        return None, [], "no form library"
    zs = _z(silhouette_scores(reading.get("structure", {}), lib))
    zi = np.zeros(len(lib))
    used = "outline"
    if clip is not None and image_vec is not None:
        try:
            from machine import clip_tools
            d = clip_tools.image_embeddings(*clip, [str(drawing_path)])[0]
            vecs = [image_vec(f["image_id"]) for f in lib]
            if all(v is not None for v in vecs):
                zi = _z(np.stack(vecs) @ d)
                used = "CLIP (drawing vs. dataset pictures) + outline"
        except Exception as e:
            used = f"outline (CLIP failed: {type(e).__name__})"
    score = (0.6 * zi + 0.4 * zs) if used.startswith("CLIP") else zs
    chosen_ids = set(chosen_ids)
    for k, f in enumerate(lib):
        if f["image_id"] in chosen_ids:
            score[k] += 0.5
        if f["name"] in recent:
            score[k] -= 0.6
    order = np.argsort(-score)
    best = order[:top]
    p = np.exp((score[best] - score[best].max()) * 2.5)
    p /= p.sum()
    pick = int(np.random.default_rng(int(seed) % (2 ** 32)).choice(best, p=p))
    ranking = [{"name": lib[i]["name"], "title": lib[i]["title"], "image_id": lib[i]["image_id"],
                "score": round(float(score[i]), 2), "clip": round(float(zi[i]), 2), "shape": round(float(zs[i]), 2)}
               for i in order[:6]]
    return lib[pick], ranking, used


MEDIUM = [("glass", "glass"), ("porcelain", "ceramic"), ("earthenware", "ceramic"), ("stoneware", "ceramic"),
          ("faience", "ceramic"), ("ceramic", "ceramic"), ("terracotta", "ceramic"), ("bronze", "metal"), ("brass", "metal"),
          ("silver", "metal"), ("gold", "metal"), ("iron", "metal"), ("copper", "metal"), ("steel", "metal"),
          ("pewter", "metal"), ("wood", "wood"), ("oak", "wood"), ("walnut", "wood"), ("mahogany", "wood"),
          ("marble", "stone"), ("limestone", "stone"), ("stone", "stone"), ("alabaster", "stone"), ("paper", "paper")]


def material_of(form):
    m = (form.get("medium") or "").lower()
    return next((v for k, v in MEDIUM if k in m), "ceramic")


def spec_of(form):
    return {"name": form["name"], "gen": "met", "lathe": form["mode"] == "turn",
            "args": {"mode": form["mode"], "profile": form["profile"], "mask": form["mask"] if form["mode"] == "carve" else None}}
