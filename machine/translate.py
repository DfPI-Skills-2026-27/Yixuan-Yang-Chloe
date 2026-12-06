"""
MY TRANSLATION SCRIPT — sound + images  ->  object recipe.

This is the "own script" of the homework: it switches modality from sound
(and the images chosen with it) to a 3D object. Every rule is written here,
so you can change the grammar of the machine.

THE SOUND decides the structure:
  loudness over time (envelope)  -> the silhouette of the body (it is spun
                                    around like a vase on a potter's wheel)
  what is heard (ESC-50 class)   -> a first vote for the body family and the
                                    shape of the hanging elements
  loudness                       -> size and glow
  brightness (pitch)             -> tall and slim (bright) ... low and wide (dark),
                                    colour of the light (2000 K amber ... 7000 K white)
  density (events per second)    -> number of ribs and of hanging elements
  onsets (the rhythm)            -> the length of each hanging thread
  variation                      -> lean, twist and irregularity

THE IMAGES decide the details:
  words in titles, search words, YOLOE objects, CLIP tags
                                 -> second vote for the body family, and the
                                    figurative motifs (birds, flowers, boats,
                                    houses, moon, clock, candles...)
  dominant colours               -> palette of body, accent, plinth and sky
  the first image                -> printed on the object (lampshade, painted
                                    band or a small framed medallion)
"""
import colorsys
import hashlib
import math
import os
import re

import numpy as np

# ------------------------------------------------------------------ vocabularies
BODIES = {
    "vessel":    {"name": "vessel lamp", "material": "ceramic", "picture": "band"},
    "lampshade": {"name": "lampshade", "material": "paper", "picture": "shade"},
    "cage":      {"name": "cage lantern", "material": "brass", "picture": "medallion"},
    "tower":     {"name": "tower lamp", "material": "ceramic", "picture": "medallion"},
    "cloud":     {"name": "cloud lamp", "material": "frosted_glass", "picture": "medallion"},
    "orb":       {"name": "orb lantern", "material": "glass", "picture": "medallion"},
    "chandelier": {"name": "chandelier", "material": "glass", "picture": "medallion"},
    "cluster":   {"name": "floating mobile", "material": "glass", "picture": "medallion"},
    "pagoda":    {"name": "pagoda lamp", "material": "ceramic", "picture": "medallion"},
    "balloon":   {"name": "balloon lamp", "material": "paper", "picture": "medallion"},
    "tree":      {"name": "tree lamp", "material": "ceramic", "picture": "medallion"},
    "house":     {"name": "little house lamp", "material": "ceramic", "picture": "medallion"},
    "lantern_box": {"name": "glass-paned lantern", "material": "glass", "picture": "medallion"},
    "armillary": {"name": "armillary sphere lamp", "material": "brass", "picture": "medallion"},
    "bell_column": {"name": "bell column", "material": "ceramic", "picture": "medallion"},
    "jellyfish": {"name": "jellyfish lamp", "material": "frosted_glass", "picture": "medallion"},
}

# 1st vote: the sound (ESC-50 classes and YAMNet labels)
SOUND_BODY = [
    ({"bell_column": 2.0, "tower": 1.5}, ["church bells"]),
    ({"armillary": 2.0, "vessel": 1.0}, ["clock tick", "clock alarm"]),
    ({"lantern_box": 2.0, "house": 1.5}, ["door wood knock", "door wood creaks"]),
    ({"jellyfish": 2.0, "cloud": 1.0}, ["sea waves", "water drops"]),
    ({"cloud": 2.0, "vessel": 1.0}, ["rain", "thunderstorm", "water drops", "pouring water", "sea waves",
                                     "wind", "toilet flush", "thunder", "water", "ocean", "stream"]),
    ({"cage": 2.0, "orb": 1.0}, ["chirping birds", "crow", "rooster", "hen", "crickets", "insects", "frog",
                                 "bird", "insect", "cricket"]),
    ({"orb": 2.0, "vessel": 1.0}, ["dog", "cat", "cow", "pig", "sheep", "animal"]),
    ({"lampshade": 2.0, "orb": 1.0}, ["laughing", "crying baby", "coughing", "sneezing", "snoring",
                                      "breathing", "clapping", "footsteps", "drinking sipping",
                                      "brushing teeth", "speech", "laughter", "music"]),
    ({"vessel": 2.0, "tower": 1.0}, ["door wood knock", "door wood creaks", "mouse click", "keyboard typing",
                                     "can opening", "washing machine", "vacuum cleaner", "clock alarm",
                                     "clock tick", "glass breaking", "crackling fire"]),
    ({"tower": 2.0, "lampshade": 1.0}, ["church bells", "siren", "car horn", "engine", "train", "airplane",
                                        "helicopter", "chainsaw", "fireworks", "hand saw", "bell", "vehicle"]),
]

# 2nd vote: the images
IMAGE_BODY = {
    "cage": ["birdcage", "cage", "aviary"],
    "tower": ["tower", "church", "abbey", "cathedral", "castle", "lighthouse", "spire"],
    "pagoda": ["pagoda", "temple", "shrine"],
    "chandelier": ["chandelier", "candelabrum", "candelabra"],
    "balloon": ["balloon", "balloons"],
    "tree": ["tree", "trees", "pine", "willow", "bonsai"],
    "house": ["house", "cottage", "village", "hut"],
    "vessel": ["vase", "jar", "bowl", "pot", "pottery", "jug", "ewer", "bottle", "urn", "cup", "teapot"],
    "lampshade": ["lamp", "lampshade", "lamps"],
    "lantern_box": ["lantern", "lanterns", "candle", "candlestick"],
    "armillary": ["armillary", "astrolabe", "orrery", "gyroscope", "astronomical"],
    "bell_column": ["bells", "carillon", "chimes"],
    "jellyfish": ["jellyfish", "medusa", "octopus", "squid"],
    "cloud": ["cloud", "clouds", "rain", "storm", "sky", "mist", "fog", "snow"],
    "orb": ["moon", "globe", "sphere", "ball", "pearl", "bubble", "orb"],
}

# figurative motifs: word list, where they go on the object
MOTIFS = {
    "bird":      (["bird", "birds", "rooster", "crow", "hen", "owl", "duck", "dove", "crane", "parrot",
                   "sparrow", "swallow", "heron", "peacock", "phoenix", "egret", "goose"], "rim"),
    "flower":    (["flower", "flowers", "blossom", "blossoms", "lotus", "rose", "peony", "chrysanthemum",
                   "iris", "lily", "garden", "bouquet", "plum"], "top"),
    "branch":    (["tree", "trees", "branch", "leaves", "leaf", "forest", "pine", "willow", "bamboo",
                   "paulownia", "maple", "wood", "woods"], "top"),
    "moon":      (["moon", "moonlight", "night", "crescent", "evening", "nocturne"], "top"),
    "cloud":     (["cloud", "clouds", "rain", "storm", "mist", "thunder"], "top"),
    "stars":     (["star", "stars", "starry", "constellation", "heaven", "night"], "hang"),
    "bell":      (["bell", "bells", "chime", "gong"], "hang"),
    "gems":      (["jewellery", "jewelry", "necklace", "pendant", "earring", "bead", "beads", "pearl"], "hang"),
    "boat":      (["boat", "boats", "ship", "ships", "sail", "ferry", "river", "sea", "fishing", "wave", "waves"], "ground"),
    "house":     (["house", "houses", "village", "street", "building", "cottage", "town", "city",
                   "room", "interior"], "ground"),
    "mountains": (["mountain", "mountains", "landscape", "hill", "hills", "valley", "fuji", "view"], "ground"),
    "figure":    (["lady", "woman", "man", "child", "children", "girl", "boy", "figure", "portrait",
                   "person", "people", "dancer", "musician", "poet"], "ground"),
    "flame":     (["candle", "candles", "candlestick", "fire", "flame", "torch", "light"], "rim"),
    "clock":     (["clock", "watch", "timepiece", "dial", "sundial"], "surface"),
    "window":    (["window", "windows", "shutter"], "surface"),
    "spiral":    (["spiral", "dance", "whirl", "swirl"], "surface"),
    # the bigger parts library
    "crown":     (["crown", "king", "queen", "royal", "tiara", "emperor"], "top"),
    "finial":    (["finial", "spire", "minaret", "steeple"], "top"),
    "heart":     (["heart", "love", "lovers", "valentine"], "top"),
    "armillary": (["armillary", "astrolabe", "orrery", "globe", "planet"], "top"),
    "windmill":  (["windmill", "mill"], "top"),
    "egg":       (["egg", "eggs", "ostrich"], "top"),
    "lotus":     (["lotus", "water lily"], "top"),
    "scroll":    (["scroll", "filigree", "rococo", "baroque", "ornamental", "arabesque"], "rim"),
    "note":      (["music", "song", "melody", "musician", "musical", "sonata", "concert"], "rim"),
    "feather":   (["feather", "feathers", "plume", "quill"], "rim"),
    "wreath":    (["wreath", "garland", "laurel"], "rim"),
    "gears":     (["clockwork", "gear", "gears", "machine", "mechanism", "engine", "automaton"], "surface"),
    "door":      (["door", "doorway", "gate", "entrance"], "surface"),
    "vine":      (["vine", "ivy", "grape", "grapes", "creeper"], "surface"),
    "bridge":    (["bridge", "bridges"], "ground"),
    "fence":     (["fence", "railing"], "ground"),
    "stairs":    (["stairs", "staircase", "steps", "ladder"], "ground"),
    "rocks":     (["rock", "rocks", "stone", "stones", "cliff", "cliffs", "boulder"], "ground"),
    "lilypads":  (["pond", "lake", "pool", "lily pad"], "ground"),
    "books":     (["book", "books", "library", "manuscript", "scholar", "reading"], "ground"),
    "teacup":    (["cup", "teacup", "tea", "teapot", "coffee"], "ground"),
    "anchor":    (["anchor", "harbor", "harbour", "port", "sailor"], "ground"),
    "shells":    (["shell", "shells", "seashell", "beach", "nautilus"], "ground"),
    "violin":    (["violin", "cello", "guitar", "lute", "instrument", "viola", "harp"], "ground"),
    "hourglass": (["hourglass", "sand", "time"], "ground"),
    "key":       (["key", "keys", "lock"], "ground"),
    "crystals":  (["crystal", "crystals", "quartz", "mineral", "gem", "gems", "diamond"], "ground"),
    "lighthouse": (["lighthouse", "beacon"], "ground"),
    "fountain":  (["fountain", "fountains"], "ground"),
    "butterfly": (["butterfly", "butterflies", "moth", "insect", "insects"], "rim"),
    "umbrella":  (["umbrella", "parasol"], "top"),
    "sun":       (["sun", "sunrise", "sunset", "dawn", "daybreak"], "top"),
    "mushroom":  (["mushroom", "mushrooms", "fungus"], "ground"),
    "fish":      (["fish", "carp", "goldfish", "koi"], "hang"),
}
# CLIP tags are guesses for every image, so they count less; these ones are too common to mean much
WEAK_TAGS = {"ornament", "pattern", "textile", "ceramic", "instrument", "jewellery", "light", "room",
             "child", "portrait", "dark"}

# sound -> a motif of its own (the sound can also bring a figure)
SOUND_MOTIF = {
    "bird": ["chirping birds", "crow", "rooster", "hen"], "branch": ["crickets", "insects", "frog", "wind"],
    "clock": ["clock tick", "clock alarm"], "bell": ["church bells"], "flame": ["crackling fire", "fireworks"],
    "cloud": ["rain", "thunderstorm"], "boat": ["sea waves"], "figure": ["footsteps", "laughing", "clapping"],
}

# sound -> shape of the hanging elements
SOUND_HANG = {
    "drop": ["rain", "water drops", "pouring water", "toilet flush", "sea waves", "thunderstorm",
             "drinking sipping", "brushing teeth", "washing machine"],
    "leaf": ["wind", "chirping birds", "crow", "rooster", "hen", "crickets", "insects", "frog"],
    "bell": ["church bells", "clock alarm", "clock tick", "door wood knock", "car horn", "siren"],
    "bead": ["laughing", "crying baby", "coughing", "sneezing", "snoring", "breathing", "clapping",
             "footsteps", "cat", "dog", "cow", "pig", "sheep"],
    "shard": ["glass breaking", "can opening", "keyboard typing", "mouse click", "hand saw", "chainsaw",
              "engine", "train", "airplane", "helicopter", "vacuum cleaner", "door wood creaks"],
    "flame": ["crackling fire", "fireworks"],
}
HANG_FROM_MOTIF = {"stars": "star", "bell": "bell", "gems": "bead", "fish": "fish"}


# ------------------------------------------------------------------ words
def has_word(text, word):
    """Whole-word match, so that 'rain' does not match 'train' (plural s allowed)."""
    return re.search(r"\b" + re.escape(word) + r"s?\b", text.lower()) is not None


def _sound_words(sound):
    return " ".join([sound.get("category", "")] + [l["name"] for l in sound.get("labels", [])[:3]]).lower()


def _image_texts(im):
    return {"title": im.get("title", ""), "query": im.get("query", ""),
            "yolo": " ".join(im.get("yoloe_objects", []) or []),
            "tags": " ".join(t for t in im.get("tags", []) if t not in WEAK_TAGS)}


FIELD_W = {"title": 1.2, "query": 1.0, "yolo": 1.0, "tags": 0.35}


def _image_votes(images, words, fields=("title", "query", "yolo", "tags")):
    """Score of a word list in the chosen images, and which image said it."""
    score, why = 0.0, None
    for rank, im in enumerate(images):
        w_img = 1.0 / (1 + 0.5 * rank)
        for field, text in _image_texts(im).items():
            if field not in fields:
                continue
            hit = next((w for w in words if has_word(text, w)), None)
            if hit:
                score += FIELD_W[field] * w_img
                why = why or f'"{hit}" in {im.get("title", "an image")[:40]}'
    return score, why


# ------------------------------------------------------------------ sound shape
def sound_envelope(path, n=24):
    """Loudness over time (0..1, n points), silence at the ends cut away."""
    try:
        import soundfile as sf
        y, sr = sf.read(path, always_2d=True)
        y = y.mean(axis=1)
        hop = max(1, len(y) // 400)
        rms = np.sqrt(np.convolve(y ** 2, np.ones(hop) / hop, mode="same"))[::hop]
        rms = rms / (rms.max() + 1e-9)
        on = np.where(rms > 0.06)[0]
        if len(on) > 8:
            rms = rms[on[0]:on[-1] + 1]
        k = max(1, len(rms) // n)
        rms = np.convolve(rms, np.ones(k) / k, mode="same")
        env = np.interp(np.linspace(0, len(rms) - 1, n), np.arange(len(rms)), rms)
        env = (env - env.min()) / (env.max() - env.min() + 1e-9)
        return [round(float(v), 3) for v in env]
    except Exception:
        return [round(0.5 + 0.3 * math.sin(i / 3), 3) for i in range(n)]


def kelvin_to_rgb(k):
    """Approximate colour of light at temperature k (Kelvin), 0..1 sRGB."""
    t = k / 100.0
    if t <= 66:
        r = 255
        g = 99.4708025861 * math.log(t) - 161.1195681661
    else:
        r = 329.698727446 * ((t - 60) ** -0.1332047592)
        g = 288.1221695283 * ((t - 60) ** -0.0755148492)
    if t >= 66:
        b = 255
    elif t <= 19:
        b = 0
    else:
        b = 138.5177312231 * math.log(t - 10) - 305.0447927307
    return [round(max(0, min(255, v)) / 255, 3) for v in (r, g, b)]


# ------------------------------------------------------------------ colours
def _hsv(c):
    return colorsys.rgb_to_hsv(*c)


def _mix(a, b, t):
    return [round(a[i] * (1 - t) + b[i] * t, 3) for i in range(3)]


def palette_from_images(images):
    """My palette rules, using the dominant colours of the chosen images."""
    cols = []
    for rank, im in enumerate(images):
        w_img = 1.0 / (1 + rank)
        for c in im.get("colours", []):
            cols.append((c["rgb"], c["share"] * w_img))
    if not cols:
        cols = [([0.7, 0.75, 0.85], 1.0), ([0.3, 0.2, 0.15], 0.5)]

    def score_body(item):
        rgb, w = item
        h, s, v = _hsv(rgb)
        return w * (0.3 + s) * (1 if 0.3 < v < 0.95 else 0.3)
    body = max(cols, key=score_body)[0]
    hb = _hsv(body)[0]

    def hue_dist(c):
        h = _hsv(c)[0]
        return min(abs(h - hb), 1 - abs(h - hb))
    far = [c for c in cols if hue_dist(c[0]) > 0.08 and _hsv(c[0])[1] > 0.2]
    if far:
        accent = max(far, key=lambda it: it[1] * (0.2 + _hsv(it[0])[1]) * (0.2 + hue_dist(it[0])))[0]
    else:                                    # no second colour: use the complementary hue
        accent = list(colorsys.hsv_to_rgb((hb + 0.5) % 1, 0.45, 0.85))
    darkest = min(cols, key=lambda it: _hsv(it[0])[2])[0]
    h, s, v = _hsv(darkest)
    plinth = list(colorsys.hsv_to_rgb(h, min(0.6, s + 0.1), max(0.12, min(0.3, v))))
    bh = hb if s < 0.15 else h
    background = list(colorsys.hsv_to_rgb(bh, 0.55, 0.2))
    return {"body": [round(x, 3) for x in body], "accent": [round(x, 3) for x in accent],
            "plinth": [round(x, 3) for x in plinth], "background": [round(x, 3) for x in background]}


# ------------------------------------------------------------------ the rules
def choose_body(sound, images, seed):
    votes, reasons = body_votes(sound, images, seed)
    best = max(votes, key=votes.get)
    return best, "; ".join(reasons[best]) or "no clear vote, chosen by the sound's fingerprint"


def body_votes(sound, images, seed):
    """Votes of the sound and of the pictures for every body family."""
    votes = {b: 0.0 for b in BODIES}
    reasons = {b: [] for b in BODIES}
    # the ESC-50 class is checked first, the YAMNet labels only if the class says nothing
    for words in (sound.get("category", "").lower(), _sound_words(sound)):
        hit = None
        for prior, keys in SOUND_BODY:
            hit = next((k for k in keys if has_word(words, k)), None)
            if hit:
                for b, v in prior.items():
                    votes[b] += v
                    reasons[b].append(f'sound "{hit}" +{v:g}')
                break
        if hit:
            break
    for b, keys in IMAGE_BODY.items():
        v, why = _image_votes(images, keys, fields=("title", "query", "yolo"))
        if v:
            v = min(v * 1.2, 3.0)
            votes[b] += v
            reasons[b].append(f"images {why} +{v:.1f}")
    # small, repeatable nudge from the sound itself, so equal votes do not always give the same body
    for i, b in enumerate(BODIES):
        votes[b] += ((seed >> (i * 3)) % 8) / 40
    return votes, reasons


def choose_motifs(sound, images, density):
    words = _sound_words(sound)
    scores = {}
    for m, (keys, slot) in MOTIFS.items():
        v, why = _image_votes(images, keys)
        if v:
            scores[m] = [v, why]
    for m, cats in SOUND_MOTIF.items():
        hit = next((c for c in cats if has_word(words, c)), None)
        if hit:
            scores.setdefault(m, [0.0, None])
            scores[m][0] += 1.0
            scores[m][1] = (scores[m][1] + " + " if scores[m][1] else "") + f'the sound "{hit}"'
    limits = {"top": 1, "rim": 1, "ground": 2, "surface": 1, "hang": 1}
    chosen = []
    for m, (v, why) in sorted(scores.items(), key=lambda kv: -kv[1][0]):
        slot = MOTIFS[m][1]
        if v < 0.9 or limits[slot] == 0:
            continue
        limits[slot] -= 1
        count = 1
        if m in ("bird", "flame", "figure", "house"):
            count = 1 + int(round(min(v, 4) / 2 + density * 2))
        chosen.append({"kind": m, "slot": slot, "count": int(min(count, 4)), "score": round(v, 2), "why": why})
        if len(chosen) >= 3:
            break
    return chosen


def hang_shape_for(sound):
    for words in (sound.get("category", "").lower(), _sound_words(sound)):
        for shape, cats in SOUND_HANG.items():
            if any(has_word(words, c) for c in cats):
                return shape
    return "bead"


# ------------------------------------------------------------------ following the drawing
# what the drawing reader can find -> (motif, place on the object)
PART_SLOT = {k: v[1] for k, v in MOTIFS.items()}
DRAWN_MOTIF = {"flower": ("flower", "top"), "branch": ("branch", "top"), "bird": ("bird", "rim"),
               "moon": ("moon", "top"), "cloud": ("cloud", "top"), "house": ("house", "ground"),
               "boat": ("boat", "ground"), "mountains": ("mountains", "ground"), "figure": ("figure", "ground"),
               "flame": ("flame", "rim"), "clock": ("clock", "surface"), "window": ("window", "surface"),
               "spiral": ("spiral", "surface"), "butterfly": ("butterfly", "rim"), "umbrella": ("umbrella", "top"),
               "mushroom": ("mushroom", "ground"), "sun": ("sun", "top"), "trees": ("trees", "ground")}
for _k in ("crown", "finial", "heart", "armillary", "windmill", "egg", "lotus", "scroll", "note", "feather", "wreath",
           "gears", "door", "vine", "bridge", "fence", "stairs", "rocks", "lilypads", "books", "teacup", "anchor",
           "shells", "violin", "hourglass", "key", "crystals", "lighthouse", "fountain"):
    DRAWN_MOTIF[_k] = (_k, PART_SLOT[_k])
DRAWN_MOTIF["star_top"] = ("star_top", "top")
# ... or the things that hang from it
DRAWN_HANG = {"beads": "bead", "crystals": "prism", "drops": "drop", "stars": "star", "bell": "bell",
              "fish": "fish", "lanterns": "lantern", "house": "house", "cloud": "cloud", "bird": "bird",
              "flower": "flower", "butterfly": "butterfly", "heart": "heart", "note": "note", "feather": "feather",
              "moon": "moon", "key": "key"}
PENDANT_OK = {"cage", "cloud", "orb", "lampshade", "chandelier", "cluster", "balloon", "lantern_box", "jellyfish"}
SLOT_LIMIT = {"top": 1, "rim": 1, "ground": 2, "surface": 1, "hang": 1, "inside": 1}
# crystals in a hanging drawing hang as prisms, otherwise they grow on the plinth


def _peaks(p):
    return sum(1 for i in range(1, len(p) - 1) if p[i] > p[i - 1] and p[i] >= p[i + 1] and p[i] > 0.6)


def follow_drawing(recipe, reading, sound, images=()):
    """Change the recipe so the 3D object keeps what the concept drawing shows.
    The pictures and the sound still decide first: the drawing is one more vote.
    Returns the new recipe and the explanation lines."""
    r = dict(recipe)
    st = reading.get("structure", {})
    bodies = reading.get("bodies") or {}
    els = reading.get("elements") or {}
    lines = []

    # 1. which object: sound + pictures votes, plus the drawing's vote (CLIP on the drawing)
    votes, _ = body_votes(sound, list(images), int(r.get("seed", 1)))
    votes = {b: 0.3 * v for b, v in votes.items()}  # the sound and the pictures only break ties now:
    how = "sound and pictures (the drawing was unclear)"
    for b, z in bodies.items():                      # the drawing was made from them, and it decides
        if b in votes and z > 0:
            votes[b] += 1.6 * z
    if bodies and max(bodies.values()) > 0.8:
        how = "what the drawing looks like (CLIP)"
    if not bodies:                                      # no CLIP: the pixels can add a vote
        if st.get("strands", 0) >= 0.45:
            votes["chandelier"] += 1.5
        elif st.get("solidity", 1) < 0.5 and st.get("pieces", 1) >= 4:
            votes["cluster"] += 1.5
    body = max(votes, key=votes.get)
    r["archetype"] = body
    lines.append(f"Drawing -> body: {BODIES[body]['name']} ({how})")

    # 2. hanging from above or standing
    pend = (st.get("hangs") or bodies.get("pendant", 0) >= 1.5 or els.get("chain", 0) >= 1.5 or
            body in ("chandelier", "cluster")) and body in PENDANT_OK
    r["mount"] = "pendant" if pend else "stand"
    if pend:
        lines.append("Drawing -> it hangs from a chain: an arched brass stand holds it")

    # 3. elements: motifs on the object, or things that hang from it
    hanging_context = pend or body in ("cloud", "chandelier", "cluster", "tree", "balloon")
    found = [e for e, z in sorted(els.items(), key=lambda kv: -kv[1]) if z >= 0.9 and e != "chain"][:6]
    drawn_motifs, hang_mix = [], []
    limits = dict(SLOT_LIMIT)
    for e in found:
        if e in DRAWN_HANG and (hanging_context or e in ("beads", "drops")) and len(hang_mix) < 3:
            hang_mix.append(DRAWN_HANG[e])
            continue
        if e in DRAWN_MOTIF:
            kind, slot = DRAWN_MOTIF[e]
            if kind == "flower" and body in ("cage", "orb", "lantern_box"):
                kind, slot = "inside_flowers", "inside"
            elif kind == "bird" and body == "cage":
                kind, slot = "inside_bird", "inside"
            elif kind == "flame" and body in ("lantern_box", "cage"):
                kind, slot = "inside_candle", "inside"
            if limits.get(slot, 0) <= 0:
                continue
            limits[slot] -= 1
            drawn_motifs.append({"kind": kind, "slot": slot, "count": 2, "score": round(els[e], 2),
                                 "why": f"the drawing (CLIP {els[e]:.1f})", "from_drawing": True})
    hung_kinds = {k for k, v in DRAWN_HANG.items() if v in hang_mix} | {body}
    for m in r.get("motifs", []):                       # keep the picture motifs where there is room
        if pend and m["slot"] == "top":                 # the chain comes down there
            continue
        if m["kind"] in hung_kinds:
            continue
        if limits.get(m["slot"], 0) > 0 and m["kind"] not in [d["kind"] for d in drawn_motifs]:
            limits[m["slot"]] -= 1
            drawn_motifs.append(m)
    r["motifs"] = drawn_motifs[:6]
    if hang_mix:
        base = r.get("hang_shape", "bead")
        r["hang_mix"] = ([base] if base not in hang_mix else []) + hang_mix
        lines.append("Drawing -> hanging: " + ", ".join(dict.fromkeys(r["hang_mix"])))
    if found:
        lines.append("Drawing -> elements: " + ", ".join(found))

    # 4. strings and swarms
    if st.get("strands", 0) >= 0.4 or "beads" in found[:3] or body == "chandelier":
        r["strands"] = True
        r["hang_count"] = int(min(64, r["hang_count"] * 1.6 + 8))
        r["hang_lengths"] = (r.get("hang_lengths") or [0.6]) * 3
        lines.append(f"Drawing -> a curtain of strings: {r['hang_count']} strands of beads")
    if body == "chandelier":
        r["hang_count"] = max(r["hang_count"], 60)
    if body == "cluster":                               # a swarm: many, bigger, at every height
        r["hang_count"] = max(r["hang_count"], 42)
        r["hang_size"] = round(r.get("hang_size", 0.015) * 1.9, 4)
        r["hang_len"] = [0.02, round(r["hang_len"][1] * 2.4, 3)]
        r["hang_lengths"] = [round(((i * 0.618) % 1.0), 3) for i in range(r["hang_count"])]

    # 5. the outline and the colours of the drawing
    if st.get("profile"):
        snd = r.get("profile") or st["profile"]
        r["profile"] = [round(0.85 * a + 0.15 * b, 3) for a, b in zip(st["profile"], snd)]
        r["tiers"] = int(max(2, min(5, _peaks(st["profile"]) + 1)))
        if st.get("aspect"):
            r["aspect"] = round(max(0.7, min(1.9, 0.2 * r.get("aspect", 1) + 0.8 * st["aspect"])), 3)
        if body in ("tower", "pagoda"):                 # towers stay tall
            r["aspect"] = max(r["aspect"], 1.6)
        lines.append("Drawing -> silhouette: its outline (85%) mixed with the sound (15%)")
    # 6. the drawing, thing by thing: every separate thing is rebuilt where it is in the drawing
    lay = [it for it in (reading.get("layout") or []) if it.get("area", 0) > 0.004]
    if lay:
        r["scene"] = scene_from_layout(lay, body, max(bodies.values()) if bodies else 0.0)
        lines.append(f"Drawing -> {len(lay)} separate things, each rebuilt in 3D where it is, as big as it is, "
                     "with its own colours:")
        for it in r["scene"]:
            lines.append("   " + it["why"])
        r["mount"] = "stand"                        # no lamp pole: each thing hangs on its own thread
        lines = [l for l in lines if "arched brass stand" not in l]
    if st.get("row_colours"):
        r["draw_colours"] = st["row_colours"]
        lines.append("Drawing -> colours: the body is painted with the drawing's colours, bottom to top")
    cols = st.get("colours") or []
    if cols:
        def score(c):
            h, sat, v = _hsv(c)
            return (0.25 + sat) * (1 if 0.25 < v < 0.95 else 0.3)
        ordered = sorted(cols, key=score, reverse=True)
        pal = dict(r["palette"])
        pal["body"] = _mix(pal["body"], ordered[0], 0.7)
        if len(ordered) > 1:
            pal["accent"] = _mix(pal["accent"], ordered[1], 0.7)
        r["palette"] = pal
        lines.append("Drawing -> colours of the body and the accents")
    return r, lines


THING_BODIES = {"vessel", "lampshade", "cage", "tower", "cloud", "orb", "chandelier", "cluster", "pagoda", "balloon",
                "tree", "house", "lantern_box", "armillary", "bell_column", "jellyfish"}


def _where(it):
    cx, cy = (it["x0"] + it["x1"]) / 2, (it["y0"] + it["y1"]) / 2
    h = "left" if cx < 0.38 else "right" if cx > 0.62 else "centre"
    v = "top" if cy < 0.38 else "bottom" if cy > 0.62 else "middle"
    return f"{v} {h}"


def scene_from_layout(layout, main_body, main_z=9.0):
    """What the builder makes for each thing of the drawing.
    The biggest thing is the main body (the body the drawing looks like, built in full detail);
    the others are what CLIP sees in them, or, if CLIP is unsure, the body closest to their outline."""
    out = []
    for i, it in enumerate(sorted(layout, key=lambda t: -t["area"])):
        it = dict(it)
        lab, z = it.get("label"), float(it.get("label_z") or 0)
        if i == 0 and lab in THING_BODIES and z >= 1.4:
            it["kind"] = lab
            src = f"main body, CLIP sees {lab} ({z:.1f})"
        elif i == 0 and lab and z >= 2.2:
            it["kind"] = lab
            src = f"main thing, CLIP sees {lab} ({z:.1f})"
        elif i == 0:
            it["kind"] = main_body
            src = "main body, as the whole drawing looks like"
        elif lab and z >= 1.6:
            it["kind"] = lab
            src = f"CLIP sees {lab} ({z:.1f})"
        else:                                       # CLIP is unsure: the closest body by its outline
            if it.get("sym", 0) > 0.72 and it.get("rect", 0) > 0.55:
                it["kind"] = "vessel"
            elif it.get("rect", 0) > 0.8:
                it["kind"] = "lantern_box"
            else:
                it["kind"] = "cloud"
            src = f"CLIP unsure; closest body by its outline: {it['kind']}"
        how = "hangs on a thread" if it.get("hangs") else "stands"
        it["why"] = f"{it['kind']} at {_where(it)}, {how} ({src}; used only if the 3D reconstruction is off)"
        out.append(it)
    return out


COLOUR_NAMES = [((0.9, 0.9, 0.9), "white"), ((0.1, 0.1, 0.1), "black"), ((0.5, 0.5, 0.5), "grey"),
                ((0.8, 0.2, 0.2), "red"), ((0.9, 0.5, 0.2), "orange"), ((0.9, 0.8, 0.3), "golden"),
                ((0.3, 0.6, 0.3), "green"), ((0.3, 0.5, 0.8), "blue"), ((0.5, 0.3, 0.7), "violet"),
                ((0.9, 0.6, 0.7), "pink"), ((0.5, 0.35, 0.2), "brown"), ((0.2, 0.6, 0.6), "teal")]


def _colour_word(c):
    return min(COLOUR_NAMES, key=lambda kv: sum((a - b) ** 2 for a, b in zip(kv[0], c)))[1]


def concept_prompt(recipe, sound, images):
    """Fallback drawing prompt (when Ollama does not write one): only the pictures and the sound.
    Nothing about lamps, bodies or hanging things, so the drawing is free."""
    def short(t):
        return " ".join(re.sub(r"[\[\]()]", "", t).split()[:5])
    n = sound.get("norm", {})
    mood = ["quiet" if n.get("loudness", .5) < .33 else "bold" if n.get("loudness", .5) > .66 else "gentle",
            "dark" if n.get("brightness", .5) < .4 else "bright" if n.get("brightness", .5) > .6 else "soft",
            "restless" if n.get("density", .5) > .6 else "calm"]
    pics = " and ".join(short(im.get("title", "")) for im in images[:2] if im.get("title"))
    tags = ", ".join(dict.fromkeys(t for im in images[:3] for t in im.get("tags", [])[:2] if t not in WEAK_TAGS))
    medium = images[0].get("medium", "").split(",")[0] if images else ""
    cols = " and ".join(dict.fromkeys(_colour_word(recipe["palette"][k]) for k in ("body", "accent")))
    parts = [f"an imaginary object that merges {pics}" if pics else "an imaginary object",
             tags, f"made like {medium.lower()}" if medium else "",
             f"{', '.join(mood)}, like the sound of {sound.get('category', '')}", f"{cols} colours"]
    return ", ".join(p for p in parts if p)


def make_recipe(sound, images, data_dir, images_dir):
    n = sound.get("norm", {})
    loud, dens = n.get("loudness", 0.5), n.get("density", 0.5)
    bright, var = n.get("brightness", 0.5), n.get("variation", 0.5)
    seed_src = sound["id"] + "|" + ",".join(im["id"] for im in images)
    seed = int(hashlib.md5(seed_src.encode()).hexdigest()[:8], 16)

    body, why_body = choose_body(sound, images, seed)
    b = BODIES[body]
    motifs = choose_motifs(sound, images, dens)

    sound_path = os.path.join(data_dir, "library", "sounds", sound["file"])
    profile = sound_envelope(sound_path)
    feats = sound.get("features", {})
    duration = max(float(feats.get("duration", 5.0)), 0.1)
    onsets = [t / duration for t in feats.get("onset_times", [])][:40]

    hang_shape = hang_shape_for(sound)
    plural = {"leaf": "leaves", "shard": "glass shards", "flame": "flames"}
    extra = next((HANG_FROM_MOTIF[m["kind"]] for m in motifs if m["kind"] in HANG_FROM_MOTIF), None)
    hang_count = int(5 + round(22 * dens) + min(len(onsets), 10))
    # the rhythm: element i hangs at the i-th onset, its length = loudness at that moment
    lengths = []
    for i in range(hang_count):
        if onsets:
            t = onsets[i % len(onsets)]
        else:
            t = ((seed >> (i % 24)) % 97) / 97
        lengths.append(round(0.25 + 0.75 * profile[min(len(profile) - 1, int(t * len(profile)))], 3))

    pal = palette_from_images(images)
    material = b["material"]
    if any(has_word(_image_texts(im)["title"] + " " + im.get("medium", ""), "glass") for im in images[:3]) \
            and body in ("vessel", "orb", "lampshade"):
        material = "glass"
    if material in ("frosted_glass", "paper", "glass"):
        pal["body"] = _mix(pal["body"], [1, 1, 1], 0.4)
    kelvin = int(2000 + 5000 * bright)
    picture = None
    for im in images:
        p = os.path.join(images_dir, im["file"])
        if os.path.exists(p):
            picture = p
            break
    ornament = None
    for cand in [f"{im['id']}.glb" for im in images[:3]] + [f"{sound['id']}.glb"]:
        p = os.path.join(data_dir, "sam3d", cand)
        if os.path.exists(p):
            ornament = p
            break
    plinth = {"Animals": "round", "Natural soundscapes & water": "stone", "Human sounds": "square",
              "Interior / domestic": "stepped", "Exterior / urban": "octagon"}.get(sound.get("group"), "round")

    recipe = {
        "seed": seed,
        "archetype": body,                       # the body family
        "size": round(0.3 + 0.2 * loud, 3),
        "aspect": round(0.75 + 1.0 * bright, 3),     # height / width
        "profile": profile,
        "ribs": int(6 + round(18 * dens)),
        "tiers": int(max(2, min(5, sum(1 for i in range(1, len(profile) - 1)
                                       if profile[i] > profile[i - 1] and profile[i] >= profile[i + 1]
                                       and profile[i] > 0.6)))),
        "twist": round(var * 0.8, 3),
        "irregularity": round(var, 3),
        "hang_shape": hang_shape,
        "hang_extra": extra,
        "hang_count": hang_count,
        "hang_lengths": lengths,
        "hang_len": [0.03, round(0.08 + 0.12 * (1 - bright), 3)],
        "hang_size": round(0.011 + 0.009 * loud, 4),
        "motifs": motifs,
        "plinth": plinth,
        "light_kelvin": kelvin,
        "light_srgb": kelvin_to_rgb(kelvin),
        "light_energy": round((6 + 16 * loud) * (0.6 if material in ("frosted_glass", "paper") else 1.0), 1),
        "glow": round(0.3 + 0.6 * loud, 3),
        "haze": round(0.25 + 0.5 * (1 - bright), 3),
        "material": material,
        "palette": pal,
        "picture": picture,
        "picture_mode": b["picture"],
        "ornament_glb": ornament,
    }
    motif_words = ", ".join(f"{m['count']} {m['kind']}" if m["count"] > 1 else m["kind"] for m in motifs)
    recipe["summary"] = (f"a {b['name']} whose silhouette is the loudness of the sound, "
                         f"with {hang_count} hanging {plural.get(hang_shape, hang_shape + 's')}"
                         + (f", decorated with {motif_words}" if motifs else "")
                         + (" and the first image printed on it" if picture else ""))
    explain = [
        f"Body: {b['name']} ({why_body})",
        f"Silhouette: the loudness envelope of the sound ({len(profile)} points), spun around",
        f"Loudness {loud:.2f} -> size {recipe['size'] * 100:.0f} cm, glow {recipe['glow']:.2f}",
        f"Brightness {bright:.2f} -> height/width {recipe['aspect']:.2f}, light {kelvin} K",
        f"Density {dens:.2f} + {len(onsets)} onsets -> {recipe['ribs']} ribs, {hang_count} hanging {plural.get(hang_shape, hang_shape + 's')}"
        + (f" and {extra}s" if extra else ""),
        f"Rhythm -> each thread is as long as the sound is loud at one onset",
        f"Variation {var:.2f} -> twist {recipe['twist']:.2f}, irregularity {var:.2f}",
    ]
    for m in motifs:
        explain.append(f"Motif: {m['kind']} on the {m['slot']} (from {m['why']})")
    explain.append(f"Palette from {len(images)} images; plinth: {plinth} ({sound.get('group', '')})")
    if picture:
        explain.append(f"Picture: {images[0].get('title', '')[:50]} -> {b['picture']}")
    if ornament:
        explain.append("SAM 3D ornament found and added")
    return recipe, explain
