"""
Local agent (Ollama): writes the name and description of the object and the
prompt for the concept image. It only writes words; all numbers come from
translate.py, so the agent cannot break the geometry.

If Ollama is not running, a template writes the text instead.
"""
import json

import requests


def _template(sound, recipe, images, adjectives):
    hear = ", ".join(l["name"].lower() for l in sound["labels"][:3])
    pics = "; ".join(im.get("title", "") for im in images[:3])
    nouns = {"cloud": "cloud lamp", "cage": "cage lantern", "lampshade": "lampshade", "vessel": "vessel lamp",
             "tower": "tower lamp", "orb": "orb lantern", "lantern": "paper lantern", "house": "little house lamp"}
    noun = "object"
    motifs = [m["kind"] for m in recipe.get("motifs", [])]
    name = f"The {adjectives[0].capitalize()} {noun.title()}"
    desc = (f"A {adjectives[0]}, {adjectives[1]} {noun} made from the sound of {hear}"
            + (f", with {' and '.join(motifs)} taken from the pictures" if motifs else "")
            + f". Its colours come from {pics or 'the archive'}.")
    prompt = (f"a {adjectives[0]} {adjectives[1]} decorative {noun} with hanging {recipe.get('hang_shape', 'bead')}s"
              + (f", {', '.join(motifs)}" if motifs else "") + ", on a small plinth")
    return {"name": name, "description": desc, "image_prompt": prompt, "by": "template"}


def adjectives_for(sound):
    n = sound.get("norm", {})
    a1 = "quiet" if n.get("loudness", .5) < .33 else "glowing" if n.get("loudness", .5) < .66 else "radiant"
    a2 = "calm" if n.get("density", .5) < .33 else "lively" if n.get("density", .5) < .66 else "restless"
    return [a1, a2]


def describe(sound, recipe, images, url, model, timeout=90):
    adjectives = adjectives_for(sound)
    fallback = _template(sound, recipe, images, adjectives)
    try:
        from machine import translate
        fallback["image_prompt"] = translate.concept_prompt(recipe, sound, images)
    except Exception:
        pass
    hear = ", ".join(f"{l['name']} ({l['score']:.2f})" for l in sound["labels"][:5])
    pics = "\n".join(f"- {im.get('title', '')} ({', '.join(im.get('tags', [])[:4])})" for im in images[:5])
    meds = "; ".join(dict.fromkeys(im.get("medium", "") for im in images[:4] if im.get("medium")))
    prompt = f"""You are the curator of a machine that turns a sound and some museum pictures into one imaginary object.
The machine heard: {hear}.
The sound feels: {adjectives[0]} and {adjectives[1]}.
The chosen pictures from the museum archive:
{pics}
Their materials: {meds or "unknown"}.

Imagine ONE object that could only come from these pictures and this sound. Do not default to lamps,
lanterns or cages unless the pictures show them. Take its shape, details and materials from the pictures,
and its mood and rhythm from the sound.

Reply with JSON only, with these keys:
"name": a poetic name for the object, at most 6 words, in English;
"description": two sentences in English describing the object and the memory of the sound;
"image_prompt": one English sentence for an image generator describing this object (its shape, details, material, colours), no people, no text."""
    try:
        r = requests.post(f"{url}/api/generate", timeout=timeout,
                          json={"model": model, "prompt": prompt, "stream": False, "format": "json",
                                "options": {"temperature": 0.7, "seed": int(recipe.get("seed", 0)) % 2147483647}})
        r.raise_for_status()
        data = json.loads(r.json()["response"])
        out = {k: str(data.get(k) or fallback[k]).strip() for k in ("name", "description", "image_prompt")}
        out["by"] = f"Ollama ({model})"
        return out
    except Exception as e:
        fallback["by"] = f"template (Ollama not available: {type(e).__name__})"
        return fallback
