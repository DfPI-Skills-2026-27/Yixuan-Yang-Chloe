"""
CODEX AS THE MODELLER — an AI that can see looks at the drawing and its views and models it in Blender.

  1. pack()   saves everything the Draw step made as one modelling data pack (model_pack/):
              the drawing, every cut-out thing, the six views, where each thing is and how big (in metres),
              the name and description, the sound and the pictures it came from.
  2. model()  starts your Codex (the one in Terminal, already connected to Blender through MCP) with those
              pictures. Codex writes Blender Python itself, part by part, with real materials, looks at a
              screenshot of the result, compares it with the views and corrects it.
  3. The finished objects are saved from your open Blender (codex_model.blend); the website then renders
              them, makes the orthographic drawing sheet and the GLB exactly as before.

If Codex is missing, fails or takes too long, the machine falls back to the TripoSR model.
Switch: MODELLER = "codex" in config.py. Codex uses your own Codex / ChatGPT account.
"""
import json
import os
import shutil
import subprocess
from pathlib import Path

from machine import blender_bridge
from machine.brief import find_codex

SCENE = "Sound Object Machine"


def pack(out, recipe, text, sound, images):
    """The modelling data pack. Returns its folder and the list of things with their boxes in metres."""
    out = Path(out)
    pk = out / "model_pack"
    pk.mkdir(exist_ok=True)
    things = recipe.get("scene") or []
    U = float(recipe.get("size", 0.3)) * 2.4                 # the whole drawing is U metres wide
    standing = [t for t in things if not t.get("hangs")]
    ground_y = max((t["y1"] for t in standing), default=max((t["y1"] for t in things), default=1.0))
    rows = []
    for i, t in enumerate(things):
        crop = ""
        if t.get("crop") and os.path.exists(t["crop"]):
            crop = f"thing_{i}.png"
            shutil.copy(t["crop"], pk / crop)
        rows.append({"thing": i, "picture": crop, "hangs_on_a_thread": bool(t.get("hangs")),
                     "centre_x_m": round(((t["x0"] + t["x1"]) / 2 - 0.5) * U, 4),
                     "bottom_z_m": round((ground_y - t["y1"]) * U, 4),
                     "width_m": round((t["x1"] - t["x0"]) * U, 4), "height_m": round((t["y1"] - t["y0"]) * U, 4),
                     "mirror_symmetry": t.get("sym"), "clip_guess": t.get("label")})
    files = {}
    for name, src in (("drawing.png", out / "concept.png"), ("views.png", out / "things" / "views_0.png"),
                      ("sketch.png", out / "sketch.png")):
        if src.exists():
            shutil.copy(src, pk / name)
            files[name] = True
    data = {"name": text.get("name"), "description": text.get("description"), "drawing_prompt": text.get("image_prompt"),
            "sound": sound.get("category"), "pictures": [im.get("title") for im in images],
            "top_of_threads_z_m": round(ground_y * U, 4), "drawing_width_m": round(U, 4),
            "views_note": "views.png: six pictures of thing 0 around it, 2 columns x 3 rows, azimuth 30, 90, 150, 210, "
                          "270, 330 degrees, elevation +20 / -10 degrees alternating (Zero123++)",
            "things": rows, "files": sorted(files)}
    (pk / "pack.json").write_text(json.dumps(data, indent=1), encoding="utf-8")
    return pk, data


PREPARE = f'''
import bpy
scene = bpy.data.scenes.get("{SCENE}") or bpy.data.scenes.new("{SCENE}")
for win in bpy.context.window_manager.windows:
    win.scene = scene
for name in ("SoundObject", "Atmosphere"):
    c = bpy.data.collections.get(name) or bpy.data.collections.new(name)
    if c.name not in scene.collection.children:
        scene.collection.children.link(c)
    for ob in list(c.all_objects):
        bpy.data.objects.remove(ob, do_unlink=True)
print("SOM_PREPARED")
'''

SAVE = '''
import bpy
c = bpy.data.collections.get("SoundObject")
objs = set(c.all_objects) if c else set()
meshes = [o for o in objs if o.type == "MESH"]
if meshes:
    bpy.data.libraries.write(%r, objs, fake_user=True)
print("SOM_CODEX_SAVED", len(meshes))
'''


def _prompt(data, rounds):
    return f"""You are a careful 3D modeller working in the user's open Blender through the Blender MCP tools.
The attached pictures show ONE imaginary object "{data.get('name')}": the drawing (front view), cut-outs of its
things, and views.png with six pictures around the main thing ({data['views_note']}).
The same files and all measurements are in this folder; read pack.json first.

Model what the pictures show, as faithfully as you can, in Blender:
- Use the Blender MCP tool that executes Python code. Work ONLY in the scene "{SCENE}", and link every object you
  make to the collection "SoundObject" (both exist and are empty). Do not touch other scenes or files.
- Units are metres, Z is up, the drawing is seen from -Y. For every thing in pack.json use its centre_x_m,
  bottom_z_m, width_m and height_m; the depth comes from the six views. Keep the proportions of the pictures.
- Build each thing from its real parts (turned profiles with the Screw/Spin approach or bmesh, bevelled boxes,
  curves with bevel depth, arrays, solidify for thin shells, subdivision where surfaces are smooth). Bevel hard edges.
  No part may float or cut through another unless the pictures show it.
- Whatever can be recognised must be modelled as what it is: if an ornament, a handle or part of a frame is a
  bird, a flower, a leaf, a fish, a figure..., model that creature or plant with its real parts (body, head,
  beak, wings, tail, petals...), not as a lump. Do not add a plinth or stage unless the drawing shows one.
- A thing with hangs_on_a_thread = true hangs on a thin thread (radius 0.001 m) up to z = top_of_threads_z_m.
- Materials: one Principled BSDF material per kind of surface, with plain values only (Base Color, Metallic,
  Roughness, Transmission, Coat) taken from the pictures: gilded parts metallic, porcelain glossy, glass
  transmissive, wood and paper matt. No image textures, no procedural colour nodes (the model is exported to GLB).
- For every thing create an Empty named hang_<n> (at the top of its thread) or rock_<n> (at its base) and parent
  the thing's objects to it.
- Then look at your result: take a viewport screenshot from the front and from an angle if a screenshot tool is
  available, compare with the pictures, and correct shapes, proportions, missing parts and colours.
  Do at most {rounds} rounds of corrections.
- Do not render, do not save the file, do not add lights or cameras.
Finish with one short paragraph saying which parts you modelled and what you could not reproduce."""


def model(out, recipe, text, sound, images, codex_config, timeout=900, rounds=2, extra_args=()):
    """Let Codex model the pack in the open Blender. Returns info with 'blend' = the saved model."""
    out = Path(out)
    pk, data = pack(out, recipe, text, sound, images)
    codex = find_codex()
    if not codex:
        raise RuntimeError("codex was not found on this computer")
    _, reply = blender_bridge.run_code(PREPARE, codex_config, 60)
    if "SOM_PREPARED" not in (reply or ""):
        raise RuntimeError("Blender did not answer through MCP: " + (reply or "")[-200:])
    pics = [str(pk / f) for f in ["drawing.png", "views.png"] + [r["picture"] for r in data["things"][:4] if r["picture"]]
            if (pk / f).exists()]
    prompt = _prompt(data, rounds)
    last = pk / "codex_last_message.txt"
    # Codex was installed with npm: it needs node on the PATH (the notebook's PATH is shorter than Terminal's)
    extra = [str(Path(codex).parent), "/opt/homebrew/bin", "/usr/local/bin", str(Path.home() / ".npm-global/bin")]
    env = dict(os.environ, PATH=os.pathsep.join([os.environ.get("PATH", "")] + extra))
    log, ok, stop = "", False, ""
    # Codex versions differ in their options: try the careful sandbox first, then the plain call
    for flags in (["--sandbox", "workspace-write", "-c", 'approval_policy="never"'],   # no one is there to click "approve"
                  ["--sandbox", "workspace-write"], []):
        base = [codex, "exec", "--skip-git-repo-check", *flags, "-C", str(pk), "--output-last-message", str(last),
                *extra_args]
        attempts = [(base + [a for p in pics for a in ("--image", p)] + ["--", prompt], None),
                    (base + ["--image", ",".join(pics), "-"], prompt)]          # prompt on stdin
        for cmd, stdin in attempts:
            if last.exists():
                last.unlink()
            try:
                pr = subprocess.run(cmd, input=stdin, capture_output=True, text=True, timeout=timeout, env=env,
                                    **({} if stdin is not None else {"stdin": subprocess.DEVNULL}))
                log += (f"$ {' '.join(cmd[:8])} ... (exit {pr.returncode})\n{pr.stdout[-6000:]}\n"
                        f"{pr.stderr[-6000:]}\n")
                if pr.returncode == 0:
                    ok = True
                    break
                both = (pr.stdout + pr.stderr).lower()
                if any(w in both for w in ("usage credits", "subscribe", "quota", "rate limit", "unauthorized")):
                    stop = "the model behind Codex refused: " + (pr.stderr.strip().splitlines() or ["no credits"])[-1][:200]
                    break
            except subprocess.TimeoutExpired:
                log += f"$ codex exec ... stopped after {timeout} s\n"
                ok = True                         # keep what it has modelled so far
                break
        if ok or stop:
            break
    (pk / "codex_log.txt").write_text(log, encoding="utf-8")
    blend = out / "codex_model.blend"
    _, reply = blender_bridge.run_code(SAVE % str(blend), codex_config, 120)
    n = 0
    if "SOM_CODEX_SAVED" in (reply or ""):
        try:
            n = int(reply.split("SOM_CODEX_SAVED")[1].split()[0])
        except Exception:
            n = 0
    if n == 0 or not blend.exists():
        raise RuntimeError(stop or ("Codex made no objects in Blender" + ("" if ok else "; " + log[-300:])))
    said = last.read_text(encoding="utf-8")[-700:] if last.exists() else ""
    return {"blend": str(blend), "meshes": n, "codex_said": said, "pack": str(pk)}
