"""
MESHY AS THE 3D MODELLER (optional, uses your own Meshy credits).

The cut-out main thing of the drawing is sent to Meshy's Image-to-3D API; the finished textured model
(GLB, with PBR maps) is downloaded and placed in the scene by blender_builder through the Blender MCP,
exactly like the TripoSR model: same place, same size, same render, drawing sheet, GLB and viewer.

The API key is NOT in the code: put it in the file  meshy_key.txt  next to config.py (one line),
or in the environment variable MESHY_API_KEY. Without a key (another computer, a visitor) the machine
uses the free local TripoSR model. A drawing that was already modelled is taken from the cache
(som_data/meshy_cache) and costs nothing the second time.
"""
import base64
import hashlib
import io
import json
import os
import shutil
import time
from pathlib import Path

from PIL import Image

API = "https://api.meshy.ai/openapi/v1/image-to-3d"


def api_key(root):
    k = os.environ.get("MESHY_API_KEY", "").strip()
    f = Path(root) / "meshy_key.txt"
    if not k and f.exists():
        k = f.read_text(encoding="utf-8").strip().splitlines()[0].strip() if f.read_text(encoding="utf-8").strip() else ""
    return k


def _picture(crop_path, size=1024):
    """The cut-out thing on a plain white square, as PNG bytes."""
    rgba = Image.open(crop_path).convert("RGBA")
    bbox = rgba.split()[3].getbbox()
    if bbox:
        rgba = rgba.crop(bbox)
    k = 0.86 * size / max(rgba.size)
    rgba = rgba.resize((max(1, int(rgba.width * k)), max(1, int(rgba.height * k))), Image.LANCZOS)
    canvas = Image.new("RGBA", (size, size), (255, 255, 255, 255))
    canvas.alpha_composite(rgba, ((size - rgba.width) // 2, (size - rgba.height) // 2))
    buf = io.BytesIO()
    canvas.convert("RGB").save(buf, "PNG")
    return buf.getvalue()


def generate(crop_path, out_glb, key, cache_dir, options=None, timeout=900, progress=None):
    """Image -> textured GLB. Returns info (credits used, cached or not). Raises on failure."""
    import requests
    png = _picture(crop_path)
    opts = {"ai_model": "latest", "should_texture": True, "enable_pbr": True, "should_remesh": True,
            "target_polycount": 100000, "target_formats": ["glb"], "origin_at": "bottom"}
    opts.update(options or {})
    tag = hashlib.sha1(png + json.dumps(opts, sort_keys=True).encode()).hexdigest()[:20]
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached = cache_dir / f"{tag}.glb"
    if cached.exists():
        shutil.copy(cached, out_glb)
        thumb = cache_dir / f"{tag}.png"
        return {"cached": True, "credits": 0, "thumb": str(thumb) if thumb.exists() else ""}
    head = {"Authorization": f"Bearer {key}"}
    body = dict(opts, image_url="data:image/png;base64," + base64.b64encode(png).decode())
    r = requests.post(API, headers=head, json=body, timeout=120)
    if r.status_code >= 400:
        raise RuntimeError(f"Meshy refused the request ({r.status_code}): {r.text[:300]}")
    task = r.json().get("result")
    if not task:
        raise RuntimeError("Meshy gave no task id: " + r.text[:200])
    t0 = time.time()
    while True:
        g = requests.get(f"{API}/{task}", headers=head, timeout=60)
        g.raise_for_status()
        d = g.json()
        st = d.get("status")
        if progress:
            progress(st, int(d.get("progress") or 0))
        if st == "SUCCEEDED":
            break
        if st in ("FAILED", "CANCELED"):
            raise RuntimeError("Meshy task " + st.lower() + ": " + str((d.get("task_error") or {}).get("message", ""))[:300])
        if time.time() - t0 > timeout:
            raise RuntimeError(f"Meshy took longer than {timeout} s (task {task} is still running on their side)")
        time.sleep(min(15, max(3, int(g.headers.get("Retry-After", 5) or 5))))
    url = (d.get("model_urls") or {}).get("glb")
    if not url:
        raise RuntimeError("Meshy finished without a GLB")
    data = requests.get(url, timeout=300)
    data.raise_for_status()
    Path(out_glb).write_bytes(data.content)
    shutil.copy(out_glb, cached)
    thumb = ""
    try:
        if d.get("thumbnail_url"):
            tb = requests.get(d["thumbnail_url"], timeout=60)
            thumb = str(cache_dir / f"{tag}.png")
            Path(thumb).write_bytes(tb.content)
    except Exception:
        thumb = ""
    return {"cached": False, "credits": d.get("consumed_credits"), "thumb": thumb, "task": task,
            "seconds": int(time.time() - t0)}
