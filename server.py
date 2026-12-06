"""
Sound Object Machine — web server.
It reads what the notebook (Sound_Object_Machine.ipynb) collected and analysed.
Start it from the last section of the notebook, with start.command, or:  python server.py
Then open http://127.0.0.1:8000
"""
import random

import uvicorn
from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

import config as C
from machine import blender_bridge, pipeline

C.OBJECTS_DIR.mkdir(parents=True, exist_ok=True)
app = FastAPI(title="Sound Object Machine")
CAT = pipeline.Catalogue()


@app.get("/")
def index():
    return FileResponse(C.ROOT / "web" / "index.html")


@app.get("/api/status")
def status():
    import requests
    try:
        requests.get(C.OLLAMA_URL + "/api/tags", timeout=1.5).raise_for_status()
        ollama = True
    except Exception:
        ollama = False
    mcp = blender_bridge.find_mcp_server(C.CODEX_CONFIG)
    return {"sounds": len(CAT.sounds), "images": len(CAT.images), "texts": len(CAT.texts),
            "objects": len(CAT.objects()),
            "ollama": ollama, "ollama_model": C.OLLAMA_MODEL,
            "blender_mcp": mcp["name"] if mcp else None,
            "blender_app": blender_bridge.find_blender(C.BLENDER_APP),
            "image_generation": C.USE_IMAGE_GENERATION, "busy": pipeline.LOCK.locked()}


@app.get("/api/sounds")
def sounds(group: str = "", category: str = "", limit: int = 400):
    items = [s for s in CAT.sounds if (not group or s["group"] == group)
             and (not category or s["category"] == category)]
    return {"groups": sorted({s["group"] for s in CAT.sounds}), "sounds": items[:limit]}


@app.get("/api/categories")
def categories():
    """Workflow B: sound families and their classes."""
    return CAT.categories()


@app.get("/api/image_search")
def image_search(q: str, limit: int = 24):
    """Workflow A, step 1: pictures for a word (CLIP + titles and tags)."""
    return pipeline.search_images(CAT, q, limit)


@app.get("/api/sounds_for_images")
def sounds_for_images(ids: str, q: str = "", k: int = 6):
    """Workflow A, step 2: sounds that the chosen pictures suggest."""
    return pipeline.sounds_for_images(CAT, [i for i in ids.split(",") if i], q, k)


@app.get("/api/images_for_sound/{sound_id}")
def images_for_sound(sound_id: str, k: int = 8):
    """Workflow B, step 2: pictures that a sound finds."""
    if sound_id not in CAT.sound_by_id:
        raise HTTPException(404, "Unknown sound")
    return pipeline.images_for_sound(CAT, sound_id, k)


@app.get("/api/random_sound")
def random_sound():
    if not CAT.sounds:
        raise HTTPException(404, "No sounds yet. Run the data scripts first.")
    return random.choice(CAT.sounds)


@app.get("/api/search")
def search(q: str):
    return pipeline.search(CAT, q)


@app.get("/api/library")
def library():
    return CAT.library()


@app.get("/api/objects")
def objects():
    return CAT.objects()


@app.post("/api/generate/{sound_id}")
def generate(sound_id: str, body: dict = Body(default={})):
    try:
        return pipeline.start(CAT, sound_id, (body or {}).get("image_ids"))
    except KeyError:
        raise HTTPException(404, "Unknown sound")
    except RuntimeError as e:
        raise HTTPException(409, str(e))


@app.get("/api/job/{job_id}")
def job(job_id: str):
    j = pipeline.JOBS.get(job_id)
    if not j:
        raise HTTPException(404, "Unknown job")
    return j


@app.post("/api/reload")
def reload():
    CAT.reload()
    return status()


C.DATA.mkdir(parents=True, exist_ok=True)
app.mount("/files", StaticFiles(directory=C.DATA), name="files")
app.mount("/vendor", StaticFiles(directory=C.ROOT / "web" / "vendor"), name="vendor")

if __name__ == "__main__":
    print(f"Open http://127.0.0.1:{C.PORT}")
    uvicorn.run(app, host="127.0.0.1", port=C.PORT, log_level="warning")
