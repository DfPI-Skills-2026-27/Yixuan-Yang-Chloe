# Sound Object Machine

Every sound remembers an object. A notebook collects and analyses three datasets
(images, sounds, texts); a website turns a chosen sound into a lit 3D object built in
Blender through MCP.

`Selenium + Met API + audio files → file library → MediaPipe · CLIP · YOLOE → my translation scripts → JSON → interface → Blender MCP`

1. **Notebook** — `Sound_Object_Machine.ipynb`: collection, file library, analysis,
   the drawing machine (sound → drawing), the object grammar (sound → 3D recipe),
   Ollama, Stable Diffusion, Blender MCP, and a button to start the website.
2. **Website** — `server.py` + `web/`: *Machine* (search, listen, make an object in seven
   steps, 3D viewer) and *Library* (every image, sound, drawing, text and object).

Step-by-step instructions (Chinese): `教程_TUTORIAL.md`

```bash
cd ~/Desktop/sound_object_machine
uv venv --python 3.11 && source .venv/bin/activate
uv pip install -r requirements.txt
jupyter lab            # open Sound_Object_Machine.ipynb and run from top to bottom
```

| Folder | Content |
|---|---|
| `som_data/library/` | the file library: images, sounds, texts and their manifests |
| `som_data/analysis/` | model features (sounds.json, images.json, CLIP embeddings, YOLOE detections) |
| `som_data/drawings/` | sound drawings made by my drawing machine |
| `som_data/objects/` | every object the machine made (renders, views, GLB, .blend, record) |
| `machine/translate.py` | my sound-to-object rules (written by the notebook, used by the website) |
| `machine/blender_builder.py` | procedural modelling, lighting and rendering inside Blender |
| `machine/blender_bridge.py` | MCP client for the Blender MCP registered in `~/.codex/config.toml` |

## Links

- Datasets (OneDrive, public): **add your OneDrive link here**
- Film (3 min): **add your film link here**

## Not in this repository

| What | Where to get it |
|---|---|
| `som_data/` (all scraped images, sounds, texts, analysis and objects) | the OneDrive link above; put it next to `server.py` |
| `mobileclip2_b.ts`, `yoloe-26s-seg.pt` | model weights, downloaded by the notebook's analysis section (too large for GitHub) |
| `som_data/checkpoints/` | Stable Diffusion, Zero123++ and TripoSR weights, downloaded on first run |
| `meshy_key.txt` | your own Meshy API key (optional, paid). Without it the machine uses TripoSR, free and local |

## The eight steps of the final machine

1. **Listen** – audio classifier + my own measurements (loudness, density, brightness, variation)
2. **Pictures** – CLIP finds museum images that match the sound
3. **Translate** – my rules turn the numbers into a shape, the pictures into colours and motifs
4. **Think** – a local LLM (Ollama) names and describes the object
5. **Draw** – Stable Diffusion redraws my sketch
6. **Views + 3D** – Meshy image-to-3D (TripoSR as free fallback)
7. **Build** – Blender, driven through Blender MCP
8. **Render** – render, orthographic views and a GLB for the web viewer

Note: the web interface is in web.zip – unzip it next to server.py before running.
