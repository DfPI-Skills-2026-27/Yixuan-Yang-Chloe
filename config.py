"""
Sound Object Machine — shared paths and settings.
The notebook (Sound_Object_Machine.ipynb) fills these folders;
the website (server.py) reads them.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "som_data"

# ---------------------------------------------------------------- file library (collected data)
LIBRARY = DATA / "library"
IMAGES_DIR = LIBRARY / "images"            # Dataset 1: museum images (Selenium + Met API)
SOUNDS_DIR = LIBRARY / "sounds"            # Dataset 2: sounds (ESC-50 + your recordings)
MY_SOUNDS_DIR = SOUNDS_DIR / "my_recordings"
TEXTS_DIR = LIBRARY / "texts"              # Dataset 3: texts (titles, materials, labels, descriptions)
IMAGES_MANIFEST = LIBRARY / "images_manifest.csv"
SOUNDS_MANIFEST = LIBRARY / "sounds_manifest.csv"
TEXTS_CSV = TEXTS_DIR / "texts.csv"

# ---------------------------------------------------------------- analysis (model features)
ANALYSIS = DATA / "analysis"
SOUNDS_JSON = ANALYSIS / "sounds.json"
IMAGES_JSON = ANALYSIS / "images.json"
IMAGE_EMB = ANALYSIS / "clip_image_embeddings.npy"

# ---------------------------------------------------------------- my translations (new data)
DRAWINGS_DIR = DATA / "drawings"           # sound -> drawing (my drawing machine)
OBJECTS_DIR = DATA / "objects"             # sound -> 3D object (every run of the machine)
SAM3D_DIR = DATA / "sam3d"                 # optional .glb files made with your SAM 3D app
CHECKPOINTS = DATA / "checkpoints"
CLIP_MODEL = "openai/clip-vit-base-patch32"
CLIP_DIR = CHECKPOINTS / "clip-vit-base-patch32"

# ---------------------------------------------------------------- local agent and image model
OLLAMA_URL = "http://localhost:11434"
OLLAMA_MODEL = "llama3.2"                  # run once in Terminal:  ollama pull llama3.2
SD_MODEL = "stabilityai/sd-turbo"          # concept image, about 2.5 GB the first time
USE_IMAGE_GENERATION = True

# ---------------------------------------------------------------- Blender
BLENDER_APP = "/Applications/Blender.app/Contents/MacOS/Blender"
CODEX_CONFIG = Path.home() / ".codex" / "config.toml"   # where Codex keeps your Blender MCP
USE_LIVE_BLENDER = True                    # build each object in your open Blender through MCP
RENDER_SAMPLES = 48                        # lower = faster render, cooler laptop

PORT = 8000

# ---------------------------------------------------------------- from the drawing to 3D (section 9B)
RECON_MODE = "mesh"                        # every thing: six detailed views (Zero123++) -> 3D (TripoSR), coloured from the drawing and the views
BRIEF_WRITER = "none"                      # no text model anywhere
VISION_MODEL = "qwen2.5vl:7b"              # run once in Terminal:  ollama pull qwen2.5vl:7b
USE_DETAILED_VIEWS = True                  # Zero123++ six views of the main thing (about 3.5 GB once)

# ---------------------------------------------------------------- who models the object in 3D
MODELLER = "meshy"                         # "meshy": Meshy Image-to-3D (your credits; needs meshy_key.txt) | "triposr": free, local | "codex"
                                           # "triposr": the automatic TripoSR model only (free, local)
CODEX_TIMEOUT = 900                        # seconds Codex may work on one object
CODEX_ROUNDS = 2                           # how many times it compares its model with the pictures and corrects it
CODEX_ARGS = ()                            # extra options for "codex exec", e.g. ("--model", "gpt-5")

# ---------------------------------------------------------------- the model picture (between Draw and 3D)
USE_MODEL_IMAGE = True                     # analyse the drawn thing, redraw it as a clean picture made to be modelled
MODEL_IMAGE_FREEDOM = 0.4                  # how much Stable Diffusion may change it (0.25 = almost nothing, 0.6 = a lot)
MODEL_IMAGE_MIN_MATCH = 0.6                # if the outline matches the drawing less than this, the drawing itself is used

# ---------------------------------------------------------------- which picture TripoSR is shown
RECON_INPUT_VIEW = 0                       # 0..5 = one of the six views (0 = turned 30 degrees, seen from a little above:
                                           # front, side and top at once); -1 = the flat front picture, as before

# ---------------------------------------------------------------- Meshy (only when MODELLER = "meshy")
# The key is NOT written here: put it in the file meshy_key.txt next to this file (one line). No key -> TripoSR.
MESHY_THINGS = 1                           # how many things of one drawing go to Meshy (1 = the main thing; each costs credits)
MESHY_OPTIONS = {"ai_model": "latest", "enable_pbr": True, "target_polycount": 100000}
MESHY_TIMEOUT = 900                        # seconds to wait for one model
