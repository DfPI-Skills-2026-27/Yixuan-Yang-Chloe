"""
CLIP helpers shared by the notebook (Section 4) and the website (search).
Same calls as Workshop 2: the checkpoint is downloaded into som_data/checkpoints.
"""
import numpy as np


def device():
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_clip(local_dir, model_id="openai/clip-vit-base-patch32"):
    from transformers import CLIPModel, CLIPProcessor
    src = str(local_dir) if local_dir and (local_dir / "config.json").exists() else model_id
    dev = device()
    model = CLIPModel.from_pretrained(src).to(dev).eval()
    proc = CLIPProcessor.from_pretrained(src)
    return model, proc, dev


def _projected(out):
    # Newer transformers return an object, older ones a tensor (as in Workshop 2).
    return out.pooler_output if hasattr(out, "pooler_output") else out


def text_embeddings(model, proc, dev, texts):
    import torch
    inputs = proc(text=list(texts), return_tensors="pt", padding=True)
    inputs = {k: v.to(dev) for k, v in inputs.items()}
    with torch.inference_mode():
        f = _projected(model.get_text_features(**inputs))
        f = f / f.norm(dim=-1, keepdim=True)
    return f.cpu().float().numpy()


def image_embeddings(model, proc, dev, paths, batch=8, progress=None):
    import torch
    from PIL import Image
    out = []
    steps = range(0, len(paths), batch)
    for i in (progress(steps, desc="CLIP image embeddings") if progress else steps):
        ims = [Image.open(p).convert("RGB") for p in paths[i:i + batch]]
        inputs = proc(images=ims, return_tensors="pt")
        inputs = {k: v.to(dev) for k, v in inputs.items()}
        with torch.inference_mode():
            f = _projected(model.get_image_features(**inputs))
            f = f / f.norm(dim=-1, keepdim=True)
        out.append(f.cpu().float().numpy())
    return np.vstack(out) if out else np.zeros((0, 512), "float32")
