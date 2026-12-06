"""
Concept image: a local Stable Diffusion model (SD-Turbo) draws the object
from the agent's description, before it is built in 3D.
The model downloads once (about 2.5 GB) and then runs offline on the Mac GPU.
"""
_PIPE = None


def _load(model_id):
    global _PIPE
    if _PIPE is None:
        import torch
        from diffusers import AutoPipelineForText2Image
        dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
        pipe = AutoPipelineForText2Image.from_pretrained(model_id, torch_dtype=torch.float32)
        _PIPE = pipe.to(dev)
    return _PIPE


def concept_image(prompt, palette_words, out_path, model_id, seed=0):
    import torch
    pipe = _load(model_id)
    full = (f"{prompt}, {palette_words}, one object, the whole object visible, centred, "
            f"studio photograph, plain background, highly detailed")
    g = torch.Generator("cpu").manual_seed(int(seed) % (2 ** 31))
    img = pipe(prompt=full, num_inference_steps=2, guidance_scale=0.0,
               width=512, height=512, generator=g).images[0]
    img.save(out_path)
    return full


_PIPE_I2I = None


def sketch_to_image(prompt, palette_words, sketch_path, out_path, model_id, seed=0, freedom=0.6):
    """Image-to-image: SD-Turbo redraws my sketch (sound shape + picture skin) as one object.
    freedom 0..1 = how much of the sketch may change."""
    global _PIPE_I2I
    import torch
    from PIL import Image
    from diffusers import AutoPipelineForImage2Image
    if _PIPE_I2I is None:
        _PIPE_I2I = AutoPipelineForImage2Image.from_pipe(_load(model_id))   # same weights, no new download
    full = (f"{prompt}, {palette_words}, one object, the whole object visible, centred, "
            f"studio photograph, plain background, highly detailed")
    init = Image.open(sketch_path).convert("RGB").resize((512, 512))
    g = torch.Generator("cpu").manual_seed(int(seed) % (2 ** 31))
    steps = 4                                        # SD-Turbo: steps x strength must be at least 1
    img = _PIPE_I2I(prompt=full, image=init, num_inference_steps=steps, strength=float(freedom),
                    guidance_scale=0.0, generator=g).images[0]
    img.save(out_path)
    return full
