"""
Small, free, local vision models used by CraftLab (lazy-loaded, cached on disk).

  * BiRefNet (MIT)                       - background removal / matting
  * Depth Anything V2 Small (Apache-2.0) - monocular depth for reliefs
    (Base/Large are CC-BY-NC-4.0: fine for personal use, not for selling outputs)

Weights download once from Hugging Face into ComfyUI/models/craftlab and are
then used offline (set HF_HUB_OFFLINE=1 after the first run if you like).
"""
from __future__ import annotations

import os

import numpy as np

_CACHE: dict = {}

BG_MODELS = {
    "BiRefNet (MIT, best)": "ZhengPeng7/BiRefNet",
    "BiRefNet_lite (MIT, fast)": "ZhengPeng7/BiRefNet_lite",
}
DEPTH_MODELS = {
    "Depth-Anything-V2-Small (Apache-2.0)": "depth-anything/Depth-Anything-V2-Small-hf",
    "Depth-Anything-V2-Base (non-commercial)": "depth-anything/Depth-Anything-V2-Base-hf",
    "Depth-Anything-V2-Large (non-commercial)": "depth-anything/Depth-Anything-V2-Large-hf",
}


def _model_dir() -> str:
    try:
        import folder_paths  # ComfyUI
        d = os.path.join(folder_paths.models_dir, "craftlab")
    except Exception:
        d = os.path.join(os.path.dirname(__file__), "models")
    os.makedirs(d, exist_ok=True)
    return d


def _device():
    import torch
    try:
        import comfy.model_management as mm
        return mm.get_torch_device()
    except Exception:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def unload_all():
    import torch
    _CACHE.clear()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _get(key, loader):
    if key not in _CACHE:
        _CACHE[key] = loader()
    return _CACHE[key]


def remove_background(img: np.ndarray, model_name: str, keep_loaded: bool = True) -> np.ndarray:
    """img: H x W x 3 float 0..1 -> mask H x W float 0..1 (1 = subject)."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForImageSegmentation

    repo = BG_MODELS[model_name]
    dev = _device()

    def load():
        m = AutoModelForImageSegmentation.from_pretrained(repo, trust_remote_code=True, cache_dir=_model_dir())
        return m.eval()

    model = _get(repo, load).to(dev)
    dtype = torch.float16 if dev.type == "cuda" else torch.float32
    model = model.to(dtype)
    h, w = img.shape[:2]
    x = torch.from_numpy(img).permute(2, 0, 1)[None].float()
    x = F.interpolate(x, size=(1024, 1024), mode="bilinear", align_corners=False)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    x = ((x - mean) / std).to(dev, dtype)
    with torch.no_grad():
        pred = model(x)[-1].sigmoid().float()
    pred = F.interpolate(pred, size=(h, w), mode="bilinear", align_corners=False)[0, 0]
    out = pred.clamp(0, 1).cpu().numpy().astype(np.float32)
    if not keep_loaded:
        _CACHE.pop(repo, None)
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    else:
        _CACHE[repo] = model.to("cpu")  # park in RAM so H3 keeps the VRAM
    return out


def estimate_depth(img: np.ndarray, model_name: str, keep_loaded: bool = True) -> np.ndarray:
    """Relative depth, larger = closer. Returns H x W float (unnormalised)."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    repo = DEPTH_MODELS[model_name]
    dev = _device()

    def load():
        proc = AutoImageProcessor.from_pretrained(repo, cache_dir=_model_dir())
        mdl = AutoModelForDepthEstimation.from_pretrained(repo, cache_dir=_model_dir()).eval()
        return proc, mdl

    proc, model = _get(repo, load)
    model = model.to(dev)
    from PIL import Image
    pil = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
    inputs = proc(images=pil, return_tensors="pt").to(dev)
    with torch.no_grad():
        pd = model(**inputs).predicted_depth  # (1, h', w')
    h, w = img.shape[:2]
    pd = F.interpolate(pd[:, None].float(), size=(h, w), mode="bicubic", align_corners=False)[0, 0]
    out = pd.cpu().numpy().astype(np.float32)
    if not keep_loaded:
        _CACHE.pop(repo, None)
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    else:
        _CACHE[repo] = (proc, model.to("cpu"))
    return out
