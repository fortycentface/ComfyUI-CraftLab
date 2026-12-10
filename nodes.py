"""ComfyUI node wrappers for CraftLab."""
from __future__ import annotations

import json
import os

import numpy as np

from . import agent, craft_cv as cv

try:
    import folder_paths  # type: ignore
except Exception:  # running outside ComfyUI (tests / workflow builder)
    folder_paths = None

CAT = "CraftLab"
DITHERS = ["jarvis", "stucki", "floyd_steinberg", "atkinson", "ordered", "halftone",
           "threshold", "otsu", "adaptive", "grayscale"]
ASPECTS = ["agent", "1:1", "4:3", "3:4", "3:2", "2:3", "16:9", "9:16", "21:9"]
MATERIALS = ["any"] + list(cv.MATERIALS.keys())


# ---------------------------------------------------------------- tensors
def _imgs(t):
    """IMAGE tensor (B,H,W,C) -> list of numpy H,W,3."""
    a = t.detach().cpu().float().numpy()
    return [x[..., :3] for x in a]


def _masks(t, n):
    if t is None:
        return [None] * n
    a = t.detach().cpu().float().numpy()
    if a.ndim == 2:
        a = a[None]
    return [a[min(i, a.shape[0] - 1)] for i in range(n)]


def _to_image(arrs):
    import torch
    out = []
    for a in arrs:
        if a.ndim == 2:
            a = cv.gray_to_rgb(a)
        out.append(torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)))
    return torch.stack(out)


def _to_mask(arrs):
    import torch
    return torch.stack([torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)) for a in arrs])


def _save_path(prefix, ext, w=1, h=1):
    if folder_paths is None:  # outside ComfyUI
        base = os.path.join("output", prefix)
        os.makedirs(os.path.dirname(base), exist_ok=True)
        i = 1
        while os.path.exists(f"{base}_{i:05}_.{ext}"):
            i += 1
        p = f"{base}_{i:05}_.{ext}"
        return p, os.path.basename(p), os.path.dirname(prefix)
    out_dir = folder_paths.get_output_directory()
    full, fname, counter, sub, _ = folder_paths.get_save_image_path(prefix, out_dir, w, h)
    os.makedirs(full, exist_ok=True)
    # get_save_image_path only counts .png-style names; bump until free
    while os.path.exists(os.path.join(full, f"{fname}_{counter:05}_.{ext}")):
        counter += 1
    name = f"{fname}_{counter:05}_.{ext}"
    return os.path.join(full, name), name, sub


# ---------------------------------------------------------------- agent
class CraftLabAgentPrompt:
    """Builds the craft-aware instructions for the local LLM (TextGenerateV2)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "idea": ("STRING", {"multiline": True, "default": "a fox curled up asleep under a crescent moon"}),
            "process": (list(agent.PROCESSES.keys()), {"default": "engrave_lineart"}),
            "material": (MATERIALS, {"default": "basswood"}),
            "mode": (["generate", "edit"], {"default": "generate",
                                            "tooltip": "edit = transform the photo wired into Picture 1"}),
        }}

    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("system_prompt", "task_prompt", "brief")
    FUNCTION = "run"
    CATEGORY = CAT

    def run(self, idea, process, material, mode):
        sys_p, task = agent.build_prompts(idea, process, material, mode)
        brief = json.dumps({"idea": idea, "process": process, "material": material, "mode": mode})
        return (sys_p, task, brief)


class CraftLabAgentParse:
    """Reads the LLM's JSON, or falls back to rule-based prompting. Outputs prompt + size."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
                    "brief": ("STRING", {"forceInput": True}),
                    "use_agent": ("BOOLEAN", {"default": True,
                                              "tooltip": "Off = skip the LLM entirely (saves VRAM/time)"}),
                    "megapixels": ("FLOAT", {"default": 4.0, "min": 0.5, "max": 20.0, "step": 0.5,
                                             "tooltip": "H3-Image native ~16 MP; 4 MP is fast and plenty for laser work"}),
                    "aspect": (ASPECTS, {"default": "agent"}),
                },
                "optional": {
                    "agent_output": ("STRING", {"forceInput": True, "lazy": True}),
                }}

    RETURN_TYPES = ("STRING", "INT", "INT", "STRING")
    RETURN_NAMES = ("prompt", "width", "height", "tips")
    FUNCTION = "run"
    CATEGORY = CAT

    def check_lazy_status(self, brief, use_agent, megapixels, aspect, agent_output=None):
        return ["agent_output"] if (use_agent and agent_output is None) else []

    def run(self, brief, use_agent, megapixels, aspect, agent_output=None):
        b = json.loads(brief)
        res = None
        if use_agent and agent_output:
            res = agent.parse_agent_output(agent_output)
            if res is None:
                print("[CraftLab] agent output not parseable - using rule-based prompt")
        if res is None:
            res = agent.rule_based(b["idea"], b["process"], b["material"], b["mode"])
        ar = res["aspect_ratio"] if aspect == "agent" else aspect
        w, h = cv.size_for_aspect(ar, megapixels)
        if b["mode"] == "edit":
            w = h = 0  # H3-Image: 0 = follow Picture 1
        tips = res.get("tips") or agent.PROCESSES[b["process"]]["tips"]
        return (res["caption"], w, h, tips)


# ---------------------------------------------------------------- utility
class CraftLabResize:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
            "megapixels": ("FLOAT", {"default": 4.0, "min": 0.25, "max": 20.0, "step": 0.25}),
            "multiple_of": ("INT", {"default": 32, "min": 1, "max": 128}),
        }}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "run"
    CATEGORY = CAT

    def run(self, image, megapixels, multiple_of):
        return (_to_image([cv.resize_to_megapixels(i, megapixels, multiple_of) for i in _imgs(image)]),)


class CraftLabRemoveBackground:
    @classmethod
    def INPUT_TYPES(cls):
        from .ml_models import BG_MODELS
        return {"required": {
            "image": ("IMAGE",),
            "method": (list(BG_MODELS.keys()) + ["flood-fill (no AI)", "none"],
                       {"default": "BiRefNet (MIT, best)"}),
            "threshold": ("FLOAT", {"default": 0.5, "min": 0.01, "max": 0.99, "step": 0.01}),
            "flood_tolerance": ("FLOAT", {"default": 0.08, "min": 0.0, "max": 0.5, "step": 0.01}),
            "fill_holes": ("BOOLEAN", {"default": False}),
            "min_area_px": ("INT", {"default": 200, "min": 0, "max": 100000}),
            "feather_px": ("INT", {"default": 1, "min": 0, "max": 32}),
            "keep_loaded": ("BOOLEAN", {"default": False}),
        }}

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("image_on_white", "mask")
    FUNCTION = "run"
    CATEGORY = CAT

    def run(self, image, method, threshold, flood_tolerance, fill_holes, min_area_px, feather_px, keep_loaded):
        ims, ms = [], []
        for im in _imgs(image):
            if method == "none":
                m = np.ones(im.shape[:2], np.float32)
            elif method.startswith("flood"):
                m = cv.floodfill_background_mask(im, flood_tolerance, 0)
                m = cv.refine_mask(m, 0.5, fill_holes, min_area_px, feather_px)
            else:
                from .ml_models import remove_background
                m = remove_background(im, method, keep_loaded)
                m = cv.refine_mask(m, threshold, fill_holes, min_area_px, feather_px)
            ims.append(cv.composite_on_white(im, m))
            ms.append(m)
        return (_to_image(ims), _to_mask(ms))


# ---------------------------------------------------------------- engrave
class CraftLabLaserPrep:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
                    "image": ("IMAGE",),
                    "mode": (DITHERS, {"default": "jarvis"}),
                    "brightness": ("FLOAT", {"default": 0.0, "min": -1.0, "max": 1.0, "step": 0.01}),
                    "contrast": ("FLOAT", {"default": 1.15, "min": 0.0, "max": 4.0, "step": 0.01}),
                    "gamma": ("FLOAT", {"default": 1.0, "min": 0.1, "max": 4.0, "step": 0.01}),
                    "clahe": ("FLOAT", {"default": 1.5, "min": 0.0, "max": 10.0, "step": 0.1,
                                        "tooltip": "local contrast boost; 0 = off"}),
                    "sharpen": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 5.0, "step": 0.05}),
                    "threshold": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01}),
                    "invert": ("BOOLEAN", {"default": False,
                                           "tooltip": "On for slate, black acrylic, black anodised metal"}),
                    "dot_size": ("INT", {"default": 6, "min": 3, "max": 64, "tooltip": "halftone cell (px)"}),
                },
                "optional": {"mask": ("MASK",)}}

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("engrave_image",)
    FUNCTION = "run"
    CATEGORY = CAT

    def run(self, image, mode, brightness, contrast, gamma, clahe, sharpen, threshold, invert, dot_size, mask=None):
        ims = _imgs(image)
        out = [cv.laser_prep(im, mode, m, brightness, contrast, gamma, clahe, sharpen, threshold, invert, dot_size)
               for im, m in zip(ims, _masks(mask, len(ims)))]
        return (_to_image(out),)


class CraftLabMaterialPreview:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"engrave_image": ("IMAGE",),
                             "material": (list(cv.MATERIALS.keys()), {"default": "basswood"})}}

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("preview",)
    FUNCTION = "run"
    CATEGORY = CAT

    def run(self, engrave_image, material):
        return (_to_image([cv.material_preview(i, material) for i in _imgs(engrave_image)]),)


# ---------------------------------------------------------------- vector / cut
class CraftLabVectorize:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
                    "image": ("IMAGE",),
                    "source": (["dark_pixels", "mask"], {"default": "dark_pixels",
                               "tooltip": "trace dark ink, or the subject mask (silhouette)"}),
                    "threshold": ("FLOAT", {"default": 0.5, "min": 0.01, "max": 0.99, "step": 0.01}),
                    "width_mm": ("FLOAT", {"default": 100.0, "min": 1.0, "max": 2000.0, "step": 1.0}),
                    "kerf_mm": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 2.0, "step": 0.01,
                                          "tooltip": "laser beam width; parts are grown by half of it"}),
                    "engine": (["auto", "shapes", "potrace", "vtracer", "opencv"], {"default": "auto",
                               "tooltip": "shapes = Illustrator-style: real circles, rectangles, polygons"}),
                    "speckle_px": ("INT", {"default": 8, "min": 0, "max": 1000}),
                    "smoothness": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.334, "step": 0.01,
                                             "tooltip": "potrace alphamax (0 = sharp corners)"}),
                    "simplify_px": ("FLOAT", {"default": 1.0, "min": 0.1, "max": 10.0, "step": 0.1,
                                              "tooltip": "opencv engine only"}),
                },
                "optional": {"mask": ("MASK",)}}

    RETURN_TYPES = ("STRING", "IMAGE")
    RETURN_NAMES = ("svg", "traced_preview")
    FUNCTION = "run"
    CATEGORY = CAT

    def run(self, image, source, threshold, width_mm, kerf_mm, engine, speckle_px, smoothness, simplify_px,
            mask=None):
        im = _imgs(image)[0]  # SVG is one document: first image of the batch
        m = _masks(mask, 1)[0]
        if source == "mask":
            if m is None:
                raise ValueError("source=mask needs the mask input connected")
            ink = (m >= threshold).astype(np.uint8)
        else:
            ink = (cv.gray_of(im) < threshold).astype(np.uint8)
            if m is not None:
                ink &= (m >= 0.5).astype(np.uint8)
        ink = cv.kerf_offset(ink, kerf_mm, cv.px_per_mm(ink.shape[1], width_mm))
        svg = cv.trace_binary(ink, width_mm, engine, turdsize=speckle_px, alphamax=smoothness,
                              epsilon_px=simplify_px)
        return (svg, _to_image([1.0 - ink.astype(np.float32)]))


class CraftLabColorLayers:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
                    "image": ("IMAGE",),
                    "n_colors": ("INT", {"default": 5, "min": 2, "max": 24}),
                    "min_area_px": ("INT", {"default": 150, "min": 0, "max": 100000}),
                    "smooth": ("INT", {"default": 2, "min": 0, "max": 10}),
                    "kmeans_seed": ("INT", {"default": 0, "min": 0, "max": 2 ** 31 - 1}),
                },
                "optional": {"mask": ("MASK",)}}

    RETURN_TYPES = ("IMAGE", "MASK", "CRAFTLAB_LAYERS", "STRING")
    RETURN_NAMES = ("posterized", "layer_masks", "layers", "palette")
    FUNCTION = "run"
    CATEGORY = CAT

    def run(self, image, n_colors, min_area_px, smooth, kmeans_seed, mask=None):
        im = _imgs(image)[0]
        m = _masks(mask, 1)[0]
        poster, masks, pal = cv.color_layers(im, n_colors, m, min_area_px, smooth, kmeans_seed)
        hexes = ["#%02x%02x%02x" % tuple((p * 255).astype(int)) for p in pal]
        return (_to_image([cv.composite_on_white(poster, m)]), _to_mask(list(masks)),
                {"masks": masks, "palette": pal}, ", ".join(hexes))


class CraftLabVectorizeLayers:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "layers": ("CRAFTLAB_LAYERS",),
            "width_mm": ("FLOAT", {"default": 100.0, "min": 1.0, "max": 2000.0, "step": 1.0}),
            "simplify_px": ("FLOAT", {"default": 1.0, "min": 0.1, "max": 10.0, "step": 0.1}),
        }}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("svg",)
    FUNCTION = "run"
    CATEGORY = CAT

    def run(self, layers, width_mm, simplify_px):
        return (cv.trace_color_layers(layers["masks"], layers["palette"], width_mm, simplify_px),)


class CraftLabCutOutline:
    """Print-then-cut: offset contour around the subject + bleed-extended print file."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
            "mask": ("MASK",),
            "width_mm": ("FLOAT", {"default": 75.0, "min": 1.0, "max": 2000.0, "step": 1.0}),
            "offset_mm": ("FLOAT", {"default": 2.5, "min": 0.0, "max": 50.0, "step": 0.1}),
            "smooth_mm": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 20.0, "step": 0.1}),
            "border": (["white", "bleed"], {"default": "white",
                                            "tooltip": "white sticker border, or extend artwork colours to the cut"}),
        }}

    RETURN_TYPES = ("IMAGE", "STRING", "IMAGE", "MASK")
    RETURN_NAMES = ("print_image", "cutline_svg", "preview", "outline_mask")
    FUNCTION = "run"
    CATEGORY = CAT

    def run(self, image, mask, width_mm, offset_mm, smooth_mm, border):
        import cv2
        im = _imgs(image)[0]
        m = _masks(mask, 1)[0]
        ppmm = cv.px_per_mm(im.shape[1], width_mm)
        outline = cv.offset_outline(m, offset_mm * ppmm, smooth_mm * ppmm)
        art = cv.composite_on_white(im, m)
        if border == "bleed":
            ring = ((outline >= 0.5) & (m < 0.5)).astype(np.uint8)
            u8 = cv.to_u8(art)
            r = max(3, int(offset_mm * ppmm))
            art = cv.to_f32(cv2.inpaint(u8, ring * 255, r, cv2.INPAINT_TELEA))
            art = np.where(outline[..., None] >= 0.5, art, 1.0)
        svg = cv.cutline_svg(outline, width_mm)
        prev = cv.draw_outline_preview(art, outline, thickness=max(2, im.shape[1] // 500))
        return (_to_image([art]), svg, _to_image([prev]), _to_mask([outline]))


# ---------------------------------------------------------------- relief / 3D
class CraftLabDepthMap:
    @classmethod
    def INPUT_TYPES(cls):
        from .ml_models import DEPTH_MODELS
        return {"required": {
            "image": ("IMAGE",),
            "model": (list(DEPTH_MODELS.keys()), {"default": "Depth-Anything-V2-Small (Apache-2.0)"}),
            "keep_loaded": ("BOOLEAN", {"default": False}),
        }}

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("depth",)
    FUNCTION = "run"
    CATEGORY = CAT

    def run(self, image, model, keep_loaded):
        from .ml_models import estimate_depth
        outs = []
        for im in _imgs(image):
            d = estimate_depth(im, model, keep_loaded)
            d = (d - d.min()) / max(float(d.max() - d.min()), 1e-6)
            outs.append(d)
        return (_to_image(outs),)


class CraftLabReliefPrep:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
                    "depth": ("IMAGE",),
                    "gamma": ("FLOAT", {"default": 1.0, "min": 0.1, "max": 4.0, "step": 0.01}),
                    "blur_px": ("FLOAT", {"default": 1.5, "min": 0.0, "max": 20.0, "step": 0.1}),
                    "levels": ("INT", {"default": 0, "min": 0, "max": 256,
                                       "tooltip": "0 = smooth; 8-16 = stepped 2.5D layers"}),
                    "background": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                    "low_pct": ("FLOAT", {"default": 2.0, "min": 0.0, "max": 49.0, "step": 0.5}),
                    "high_pct": ("FLOAT", {"default": 98.0, "min": 51.0, "max": 100.0, "step": 0.5}),
                    "detail": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 2.0, "step": 0.05,
                                         "tooltip": "mix in fine texture from detail_image"}),
                },
                "optional": {"mask": ("MASK",), "detail_image": ("IMAGE",)}}

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("heightmap",)
    FUNCTION = "run"
    CATEGORY = CAT

    def run(self, depth, gamma, blur_px, levels, background, low_pct, high_pct, detail, mask=None,
            detail_image=None):
        ds = _imgs(depth)
        ms = _masks(mask, len(ds))
        dets = _imgs(detail_image) if detail_image is not None else [None] * len(ds)
        out = [cv.relief_prep(cv.gray_of(d), m, low_pct, high_pct, gamma, blur_px, levels, background, detail,
                              dets[min(i, len(dets) - 1)])
               for i, (d, m) in enumerate(zip(ds, ms))]
        return (_to_image(out),)


# ---------------------------------------------------------------- savers
class CraftLabSaveSVG:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"svg": ("STRING", {"forceInput": True}),
                             "filename_prefix": ("STRING", {"default": "craftlab/vector"})}}

    RETURN_TYPES = ()
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = CAT

    def run(self, svg, filename_prefix):
        path, name, sub = _save_path(filename_prefix, "svg")
        with open(path, "w", encoding="utf-8") as f:
            f.write(svg)
        print(f"[CraftLab] saved {path}")
        return {"ui": {"text": [os.path.join(sub, name)]}}


class CraftLabSaveSTL:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
                    "heightmap": ("IMAGE",),
                    "filename_prefix": ("STRING", {"default": "craftlab/relief"}),
                    "width_mm": ("FLOAT", {"default": 100.0, "min": 1.0, "max": 1000.0, "step": 1.0}),
                    "max_height_mm": ("FLOAT", {"default": 4.0, "min": 0.1, "max": 200.0, "step": 0.1}),
                    "base_mm": ("FLOAT", {"default": 2.0, "min": 0.0, "max": 50.0, "step": 0.1}),
                    "grid": ("INT", {"default": 300, "min": 32, "max": 1500,
                                     "tooltip": "mesh resolution along the long edge"}),
                }}

    RETURN_TYPES = ()
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = CAT

    def run(self, heightmap, filename_prefix, width_mm, max_height_mm, base_mm, grid):
        hm = cv.gray_of(_imgs(heightmap)[0])
        path, name, sub = _save_path(filename_prefix, "stl")
        n = cv.heightmap_to_stl(hm, path, width_mm, max_height_mm, base_mm, grid)
        print(f"[CraftLab] saved {path} ({n} triangles)")
        return {"ui": {"text": [os.path.join(sub, name)]}}


# ---------------------------------------------------------------- challenge coins
class CraftLabCoinDesign:
    """Lays out a challenge-coin face: rim pattern, arc lettering, centre art or text, depth map."""

    @classmethod
    def INPUT_TYPES(cls):
        from . import coin as cn
        fonts = list(cn.list_fonts().keys())
        return {"required": {
                    "style": (cn.STYLES, {"default": "enamel",
                              "tooltip": "enamel = colour wells + metal walls; patina = blacken recesses; relief = 3D centre"}),
                    "diameter_mm": ("FLOAT", {"default": 44.45, "min": 15.0, "max": 100.0, "step": 0.05,
                                              "tooltip": "measure your blanks; 1.75 in = 44.45 mm, 2 in = 50.8 mm"}),
                    "top_text": ("STRING", {"default": "THE SMITH FAMILY CREW"}),
                    "bottom_text": ("STRING", {"default": "CHRISTMAS 2026"}),
                    "center_text": ("STRING", {"multiline": True, "default": "",
                                               "tooltip": "for backs: e.g. PRESENTED TO / NAME (used with or instead of art)"}),
                    "font": (fonts, {"default": fonts[0]}),
                    "text_mm": ("FLOAT", {"default": 3.2, "min": 1.0, "max": 10.0, "step": 0.1,
                                          "tooltip": "capital letter height"}),
                    "center_text_mm": ("FLOAT", {"default": 3.5, "min": 1.0, "max": 15.0, "step": 0.1}),
                    "tracking_mm": ("FLOAT", {"default": 0.35, "min": -1.0, "max": 3.0, "step": 0.05}),
                    "text_style": (["raised", "recessed"], {"default": "raised"}),
                    "separator": (cn.SEPARATORS, {"default": "star"}),
                    "rim_mm": ("FLOAT", {"default": 2.0, "min": 0.5, "max": 8.0, "step": 0.1}),
                    "rim_pattern": (cn.RIM_PATTERNS, {"default": "beaded"}),
                    "band_mm": ("FLOAT", {"default": 6.0, "min": 0.0, "max": 15.0, "step": 0.1,
                                          "tooltip": "lettering ring width; 0 = no lettering ring"}),
                    "ring_mm": ("FLOAT", {"default": 0.6, "min": 0.0, "max": 3.0, "step": 0.05}),
                    "art_scale": ("FLOAT", {"default": 1.0, "min": 0.3, "max": 1.6, "step": 0.01}),
                    "art_mode": (cn.ART_MODES, {"default": "auto", "tooltip": "patina style only"}),
                    "ink_threshold": ("FLOAT", {"default": 0.5, "min": 0.05, "max": 0.95, "step": 0.01}),
                    "field_depth_mm": ("FLOAT", {"default": 0.30, "min": 0.02, "max": 1.5, "step": 0.01}),
                    "well_depth_mm": ("FLOAT", {"default": 0.35, "min": 0.05, "max": 1.5, "step": 0.01}),
                    "relief_depth_mm": ("FLOAT", {"default": 0.60, "min": 0.05, "max": 2.0, "step": 0.01}),
                    "wall_mm": ("FLOAT", {"default": 0.30, "min": 0.1, "max": 2.0, "step": 0.05,
                                          "tooltip": "raised metal between enamel colours"}),
                    "enamel_colors": ("INT", {"default": 4, "min": 1, "max": 12}),
                    "darkest_is_metal": ("BOOLEAN", {"default": True,
                                                     "tooltip": "black outlines in the art become raised metal"}),
                    "field_color": ("STRING", {"default": "#1d3557", "tooltip": "enamel colour of the background/lettering ring"}),
                    "min_well_mm2": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 50.0, "step": 0.1}),
                    "metal": (list(cn.METALS.keys()), {"default": "brass"}),
                    "px_per_mm": ("FLOAT", {"default": 25.0, "min": 8.0, "max": 60.0, "step": 1.0,
                                            "tooltip": "25 px/mm = 635 dpi"}),
                    "color_seed": ("INT", {"default": 0, "min": 0, "max": 99999}),
                },
                "optional": {
                    "art": ("IMAGE",),
                    "art_mask": ("MASK",),
                    "relief_depth": ("IMAGE", {"lazy": True}),
                }}

    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "CRAFTLAB_COIN", "STRING")
    RETURN_NAMES = ("preview", "depth_map", "enamel_guide", "coin", "palette")
    FUNCTION = "run"
    CATEGORY = CAT + "/coins"

    def check_lazy_status(self, style, relief_depth=None, **kwargs):
        return ["relief_depth"] if style == "relief" and relief_depth is None else []

    def run(self, style, diameter_mm, top_text, bottom_text, center_text, font, text_mm, center_text_mm,
            tracking_mm, text_style, separator, rim_mm, rim_pattern, band_mm, ring_mm, art_scale, art_mode,
            ink_threshold, field_depth_mm, well_depth_mm, relief_depth_mm, wall_mm, enamel_colors,
            darkest_is_metal, field_color, min_well_mm2, metal, px_per_mm, color_seed, art=None, art_mask=None,
            relief_depth=None):
        from . import coin as cn
        a = _imgs(art)[0] if art is not None else None
        m = _masks(art_mask, 1)[0] if art_mask is not None else None
        d = cv.gray_of(_imgs(relief_depth)[0]) if (relief_depth is not None and style == "relief") else None
        c = cn.build_coin(a, m, d, diameter_mm=diameter_mm, px_per_mm=px_per_mm, style=style, rim_mm=rim_mm,
                          rim_pattern=rim_pattern, band_mm=band_mm, ring_mm=ring_mm, top_text=top_text,
                          bottom_text=bottom_text, font=font, text_mm=text_mm, tracking_mm=tracking_mm,
                          text_style=text_style, separator=separator, art_scale=art_scale, art_mode=art_mode,
                          ink_threshold=ink_threshold, field_depth_mm=field_depth_mm, well_depth_mm=well_depth_mm,
                          relief_depth_mm=relief_depth_mm, wall_mm=wall_mm, enamel_colors=enamel_colors,
                          darkest_is_metal=darkest_is_metal, field_color=field_color, min_well_mm2=min_well_mm2,
                          center_text=center_text, center_text_mm=center_text_mm, seed=color_seed)
        c["metal"] = metal
        guide, pal = cn.enamel_guide(c)
        info = (f"{style} coin, D {diameter_mm} mm, max depth {c['max_depth_mm']:.2f} mm\n" + pal)
        return (_to_image([cn.render_preview(c, metal)]), _to_image([cn.depth_image(c)]), _to_image([guide]),
                c, info)


class CraftLabCoinExport:
    """Saves the true-size engrave files: depth PNG (with DPI), layered SVG, colour list."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "coin": ("CRAFTLAB_COIN",),
            "filename_prefix": ("STRING", {"default": "craftlab/coin_front"}),
            "black_is_deep": ("BOOLEAN", {"default": True,
                                          "tooltip": "most 3D/relief engrave modes expect black = deepest"}),
            "sixteen_bit": ("BOOLEAN", {"default": False}),
            "svg_depth_steps": ("INT", {"default": 0, "min": 0, "max": 64,
                                        "tooltip": "0 = one layer per distinct depth; relief: try 8-16"}),
        }}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("svg",)
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = CAT + "/coins"

    def run(self, coin, filename_prefix, black_is_deep, sixteen_bit, svg_depth_steps):
        from . import coin as cn
        ppm = coin["px_per_mm"]
        p_png, n_png, sub = _save_path(filename_prefix + "_depth", "png")
        cn.save_png_dpi(cn.depth_image(coin, black_is_deep), p_png, ppm, sixteen_bit)
        svg = cn.coin_svg(coin, svg_depth_steps)
        p_svg, n_svg, _ = _save_path(filename_prefix, "svg")
        with open(p_svg, "w", encoding="utf-8") as f:
            f.write(svg)
        _, pal = cn.enamel_guide(coin)
        p_txt, n_txt, _ = _save_path(filename_prefix + "_info", "txt")
        with open(p_txt, "w", encoding="utf-8") as f:
            f.write(f"style: {coin['style']}\ndiameter_mm: {coin['diameter_mm']}\n"
                    f"max_depth_mm: {coin['max_depth_mm']:.3f}\npx_per_mm: {ppm} (dpi {ppm * 25.4:.0f})\n"
                    f"enamel colours:\n{pal}\n")
        files = [os.path.join(sub, n) for n in (n_png, n_svg, n_txt)]
        print("[CraftLab] coin files:", files)
        return {"ui": {"text": files}, "result": (svg,)}


class CraftLabCoinJig:
    """Plywood holding jig (diode cut) + a sheet-size batch engrave file that lines up with it."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "coin": ("CRAFTLAB_COIN",),
            "filename_prefix": ("STRING", {"default": "craftlab/coin_front_batch"}),
            "sheet_w_mm": ("FLOAT", {"default": 200.0, "min": 50.0, "max": 600.0, "step": 1.0,
                                     "tooltip": "F2 Ultra field is about 220 x 220 mm"}),
            "sheet_h_mm": ("FLOAT", {"default": 200.0, "min": 50.0, "max": 600.0, "step": 1.0}),
            "margin_mm": ("FLOAT", {"default": 8.0, "min": 0.0, "max": 50.0, "step": 0.5}),
            "gap_mm": ("FLOAT", {"default": 5.0, "min": 1.0, "max": 50.0, "step": 0.5}),
            "clearance_mm": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 2.0, "step": 0.05,
                                       "tooltip": "hole = coin + clearance; test-cut one hole first"}),
            "notch_mm": ("FLOAT", {"default": 10.0, "min": 0.0, "max": 25.0, "step": 0.5,
                                   "tooltip": "finger notch to lift coins out; 0 = none"}),
            "save_jig_svg": ("BOOLEAN", {"default": True, "tooltip": "off for the back side (same jig)"}),
            "black_is_deep": ("BOOLEAN", {"default": True}),
        }}

    RETURN_TYPES = ("IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("jig_preview", "batch_preview", "positions")
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = CAT + "/coins"

    def run(self, coin, filename_prefix, sheet_w_mm, sheet_h_mm, margin_mm, gap_mm, clearance_mm, notch_mm,
            save_jig_svg, black_is_deep):
        import cv2
        from . import coin as cn
        D = coin["diameter_mm"]
        ppm = coin["px_per_mm"]
        svg, centres = cn.build_jig(D, sheet_w_mm, sheet_h_mm, margin_mm, gap_mm, clearance_mm, notch_mm)
        files = []
        if save_jig_svg:
            p, n, sub = _save_path(filename_prefix + "_JIG_diode_cut", "svg")
            with open(p, "w", encoding="utf-8") as f:
                f.write(svg)
            files.append(os.path.join(sub, n))
        batch = cn.batch_layout(cn.depth_image(coin, black_is_deep), ppm, centres, sheet_w_mm, sheet_h_mm)
        p, n, sub = _save_path(filename_prefix + "_engrave", "png")
        cn.save_png_dpi(batch, p, ppm)
        files.append(os.path.join(sub, n))
        pos = json.dumps({"diameter_mm": D, "sheet_mm": [sheet_w_mm, sheet_h_mm], "centres_mm": centres})
        p, n, sub = _save_path(filename_prefix + "_positions", "json")
        with open(p, "w", encoding="utf-8") as f:
            f.write(pos)
        files.append(os.path.join(sub, n))
        print("[CraftLab] jig files:", files)
        small = cv2.resize(batch, (int(sheet_w_mm * 4), int(sheet_h_mm * 4)), interpolation=cv2.INTER_AREA)
        jp = cn.jig_preview(D, centres, sheet_w_mm, sheet_h_mm, notch_mm, clearance_mm)
        return {"ui": {"text": files}, "result": (_to_image([jp]), _to_image([small]), pos)}


# ---------------------------------------------------------------- clean depth maps
class CraftLabDepthFuse:
    """Combine two depth estimates: stable low-res shape + crisp high-res (or AI-painted) detail."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
                    "base": ("IMAGE", {"tooltip": "overall shape, e.g. Depth Anything 3 at 504 px"}),
                    "detail": ("IMAGE", {"tooltip": "fine detail, e.g. DA3 at 1512 px or an H3-painted relief; "
                                                    "output uses this resolution"}),
                    "mode": (["detail_transfer", "blend"], {"default": "detail_transfer"}),
                    "detail_sigma_pct": ("FLOAT", {"default": 1.0, "min": 0.1, "max": 10.0, "step": 0.1,
                                                   "tooltip": "split between shape and detail, % of long side"}),
                    "detail_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 4.0, "step": 0.05}),
                    "blend_weight": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05,
                                               "tooltip": "blend mode only: share of the detail map"}),
                },
                "optional": {"mask": ("MASK",)}}

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("depth",)
    FUNCTION = "run"
    CATEGORY = CAT + "/depth"

    def run(self, base, detail, mode, detail_sigma_pct, detail_strength, blend_weight, mask=None):
        from . import depth as dp
        bs, ds = _imgs(base), _imgs(detail)
        ms = _masks(mask, len(ds))
        out = []
        for i, d in enumerate(ds):
            b = bs[min(i, len(bs) - 1)]
            f = dp.fuse(dp.as_depth(b), dp.as_depth(d), mode, ms[i], detail_sigma_pct, detail_strength, blend_weight)
            out.append(dp.robust_normalize(f, None, 0.1, 99.9))
        return (_to_image(out),)


class CraftLabDepthClean:
    """Turns a raw depth estimate into a clean, relief-ready height map (white = near/high)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
                    "depth": ("IMAGE",),
                    "orient": (["auto", "keep", "invert"], {"default": "auto",
                               "tooltip": "auto: make the masked subject the near/white side"}),
                    "low_pct": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 30.0, "step": 0.5}),
                    "high_pct": ("FLOAT", {"default": 99.0, "min": 70.0, "max": 100.0, "step": 0.5}),
                    "speckle_px": ("INT", {"default": 3, "min": 0, "max": 21, "step": 2,
                                           "tooltip": "median filter size; 0 = off"}),
                    "edge_snap_radius": ("INT", {"default": 8, "min": 0, "max": 64,
                                                 "tooltip": "guided filter radius: aligns depth edges to the photo"}),
                    "edge_snap_eps": ("FLOAT", {"default": 0.001, "min": 0.00001, "max": 0.1, "step": 0.0001}),
                    "remove_tilt": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05,
                                              "tooltip": "flatten a subject shot at an angle"}),
                    "relief_compress": ("FLOAT", {"default": 1.0, "min": 0.05, "max": 1.0, "step": 0.05,
                                                  "tooltip": "<1 squashes big depth jumps (bas-relief look)"}),
                    "detail_boost": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 5.0, "step": 0.05}),
                    "background": (["flat", "fade", "keep"], {"default": "flat"}),
                    "background_level": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                    "falloff_px": ("INT", {"default": 12, "min": 0, "max": 400,
                                           "tooltip": "fade mode: bevel width where the subject meets the background"}),
                    "gamma": ("FLOAT", {"default": 1.0, "min": 0.2, "max": 4.0, "step": 0.05}),
                },
                "optional": {"guide": ("IMAGE", {"tooltip": "the original image (sets output size, edge snapping)"}),
                             "mask": ("MASK", {"tooltip": "subject mask (Remove Background)"})}}

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("depth", "mask")
    FUNCTION = "run"
    CATEGORY = CAT + "/depth"

    def run(self, depth, orient, low_pct, high_pct, speckle_px, edge_snap_radius, edge_snap_eps, remove_tilt,
            relief_compress, detail_boost, background, background_level, falloff_px, gamma, guide=None, mask=None):
        from . import depth as dp
        ds = _imgs(depth)
        gs = _imgs(guide) if guide is not None else [None] * len(ds)
        ms = _masks(mask, len(ds))
        outs, masks = [], []
        for i, d in enumerate(ds):
            o, m = dp.clean(d, gs[min(i, len(gs) - 1)], ms[i], orient=orient, low_pct=low_pct, high_pct=high_pct,
                            speckle_px=speckle_px, edge_radius=edge_snap_radius, edge_eps=edge_snap_eps,
                            tilt=remove_tilt, compress=relief_compress, detail_boost=detail_boost,
                            background=background, background_level=background_level, falloff_px=falloff_px,
                            gamma=gamma)
            outs.append(o)
            masks.append(m)
        return (_to_image(outs), _to_mask(masks))


class CraftLabDepthPreview:
    """Lit clay render + false-colour view of a height map, for judging quality at a glance."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "depth": ("IMAGE",),
            "height_scale": ("FLOAT", {"default": 40.0, "min": 1.0, "max": 400.0, "step": 1.0}),
            "light_angle": ("FLOAT", {"default": 135.0, "min": 0.0, "max": 360.0, "step": 5.0}),
        }}

    RETURN_TYPES = ("IMAGE", "IMAGE")
    RETURN_NAMES = ("shaded", "colorized")
    FUNCTION = "run"
    CATEGORY = CAT + "/depth"

    def run(self, depth, height_scale, light_angle):
        from . import depth as dp
        ds = [dp.as_depth(d) for d in _imgs(depth)]
        return (_to_image([dp.shaded(d, height_scale, light_angle) for d in ds]),
                _to_image([dp.colorize(d) for d in ds]))


class CraftLabSaveDepth:
    """Saves a true 16-bit grayscale PNG (65,536 levels: no stair-steps in reliefs), optional DPI."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "depth": ("IMAGE",),
            "filename_prefix": ("STRING", {"default": "craftlab/depth"}),
            "bit_depth": (["16", "8"], {"default": "16"}),
            "invert": ("BOOLEAN", {"default": False, "tooltip": "off: white = near/high (black = deepest cut)"}),
            "width_mm": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 2000.0, "step": 1.0,
                                   "tooltip": "embed DPI so it imports at this width; 0 = no DPI"}),
        }}

    RETURN_TYPES = ()
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = CAT + "/depth"

    def run(self, depth, filename_prefix, bit_depth, invert, width_mm):
        from PIL import Image
        from . import depth as dp
        files = []
        for d in _imgs(depth):
            g = dp.as_depth(d)
            g = 1.0 - g if invert else g
            h, w = g.shape
            p, n, sub = _save_path(filename_prefix + f"_{bit_depth}bit", "png", w, h)
            kw = {}
            if width_mm > 0:
                dpi = w / width_mm * 25.4
                kw["dpi"] = (dpi, dpi)
            if bit_depth == "16":
                Image.fromarray((np.clip(g, 0, 1) * 65535 + 0.5).astype(np.uint16)).save(p, **kw)
            else:
                Image.fromarray(cv.to_u8(g), mode="L").save(p, **kw)
            files.append(os.path.join(sub, n))
        print("[CraftLab] depth saved:", files)
        return {"ui": {"text": files}}


# ---------------------------------------------------------------- SAM2 / SAM3 elements -> vector
class CraftLabFitSquare:
    """Letterbox an image into a white square (Points Editor + SAM2 work in this space)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"image": ("IMAGE",),
                             "size": ("INT", {"default": 1024, "min": 256, "max": 4096, "step": 64})}}

    RETURN_TYPES = ("IMAGE", "CRAFTLAB_PAD")
    RETURN_NAMES = ("square_image", "pad")
    FUNCTION = "run"
    CATEGORY = CAT + "/elements"

    def run(self, image, size):
        from . import elements as el
        sq, pad = el.fit_square(_imgs(image)[0], size)
        return (_to_image([sq]), pad)


class CraftLabMaskRefine:
    """SAM masks -> clean full-resolution element masks, with a numbered preview to pick from."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
                    "image": ("IMAGE", {"tooltip": "the ORIGINAL full-resolution image"}),
                    "masks": ("MASK", {"tooltip": "one mask per element (SAM2 individual_objects / SAM3 individual_masks)"}),
                    "keep": ("STRING", {"default": "all",
                                        "tooltip": "which numbered elements to keep, e.g. 1,3,5-7 (see the preview)"}),
                    "merge": ("BOOLEAN", {"default": False, "tooltip": "combine the kept elements into one"}),
                    "edge_snap_radius": ("INT", {"default": 6, "min": 0, "max": 64,
                                                 "tooltip": "guided filter: pulls mask edges onto the photo's edges"}),
                    "edge_snap_eps": ("FLOAT", {"default": 0.001, "min": 0.00001, "max": 0.1, "step": 0.0001}),
                    "threshold": ("FLOAT", {"default": 0.5, "min": 0.05, "max": 0.95, "step": 0.01}),
                    "fill_holes_max_px": ("INT", {"default": 400, "min": -1, "max": 10000000,
                                                  "tooltip": "fill enclosed holes up to this area; -1 = all, 0 = none"}),
                    "min_island_px": ("INT", {"default": 200, "min": 0, "max": 10000000}),
                    "smooth_px": ("FLOAT", {"default": 1.5, "min": 0.0, "max": 20.0, "step": 0.1}),
                    "grow_px": ("INT", {"default": 0, "min": -50, "max": 50}),
                },
                "optional": {"pad": ("CRAFTLAB_PAD",), "masks_2": ("MASK",)}}

    RETURN_TYPES = ("MASK", "IMAGE", "STRING")
    RETURN_NAMES = ("masks", "numbered_preview", "info")
    FUNCTION = "run"
    CATEGORY = CAT + "/elements"

    @staticmethod
    def _parse_keep(keep, n):
        keep = (keep or "all").strip().lower()
        if keep in ("", "all", "*"):
            return list(range(n))
        idx = []
        for part in keep.replace(" ", "").split(","):
            if "-" in part:
                a, b = part.split("-", 1)
                idx += list(range(int(a) - 1, int(b)))
            elif part:
                idx.append(int(part) - 1)
        return [i for i in dict.fromkeys(idx) if 0 <= i < n]

    def run(self, image, masks, keep, merge, edge_snap_radius, edge_snap_eps, threshold, fill_holes_max_px,
            min_island_px, smooth_px, grow_px, pad=None, masks_2=None):
        from . import elements as el
        img = _imgs(image)[0]
        H, W = img.shape[:2]
        raw = [m for m in masks.detach().cpu().float().numpy().reshape(-1, *masks.shape[-2:])]
        if masks_2 is not None:
            raw += [m for m in masks_2.detach().cpu().float().numpy().reshape(-1, *masks_2.shape[-2:])]
        scale = max(H, W) / 1024.0
        clean = []
        for m in raw:
            m = el.unfit_mask(m, pad, (H, W))
            if m.max() < 0.5:
                continue
            r = el.refine_mask(m, img, int(round(edge_snap_radius * scale)), edge_snap_eps, threshold,
                               int(fill_holes_max_px * scale * scale) if fill_holes_max_px > 0 else fill_holes_max_px,
                               int(min_island_px * scale * scale), smooth_px * scale, int(round(grow_px * scale)))
            if r.any():
                clean.append(r)
        idx = self._parse_keep(keep, len(clean))
        chosen = [clean[i] for i in idx]
        if merge and chosen:
            chosen = [np.clip(np.sum(chosen, axis=0), 0, 1)]
        if not chosen:
            chosen = [np.zeros((H, W), np.float32)]
        preview = el.overlay(img, clean)  # always number ALL found elements so you can choose
        info = f"{len(clean)} elements found; keeping {len(idx)}: " + ", ".join(str(i + 1) for i in idx)
        return (_to_mask(chosen), _to_image([preview]), info)


class CraftLabElementsPrep:
    """Crop each element and make it vector-ready: silhouette, ink lines, or flat colours."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
                    "image": ("IMAGE",),
                    "masks": ("MASK",),
                    "mode": (["ink_lines", "silhouette", "posterize"], {"default": "ink_lines",
                             "tooltip": "ink_lines = trace dark lines inside the element; silhouette = outline only "
                                        "(cut path); posterize = flat colour layers"}),
                    "ink_method": (["otsu", "adaptive", "fixed"], {"default": "otsu"}),
                    "threshold": ("FLOAT", {"default": 0.5, "min": 0.01, "max": 0.99, "step": 0.01,
                                            "tooltip": "fixed ink method only"}),
                    "n_colors": ("INT", {"default": 4, "min": 2, "max": 16}),
                    "supersample": ("INT", {"default": 2, "min": 1, "max": 4,
                                            "tooltip": "upscale before binarising for smoother curves"}),
                    "pad_px": ("INT", {"default": 16, "min": 0, "max": 512}),
                    "despeckle_px": ("INT", {"default": 30, "min": 0, "max": 100000}),
                    "close_gaps_px": ("INT", {"default": 1, "min": 0, "max": 10}),
                    "color_seed": ("INT", {"default": 0, "min": 0, "max": 99999}),
                },
                "optional": {"names": ("STRING", {"forceInput": True,
                                                  "tooltip": "one name per line (from Collect + Label)"})}}

    RETURN_TYPES = ("CRAFTLAB_ELEMENTS", "IMAGE", "IMAGE")
    RETURN_NAMES = ("elements", "element_bitmaps", "contact_sheet")
    FUNCTION = "run"
    CATEGORY = CAT + "/elements"

    def run(self, image, masks, mode, ink_method, threshold, n_colors, supersample, pad_px, despeckle_px,
            close_gaps_px, color_seed, names=None):
        from . import elements as el
        img = _imgs(image)[0]
        H, W = img.shape[:2]
        ms = [m for m in masks.detach().cpu().float().numpy().reshape(-1, *masks.shape[-2:])]
        name_list = [n for n in (names or "").splitlines() if n.strip()]
        els = []
        for i, m in enumerate(ms):
            if m.shape != (H, W):
                m = el.unfit_mask(m, None, (H, W))
            e = el.prep_element(img, m, mode, pad_px, supersample, ink_method, threshold, n_colors, despeckle_px,
                                close_gaps_px, color_seed)
            if e is not None:
                e["name"] = name_list[i] if i < len(name_list) else f"element {i + 1}"
                els.append(e)
        prevs = [e["preview"] for e in els] or [np.ones((64, 64, 3), np.float32)]
        data = {"elements": els, "img_w": W, "img_h": H}
        return (data, _to_image(el.pad_batch(prevs)), _to_image([el.contact_sheet(prevs)]))


class CraftLabElementsToSVG:
    """Traces every element. Saves one layered SVG (elements in place) + optional one SVG/PNG per element."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "elements": ("CRAFTLAB_ELEMENTS",),
            "filename_prefix": ("STRING", {"default": "craftlab/elements"}),
            "width_mm": ("FLOAT", {"default": 200.0, "min": 1.0, "max": 3000.0, "step": 1.0,
                                   "tooltip": "physical width of the WHOLE original image"}),
            "engine": (["auto", "shapes", "potrace", "vtracer", "opencv"], {"default": "auto",
                               "tooltip": "shapes = Illustrator-style: real circles, rectangles, polygons"}),
            "speckle_px": ("INT", {"default": 4, "min": 0, "max": 1000}),
            "smoothness": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.334, "step": 0.01}),
            "save_each_element": ("BOOLEAN", {"default": True}),
        }}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("svg",)
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = CAT + "/elements"

    def run(self, elements, filename_prefix, width_mm, engine, speckle_px, smoothness, save_each_element):
        from PIL import Image
        from . import elements as el
        els, W, H = elements["elements"], elements["img_w"], elements["img_h"]
        bodies = [el.element_svg_body(e, engine, speckle_px, smoothness) for e in els]
        svg = el.combined_svg(els, bodies, W, H, width_mm)
        files = []
        p, n, sub = _save_path(filename_prefix + "_all", "svg")
        with open(p, "w", encoding="utf-8") as f:
            f.write(svg)
        files.append(os.path.join(sub, n))
        if save_each_element:
            for i, (e, b) in enumerate(zip(els, bodies)):
                tag = f"{i + 1:02d}_{el._slug(e.get('name', ''))}" if e.get("name") else f"{i + 1:02d}"
                p, n, sub = _save_path(f"{filename_prefix}_{tag}", "svg")
                with open(p, "w", encoding="utf-8") as f:
                    f.write(el.single_svg(e, b, W, width_mm))
                files.append(os.path.join(sub, n))
                p, n, sub = _save_path(f"{filename_prefix}_{tag}_bitmap", "png")
                dpi = e["scale"] * W / width_mm * 25.4
                Image.fromarray(cv.to_u8(e["preview"])).save(p, dpi=(dpi, dpi))
                files.append(os.path.join(sub, n))
        print(f"[CraftLab] {len(els)} elements traced:", files)
        return {"ui": {"text": files}, "result": (svg,)}


# ---------------------------------------------------------------- Illustrator-style shape tracing
class CraftLabShapeTrace:
    """Vectorises like Illustrator's Image Trace 'Shapes' option: real circles, ellipses, rectangles,
    rounded rectangles and straight polygons where they fit; smooth low-anchor Beziers elsewhere."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
                    "image": ("IMAGE",),
                    "mode": (["colour", "black_and_white"], {"default": "colour"}),
                    "threshold": ("FLOAT", {"default": 0.5, "min": 0.01, "max": 0.99, "step": 0.01,
                                            "tooltip": "black_and_white: darker than this = ink"}),
                    "bw_threshold_mode": (["global", "adaptive"], {"default": "global",
                                          "tooltip": "adaptive: for photos/renders with uneven light - ink = darker "
                                                     "than its surroundings (or darker than threshold/2)"}),
                    "adaptive_offset": ("FLOAT", {"default": 0.04, "min": 0.0, "max": 0.3, "step": 0.01}),
                    "n_colors": ("INT", {"default": 8, "min": 2, "max": 32,
                                         "tooltip": "colour: palette size incl. background; raise it if colours merge"}),
                    "colour_method": (["cutouts", "stacked"], {"default": "cutouts",
                                      "tooltip": "cutouts: shapes butt together (laser layers); stacked: shapes "
                                                 "overlap, no hairline gaps (print)"}),
                    "ignore_background": ("BOOLEAN", {"default": True}),
                    "tolerance_px": ("FLOAT", {"default": 1.5, "min": 0.3, "max": 10.0, "step": 0.1,
                                               "tooltip": "how far an edge may stray from a perfect circle/rect/line"}),
                    "detect_circles": ("BOOLEAN", {"default": True}),
                    "detect_ellipses": ("BOOLEAN", {"default": True}),
                    "detect_rectangles": ("BOOLEAN", {"default": True}),
                    "detect_polygons": ("BOOLEAN", {"default": True}),
                    "max_polygon_sides": ("INT", {"default": 12, "min": 3, "max": 64}),
                    "snap_angle_deg": ("FLOAT", {"default": 2.0, "min": 0.0, "max": 10.0, "step": 0.5,
                                                 "tooltip": "straighten edges within this many degrees of 0/45/90"}),
                    "corner_angle_deg": ("FLOAT", {"default": 55.0, "min": 15.0, "max": 150.0, "step": 1.0,
                                                   "tooltip": "curves: sharper turns than this stay corners"}),
                    "curve_error_px": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 10.0, "step": 0.1,
                                                 "tooltip": "curve fit tolerance; 0 = 1.2 x tolerance. Higher = fewer anchors"}),
                    "min_area_px": ("INT", {"default": 40, "min": 0, "max": 100000}),
                    "upscale": ("INT", {"default": 1, "min": 1, "max": 4,
                                        "tooltip": "trace at 2-4x for small images (more accurate shapes)"}),
                    "width_mm": ("FLOAT", {"default": 100.0, "min": 1.0, "max": 3000.0, "step": 1.0}),
                },
                "optional": {"mask": ("MASK",)}}

    RETURN_TYPES = ("STRING", "IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("svg", "preview", "shape_map", "stats")
    FUNCTION = "run"
    CATEGORY = CAT

    def run(self, image, mode, threshold, bw_threshold_mode, adaptive_offset, n_colors, colour_method,
            ignore_background, tolerance_px, detect_circles,
            detect_ellipses, detect_rectangles, detect_polygons, max_polygon_sides, snap_angle_deg, corner_angle_deg,
            curve_error_px, min_area_px, upscale, width_mm, mask=None):
        import cv2
        from . import shapes as sh
        img = _imgs(image)[0]
        m = _masks(mask, 1)[0]
        k = int(upscale)
        if k > 1:
            img = np.clip(cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC), 0, 1)
            if m is not None:
                m = cv2.resize(m, None, fx=k, fy=k, interpolation=cv2.INTER_LINEAR)
        allow = set()
        if detect_circles:
            allow.add("circle")
        if detect_ellipses:
            allow.add("ellipse")
        if detect_rectangles:
            allow |= {"rect", "rounded_rect"}
        if detect_polygons:
            allow.add("polygon")
        tol = tolerance_px * k
        opts = {"allow": allow, "snap_deg": snap_angle_deg, "corner_deg": corner_angle_deg,
                "max_vertices": max_polygon_sides, "ignore_background": ignore_background,
                "curve_error": (curve_error_px * k) if curve_error_px > 0 else tol * 1.2,
                "adaptive": bw_threshold_mode == "adaptive", "adaptive_offset": adaptive_offset}
        svg, prev, types, st = sh.shape_trace_image(img, mode, m, threshold, n_colors, colour_method, tol,
                                                    min_area_px * k * k, opts, width_mm)
        return (svg, _to_image([cv.to_f32(prev)]), _to_image([cv.to_f32(types)]), st)


# ---------------------------------------------------------------- automatic element identification
class CraftLabElementBrief:
    """Instructions for the local vision LLM (Qwen 3.5 via TextGenerateV2): list the image's elements."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "max_elements": ("INT", {"default": 12, "min": 1, "max": 40}),
            "hint": ("STRING", {"multiline": True, "default": "",
                                "tooltip": "optional context, e.g. 'challenge coin design, keep the rim text separate'"}),
        }}

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("system_prompt", "task_prompt")
    FUNCTION = "run"
    CATEGORY = CAT + "/elements"

    def run(self, max_elements, hint):
        from . import elements as el
        return el.identify_prompts(max_elements, hint)


class CraftLabElementList:
    """Turns the LLM's answer (and/or your own list) into one text prompt per element.
    The outputs are ComfyUI LISTS: everything wired after them runs once per element."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
                    "source": (["auto", "auto + manual", "manual"], {"default": "auto",
                               "tooltip": "manual = skip the LLM and use only your list"}),
                    "manual_elements": ("STRING", {"multiline": True, "default": "",
                                                   "tooltip": "one per line: 'satellite' or 'name: prompt'"}),
                    "max_elements": ("INT", {"default": 12, "min": 1, "max": 40}),
                },
                "optional": {"agent_output": ("STRING", {"forceInput": True, "lazy": True})}}

    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("prompts", "names", "summary")
    OUTPUT_IS_LIST = (True, True, False)
    FUNCTION = "run"
    CATEGORY = CAT + "/elements"

    def check_lazy_status(self, source, manual_elements, max_elements, agent_output=None):
        return ["agent_output"] if (source != "manual" and agent_output is None) else []

    def run(self, source, manual_elements, max_elements, agent_output=None):
        from . import elements as el
        pairs = el.parse_element_list(agent_output or "", manual_elements, source, max_elements)
        if not pairs:
            pairs = [("object", "object")]
            print("[CraftLab] no elements identified - falling back to 'object'")
        summary = "\n".join(f"{i + 1}. {n}  (SAM prompt: '{p}')" for i, (n, p) in enumerate(pairs))
        return ([p for _, p in pairs], [n for n, _ in pairs], summary)


class CraftLabElementsCollect:
    """Gathers the per-element SAM 3 masks back together: numbers repeated objects, removes duplicates,
    gives each pixel to one element (front-most first), and shows a labelled 'layers' view."""

    INPUT_IS_LIST = True

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
            "names": ("STRING", {"forceInput": True}),
            "masks": ("MASK",),
            "overlap": (["listed_order", "smaller_on_top", "larger_on_top", "keep_full"], {"default": "listed_order",
                        "tooltip": "listed_order: elements listed first (front-most) win shared pixels, so an eye in "
                                   "front of a spear is cut out of the spear; keep_full: masks may overlap"}),
            "min_area_px": ("INT", {"default": 300, "min": 0, "max": 1000000}),
            "dedupe_iou": ("FLOAT", {"default": 0.85, "min": 0.3, "max": 1.0, "step": 0.01}),
            "edge_snap_radius": ("INT", {"default": 4, "min": 0, "max": 64}),
            "fill_holes_max_px": ("INT", {"default": 0, "min": -1, "max": 10000000,
                                          "tooltip": "0 keeps every hole (line art); -1 fills all"}),
            "keep": ("STRING", {"default": "all", "tooltip": "numbers from the labelled preview, e.g. 1,3,5-7"}),
        }}

    RETURN_TYPES = ("MASK", "STRING", "IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("masks", "names", "labelled_preview", "layers_sheet", "info")
    FUNCTION = "run"
    CATEGORY = CAT + "/elements"

    def run(self, image, names, masks, overlap, min_area_px, dedupe_iou, edge_snap_radius, fill_holes_max_px, keep):
        from . import elements as el
        img = _imgs(image[0])[0]
        g = lambda v: v[0] if isinstance(v, list) else v
        mask_sets = [m.detach().cpu().float().numpy() if m is not None else None for m in masks]
        refine = {"edge_radius": int(g(edge_snap_radius)), "max_hole_px": int(g(fill_holes_max_px)),
                  "min_island_px": int(g(min_area_px)) // 3, "smooth_px": 1.0}
        items = el.collect_elements(img, list(names), mask_sets, int(g(min_area_px)), float(g(dedupe_iou)),
                                    g(overlap), refine)
        idx = CraftLabMaskRefine._parse_keep(g(keep), len(items))
        chosen = [items[i] for i in idx]
        H, W = img.shape[:2]
        ms = [m for _, m in chosen] or [np.zeros((H, W), np.float32)]
        info = (f"{len(items)} elements found, keeping {len(chosen)}:\n" +
                "\n".join(f"{i + 1}. {lab}  ({int(m.sum())} px)" for i, (lab, m) in enumerate(items)))
        return (_to_mask(ms), "\n".join(l for l, _ in chosen), _to_image([el.labelled_overlay(img, items)]),
                _to_image([el.named_sheet(img, chosen)]), info)


# ---------------------------------------------------------------- model comparison
class CraftLabCompareSheet:
    """Lays up to 6 images side by side with labels, a 'grey pixels' cleanliness score and an optional note
    (e.g. Shape Trace stats). Every input is optional: a muted lane just shows an empty labelled cell."""

    N = 6

    @classmethod
    def INPUT_TYPES(cls):
        opt = {}
        for i in range(1, cls.N + 1):
            opt[f"image_{i}"] = ("IMAGE",)
        for i in range(1, cls.N + 1):
            opt[f"note_{i}"] = ("STRING", {"forceInput": True})
        return {"required": {
            "labels": ("STRING", {"multiline": True, "default": "image 1\nimage 2\nimage 3",
                                  "tooltip": "one label per line, in slot order"}),
            "slots": ("INT", {"default": 6, "min": 1, "max": cls.N,
                              "tooltip": "how many cells to draw (empty slots show as 'not run')"}),
            "columns": ("INT", {"default": 3, "min": 1, "max": 6}),
            "cell_px": ("INT", {"default": 512, "min": 128, "max": 2048, "step": 32}),
            "show_grey_score": ("BOOLEAN", {"default": True,
                                            "tooltip": "% of pixels that are neither black nor white (lower = cleaner)"}),
        }, "optional": opt}

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("sheet", "summary")
    FUNCTION = "run"
    CATEGORY = CAT

    def run(self, labels, slots, columns, cell_px, show_grey_score, **kw):
        from . import compare as cmp_
        labs = [l.strip() for l in str(labels).splitlines() if l.strip()]
        imgs, notes, summary = [], [], []
        for i in range(1, int(slots) + 1):
            t = kw.get(f"image_{i}")
            im = _imgs(t)[0] if t is not None else None
            note = kw.get(f"note_{i}") or ""
            imgs.append(im)
            notes.append(note)
            lab = labs[i - 1] if i - 1 < len(labs) else f"#{i}"
            if im is None:
                summary.append(f"{lab}: not run")
            else:
                bits = [f"grey {cmp_.grey_fraction(im) * 100:.1f}%"] if show_grey_score else []
                if note:
                    bits.append(cmp_.compact_stats(note))
                summary.append(f"{lab}: " + (" | ".join(bits) or "ok"))
        sheet = cmp_.compare_sheet(imgs, labs, notes, int(cell_px), int(columns), bool(show_grey_score))
        return (_to_image([sheet]), "\n".join(summary))


class CraftLabMatchReference:
    """Illustrator-style 'Match Reference Image' slider for any reference-editing model. Wire `photo_strength`
    into DualCFGGuider's cfg_conds (style 'nested', cond1 = with the photo, cond2 = the prompt without it):
    every step then blends the two, so 100 is a normal edit and lower values drift toward the prompt alone."""

    @classmethod
    def INPUT_TYPES(cls):
        from . import compare as cmp_
        return {"required": {
            "image": ("IMAGE",),
            "match_reference": ("INT", {"default": 60, "min": 0, "max": 100, "step": 1, "display": "slider",
                                        "tooltip": "100 = faithful copy of the photo's details; 0 = the photo "
                                                   "only sets the layout"}),
            "style": (list(cmp_.STYLE_PRESETS.keys()) + ["custom"],
                      {"default": "geometric shapes (Illustrator prompt)"}),
            "custom_prompt": ("STRING", {"multiline": True, "default": "",
                                         "tooltip": "used when style = custom; otherwise appended to the preset"}),
            "simplify_reference": ("BOOLEAN", {"default": False,
                                               "tooltip": "soften the photo the model sees as the slider goes "
                                                          "down, so it can't copy fine texture"}),
        }}

    RETURN_TYPES = ("IMAGE", "STRING", "FLOAT", "STRING")
    RETURN_NAMES = ("reference", "prompt", "photo_strength", "info")
    FUNCTION = "run"
    CATEGORY = CAT

    def run(self, image, match_reference, style, custom_prompt, simplify_reference):
        from . import compare as cmp_
        imgs = _imgs(image)
        if simplify_reference:
            imgs = [cmp_.simplify_reference(i, match_reference) for i in imgs]
        extra = str(custom_prompt or "").strip()
        if style == "custom":
            prompt = extra or cmp_.STYLE_PRESETS["faithful line art"]
        else:
            prompt = cmp_.STYLE_PRESETS[style] + (" " + extra if extra else "")
        w = cmp_.photo_strength(match_reference)
        info = (f"match {match_reference}: each step = prompt-only + {w:.2f} x (with-photo - prompt-only). "
                + ("A normal, faithful edit." if w >= 0.999 else
                   "Lower = looser; the prompt's style takes over.")
                + (" Reference softened." if simplify_reference and match_reference < 100 else ""))
        return (_to_image(imgs), prompt, w, info)


class CraftLabMatchMix:
    """Applies the Match Reference slider to one model: the conditioning that sees the photo drives the first
    part of sampling, the prompt-only conditioning the rest. No settings here - it follows the slider."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "photo_conditioning": ("CONDITIONING", {"tooltip": "the model's edit conditioning (with the photo)"}),
            "prompt_conditioning": ("CONDITIONING", {"tooltip": "the same prompt encoded WITHOUT the photo"}),
            "reference_until": ("FLOAT", {"forceInput": True,
                                          "tooltip": "from Match Reference - drag the slider there"}),
        }}

    RETURN_TYPES = ("CONDITIONING",)
    RETURN_NAMES = ("conditioning",)
    FUNCTION = "run"
    CATEGORY = CAT

    @staticmethod
    def _ranged(cond, start, end):
        # same keys ComfyUI's own ConditioningSetTimestepRange writes
        return [[t, {**d, "start_percent": float(start), "end_percent": float(end)}] for t, d in cond]

    def run(self, photo_conditioning, prompt_conditioning, reference_until):
        u = min(max(float(reference_until), 0.0), 1.0)
        if u >= 0.999:  # slider at 100: a plain edit, exactly as without this node
            return (photo_conditioning,)
        return (self._ranged(photo_conditioning, 0.0, u) + self._ranged(prompt_conditioning, u, 1.0),)


NODE_CLASS_MAPPINGS = {
    "CraftLabMatchMix": CraftLabMatchMix,
    "CraftLabMatchReference": CraftLabMatchReference,
    "CraftLabCompareSheet": CraftLabCompareSheet,
    "CraftLabAgentPrompt": CraftLabAgentPrompt,
    "CraftLabAgentParse": CraftLabAgentParse,
    "CraftLabResize": CraftLabResize,
    "CraftLabRemoveBackground": CraftLabRemoveBackground,
    "CraftLabLaserPrep": CraftLabLaserPrep,
    "CraftLabMaterialPreview": CraftLabMaterialPreview,
    "CraftLabVectorize": CraftLabVectorize,
    "CraftLabColorLayers": CraftLabColorLayers,
    "CraftLabVectorizeLayers": CraftLabVectorizeLayers,
    "CraftLabCutOutline": CraftLabCutOutline,
    "CraftLabDepthMap": CraftLabDepthMap,
    "CraftLabReliefPrep": CraftLabReliefPrep,
    "CraftLabSaveSVG": CraftLabSaveSVG,
    "CraftLabSaveSTL": CraftLabSaveSTL,
    "CraftLabCoinDesign": CraftLabCoinDesign,
    "CraftLabCoinExport": CraftLabCoinExport,
    "CraftLabCoinJig": CraftLabCoinJig,
    "CraftLabDepthFuse": CraftLabDepthFuse,
    "CraftLabDepthClean": CraftLabDepthClean,
    "CraftLabDepthPreview": CraftLabDepthPreview,
    "CraftLabSaveDepth": CraftLabSaveDepth,
    "CraftLabFitSquare": CraftLabFitSquare,
    "CraftLabMaskRefine": CraftLabMaskRefine,
    "CraftLabElementsPrep": CraftLabElementsPrep,
    "CraftLabElementsToSVG": CraftLabElementsToSVG,
    "CraftLabShapeTrace": CraftLabShapeTrace,
    "CraftLabElementBrief": CraftLabElementBrief,
    "CraftLabElementList": CraftLabElementList,
    "CraftLabElementsCollect": CraftLabElementsCollect,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "CraftLabMatchReference": "CraftLab ⇄ Match Reference (slider + style)",
    "CraftLabMatchMix": "CraftLab ⇄ Match Reference Mix (follows the slider)",
    "CraftLabCompareSheet": "CraftLab ⇄ Compare Sheet (side by side)",
    "CraftLabAgentPrompt": "CraftLab ① Agent Brief",
    "CraftLabAgentParse": "CraftLab ① Agent → Prompt & Size",
    "CraftLabResize": "CraftLab Resize to Megapixels",
    "CraftLabRemoveBackground": "CraftLab ③ Remove Background",
    "CraftLabLaserPrep": "CraftLab ④ Laser Prep (dither/threshold)",
    "CraftLabMaterialPreview": "CraftLab ④ Material Preview",
    "CraftLabVectorize": "CraftLab ⑤ Vectorize (cut/score)",
    "CraftLabColorLayers": "CraftLab ⑦ Colour Layers",
    "CraftLabVectorizeLayers": "CraftLab ⑦ Vectorize Colour Layers",
    "CraftLabCutOutline": "CraftLab ⑥ Print-then-Cut Outline",
    "CraftLabDepthMap": "CraftLab ⑧ Depth Map",
    "CraftLabReliefPrep": "CraftLab ⑧ Relief Prep",
    "CraftLabSaveSVG": "CraftLab Save SVG",
    "CraftLabSaveSTL": "CraftLab Save STL",
    "CraftLabCoinDesign": "CraftLab Coin ◉ Design",
    "CraftLabCoinExport": "CraftLab Coin ◉ Export (depth PNG + SVG)",
    "CraftLabCoinJig": "CraftLab Coin ◉ Jig + Batch Layout",
    "CraftLabDepthFuse": "CraftLab Depth ▦ Fuse (shape + detail)",
    "CraftLabDepthClean": "CraftLab Depth ▦ Clean",
    "CraftLabDepthPreview": "CraftLab Depth ▦ Preview (shaded + colour)",
    "CraftLabSaveDepth": "CraftLab Depth ▦ Save 16-bit PNG",
    "CraftLabFitSquare": "CraftLab Elements ◈ Fit to Square (for SAM2)",
    "CraftLabMaskRefine": "CraftLab Elements ◈ Refine Masks + Pick",
    "CraftLabElementsPrep": "CraftLab Elements ◈ Prep for Vector",
    "CraftLabElementsToSVG": "CraftLab Elements ◈ Trace + Save SVG",
    "CraftLabShapeTrace": "CraftLab ⬟ Shape Trace (Illustrator-style)",
    "CraftLabElementBrief": "CraftLab Elements ◈ Identify: Brief for the vision LLM",
    "CraftLabElementList": "CraftLab Elements ◈ Identify: Element List (runs once per element)",
    "CraftLabElementsCollect": "CraftLab Elements ◈ Collect + Label Elements",
}
