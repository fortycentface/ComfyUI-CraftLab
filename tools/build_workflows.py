"""
Generates the CraftLab ComfyUI workflows (UI format, version 0.4).

    python tools/build_workflows.py        # writes ../example_workflows/*.json

Core-node layouts mirror Comfy-Org's official MiniMax H3-Image templates
(image_minimax_h3_image_t2i.json / _edit.json). CraftLab node specs are read
straight from nodes.py so widget order can never drift.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import uuid
from collections import defaultdict, deque

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
OUT = os.path.join(PKG, "example_workflows")

# import the node pack as a package without ComfyUI
spec = importlib.util.spec_from_file_location("craftlab", os.path.join(PKG, "__init__.py"),
                                              submodule_search_locations=[PKG])
craftlab = importlib.util.module_from_spec(spec)
sys.modules["craftlab"] = craftlab
spec.loader.exec_module(craftlab)
MAPPINGS = craftlab.NODE_CLASS_MAPPINGS
TITLES = craftlab.NODE_DISPLAY_NAME_MAPPINGS

H3_UNET = "minimax_h3_image_pruned_int8_convrot.safetensors"
H3_TE = "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
H3_VAE = "minimax_h3_image_vae_fp16.safetensors"
PE_LLM = "qwen3.5_9b_w4a8_gptq.safetensors"

WIDGET_TYPES = {"INT", "FLOAT", "STRING", "BOOLEAN", "COMBO"}

# ---- core node specs: sockets (name, type, shape?), widgets (name, type), outputs (name, type)
CORE = {
    "UNETLoader": dict(sockets=[], widgets=[("unet_name", "COMBO"), ("weight_dtype", "COMBO")],
                       outputs=[("MODEL", "MODEL")]),
    "CLIPLoader": dict(sockets=[], widgets=[("clip_name", "COMBO"), ("type", "COMBO"), ("device", "COMBO")],
                       outputs=[("CLIP", "CLIP")]),
    "VAELoader": dict(sockets=[], widgets=[("vae_name", "COMBO")], outputs=[("VAE", "VAE")]),
    "MiniMaxH3ImageConditioning": dict(
        sockets=[("clip", "CLIP", None, "clip"), ("vae", "VAE", 7, "vae"), ("images.image_1", "IMAGE", 7, "image_1")],
        widgets=[("prompt", "STRING"), ("width", "INT"), ("height", "INT")],
        outputs=[("positive", "CONDITIONING"), ("LATENT", "LATENT")]),
    "ConditioningZeroOut": dict(sockets=[("conditioning", "CONDITIONING", None, "conditioning")], widgets=[],
                                outputs=[("CONDITIONING", "CONDITIONING")]),
    "KSampler": dict(
        sockets=[("model", "MODEL", None, "model"), ("positive", "CONDITIONING", None, "positive"),
                 ("negative", "CONDITIONING", None, "negative"), ("latent_image", "LATENT", None, "latent_image")],
        # 'control_after_generate' is the frontend's extra value after seed
        widgets=[("seed", "INT"), ("control_after_generate", "COMBO"), ("steps", "INT"), ("cfg", "FLOAT"),
                 ("sampler_name", "COMBO"), ("scheduler", "COMBO"), ("denoise", "FLOAT")],
        outputs=[("LATENT", "LATENT")]),
    "VAEDecode": dict(sockets=[("samples", "LATENT", None, "samples"), ("vae", "VAE", None, "vae")], widgets=[],
                      outputs=[("IMAGE", "IMAGE")]),
    "TextGenerateV2": dict(
        sockets=[("clip", "CLIP", None, "clip"), ("images.image1", "IMAGE", 7, "image1"),
                 ("videos.video1", "IMAGE", 7, "video1"), ("audios.audio1", "AUDIO", 7, "audio1"),
                 ("system_prompt", "STRING", 7, "system_prompt")],
        widgets=[("prompt", "STRING"), ("max_length", "INT"), ("sampling_mode", "COMBO"), ("temperature", "FLOAT"),
                 ("top_k", "INT"), ("top_p", "FLOAT"), ("min_p", "FLOAT"), ("repetition_penalty", "FLOAT"),
                 ("presence_penalty", "FLOAT"), ("seed", "INT"), ("thinking", "BOOLEAN"),
                 ("use_default_template", "BOOLEAN"), ("mtp", "COMBO")],
        outputs=[("generated_text", "STRING"), ("thinking", "STRING")]),
    "LoadImage": dict(sockets=[], widgets=[("image", "COMBO"), ("upload", "IMAGEUPLOAD")],
                      outputs=[("IMAGE", "IMAGE"), ("MASK", "MASK")]),
    "SaveImage": dict(sockets=[("images", "IMAGE", None, "images")], widgets=[("filename_prefix", "STRING")],
                      outputs=[]),
    "PreviewImage": dict(sockets=[("images", "IMAGE", None, "images")], widgets=[], outputs=[]),
    "PreviewAny": dict(sockets=[("source", "*", None, "source")], widgets=[], outputs=[]),
    "MaskToImage": dict(sockets=[("mask", "MASK", None, "mask")], widgets=[], outputs=[("IMAGE", "IMAGE")]),
    "MarkdownNote": dict(sockets=[], widgets=[("text", "STRING")], outputs=[]),
    # native Depth Anything 3 (ComfyUI core); layout mirrors Comfy-Org's
    # utility_depth_anything3_image_depth_estimation.json template
    "LoadDA3Model": dict(sockets=[], widgets=[("model_name", "COMBO"), ("weight_dtype", "COMBO")],
                         outputs=[("DA3_MODEL", "DA3_MODEL")]),
    "DA3Inference": dict(sockets=[("da3_model", "DA3_MODEL", None, "da3_model"), ("image", "IMAGE", None, "image")],
                         widgets=[("resolution", "INT"), ("resize_method", "COMBO"), ("mode", "COMBO")],
                         outputs=[("da3_geometry", "DA3_GEOMETRY")]),
    "DA3Render": dict(sockets=[("da3_geometry", "DA3_GEOMETRY", None, "da3_geometry")],
                      widgets=[("output", "COMBO"), ("output.normalization", "COMBO"),
                               ("output.apply_sky_clip", "BOOLEAN")],
                      outputs=[("IMAGE", "IMAGE")]),
    "ImageCompare": dict(sockets=[("image_a", "IMAGE", None, "image_a"), ("image_b", "IMAGE", None, "image_b")],
                         widgets=[], outputs=[]),
    # kijai/ComfyUI-segment-anything-2 + kijai/ComfyUI-KJNodes (layout from kijai's example workflows)
    "DownloadAndLoadSAM2Model": dict(sockets=[], widgets=[("model", "COMBO"), ("segmentor", "COMBO"),
                                                          ("device", "COMBO"), ("precision", "COMBO")],
                                     outputs=[("sam2_model", "SAM2MODEL")]),
    "Sam2Segmentation": dict(
        sockets=[("sam2_model", "SAM2MODEL", None, "sam2_model"), ("image", "IMAGE", None, "image"),
                 ("bboxes", "BBOX", 7, "bboxes")],
        widgets=[("keep_model_loaded", "BOOLEAN"), ("coordinates_positive", "STRING"),
                 ("coordinates_negative", "STRING"), ("individual_objects", "BOOLEAN")],
        outputs=[("mask", "MASK")]),
    "PointsEditor": dict(
        sockets=[("bg_image", "IMAGE", 7, "bg_image")],
        widgets=[("points_store", "STRING"), ("coordinates", "STRING"), ("neg_coordinates", "STRING"),
                 ("bbox_store", "STRING"), ("bboxes", "STRING"), ("bbox_format", "COMBO"), ("width", "INT"),
                 ("height", "INT"), ("normalize", "BOOLEAN"), ("_dom1", "X"), ("_dom2", "X"), ("_dom3", "X")],
        outputs=[("positive_coords", "STRING"), ("negative_coords", "STRING"), ("bbox", "BBOX"),
                 ("bbox_mask", "MASK"), ("cropped_image", "IMAGE")]),
    # native SAM 3.1 (layout from Comfy-Org's utility_image_segment_sam3.json)
    "CheckpointLoaderSimple": dict(sockets=[], widgets=[("ckpt_name", "COMBO")],
                                   outputs=[("MODEL", "MODEL"), ("CLIP", "CLIP"), ("VAE", "VAE")]),
    "CLIPTextEncode": dict(sockets=[("clip", "CLIP", None, "clip")], widgets=[("text", "STRING")],
                           outputs=[("CONDITIONING", "CONDITIONING")]),
    "SAM3_Detect": dict(
        sockets=[("model", "MODEL", None, "model"), ("image", "IMAGE", None, "image"),
                 ("conditioning", "CONDITIONING", 7, "conditioning"), ("bboxes", "BOUNDING_BOX", 7, "bboxes"),
                 ("positive_coords", "STRING", 7, "positive_coords"),
                 ("negative_coords", "STRING", 7, "negative_coords")],
        widgets=[("threshold", "FLOAT"), ("refine_iterations", "INT"), ("individual_masks", "BOOLEAN")],
        outputs=[("masks", "MASK"), ("bboxes", "BOUNDING_BOX")]),
}
CORE_DEFAULTS = {
    "UNETLoader": [H3_UNET, "default"],
    "VAELoader": [H3_VAE],
    "CLIPLoader": [H3_TE, "minimax", "default"],
    "MiniMaxH3ImageConditioning": ["", 2048, 2048],
    "KSampler": [42, "randomize", 6, 1, "euler", "simple", 1],
    # values copied from the official template (prompt, max_length 8192, sampling on, temp 1, top_k 20, ...)
    "TextGenerateV2": ["", 8192, "on", 1, 20, 0.95, 0, 1, 0, 0, True, True, "auto"],
    "LoadImage": ["your_photo.png", "image"],
    "SaveImage": ["craftlab/image"],
    "MarkdownNote": [""],
    "LoadDA3Model": ["depth_anything_3_mono_large.safetensors", "default"],
    "DA3Inference": [504, "upper_bound_resize", "mono"],
    "DA3Render": ["depth", "v2_style", False],
    "DownloadAndLoadSAM2Model": ["sam2_hiera_base_plus.safetensors", "single_image", "cuda", "bf16"],
    "Sam2Segmentation": [True, "", "", True],
    "PointsEditor": ['{"positive":[{"x":512,"y":512}],"negative":[{"x":8,"y":8}]}', '[{"x":512,"y":512}]',
                     '[{"x":8,"y":8}]', "[{}]", "[{}]", "xyxy", 1024, 1024, False, None, None, None],
    "CheckpointLoaderSimple": ["sam3.1_multiplex_fp16.safetensors"],
    "CLIPTextEncode": [""],
    "SAM3_Detect": [0.5, 2, True],
}
SAM3_URL = "https://huggingface.co/Comfy-Org/sam3.1/resolve/main/checkpoints/sam3.1_multiplex_fp16.safetensors"
DA3_URL = ("https://huggingface.co/Comfy-Org/Depth-Anything-3/resolve/main/geometry_estimation/"
           "depth_anything_3_mono_large.safetensors")


def craft_spec(cls):
    it = cls.INPUT_TYPES()
    sockets, widgets = [], []
    for sect in ("required", "optional"):
        for name, val in it.get(sect, {}).items():
            typ = val[0]
            opts = val[1] if len(val) > 1 else {}
            if isinstance(typ, list):
                default = opts.get("default", typ[0])
                widgets.append((name, "COMBO", default))
            elif typ in WIDGET_TYPES and not opts.get("forceInput"):
                widgets.append((name, typ, opts.get("default", "" if typ == "STRING" else 0)))
            else:
                sockets.append((name, typ, 7 if sect == "optional" else None, name))
    outputs = list(zip(cls.RETURN_NAMES if hasattr(cls, "RETURN_NAMES") else cls.RETURN_TYPES, cls.RETURN_TYPES))
    return dict(sockets=sockets, widgets=[(n, t) for n, t, _ in widgets], outputs=outputs,
                defaults=[d for _, _, d in widgets])


class Graph:
    def __init__(self):
        self.nodes, self.links, self.groups = {}, [], []
        self.nid = 0
        self.lid = 0

    def add(self, typ, pos, title=None, size=None, **widget_overrides):
        self.nid += 1
        if typ in CORE:
            sp = dict(CORE[typ])
            defaults = list(CORE_DEFAULTS.get(typ, [None] * len(sp["widgets"])))
        else:
            sp = craft_spec(MAPPINGS[typ])
            defaults = list(sp["defaults"])
            title = title or TITLES.get(typ)
        names = [w[0] for w in sp["widgets"]]
        vals = defaults
        for k, v in widget_overrides.items():
            if k not in names:
                raise KeyError(f"{typ} has no widget {k}; has {names}")
            vals[names.index(k)] = v
        if None in vals and typ != "PointsEditor":
            raise ValueError(f"{typ}: missing widget values {list(zip(names, vals))}")
        n_rows = len(sp["sockets"]) + len(sp["widgets"]) + len(sp["outputs"])
        node = {
            "id": self.nid, "type": typ, "pos": list(pos),
            "size": list(size or [340, max(60, 26 * n_rows + 40)]),
            "flags": {}, "order": 0, "mode": 0,
            "inputs": [], "outputs": [],
            "properties": {"Node name for S&R": typ},
            "widgets_values": vals,
            "_spec": sp,
        }
        if title:
            node["title"] = title
        for sname, stype, shape, lname in sp["sockets"]:
            inp = {"localized_name": lname, "name": sname, "type": stype, "link": None}
            if shape is not None:
                inp["shape"] = shape
            node["inputs"].append(inp)
        for oname, otype in sp["outputs"]:
            node["outputs"].append({"localized_name": oname, "name": oname, "type": otype, "links": []})
        self.nodes[self.nid] = node
        return self.nid

    def link(self, src, out_name, dst, in_name):
        s, d = self.nodes[src], self.nodes[dst]
        oi = next(i for i, o in enumerate(s["outputs"]) if o["name"] == out_name)
        otype = s["outputs"][oi]["type"]
        idx = next((i for i, x in enumerate(d["inputs"]) if x["name"] == in_name), None)
        if idx is None:  # linking into a widget -> add a widget-input socket
            wnames = [w[0] for w in d["_spec"]["widgets"]]
            if in_name not in wnames:
                raise KeyError(f"{d['type']} has no input {in_name}")
            wtype = dict(d["_spec"]["widgets"])[in_name]
            d["inputs"].append({"localized_name": in_name, "name": in_name, "type": wtype,
                                "widget": {"name": in_name}, "link": None})
            idx = len(d["inputs"]) - 1
        it = d["inputs"][idx]
        if it["link"] is not None:
            raise ValueError(f"input {in_name} of {d['type']} already linked")
        if it["type"] not in ("*", otype) and not (it["type"] == "COMBO" and otype == "COMBO"):
            raise TypeError(f"type mismatch {s['type']}.{out_name}({otype}) -> {d['type']}.{in_name}({it['type']})")
        self.lid += 1
        it["link"] = self.lid
        s["outputs"][oi]["links"].append(self.lid)
        self.links.append([self.lid, src, oi, dst, idx, otype])
        return self.lid

    def group(self, title, ids, color="#3f789e", pad=40):
        xs = [self.nodes[i]["pos"][0] for i in ids]
        ys = [self.nodes[i]["pos"][1] for i in ids]
        x2 = [self.nodes[i]["pos"][0] + self.nodes[i]["size"][0] for i in ids]
        y2 = [self.nodes[i]["pos"][1] + self.nodes[i]["size"][1] for i in ids]
        self.groups.append({"id": len(self.groups) + 1, "title": title,
                            "bounding": [min(xs) - pad, min(ys) - pad - 40, max(x2) - min(xs) + 2 * pad,
                                         max(y2) - min(ys) + 2 * pad + 40],
                            "color": color, "font_size": 24, "flags": {}})

    def to_json(self):
        # topological execution order
        indeg = defaultdict(int)
        adj = defaultdict(list)
        for _, s, _, d, _, _ in self.links:
            adj[s].append(d)
            indeg[d] += 1
        q = deque(sorted(i for i in self.nodes if indeg[i] == 0))
        order = 0
        while q:
            i = q.popleft()
            self.nodes[i]["order"] = order
            order += 1
            for j in adj[i]:
                indeg[j] -= 1
                if indeg[j] == 0:
                    q.append(j)
        if order != len(self.nodes):
            raise RuntimeError("cycle in graph")
        nodes = []
        for n in self.nodes.values():
            n = {k: v for k, v in n.items() if k != "_spec"}
            for o in n["outputs"]:
                if not o["links"]:
                    o["links"] = None
            nodes.append(n)
        return {"id": str(uuid.uuid4()), "revision": 0, "last_node_id": self.nid, "last_link_id": self.lid,
                "nodes": nodes, "links": self.links, "groups": self.groups, "config": {},
                "extra": {"ds": {"scale": 0.45, "offset": [200, 300]}}, "version": 0.4}


# ------------------------------------------------------------------ sections
def add_agent(g, x, y, mode, idea, process="engrave_lineart", **parse_kw):
    ap = g.add("CraftLabAgentPrompt", (x, y), size=[380, 300], idea=idea, process=process, mode=mode)
    pe = g.add("CLIPLoader", (x, y + 360), title="Load local LLM (craft agent)", size=[380, 130],
               clip_name=PE_LLM)
    tg = g.add("TextGenerateV2", (x + 430, y), title="Craft agent (local Qwen) - collapsed, click the dot to expand",
               size=[380, 130])
    g.nodes[tg]["flags"] = {"collapsed": True}  # its live text output grows the node; keep it folded
    th = g.add("PreviewAny", (x + 430, y + 180), title="Agent thinking (scroll)", size=[380, 300])
    ps = g.add("CraftLabAgentParse", (x + 860, y), size=[360, 200], **parse_kw)
    pv = g.add("PreviewAny", (x + 860, y + 260), title="Final prompt", size=[360, 220])
    tp = g.add("PreviewAny", (x + 860, y + 530), title="Agent production tips", size=[360, 120])
    g.link(pe, "CLIP", tg, "clip")
    g.link(ap, "system_prompt", tg, "system_prompt")
    g.link(ap, "task_prompt", tg, "prompt")
    g.link(ap, "brief", ps, "brief")
    g.link(tg, "generated_text", ps, "agent_output")
    g.link(tg, "thinking", th, "source")
    g.link(ps, "prompt", pv, "source")
    g.link(ps, "tips", tp, "source")
    g.group("① Describe it - local craft agent", [ap, pe, tg, th, ps, pv, tp], "#8A8")
    return ps


def add_generate(g, x, y, parse_id, image_in=None):
    un = g.add("UNETLoader", (x, y), size=[360, 110])
    te = g.add("CLIPLoader", (x, y + 150), title="Load H3 text encoder (Qwen3-VL)", size=[360, 130])
    va = g.add("VAELoader", (x, y + 320), size=[360, 80])
    cond = g.add("MiniMaxH3ImageConditioning", (x + 410, y), title="MiniMax H3-Image Conditioning", size=[360, 230])
    if image_in is not None:
        g.nodes[cond]["widgets_values"] = ["", 0, 0]
    zo = g.add("ConditioningZeroOut", (x + 410, y + 290), size=[360, 60])
    ks = g.add("KSampler", (x + 820, y), size=[340, 320])
    dec = g.add("VAEDecode", (x + 820, y + 370), size=[340, 60])
    sv = g.add("SaveImage", (x + 1210, y), size=[420, 460], filename_prefix="craftlab/01_generated")
    g.link(te, "CLIP", cond, "clip")
    g.link(va, "VAE", cond, "vae")
    if image_in is not None:
        g.link(image_in, "IMAGE", cond, "images.image_1")
    g.link(parse_id, "prompt", cond, "prompt")
    if image_in is None:
        g.link(parse_id, "width", cond, "width")
        g.link(parse_id, "height", cond, "height")
    g.link(cond, "positive", zo, "conditioning")
    g.link(un, "MODEL", ks, "model")
    g.link(cond, "positive", ks, "positive")
    g.link(zo, "CONDITIONING", ks, "negative")
    g.link(cond, "LATENT", ks, "latent_image")
    g.link(ks, "LATENT", dec, "samples")
    g.link(va, "VAE", dec, "vae")
    g.link(dec, "IMAGE", sv, "images")
    g.group("② Generate - MiniMax H3-Image (6 steps, cfg 1, euler/simple)", [un, te, va, cond, zo, ks, dec, sv],
            "#a1309b")
    return dec


def add_downstream(g, x, y, img_src, img_out="IMAGE"):
    """Groups ③-⑧: isolate, engrave, vector, sticker, colour layers, relief."""
    bg = g.add("CraftLabRemoveBackground", (x, y), size=[360, 260])
    mi = g.add("MaskToImage", (x, y + 320), size=[360, 60])
    mp = g.add("PreviewImage", (x, y + 440), title="Subject mask", size=[360, 300])
    g.link(img_src, img_out, bg, "image")
    g.link(bg, "mask", mi, "mask")
    g.link(mi, "IMAGE", mp, "images")
    g.group("③ Isolate subject", [bg, mi, mp], "#444")

    ex = x + 540
    lp = g.add("CraftLabLaserPrep", (ex, y), size=[360, 330])
    se = g.add("SaveImage", (ex + 400, y), size=[380, 400], filename_prefix="craftlab/02_engrave")
    mt = g.add("CraftLabMaterialPreview", (ex, y + 390), size=[360, 90])
    mpv = g.add("PreviewImage", (ex + 400, y + 460), title="Production preview", size=[380, 340])
    g.link(bg, "image_on_white", lp, "image")
    g.link(bg, "mask", lp, "mask")
    g.link(lp, "engrave_image", se, "images")
    g.link(lp, "engrave_image", mt, "engrave_image")
    g.link(mt, "preview", mpv, "images")
    g.group("④ Engrave - laser prep + material preview", [lp, se, mt, mpv], "#b06634")

    vx = ex + 880
    vz = g.add("CraftLabVectorize", (vx, y), size=[360, 330])
    vs = g.add("CraftLabSaveSVG", (vx, y + 390), size=[360, 90], filename_prefix="craftlab/03_vector")
    vp = g.add("PreviewImage", (vx + 400, y), title="Traced shapes", size=[360, 360])
    g.link(bg, "image_on_white", vz, "image")
    g.link(bg, "mask", vz, "mask")
    g.link(vz, "svg", vs, "svg")
    g.link(vz, "traced_preview", vp, "images")
    g.group("⑤ Cut / score - vectorize to SVG (mm, kerf)", [vz, vs, vp], "#335")

    y2 = y + 1000
    co = g.add("CraftLabCutOutline", (x, y2), size=[360, 230])
    cp = g.add("SaveImage", (x + 400, y2), title="Print file", size=[360, 360],
               filename_prefix="craftlab/04_sticker_print")
    cs = g.add("CraftLabSaveSVG", (x, y2 + 290), size=[360, 90], filename_prefix="craftlab/04_sticker_cutline")
    cv_ = g.add("PreviewImage", (x + 400, y2 + 410), title="Cut line preview", size=[360, 340])
    g.link(bg, "image_on_white", co, "image")
    g.link(bg, "mask", co, "mask")
    g.link(co, "print_image", cp, "images")
    g.link(co, "cutline_svg", cs, "svg")
    g.link(co, "preview", cv_, "images")
    g.group("⑥ Sticker / print-then-cut", [co, cp, cs, cv_], "#a88")

    lx = x + 880
    cl = g.add("CraftLabColorLayers", (lx, y2), size=[360, 230])
    lv = g.add("CraftLabVectorizeLayers", (lx, y2 + 290), size=[360, 110])
    ls = g.add("CraftLabSaveSVG", (lx, y2 + 460), size=[360, 90], filename_prefix="craftlab/05_color_layers")
    lpv = g.add("PreviewImage", (lx + 400, y2), title="Posterized layers", size=[360, 360])
    lpal = g.add("PreviewAny", (lx + 400, y2 + 420), title="Palette", size=[360, 100])
    g.link(bg, "image_on_white", cl, "image")
    g.link(bg, "mask", cl, "mask")
    g.link(cl, "layers", lv, "layers")
    g.link(lv, "svg", ls, "svg")
    g.link(cl, "posterized", lpv, "images")
    g.link(cl, "palette", lpal, "source")
    g.group("⑦ Colour layers - print / layered cut", [cl, lv, ls, lpv, lpal], "#2a6")

    rx = x + 1760
    dm = g.add("CraftLabDepthMap", (rx, y2), size=[360, 110])
    rp = g.add("CraftLabReliefPrep", (rx, y2 + 170), size=[360, 300])
    rs = g.add("SaveImage", (rx + 400, y2), title="Relief height-map", size=[360, 360],
               filename_prefix="craftlab/06_relief")
    st = g.add("CraftLabSaveSTL", (rx + 400, y2 + 420), size=[360, 200])
    g.link(img_src, img_out, dm, "image")
    g.link(dm, "depth", rp, "depth")
    g.link(bg, "mask", rp, "mask")
    g.link(img_src, img_out, rp, "detail_image")
    g.link(rp, "heightmap", rs, "images")
    g.link(rp, "heightmap", st, "heightmap")
    g.group("⑧ Relief / 3D - depth -> height-map + STL", [dm, rp, rs, st], "#456")


NOTE_T2I = """# CraftLab - text to craft (local Atomm-style pipeline)

**Type an idea in ① (Agent Brief), pick a process + material, Queue.**

1. **Agent**: a local Qwen 3.5 9B rewrites your idea into a manufacturing-aware brief
   (white background, line weight, connectivity, contrast...) and picks an aspect ratio.
   Turn `use_agent` off in *Agent → Prompt & Size* to use the built-in rules instead (no LLM, less VRAM).
2. **Generate**: MiniMax H3-Image, 6 steps / cfg 1 (distilled; no negative prompt). 4 MP default, up to ~16 MP.
3. **Isolate** subject with BiRefNet (or flood-fill: no AI).
4-8. Engrave dither, cut SVG (mm + kerf), sticker cut line, colour layers SVG, relief height-map + STL.

Everything you don't need: select the group and press **Ctrl+B** (bypass).
Output files land in `ComfyUI/output/craftlab/`.
"""

NOTE_EDIT = """# CraftLab - photo to craft

Load a photo, choose a process (e.g. `engrave_lineart` turns a pet photo into clean line art).
The photo is wired into **Picture 1** of MiniMax H3-Image; output size follows the photo
(resized to 4 MP by *Resize to Megapixels*). The agent writes the edit instruction; with
`use_agent` off the rule-based instruction is used. Downstream groups are the same as text-to-craft.
"""

NOTE_CV = """# CraftLab - CV only (no generation)

Bring your own image/photo. Runs only background removal, dithering, tracing, offsets,
colour quantisation and depth (no H3, no LLM) - good for testing the pack or low-VRAM machines.
"""


def build_t2i():
    g = Graph()
    g.add("MarkdownNote", (-620, 0), size=[460, 560], text=NOTE_T2I)
    ps = add_agent(g, 0, 0, "generate", "a fox curled up asleep under a crescent moon, folk-art style")
    dec = add_generate(g, 0, 800, ps)
    add_downstream(g, 0, 1500, dec)
    return g


def build_edit():
    g = Graph()
    g.add("MarkdownNote", (-620, 0), size=[460, 400], text=NOTE_EDIT)
    li = g.add("LoadImage", (-620, 460), size=[460, 480])
    rz = g.add("CraftLabResize", (-620, 1000), size=[460, 110], megapixels=4.0)
    g.link(li, "IMAGE", rz, "image")
    g.group("Your photo", [li, rz], "#666")
    ps = add_agent(g, 0, 0, "edit", "keep the expression, simplify the fur into bold flowing lines")
    dec = add_generate(g, 0, 800, ps, image_in=rz)
    add_downstream(g, 0, 1500, dec)
    return g


def build_cv():
    g = Graph()
    g.add("MarkdownNote", (-620, 0), size=[460, 300], text=NOTE_CV)
    li = g.add("LoadImage", (-620, 360), size=[460, 480])
    rz = g.add("CraftLabResize", (-620, 900), size=[460, 110], megapixels=4.0)
    g.link(li, "IMAGE", rz, "image")
    g.group("Input image", [li, rz], "#666")
    add_downstream(g, 0, 60, rz)
    return g


# ------------------------------------------------------------------ challenge coins
NOTE_COIN = """# CraftLab - challenge coin generator

**Front**: the agent + MiniMax H3-Image draw the centre emblem (no text, white background),
BiRefNet isolates it, *Coin Design* builds the face: rim beads/rope, arc lettering, stars,
enamel wells / patina field / 3D relief, and a shaded preview.
**Back**: same coin with centre text (PRESENTED TO ...). Keep `diameter_mm`, rim and band equal on both.

Files (ComfyUI/output/craftlab/):
- `*_depth.png`: true-size grayscale (DPI embedded), black = deepest. Use for 3D/relief engraving,
  or the SVG's `engrave_stepN` layers as stacked fills (2.5D).
- `*_info.txt`: style, depth and the enamel colour list (`*_enamel_guide` image = colour-by-number).
- `*_JIG_diode_cut.svg`: cut on the 40 W diode from ply as thick as the coin; glue on a plain base.
- `*_batch_engrave.png`: every coin position on one sheet, aligned to the jig's top-left corner.

Styles: **enamel** (wells + 0.3 mm walls, fill with enamel paint or tinted resin, sand flush),
**patina** (blacken the recesses, polish the high points), **relief** (needs the depth map).
"""


def add_coin_side(g, x, y, side, art=None, mask=None, depth=None, save_jig=True, **design_kw):
    cd = g.add("CraftLabCoinDesign", (x, y), title=f"Coin Design - {side}", size=[380, 1000], **design_kw)
    if art:
        g.link(art[0], art[1], cd, "art")
    if mask:
        g.link(mask[0], mask[1], cd, "art_mask")
    if depth:
        g.link(depth[0], depth[1], cd, "relief_depth")
    pv = g.add("SaveImage", (x + 430, y), title=f"{side} preview", size=[420, 460],
               filename_prefix=f"craftlab/coin_{side}_preview")
    eg = g.add("PreviewImage", (x + 430, y + 520), title=f"{side} enamel colour-by-number", size=[420, 460])
    dp = g.add("PreviewImage", (x + 900, y), title=f"{side} depth map (black = deep)", size=[380, 420])
    pa = g.add("PreviewAny", (x + 900, y + 480), title=f"{side} info / enamel colours", size=[380, 160])
    ex = g.add("CraftLabCoinExport", (x + 900, y + 700), size=[380, 200],
               filename_prefix=f"craftlab/coin_{side}", svg_depth_steps=0)
    jg = g.add("CraftLabCoinJig", (x + 1330, y), size=[380, 330], filename_prefix=f"craftlab/coin_{side}_batch",
               save_jig_svg=save_jig)
    jp = g.add("PreviewImage", (x + 1330, y + 390), title="jig", size=[380, 380])
    bp = g.add("PreviewImage", (x + 1760, y), title=f"{side} batch engrave sheet", size=[380, 380])
    g.link(cd, "preview", pv, "images")
    g.link(cd, "enamel_guide", eg, "images")
    g.link(cd, "depth_map", dp, "images")
    g.link(cd, "palette", pa, "source")
    g.link(cd, "coin", ex, "coin")
    g.link(cd, "coin", jg, "coin")
    g.link(jg, "jig_preview", jp, "images")
    g.link(jg, "batch_preview", bp, "images")
    g.group(f"Coin {side}", [cd, pv, eg, dp, pa, ex, jg, jp, bp], "#b58b00" if side == "front" else "#7a6a3a")
    return cd


COIN_SHARED = dict(diameter_mm=44.45, rim_pattern="beaded", band_mm=6.0, metal="brass")


def build_coin_t2i():
    g = Graph()
    g.add("MarkdownNote", (-620, 0), size=[460, 760], text=NOTE_COIN)
    ps = add_agent(g, 0, 0, "generate",
                   "a bald eagle head in profile over a pine tree and a small Christmas star, heraldic emblem",
                   process="coin_enamel", aspect="1:1", megapixels=2.0)
    dec = add_generate(g, 0, 800, ps)
    bg = g.add("CraftLabRemoveBackground", (-620, 1600), size=[420, 260])
    dm = g.add("CraftLabDepthMap", (-620, 1920), size=[420, 110])
    g.link(dec, "IMAGE", bg, "image")
    g.link(dec, "IMAGE", dm, "image")
    g.group("Isolate emblem + depth (depth only runs for style=relief)", [bg, dm], "#444")
    add_coin_side(g, 0, 1600, "front", art=(bg, "image_on_white"), mask=(bg, "mask"), depth=(dm, "depth"),
                  top_text="THE SMITH FAMILY CREW", bottom_text="CHRISTMAS 2026", **COIN_SHARED)
    add_coin_side(g, 0, 2760, "back", save_jig=False, top_text="THE SMITH FAMILY CREW",
                  bottom_text="EST. 2010", center_text="PRESENTED TO\nJAKE\nFOR COURAGE\n& KINDNESS",
                  style="patina", **COIN_SHARED)
    return g


def build_coin_logo():
    g = Graph()
    g.add("MarkdownNote", (-620, -800), size=[460, 760], text=NOTE_COIN.replace(
        "the agent + MiniMax H3-Image draw the centre emblem (no text, white background)",
        "load your own logo / emblem (no AI generation in this version)"))
    li = g.add("LoadImage", (-620, 40), size=[420, 460])
    rz = g.add("CraftLabResize", (-620, 560), size=[420, 110], megapixels=2.0)
    bg = g.add("CraftLabRemoveBackground", (-620, 730), size=[420, 260])
    dm = g.add("CraftLabDepthMap", (-620, 1050), size=[420, 110])
    g.link(li, "IMAGE", rz, "image")
    g.link(rz, "IMAGE", bg, "image")
    g.link(rz, "IMAGE", dm, "image")
    g.group("Your emblem", [li, rz, bg, dm], "#666")
    add_coin_side(g, 0, 40, "front", art=(bg, "image_on_white"), mask=(bg, "mask"), depth=(dm, "depth"),
                  top_text="THE SMITH FAMILY CREW", bottom_text="CHRISTMAS 2026", **COIN_SHARED)
    add_coin_side(g, 0, 1200, "back", save_jig=False, top_text="THE SMITH FAMILY CREW", bottom_text="EST. 2010",
                  center_text="PRESENTED TO\nJAKE\nFOR COURAGE\n& KINDNESS", style="patina", **COIN_SHARED)
    return g


# ------------------------------------------------------------------ clean depth maps
NOTE_DEPTH = """# CraftLab - clean depth maps

1. **Isolate**: BiRefNet finds the subject. For whole scenes (landscapes, rooms) set `method = none`.
2. **Depth Anything 3** (built into ComfyUI) runs twice: at 504 px for stable overall shape and at 1512 px
   for fine detail. *Fuse* keeps the shape of the first and the detail of the second.
3. **Clean**: makes the subject the white/near side, removes speckles, snaps depth edges to the photo
   (guided filter), optionally flattens tilt and compresses depth for a bas-relief look,
   and flattens or bevels the background.
4. **Check + save**: shaded clay preview (the honest test), false colour, side-by-side slider,
   **16-bit PNG** (white = near/high, black = deepest). STL save is bypassed: select it and press Ctrl+B.

Model: `depth_anything_3_mono_large.safetensors` in `models/geometry_estimation/` (Apache-2.0).
ComfyUI offers to download it when you open this workflow.

Relief tips: `relief_compress` 0.3-0.6 + `detail_boost` 1.2-1.8 = classic bas-relief.
`background = fade` + `falloff_px` gives a bevel instead of a cliff around the subject.
"""

H3_RELIEF_PROMPT = ("Transform Picture 1 into a grayscale depth map for a carved bas-relief of the main subject: "
                    "nearest surfaces pure white, farthest surfaces of the subject dark grey, background pure black, "
                    "smooth continuous shading that follows the 3D form, crisp outlines, keep every detail of the "
                    "subject's shape, no lighting, no shadows, no highlights, no surface texture, no colour, no text, "
                    "same framing as Picture 1.")


def add_depth_pipeline(g, x, y, img_src, img_out="IMAGE", painted=None, prefix="craftlab/depth"):
    """Isolate -> DA3 x2 -> fuse (-> fuse painted detail) -> clean -> previews + 16-bit save."""
    bg = g.add("CraftLabRemoveBackground", (x, y), size=[380, 260])
    mi = g.add("MaskToImage", (x, y + 320), size=[380, 60])
    mp = g.add("PreviewImage", (x, y + 440), title="Subject mask", size=[380, 340])
    g.link(img_src, img_out, bg, "image")
    g.link(bg, "mask", mi, "mask")
    g.link(mi, "IMAGE", mp, "images")
    g.group("1 Isolate subject (method = none for whole scenes)", [bg, mi, mp], "#444")

    dx = x + 480
    lm = g.add("LoadDA3Model", (dx, y), size=[380, 110])
    g.nodes[lm]["properties"]["models"] = [{"name": "depth_anything_3_mono_large.safetensors", "url": DA3_URL,
                                             "directory": "geometry_estimation"}]
    i_lo = g.add("DA3Inference", (dx, y + 170), title="DA3 @ 504 px (shape)", size=[380, 150])
    r_lo = g.add("DA3Render", (dx, y + 380), title="Render depth (shape)", size=[380, 130])
    i_hi = g.add("DA3Inference", (dx + 430, y + 170), title="DA3 @ 1512 px (detail)", size=[380, 150],
                 resolution=1512)
    r_hi = g.add("DA3Render", (dx + 430, y + 380), title="Render depth (detail)", size=[380, 130])
    for i_, r_ in ((i_lo, r_lo), (i_hi, r_hi)):
        g.link(lm, "DA3_MODEL", i_, "da3_model")
        g.link(img_src, img_out, i_, "image")
        g.link(i_, "da3_geometry", r_, "da3_geometry")
    raw = g.add("PreviewImage", (dx + 430, y + 570), title="Raw DA3 detail (before cleanup)", size=[380, 340])
    g.link(r_hi, "IMAGE", raw, "images")
    g.group("2 Depth Anything 3 - two resolutions", [lm, i_lo, r_lo, i_hi, r_hi, raw], "#3b5b8a")

    fx = dx + 910
    fu = g.add("CraftLabDepthFuse", (fx, y), size=[380, 230])
    g.link(r_lo, "IMAGE", fu, "base")
    g.link(r_hi, "IMAGE", fu, "detail")
    g.link(bg, "mask", fu, "mask")
    last = fu
    members = [fu]
    if painted is not None:
        fp = g.add("CraftLabDepthFuse", (fx, y + 290), title="Fuse H3-painted relief detail", size=[380, 230],
                   detail_sigma_pct=2.0, detail_strength=1.0)
        g.link(fu, "depth", fp, "base")
        g.link(painted[0], painted[1], fp, "detail")
        g.link(bg, "mask", fp, "mask")
        last = fp
        members.append(fp)
    cy = y + (580 if painted is not None else 290)
    cl = g.add("CraftLabDepthClean", (fx, cy), size=[380, 480], background="fade", falloff_px=12)
    g.link(last, "depth", cl, "depth")
    g.link(img_src, img_out, cl, "guide")
    g.link(bg, "mask", cl, "mask")
    members.append(cl)
    g.group("3 Fuse + clean", members, "#2a6")

    px = fx + 480
    pv = g.add("CraftLabDepthPreview", (px, y), size=[380, 130])
    sh = g.add("PreviewImage", (px, y + 190), title="Shaded clay preview", size=[420, 420])
    co = g.add("PreviewImage", (px + 470, y + 190), title="False colour", size=[380, 420])
    cmp_ = g.add("ImageCompare", (px + 470, y + 680), title="Photo vs depth (drag the slider)", size=[380, 420])
    sv = g.add("CraftLabSaveDepth", (px, y + 680), size=[420, 200], filename_prefix=prefix)
    stl = g.add("CraftLabSaveSTL", (px, y + 940), title="Save STL (bypassed - Ctrl+B to enable)",
                size=[420, 230], filename_prefix=prefix + "_mesh")
    g.nodes[stl]["mode"] = 4
    g.link(cl, "depth", pv, "depth")
    g.link(pv, "shaded", sh, "images")
    g.link(pv, "colorized", co, "images")
    g.link(img_src, img_out, cmp_, "image_a")
    g.link(cl, "depth", cmp_, "image_b")
    g.link(cl, "depth", sv, "depth")
    g.link(cl, "depth", stl, "heightmap")
    g.group("4 Check + save (16-bit PNG, STL)", [pv, sh, co, cmp_, sv, stl], "#456")


def build_depth_image():
    g = Graph()
    g.add("MarkdownNote", (-620, -40), size=[460, 820], text=NOTE_DEPTH)
    li = g.add("LoadImage", (-620, 840), size=[460, 480])
    rz = g.add("CraftLabResize", (-620, 1380), size=[460, 110], megapixels=4.0)
    g.link(li, "IMAGE", rz, "image")
    g.group("Your image", [li, rz], "#666")
    add_depth_pipeline(g, 0, 0, rz, prefix="craftlab/depth_image")
    return g


def build_depth_text():
    g = Graph()
    g.add("MarkdownNote", (-620, 0), size=[460, 820], text=NOTE_DEPTH.replace(
        "1. **Isolate**", "0. **Generate**: the agent (process `depth_subject`) asks H3-Image for a matte "
        "clay-like sculpture on a plain background, which is what depth models read best.\n1. **Isolate**"))
    ps = add_agent(g, 0, 0, "generate", "a barn owl with spread wings perched on a pine branch",
                   process="depth_subject", megapixels=4.0)
    dec = add_generate(g, 0, 800, ps)
    add_depth_pipeline(g, 0, 1500, dec, prefix="craftlab/depth_text")
    return g


def build_depth_bas_relief():
    g = Graph()
    g.add("MarkdownNote", (-620, -40), size=[460, 820], text=NOTE_DEPTH.replace(
        "3. **Clean**", "2b. **H3-Image paints a bas-relief height map** of your photo (edit mode). It is fused "
        "in as fine detail on top of the DA3 geometry: crisp, sculpted detail with correct overall shape. "
        "Edit the instruction in the H3 Conditioning node.\n3. **Clean**"))
    li = g.add("LoadImage", (-620, 840), size=[460, 480])
    rz = g.add("CraftLabResize", (-620, 1380), size=[460, 110], megapixels=2.0)
    g.link(li, "IMAGE", rz, "image")
    g.group("Your image", [li, rz], "#666")
    # H3-Image edit: photo -> painted relief height map
    x, y = 0, 0
    un = g.add("UNETLoader", (x, y), size=[360, 110])
    te = g.add("CLIPLoader", (x, y + 150), title="Load H3 text encoder (Qwen3-VL)", size=[360, 130])
    va = g.add("VAELoader", (x, y + 320), size=[360, 80])
    cond = g.add("MiniMaxH3ImageConditioning", (x + 410, y), title="H3: paint a bas-relief height map",
                 size=[400, 330])
    g.nodes[cond]["widgets_values"] = [H3_RELIEF_PROMPT, 0, 0]
    zo = g.add("ConditioningZeroOut", (x + 410, y + 390), size=[400, 60])
    ks = g.add("KSampler", (x + 860, y), size=[340, 320])
    dec = g.add("VAEDecode", (x + 860, y + 370), size=[340, 60])
    sv = g.add("SaveImage", (x + 1250, y), title="H3-painted relief", size=[400, 420],
               filename_prefix="craftlab/depth_h3_painted")
    g.link(te, "CLIP", cond, "clip")
    g.link(va, "VAE", cond, "vae")
    g.link(rz, "IMAGE", cond, "images.image_1")
    g.link(cond, "positive", zo, "conditioning")
    g.link(un, "MODEL", ks, "model")
    g.link(cond, "positive", ks, "positive")
    g.link(zo, "CONDITIONING", ks, "negative")
    g.link(cond, "LATENT", ks, "latent_image")
    g.link(ks, "LATENT", dec, "samples")
    g.link(va, "VAE", dec, "vae")
    g.link(dec, "IMAGE", sv, "images")
    g.group("H3-Image edit: photo -> painted bas-relief (output size follows the photo)",
            [un, te, va, cond, zo, ks, dec, sv], "#a1309b")
    add_depth_pipeline(g, 0, 700, rz, painted=(dec, "IMAGE"), prefix="craftlab/depth_bas_relief")
    return g


# ------------------------------------------------------------------ SAM2 / SAM3: elements -> vector
NOTE_SAM2 = """# CraftLab - pick elements with SAM2, get vector-ready files

**Needs two node packs** (install from Manager → Custom Nodes Manager, no Git URL needed):
`ComfyUI-segment-anything-2` and `ComfyUI-KJNodes` (both by kijai). SAM2 models download themselves.

**How to pick elements**
1. Load your image and press **Run** once. The image appears in the **Points Editor**.
2. In the Points Editor, put **one positive point on each element** you want (each point = one element),
   and negative points on things to exclude. The node shows its own controls/help.
3. Press **Run** again. *Refine Masks + Pick* shows every element **numbered**. To drop some,
   type e.g. `1,3,5-7` in its `keep` box and run again (SAM2 is cached, so this is quick).

**Then**: masks are mapped to full resolution, edges snapped to the photo, holes/islands cleaned.
*Prep for Vector* `mode`: `ink_lines` (dark lines inside each element), `silhouette` (outline = cut path)
or `posterize` (flat colours). *Trace + Save SVG* writes one layered SVG with every element in place,
plus one SVG and one clean PNG per element (`ComfyUI/output/craftlab/`). Set `width_mm` to the real width
of the whole image.

Better masks: choose a `sam2.1_hiera_large` model in the loader if your version lists it.
"""

NOTE_SAM3 = """# CraftLab - name the elements (SAM 3.1), get vector-ready files

**No extra node packs**: SAM 3.1 is built into ComfyUI. Model `sam3.1_multiplex_fp16.safetensors`
goes in `models/checkpoints/` (ComfyUI offers to download it).

**How to pick elements**: type what to extract in **Elements to find**, e.g. `owl`, `star`, `lettering`.
Every match becomes its own numbered element (`individual_masks` on). Want a second kind of thing?
Select the two **bypassed** nodes in "Second prompt (optional)", press **Ctrl+B**, and type it there.
Too many or too few matches: change `threshold` on SAM3 Detect. Then use `keep` (e.g. `1,3,5-7`) in
*Refine Masks + Pick* to choose from the numbered preview, and run again.

Prompts are short noun phrases (SAM3 reads up to ~32 tokens). Points also work: wire a JSON point list
like `[{"x":100,"y":200}]` into SAM3 Detect's positive_coords.

Then: full-res edge snapping and cleanup, *Prep for Vector* (`ink_lines` / `silhouette` / `posterize`),
and *Trace + Save SVG* (one layered SVG + one SVG and PNG per element). Set `width_mm` to the real width.
"""


def add_elements_tail(g, x, y, img_src, masks_src, pad_src=None, masks2_src=None):
    rf = g.add("CraftLabMaskRefine", (x, y), size=[400, 420])
    g.link(img_src, "IMAGE", rf, "image")
    g.link(masks_src[0], masks_src[1], rf, "masks")
    if pad_src:
        g.link(pad_src[0], pad_src[1], rf, "pad")
    if masks2_src:
        g.link(masks2_src[0], masks2_src[1], rf, "masks_2")
    nb = g.add("PreviewImage", (x + 450, y), title="Numbered elements (use 'keep' to choose)", size=[520, 460])
    inf = g.add("PreviewAny", (x, y + 480), title="Elements found", size=[400, 110])
    g.link(rf, "numbered_preview", nb, "images")
    g.link(rf, "info", inf, "source")
    g.group("Refine + choose elements", [rf, nb, inf], "#2a6")

    px = x + 1080
    pr = g.add("CraftLabElementsPrep", (px, y), size=[400, 380])
    cs = g.add("PreviewImage", (px + 450, y), title="Vector-ready elements", size=[460, 460])
    g.link(img_src, "IMAGE", pr, "image")
    g.link(rf, "masks", pr, "masks")
    g.link(pr, "contact_sheet", cs, "images")
    sv = g.add("CraftLabElementsToSVG", (px, y + 440), size=[400, 250])
    g.link(pr, "elements", sv, "elements")
    g.group("Prep for vector + trace (SVG per element + layered SVG)", [pr, cs, sv], "#335")


def build_sam2_elements():
    g = Graph()
    g.add("MarkdownNote", (-620, -40), size=[480, 820], text=NOTE_SAM2)
    li = g.add("LoadImage", (-620, 840), size=[480, 500])
    g.group("Your image", [li], "#666")
    fs = g.add("CraftLabFitSquare", (0, 0), size=[360, 90])
    pe = g.add("PointsEditor", (410, 0), title="Points Editor - one positive point per element",
               size=[700, 760])
    lm = g.add("DownloadAndLoadSAM2Model", (0, 150), size=[360, 170])
    sg = g.add("Sam2Segmentation", (1160, 0), size=[360, 200])
    mp = g.add("PreviewImage", (1160, 260), title="SAM2 masks (raw)", size=[360, 360])
    mi = g.add("MaskToImage", (1160, 680), size=[360, 60])
    g.link(li, "IMAGE", fs, "image")
    g.link(fs, "square_image", pe, "bg_image")
    g.link(lm, "sam2_model", sg, "sam2_model")
    g.link(fs, "square_image", sg, "image")
    g.link(pe, "positive_coords", sg, "coordinates_positive")
    g.link(pe, "negative_coords", sg, "coordinates_negative")
    g.link(sg, "mask", mi, "mask")
    g.link(mi, "IMAGE", mp, "images")
    g.group("Pick elements with SAM2 (Run once, click points, Run again)", [fs, pe, lm, sg, mp, mi], "#a1309b")
    add_elements_tail(g, 0, 920, li, (sg, "mask"), pad_src=(fs, "pad"))
    return g


def build_sam3_elements():
    g = Graph()
    g.add("MarkdownNote", (-620, -40), size=[480, 820], text=NOTE_SAM3)
    li = g.add("LoadImage", (-620, 840), size=[480, 500])
    g.group("Your image", [li], "#666")
    ck = g.add("CheckpointLoaderSimple", (0, 0), title="Load SAM 3.1", size=[380, 110])
    g.nodes[ck]["properties"]["models"] = [{"name": "sam3.1_multiplex_fp16.safetensors", "url": SAM3_URL,
                                             "directory": "checkpoints"}]
    te = g.add("CLIPTextEncode", (0, 170), title="Elements to find", size=[380, 160], text="star")
    d1 = g.add("SAM3_Detect", (430, 0), size=[380, 230])
    te2 = g.add("CLIPTextEncode", (0, 420), title="Second prompt (optional, bypassed)", size=[380, 160],
                text="moon")
    d2 = g.add("SAM3_Detect", (430, 420), title="SAM3 Detect - second prompt (bypassed)", size=[380, 230])
    for n_ in (te2, d2):
        g.nodes[n_]["mode"] = 4
    mi = g.add("MaskToImage", (860, 0), size=[340, 60])
    mp = g.add("PreviewImage", (860, 120), title="SAM3 masks (raw)", size=[340, 360])
    g.link(ck, "CLIP", te, "clip")
    g.link(ck, "CLIP", te2, "clip")
    for d_, t_ in ((d1, te), (d2, te2)):
        g.link(ck, "MODEL", d_, "model")
        g.link(li, "IMAGE", d_, "image")
        g.link(t_, "CONDITIONING", d_, "conditioning")
    g.link(d1, "masks", mi, "mask")
    g.link(mi, "IMAGE", mp, "images")
    g.group("Name the elements - SAM 3.1 (built in)", [ck, te, d1, te2, d2, mi, mp], "#a1309b")
    add_elements_tail(g, 0, 800, li, (d1, "masks"), masks2_src=(d2, "masks"))
    return g


# ------------------------------------------------------------------ Illustrator-style shape trace
NOTE_SHAPES = """# CraftLab - Shape Trace (like Illustrator's Image Trace "Shapes")

Load a logo, icon, sticker design or flat illustration and press Run. Both tracers run side by side:

- **Colour**: flat colours become layers (background ignored). `cutouts` = shapes butt together
  (best for layered laser cuts), `stacked` = shapes overlap with no hairline gaps (best for print).
- **Black & white**: everything darker than `threshold` becomes one ink layer (cut / engrave).

Each region is tested in order: **circle → ellipse → rectangle / rounded rectangle → straight polygon**.
If it fits within `tolerance_px`, the SVG gets a real `<circle>`, `<ellipse>`, `<rect rx>` or `<polygon>`
(editable live shapes in Illustrator / Inkscape). Anything else becomes smooth cubic Bezier curves with
few anchor points, with sharp corners kept sharp. Holes stay holes.

The **shape map** shows what was detected (red circle, orange ellipse, blue rect, teal rounded rect,
green polygon, grey curve, with dots marking the curve anchors). **Stats** counts shapes and anchors.

Tuning: more geometric → raise `tolerance_px` (2-3). Fewer anchors → raise `curve_error_px`.
Small or low-res images → `upscale` 2. Edges that should be straight → `snap_angle_deg` 3-5.
Photos: run Remove Background first, or use the SAM workflows to pick elements
(their Trace node also has `engine = shapes`).
"""


def build_shape_trace():
    g = Graph()
    g.add("MarkdownNote", (-620, -40), size=[480, 860], text=NOTE_SHAPES)
    li = g.add("LoadImage", (-620, 880), size=[480, 500])
    bg = g.add("CraftLabRemoveBackground", (-620, 1440), title="Optional: isolate subject (method none = off)",
               size=[480, 260], method="none")
    g.link(li, "IMAGE", bg, "image")
    g.group("Your image", [li, bg], "#666")
    rows = [("colour", 0, "craftlab/shapes_colour"), ("black_and_white", 1000, "craftlab/shapes_bw")]
    for mode, y, prefix in rows:
        st = g.add("CraftLabShapeTrace", (0, y), title=f"Shape Trace - {mode.replace('_', ' ')}",
                   size=[400, 640], mode=mode)
        sv = g.add("CraftLabSaveSVG", (0, y + 700), size=[400, 90], filename_prefix=prefix)
        pv = g.add("PreviewImage", (450, y), title=f"{mode.replace('_', ' ')} result", size=[520, 460])
        sm = g.add("PreviewImage", (1020, y), title="Shape map (what was detected)", size=[520, 460])
        ss = g.add("PreviewAny", (450, y + 520), title="Shapes + anchor count", size=[520, 120])
        g.link(bg, "image_on_white", st, "image")
        g.link(bg, "mask", st, "mask")
        g.link(st, "svg", sv, "svg")
        g.link(st, "preview", pv, "images")
        g.link(st, "shape_map", sm, "images")
        g.link(st, "stats", ss, "source")
        members = [st, sv, pv, sm, ss]
        if mode == "colour":
            cmp_ = g.add("ImageCompare", (1590, y), title="Original vs traced (drag the slider)", size=[460, 460])
            g.link(li, "IMAGE", cmp_, "image_a")
            g.link(st, "preview", cmp_, "image_b")
            members.append(cmp_)
        g.group(f"Shape Trace - {mode.replace('_', ' ')}", members, "#335" if mode == "colour" else "#444")
    return g


# ------------------------------------------------------------------ concept to vector (generative redraw + shape trace)
REDRAW_PROMPT = ("Redraw Picture 1 as clean black and white vector line art for laser engraving: only pure black and "
                 "pure white, no grey, no shading, no gradients, no texture, no metallic reflections. Keep every element "
                 "of the design in the same position and size: all lines, shapes, symbols, small details and text. "
                 "Crisp uniform line weights, perfectly round circles, straight lines kept straight, clean sharp edges, "
                 "solid black fills where the original has dark recessed areas, white where it has raised metal. "
                 "Flat graphic style, plain white background outside the design.")

NOTE_C2V = """# CraftLab - Concept to Vector (photo → clean line art → shape-traced SVG)

This works the way Illustrator's **Concept to Vector** does: first an AI *redraws* the image as clean flat art,
then the art is traced. Tracing a shaded photo directly can never be that clean; redrawing is what makes
crisp, constant-width lines, round circles and legible small text.

1. **Redraw** - MiniMax H3-Image (edit mode) turns your photo into pure black & white line art, same layout.
   Edit the instruction in the H3 node (e.g. "keep the lightning bolts solid white"). Output size follows the photo.
   Run 2-3 seeds and keep the best one: generative redraws vary.
2. **Shape Trace** - black & white, traced at 2x: real circles / rects / polygons + smooth Beziers,
   small text and grids preserved.
3. **For comparison** - the lower row traces the original photo directly (adaptive threshold, no AI).

4-6. **Every element separately** - Qwen 3.5 looks at your photo and lists its elements (eye, spear,
   satellites, orbit lines...), SAM 3.1 cuts each one out of the redraw (one pass per element), and each is
   shape-traced: `c2v_element_03_satellite_1.svg` etc., plus one layered SVG with all of them in place.
   Edit / add elements in *Element List* (`manual_elements`); drop some with `keep` in *Collect + Label*.

Files: `ComfyUI/output/craftlab/c2v_redraw_*.png` (the redraw) and `c2v_vector_*.svg`.
Set `width_mm` on the Shape Trace node to your real size.
"""


def build_concept_to_vector():
    g = Graph()
    g.add("MarkdownNote", (-620, -40), size=[480, 760], text=NOTE_C2V)
    li = g.add("LoadImage", (-620, 780), size=[480, 500])
    rz = g.add("CraftLabResize", (-620, 1340), size=[480, 110], megapixels=2.0)
    g.link(li, "IMAGE", rz, "image")
    g.group("Your image", [li, rz], "#666")
    x, y = 0, 0
    un = g.add("UNETLoader", (x, y), size=[360, 110])
    te = g.add("CLIPLoader", (x, y + 150), title="Load H3 text encoder (Qwen3-VL)", size=[360, 130])
    va = g.add("VAELoader", (x, y + 320), size=[360, 80])
    cond = g.add("MiniMaxH3ImageConditioning", (x + 410, y), title="H3: redraw as clean line art (edit me)",
                 size=[420, 360])
    g.nodes[cond]["widgets_values"] = [REDRAW_PROMPT, 0, 0]
    zo = g.add("ConditioningZeroOut", (x + 410, y + 420), size=[420, 60])
    ks = g.add("KSampler", (x + 880, y), size=[340, 320])
    dec = g.add("VAEDecode", (x + 880, y + 370), size=[340, 60])
    sv = g.add("SaveImage", (x + 1270, y), title="Redraw", size=[440, 460], filename_prefix="craftlab/c2v_redraw")
    g.link(te, "CLIP", cond, "clip")
    g.link(va, "VAE", cond, "vae")
    g.link(rz, "IMAGE", cond, "images.image_1")
    g.link(cond, "positive", zo, "conditioning")
    g.link(un, "MODEL", ks, "model")
    g.link(cond, "positive", ks, "positive")
    g.link(zo, "CONDITIONING", ks, "negative")
    g.link(cond, "LATENT", ks, "latent_image")
    g.link(ks, "LATENT", dec, "samples")
    g.link(va, "VAE", dec, "vae")
    g.link(dec, "IMAGE", sv, "images")
    g.group("1 Redraw with MiniMax H3-Image (like Concept to Vector)", [un, te, va, cond, zo, ks, dec, sv], "#a1309b")

    rows = [("redraw", dec, 640, dict(mode="black_and_white", bw_threshold_mode="global", upscale=2),
             "craftlab/c2v_vector", "2 Shape Trace the redraw (black & white, 2x)"),
            ("photo", rz, 1720, dict(mode="black_and_white", bw_threshold_mode="adaptive", threshold=0.4, upscale=2),
             "craftlab/c2v_direct", "3 For comparison: trace the photo directly (adaptive, no AI)")]
    for name, src, yy, kw, prefix, title in rows:
        st = g.add("CraftLabShapeTrace", (0, yy), size=[400, 760], **kw)
        ssv = g.add("CraftLabSaveSVG", (0, yy + 810), size=[400, 90], filename_prefix=prefix)
        pv = g.add("PreviewImage", (450, yy), title="Traced result", size=[460, 460])
        sm = g.add("PreviewImage", (960, yy), title="Shape map", size=[460, 460])
        ss = g.add("PreviewAny", (450, yy + 520), title="Shapes + anchors", size=[460, 120])
        cmp_ = g.add("ImageCompare", (1470, yy), title="Before vs traced (slider)", size=[440, 460])
        g.link(src, "IMAGE", st, "image")
        g.link(st, "svg", ssv, "svg")
        g.link(st, "preview", pv, "images")
        g.link(st, "shape_map", sm, "images")
        g.link(st, "stats", ss, "source")
        g.link(src, "IMAGE", cmp_, "image_a")
        g.link(st, "preview", cmp_, "image_b")
        g.group(title, [st, ssv, pv, sm, ss, cmp_], "#335" if name == "redraw" else "#444")
    # 4-6: identify each element in the photo, cut it out of the REDRAW, vectorise it separately
    add_identify_and_extract(g, 0, 2760, (rz, "IMAGE"), (dec, "IMAGE"), "craftlab/c2v_element")
    return g


# ------------------------------------------------------------------ identify + extract every element
def add_identify_and_extract(g, x, y, look_src, seg_src, prefix, prep_mode="ink_lines", hint=""):
    """Qwen 3.5 lists the elements -> SAM 3.1 runs once per element -> collect -> vector per element."""
    pe = g.add("CLIPLoader", (x, y + 200), title="Load Qwen 3.5 (vision LLM)", size=[380, 130], clip_name=PE_LLM)
    br = g.add("CraftLabElementBrief", (x, y), size=[380, 150], hint=hint)
    tg = g.add("TextGenerateV2", (x + 430, y), title="Qwen 3.5 looks at the image (collapsed)", size=[380, 130])
    g.nodes[tg]["flags"] = {"collapsed": True}
    lst = g.add("CraftLabElementList", (x + 430, y + 180), size=[380, 260])
    sm = g.add("PreviewAny", (x + 860, y), title="Elements found (edit via manual_elements)", size=[420, 330])
    g.link(pe, "CLIP", tg, "clip")
    g.link(look_src[0], look_src[1], tg, "images.image1")
    g.link(br, "system_prompt", tg, "system_prompt")
    g.link(br, "task_prompt", tg, "prompt")
    g.link(tg, "generated_text", lst, "agent_output")
    g.link(lst, "summary", sm, "source")
    g.group("4 Identify the elements (Qwen 3.5 vision, local)", [pe, br, tg, lst, sm], "#8A8")

    y2 = y + 480
    ck = g.add("CheckpointLoaderSimple", (x, y2), title="Load SAM 3.1", size=[380, 110])
    g.nodes[ck]["properties"]["models"] = [{"name": "sam3.1_multiplex_fp16.safetensors", "url": SAM3_URL,
                                             "directory": "checkpoints"}]
    te = g.add("CLIPTextEncode", (x, y2 + 160), title="Element prompt (runs once per element)", size=[380, 120])
    dt = g.add("SAM3_Detect", (x + 430, y2), title="SAM 3.1 Detect (runs once per element)", size=[380, 200])
    co = g.add("CraftLabElementsCollect", (x + 430, y2 + 260), size=[380, 330])
    lp = g.add("PreviewImage", (x + 860, y2), title="Labelled elements (numbers for 'keep')", size=[520, 520])
    ls = g.add("PreviewImage", (x + 1430, y2), title="Layers: each element cut out", size=[520, 520])
    inf = g.add("PreviewAny", (x + 860, y2 + 580), title="Element list", size=[520, 160])
    g.link(ck, "CLIP", te, "clip")
    g.link(lst, "prompts", te, "text")
    g.link(ck, "MODEL", dt, "model")
    g.link(seg_src[0], seg_src[1], dt, "image")
    g.link(te, "CONDITIONING", dt, "conditioning")
    g.link(seg_src[0], seg_src[1], co, "image")
    g.link(lst, "names", co, "names")
    g.link(dt, "masks", co, "masks")
    g.link(co, "labelled_preview", lp, "images")
    g.link(co, "layers_sheet", ls, "images")
    g.link(co, "info", inf, "source")
    g.group("5 Cut out each element (SAM 3.1, one pass per element)", [ck, te, dt, co, lp, ls, inf], "#a1309b")

    y3 = y2 + 880
    pr = g.add("CraftLabElementsPrep", (x, y3), size=[400, 400], mode=prep_mode)
    sv = g.add("CraftLabElementsToSVG", (x, y3 + 460), size=[400, 280], engine="shapes", filename_prefix=prefix)
    cs = g.add("PreviewImage", (x + 450, y3), title="Vector-ready elements", size=[520, 520])
    g.link(seg_src[0], seg_src[1], pr, "image")
    g.link(co, "masks", pr, "masks")
    g.link(co, "names", pr, "names")
    g.link(pr, "elements", sv, "elements")
    g.link(pr, "contact_sheet", cs, "images")
    g.group("6 Vectorise each element (Shape Trace) - one SVG per element + all in place", [pr, sv, cs], "#335")


NOTE_AUTO = """# CraftLab - find every element automatically, get one vector per element

1. **Identify**: Qwen 3.5 (local vision LLM) looks at the image and lists its elements front-to-back,
   e.g. *eye, spear, satellite, orbit lines, lightning bolt, binary text*. Read the list in
   "Elements found". To add or replace entries, type them in **manual_elements** (one per line, or
   `name: prompt`) and set `source` to `auto + manual` or `manual`.
2. **Cut out**: SAM 3.1 runs **once per element** (ComfyUI list processing). Repeated objects are
   split and numbered (satellite 1, satellite 2...). `overlap = listed_order` gives shared pixels to
   the element listed first, so an eye in front of a spear is cut out of the spear.
   Use `keep` (e.g. `1,3,5-7`) to drop elements, then run again; finished steps are cached.
3. **Vectorise**: each element is shape-traced. Files: one SVG + PNG per element named after it
   (`..._03_satellite_1.svg`) and one layered SVG with every element in place (`element_N_name` groups).

Thin line elements (orbit paths) depend on SAM 3: if one comes back empty, try another phrase in
manual_elements ("curved lines", "ellipse lines").
"""


def build_auto_elements():
    g = Graph()
    g.add("MarkdownNote", (-620, -40), size=[480, 820], text=NOTE_AUTO)
    li = g.add("LoadImage", (-620, 820), size=[480, 500])
    rz = g.add("CraftLabResize", (-620, 1380), size=[480, 110], megapixels=2.0)
    g.link(li, "IMAGE", rz, "image")
    g.group("Your image", [li, rz], "#666")
    add_identify_and_extract(g, 0, 0, (rz, "IMAGE"), (rz, "IMAGE"), "craftlab/elements_auto")
    return g


def validate(wf):
    ids = {n["id"]: n for n in wf["nodes"]}
    for lid, s, so, d, di, t in wf["links"]:
        assert ids[s]["outputs"][so]["type"] == t, (lid, "out type")
        assert lid in ids[s]["outputs"][so]["links"], (lid, "out link list")
        assert ids[d]["inputs"][di]["link"] == lid, (lid, "in link")
    for n in wf["nodes"]:
        sp = CORE.get(n["type"]) or craft_spec(MAPPINGS[n["type"]])
        assert len(n["widgets_values"]) == len(sp["widgets"]), (n["type"], "widget count")
        for i in n["inputs"]:
            if i["link"] is None and "shape" not in i and "widget" not in i and n["type"] not in (
                    "MiniMaxH3ImageConditioning", "TextGenerateV2"):
                raise AssertionError(f"required input {i['name']} of {n['type']} (#{n['id']}) unconnected")
    return True


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for name, fn in [("craftlab_text_to_craft", build_t2i), ("craftlab_photo_to_craft", build_edit),
                     ("craftlab_cv_only", build_cv), ("craftlab_challenge_coin", build_coin_t2i),
                     ("craftlab_challenge_coin_from_logo", build_coin_logo),
                     ("craftlab_depth_from_image", build_depth_image), ("craftlab_depth_from_text", build_depth_text),
                     ("craftlab_depth_bas_relief_h3", build_depth_bas_relief),
                     ("craftlab_sam2_elements_to_vector", build_sam2_elements),
                     ("craftlab_sam3_elements_to_vector", build_sam3_elements),
                     ("craftlab_shape_trace", build_shape_trace),
                     ("craftlab_concept_to_vector", build_concept_to_vector),
                     ("craftlab_auto_elements_to_vector", build_auto_elements)]:
        wf = fn().to_json()
        validate(wf)
        p = os.path.join(OUT, name + ".json")
        with open(p, "w", encoding="utf-8") as f:
            json.dump(wf, f, indent=1, ensure_ascii=False)
        print(f"{p}: {len(wf['nodes'])} nodes, {len(wf['links'])} links, {len(wf['groups'])} groups")
