"""
CraftLab "craft agent": the knowledge layer that turns a one-line idea into a
generation prompt that will survive the trip to a laser / cutter / printer.

The LLM itself runs inside ComfyUI (core TextGenerateV2 node + a local Qwen
text model). This module only builds the instructions and parses the reply,
and supplies a deterministic rule-based fallback when the agent is switched off.
"""
from __future__ import annotations

import json
import re

PROCESSES = {
    "engrave_lineart": {
        "label": "Laser engrave - line art",
        "style": ("bold black ink line-art illustration on a pure white background, clean continuous "
                  "outlines, no shading, no gradients, no grey tones, high contrast, single centred subject "
                  "with generous margin, no frame, no border, no signature"),
        "rules": ["Pure white background so the subject can be isolated automatically.",
                  "Black lines only, no grey or soft shading: the laser burns black and skips white.",
                  "Lines thick enough to survive at small size (avoid hairlines).",
                  "No text unless the user asked for text; if they did, spell it exactly."],
        "tips": "Use threshold/otsu or jarvis in Laser Prep. Vectorize for a crisp score/engrave path.",
    },
    "engrave_photo": {
        "label": "Laser engrave - photo / greyscale",
        "style": ("high-detail monochrome image, strong even lighting, crisp texture, deep blacks and clean "
                  "highlights, subject isolated on a pure white background, sharp focus"),
        "rules": ["Strong contrast and clear tonal separation: wood compresses the tonal range.",
                  "Avoid large flat mid-grey areas; they dither into noise.",
                  "Plain white background so it does not get burned."],
        "tips": "Jarvis or Stucki dither on wood; halftone on slate (and invert).",
    },
    "cut_silhouette": {
        "label": "Laser cut - silhouette / vector",
        "style": ("solid flat black silhouette on a pure white background, one single connected shape, bold "
                  "simple forms, no thin lines, no interior detail smaller than a few millimetres, no shading, "
                  "no gradients, no floating islands"),
        "rules": ["Every part must be connected to the main shape or it will fall out when cut.",
                  "No line or bridge thinner than about 1.5 mm at the final size.",
                  "Avoid tiny holes and very sharp spikes; they burn through or snap.",
                  "Flat black on white only, no texture."],
        "tips": "Vectorize with kerf compensation (~0.1-0.2 mm for 3 mm plywood/acrylic).",
    },
    "layered_cut": {
        "label": "Layered cut (stacked wood / paper art)",
        "style": ("layered paper-cut art, 4 to 5 stacked depth layers, each layer a flat solid colour, clear "
                  "separation between layers, simple bold shapes, front-facing composition, no gradients, "
                  "no fine texture, pure white background"),
        "rules": ["Design reads as a few flat colour layers stacked front to back.",
                  "Each layer must be a sturdy, connected shape.",
                  "Limited palette (4-6 colours), no gradients."],
        "tips": "Colour Layers with n_colors = number of sheets; each layer becomes its own cut group.",
    },
    "color_print": {
        "label": "Colour print (UV / DTF / inkjet)",
        "style": ("vibrant flat-colour vector-style illustration, clean crisp edges, limited harmonious "
                  "palette, no photographic noise, centred subject on a pure white background"),
        "rules": ["Clean edges and flat colour areas print and vectorise cleanly.",
                  "Plain white background so the subject can be isolated."],
        "tips": "Colour Layers + colour vectorize gives an editable layered SVG.",
    },
    "sticker_print_then_cut": {
        "label": "Sticker / print-then-cut",
        "style": ("die-cut sticker design, colourful cartoon illustration with a thick dark outline, single "
                  "compact subject, no drop shadow, isolated on a pure white background with generous margin"),
        "rules": ["One compact shape with no thin protrusions, so the cut contour is smooth.",
                  "Thick outline helps registration tolerance between print and cut.",
                  "Pure white background, no shadows (shadows break the cut line)."],
        "tips": "Cut Outline with 2-3 mm offset; print the PNG, cut the red SVG path.",
    },
    "coin_enamel": {
        "label": "Challenge coin centre - enamel fill",
        "style": ("emblem illustration for the centre of a round challenge coin, bold flat colour areas "
                  "separated by thick solid black outlines like a cloisonne enamel pin, 3 to 5 flat colours, "
                  "no gradients, no shading, no tiny details, compact composition that fits a circle, "
                  "pure white background, no text, no lettering, no circular border"),
        "rules": ["Black outlines become raised metal walls: make them thick and continuous.",
                  "Each colour area must be a closed, reasonably large shape (it becomes an enamel well).",
                  "3-5 flat colours, no gradients, no texture, no shading.",
                  "No text and no round border: the lettering ring and rim are added by the coin generator.",
                  "Compact shape that fits inside a circle, on a pure white background."],
        "tips": "Coin Design style=enamel, darkest_is_metal on, wall_mm 0.3, well depth ~0.35 mm.",
    },
    "coin_patina": {
        "label": "Challenge coin centre - patina / antique",
        "style": ("bold engraved emblem illustration for the centre of a round challenge coin, strong black "
                  "line work and solid black areas on white, woodcut / heraldic engraving style, clear "
                  "silhouette, no grey shading, no fine hatching, fits a circle, pure white background, "
                  "no text, no circular border"),
        "rules": ["Black areas get engraved and blackened with patina; white stays polished metal.",
                  "Lines at least 0.3 mm wide at coin size (about 1/150 of the coin width).",
                  "No text and no round border: the coin generator adds lettering and rim.",
                  "Pure white background, compact shape that fits a circle."],
        "tips": "Coin Design style=patina, art_mode auto; blacken, then sand/polish the high points.",
    },
    "depth_subject": {
        "label": "Subject for a clean depth map",
        "style": ("a single sculpted 3D figure of the subject, matte white clay material, soft even frontal studio "
                  "lighting, whole subject visible and centred with margin, clear readable 3D form, plain light grey "
                  "seamless background, no cast shadows, no reflections, no motion blur, sharp focus, no text"),
        "rules": ["One subject with an unambiguous 3D shape; a depth model will read it.",
                  "Matte, untextured material and even light: patterns and shadows confuse depth estimation.",
                  "Plain seamless background so the subject separates cleanly.",
                  "Frontal three-quarter view that shows depth, not a flat side profile."],
        "tips": "Depth Clean: background fade, falloff ~12 px; Save 16-bit for relief engraving or STL.",
    },
    "relief_3d": {
        "label": "Relief / 3D / crystal engraving",
        "style": ("smooth sculpted bas-relief of the subject, carved from a single block of white marble, soft "
                  "frontal studio lighting, clear readable depth, no harsh cast shadows, plain white background, "
                  "subject fills the frame"),
        "rules": ["Smooth surfaces and clear depth cues; the image becomes a height map.",
                  "Frontal view, single subject, no busy background.",
                  "Avoid tiny high-frequency detail that turns into noise when carved."],
        "tips": "Depth Map -> Relief Prep (8-16 levels for 2.5D wood relief); STL for 3D printing / crystal.",
    },
}

MATERIAL_NOTES = {
    "any": "",
    "basswood": "Light wood: burns dark brown, good tonal range.",
    "walnut": "Dark wood: low contrast, prefer bold line art over photos.",
    "bamboo": "Visible grain stripes: keep designs bold.",
    "cork": "Coarse texture: only bold shapes read well.",
    "leather": "Burns dark; medium detail.",
    "cardstock": "Cuts cleanly; fine detail OK, avoid very small islands.",
    "slate": "Laser makes slate LIGHTER: invert the image, halftone works best.",
    "black_acrylic": "Engraving shows light grey/white: invert the image.",
    "black_anodized_aluminum": "Engraving reveals bright metal: invert the image, very fine detail OK.",
    "clear_acrylic": "Engraving frosts white; best viewed edge-lit; reverse-engrave from behind.",
}

SYSTEM_PROMPT = (
    "You are CraftLab, an expert design agent for makers who use laser engravers, laser cutters, "
    "craft cutters and UV printers. You turn a short idea into a generation brief for an image model, "
    "and you always think about how the result will be physically manufactured: material, process, "
    "line thickness, connectivity, contrast and background. "
    "Reason briefly if you need to, then output EXACTLY ONE JSON object and nothing after it, with keys: "
    '"caption" (a detailed English image-generation prompt, 60-180 words, describing subject, style, '
    "composition and the manufacturing constraints visually), "
    '"aspect_ratio" (one of "1:1","4:3","3:4","3:2","2:3","16:9","9:16","21:9"), '
    '"tips" (one or two short sentences of production advice for the maker). '
    "Escape any double quotes inside strings."
)

GEN_TASK = """Create a generation brief for this maker project.

Process: {process_label}
Material: {material}
Material note: {material_note}

The image MUST respect these manufacturing rules:
{rules}

Visual style to aim for: {style}

User idea: {idea}

Return the JSON object now."""

EDIT_TASK = """The user supplied a photo (it is Picture 1). Write an image-EDIT instruction for an image model
that transforms Picture 1 into artwork ready for this process. Keep the subject's identity, pose and key
features from Picture 1; change only style, background and detail level as needed.

Process: {process_label}
Material: {material}
Material note: {material_note}

The edited image MUST respect these manufacturing rules:
{rules}

Target visual style: {style}

Extra instruction from the user (may be empty): {idea}

In "caption", write the edit instruction itself, starting with "Transform Picture 1 into". Use "1:1" for
aspect_ratio if unsure (it is ignored in edit mode). Return the JSON object now."""


def build_prompts(idea: str, process: str, material: str, mode: str = "generate") -> tuple[str, str]:
    p = PROCESSES[process]
    rules = "\n".join(f"- {r}" for r in p["rules"])
    tpl = EDIT_TASK if mode == "edit" else GEN_TASK
    task = tpl.format(process_label=p["label"], material=material,
                      material_note=MATERIAL_NOTES.get(material, "") or "none", rules=rules,
                      style=p["style"], idea=idea.strip() or "(none)")
    return SYSTEM_PROMPT, task


def rule_based(idea: str, process: str, material: str, mode: str = "generate") -> dict:
    """Deterministic fallback used when the LLM agent is disabled or returns junk."""
    p = PROCESSES[process]
    idea = idea.strip()
    if mode == "edit":
        cap = f"Transform Picture 1 into {p['style']}. Keep the subject's identity, pose and key features."
        if idea:
            cap += f" {idea}"
    else:
        cap = f"{idea}. {p['style']}." if idea else p["style"]
    tips = p["tips"]
    note = MATERIAL_NOTES.get(material, "")
    if note:
        tips = f"{tips} {note}"
    return {"caption": cap, "aspect_ratio": "1:1", "tips": tips}


_THINK = re.compile(r"<think>.*?</think>", re.S | re.I)


def parse_agent_output(text: str) -> dict | None:
    """Extract the last valid JSON object with a 'caption' key from model output."""
    if not text:
        return None
    t = _THINK.sub("", text)
    t = re.sub(r"```(?:json)?", "", t)
    # scan for balanced {...} blocks, prefer the last one
    candidates = []
    depth, start, in_str, esc = 0, None, False, False
    for i, ch in enumerate(t):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start is not None:
                candidates.append(t[start:i + 1])
    for blob in reversed(candidates):
        try:
            obj = json.loads(blob)
        except Exception:
            try:  # tolerate trailing commas / smart quotes
                fixed = re.sub(r",\s*}", "}", blob).replace("“", '"').replace("”", '"')
                obj = json.loads(fixed)
            except Exception:
                continue
        if isinstance(obj, dict):
            cap = obj.get("caption") or obj.get("expanded_caption") or obj.get("prompt")
            if isinstance(cap, str) and cap.strip():
                return {"caption": cap.strip(),
                        "aspect_ratio": str(obj.get("aspect_ratio") or obj.get("target_aspect_ratio") or "1:1"),
                        "tips": str(obj.get("tips") or "")}
    return None
