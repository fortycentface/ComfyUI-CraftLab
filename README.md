# ComfyUI-CraftLab

A local, Atomm-style "idea → ready-to-make file" pipeline for ComfyUI.
MiniMax H3-Image does the generating. A local Qwen model acts as the craft agent.
Free vision models (BiRefNet and Depth Anything V2) plus OpenCV, potrace and numpy prepare the files.
After the one-time model downloads, nothing runs in the cloud.

| Atomm stage | CraftLab node(s) | How it works |
|---|---|---|
| Agent understands what you want to make | **① Agent Brief → TextGenerateV2 → Agent → Prompt & Size** | Your idea, process and material go into a system prompt full of manufacturing rules. A local Qwen 3.5 9B returns JSON with a caption, an aspect ratio and tips. With `use_agent` off, the built-in rules are used and the LLM never loads (lazy input). |
| AI image generation / editing | **② MiniMax H3-Image** (native ComfyUI nodes) | Distilled: 6 steps, cfg 1, euler/simple. Text-to-image, or edit a photo wired into Picture 1. |
| Smart background removal | **③ Remove Background** | BiRefNet (MIT), or a no-AI border flood-fill. Flood-fill works well because the agent always asks for a white background. |
| Laser prep | **④ Laser Prep + Material Preview** | Grayscale, CLAHE, contrast, gamma and unsharp mask, then Jarvis, Stucki, Floyd–Steinberg, Atkinson, Bayer, halftone, Otsu, adaptive or a fixed threshold. Invert for slate or black anodised metal. The preview simulates the burn on wood, slate, acrylic and other materials. |
| Vectorization / cut files | **⑤ Vectorize** | potrace (best), vtracer, or OpenCV contours. Writes SVG with true mm size and optional kerf compensation. |
| Print-then-cut / stickers | **⑥ Print-then-Cut Outline** | Distance-transform offset contour, red hairline cut SVG, white border or inpainted bleed. |
| Layer separation | **⑦ Colour Layers** | k-means in CIELAB with speck cleanup. Produces one SVG group per colour (for layered cuts and UV print). |
| Relief / 3D / crystal | **⑧ Depth Map + Relief Prep + Save STL** | Depth Anything V2 → percentile normalise, gamma, stepped levels, detail mix → height-map PNG and a watertight STL. |

## Workflows (`example_workflows/`; also listed in ComfyUI under Templates → ComfyUI-CraftLab)

- **craftlab_text_to_craft.json**: idea → everything.
- **craftlab_photo_to_craft.json**: your photo → H3-Image edit (e.g. pet photo → line art) → everything.
- **craftlab_cv_only.json**: no H3 and no LLM. Good for testing the pack, or for your own art.
- **craftlab_challenge_coin.json** / **craftlab_challenge_coin_from_logo.json**: front + back challenge coins (see below).
- **craftlab_depth_from_image.json** / **_from_text.json** / **_bas_relief_h3.json**: clean depth maps (see below).
- **craftlab_sam3_elements_to_vector.json** / **craftlab_sam2_elements_to_vector.json**: pick elements, get vector-ready files (see below).
- **craftlab_shape_trace.json**: Illustrator-style shape tracing (see below).
- **craftlab_concept_to_vector.json**: AI redraw + shape trace, for photos, plus every element separately (see below).
- **craftlab_auto_elements_to_vector.json**: identify every element automatically, one vector per element (see below).
- **craftlab_redraw_model_compare.json**: the same photo redrawn by five local models, each shape-traced, side by side (see below).

Every finished file lands in `ComfyUI/output/craftlab/`.
To skip a branch you don't need, select its group and press **Ctrl+B** (bypass).

## Shape Trace, Illustrator-style (`craftlab_shape_trace`)

This is a vectoriser that works like the **Shapes** option in Illustrator's Image Trace. It tests every region in order: **circle → ellipse → rectangle / rounded rectangle → straight-edged polygon**. When one fits within `tolerance_px`, the SVG gets a real `<circle>`, `<ellipse>`, `<rect rx>` or `<polygon>` (live, editable shapes in Illustrator or Inkscape). Anything else becomes smooth cubic Bézier curves with few anchors (Schneider curve fitting, with sharp corners detected and kept). Holes stay holes, as compound paths.

- **Colour mode:** flat colours become one group per colour. The background is dropped, and anti-aliased edge colours are folded into their neighbours. `cutouts` makes shapes butt together (laser layers); `stacked` makes shapes overlap slightly so prints show no hairline gaps.
- **Black & white:** everything darker than `threshold` becomes one ink layer. `bw_threshold_mode = adaptive` is for photos and renders with uneven light: ink is whatever is darker than its surroundings.
- **Shape map** preview: red = circle, orange = ellipse, blue = rect, teal = rounded rect, green = polygon, grey = curve (dots mark anchors). **Stats** counts the shapes and anchor points.
- The same engine is available as `engine = shapes` in **Vectorize** and in the SAM workflows' **Trace + Save SVG**.

Tuning:
- More geometric: raise `tolerance_px` to 2–3.
- Fewer anchors: raise `curve_error_px`.
- Small images: set `upscale` to 2.
- Nearly straight edges: raise `snap_angle_deg`.
- Colours merging: raise `n_colors`.

## Find every element automatically (`craftlab_auto_elements_to_vector`, and steps 4–6 of Concept to Vector)

For each image you submit, the workflow works out what is in it and gives you each element as its own vector:

1. **Identify:** Qwen 3.5, the local vision model, looks at the image and lists its elements from front to back as short phrases SAM understands (`eye`, `spear`, `satellite`, `orbit lines`, `lightning bolt`, `binary text`). You can add, override or replace entries in **Element List → manual_elements** (one per line, or `name: prompt`; set `source` to `auto + manual` or `manual`).
2. **Cut out:** the element list is a ComfyUI *list*, so **SAM 3.1 runs once per element** with no loop nodes needed. **Collect + Label** then:
   - numbers repeated objects (satellite 1, satellite 2);
   - removes duplicates;
   - snaps edges to the image;
   - resolves overlaps with `overlap = listed_order`: an element listed in front owns the shared pixels, so the eye is cut out of the spear behind it.

   It shows a labelled preview and a "layers" sheet of every element cut out. Use `keep` (`1,3,5-7`) to choose elements; finished steps are cached when you re-run.
3. **Vectorise:** each element is shape-traced. You get one SVG and one PNG per element, named after it (`…_03_satellite_1.svg`), plus one layered SVG with all elements in place (`element_N_name` groups).

In **Concept to Vector**, the elements are identified on your photo but cut out of the **redraw**, so every element comes out as clean line art.
Thin line elements such as orbit paths depend on SAM 3. If one comes back empty, try another phrase in `manual_elements` ("curved lines", "ellipse outlines").

## Concept to Vector (`craftlab_concept_to_vector`)

This follows the same idea as Illustrator's **Concept to Vector**: first an AI *redraws* the photo as clean flat art, then the redraw is traced. MiniMax H3-Image (edit mode) turns the photo into pure black-and-white line art with the same layout; then Shape Trace vectorises it at 2× (real circles, rectangles and polygons, smooth Béziers, small text and grids kept). A second row traces the original photo directly with the **adaptive** threshold (no AI), for comparison. Generative redraws vary, so try 2–3 seeds and keep the best.

Tracing a shaded photo directly can never get Illustrator-clean results. The redraw step is what produces constant-width lines and legible small text. On already-clean art, Shape Trace matches Illustrator's own output closely (96% overlap in testing).

## Match Reference slider (like Illustrator's "Match Reference Image")

**CraftLab ⇄ Match Reference** sits between your photo and the redraw model in Concept to Vector and in the model comparison. It has a 0–100 slider and a style preset:

- **100**: the photo guides every sampling step, giving a faithful copy of every detail.
- **Lower**: the photo guides only the first part of the steps (where the layout forms); after that the model follows the prompt alone, so details become the prompt's style. At 0 the photo still sets the first 20% (the layout). The photo the model sees is also softened as the slider goes down, so it can't copy fine texture. Turn off `simplify_reference` to stop that.
- **Style**: *geometric shapes (Illustrator prompt)* is the default ("Create a stark black and white graphic made entirely of solid geometric shapes with hard edges, flat fills, and strong contrast between positive and negative space."). The others are *faithful line art*, *bold stencil* and *custom*; text in `custom_prompt` is added to a preset.

Each model has a **Match Reference Mix** node with no settings of its own. It takes the model's conditioning with the photo and the same prompt encoded without the photo, and gives the first to steps 0 → slider and the second to slider → end. It writes the same step-range keys as ComfyUI's own `ConditioningSetTimestepRange`, so it works with any reference-editing model. 60–80 is a good starting range.

**Where's the slider?** It's `match_reference` on the **◀ MATCH REFERENCE SLIDER** node at the far left, under your photo. In ComfyUI's newer node style it can show as a number box with − / +. Drag it sideways or type a value from 0 to 100. If the node shows red as missing, ComfyUI wasn't restarted after the update. New nodes only load at server start, so restart ComfyUI completely, then reload the workflow from Templates.

## Which redraw model is best? (`craftlab_redraw_model_compare`)

One photo, one shared instruction, five local image models. Each one redraws the photo as black-and-white line art, each redraw is shape-traced the same way, and two **Compare Sheets** lay out the redraws and the traces side by side. The sheets show a *grey pixels* score (lower = a cleaner two-tone redraw) and the trace's anchor count (fewer = smoother vectors). A sixth cell traces the photo directly with no AI, as a baseline. Every redraw (`cmp_<model>_redraw_*.png`) and every SVG (`cmp_<model>_*.svg`) is saved.

| lane | graph (from Comfy-Org's official template) | licence |
|---|---|---|
| MiniMax H3-Image | `MiniMaxH3ImageConditioning`, 6 steps | MiniMax licence (commercial use of outputs needs a MiniMax licence) |
| Qwen-Image-Edit-2511 | `TextEncodeQwenImageEditPlus`, AuraFlow shift 3.1, CFGNorm, 40 steps cfg 4 (Lightning LoRA bypassed: 4 steps cfg 1) | Apache 2.0 |
| Qwen-Image 2.1 | `TextEncodeQwenImage21` (resolution 0 = keep size), 25 steps cfg 1 | research licence; commercial use needs separate permission |
| FLUX 3 Image Klein (distilled) | `ReferenceMultiLatent`, 16 steps cfg 1 | FLUX Kommunity: free commercial use under $5M/yr revenue |
| Ideogram 4.6 Dev | Magic Prompt (instruction → JSON caption) → `ReferenceMultiLatent` → `Ideogram4Scheduler` 12 steps | free commercial use under $1M/yr revenue; gated download |

The model downloads are listed in the workflow's second note. **Skip a model you don't have**: right-click its group → *Set Group Nodes to Never* (Ctrl+M). Its cell then reads "not run" and the rest still runs. Ideogram 4.6 needs ComfyUI 0.48 or newer. Seeds are fixed at 42 so reruns compare fairly. Generative redraws vary, so judge on 2–3 seeds, and zoom in: a model that invents details is worse than one that leaves a little grey.

## Pick elements → vector (`craftlab_sam3_elements_to_vector`, `craftlab_sam2_elements_to_vector`)

Both workflows extract chosen elements from an image, clean them up, and write vector-ready files:

- **SAM 3.1 (built into ComfyUI, no extra packs):** type what to extract (`owl`, `star`, `lettering`). Every match becomes its own numbered element. A second prompt is included but bypassed; press Ctrl+B to enable it.
- **SAM2 (needs kijai's `ComfyUI-segment-anything-2` + `ComfyUI-KJNodes` from Manager):** press Run once so the image appears in the **Points Editor**. Click one positive point per element, then Run again.

What happens next:

| Node | What it does |
|---|---|
| **Fit to Square** (SAM2 only) | Letterboxes the photo to 1024 × 1024, so Points Editor clicks and SAM2 share one coordinate space. |
| **Refine Masks + Pick** | Maps SAM masks back to the full-resolution photo and snaps edges to the photo (guided filter). Fills small holes (large intentional holes stay), drops stray islands, smooths. Shows every element **numbered**; type `keep` = `1,3,5-7` to choose, or `merge` to combine them. |
| **Prep for Vector** | Crops each element and makes it vector-ready: `ink_lines` (dark line work inside the element), `silhouette` (outline = cut path) or `posterize` (flat colour layers). Supersampling smooths the curves. |
| **Trace + Save SVG** | potrace / vtracer / OpenCV. Saves one layered SVG with every element in its original place (`element_N` groups, sized by `width_mm`), plus one SVG and one clean PNG per element. |

## Clean depth maps (`craftlab_depth_from_image`, `craftlab_depth_from_text`, `craftlab_depth_bas_relief_h3`)

Depth estimation uses ComfyUI's **built-in Depth Anything 3** nodes, with the `depth_anything_3_mono_large.safetensors` model (Apache-2.0) in `models/geometry_estimation/`. ComfyUI offers to download it when you open a workflow. CraftLab adds the cleanup:

| Node | What it does |
|---|---|
| **Depth Fuse** | DA3 runs at 504 px (stable overall shape) and at 1512 px (fine detail but wobbly). Fuse aligns the two (it auto-flips if one is inverted) and keeps the low frequencies of the first and the high frequencies of the second. `blend` mode averages two estimates instead. |
| **Depth Clean** | Makes the subject the white/near side, normalises with percentiles, removes speckles, then snaps depth edges to the photo with a guided filter. Optional: removes tilt, applies bas-relief compression (`relief_compress` + `detail_boost`), and sets the background to flat, a beveled fade, or keep. |
| **Depth Preview** | Renders the depth as lit clay (the quickest way to judge quality), plus a false-colour view. |
| **Save 16-bit PNG** | Saves 65,536 grey levels (no stair-stepping in reliefs), with optional DPI. White = near/high, black = deepest cut. |

The three workflows:
- **from image**: photo or artwork → depth.
- **from text**: the agent (process `depth_subject`) asks H3-Image for a matte, clay-like sculpture on a plain background, which depth models read best → depth.
- **bas-relief (H3)**: H3-Image also *paints* a bas-relief height map of your photo in edit mode. That map is fused as fine detail on top of the DA3 geometry, giving sculpted detail with correct overall shape.

Each ends with a shaded preview, false colour, a photo-vs-depth slider, the 16-bit PNG, and an STL saver that starts bypassed (select it and press Ctrl+B to enable).
For whole scenes rather than a single subject, set Remove Background `method` to `none`.

## Challenge coins (`craftlab_challenge_coin.json`, `craftlab_challenge_coin_from_logo.json`)

**Coin Design** builds a complete coin face at true size:
- a rim (plain, beaded or rope);
- lettering curved along the top and bottom, with star or dot separators;
- a raised inner ring;
- the centre: your emblem (AI-generated or your own logo), centre text for backs ("PRESENTED TO / NAME"), or both.

It then renders a shaded preview in brass, gold, nickel, copper, antique bronze, black nickel or stainless.

| style | what gets engraved | finishing |
|---|---|---|
| **enamel** | Colour areas become recessed wells (≈0.35 mm). Black outlines and 0.3 mm walls stay as raised metal. The background and lettering ring become one field-colour well. | Fill each well with soft-enamel paint or tinted epoxy/UV resin, following the colour-by-number guide. Overfill slightly, cure, then sand or polish flush. |
| **patina** | The field around raised lettering and art is recessed (≈0.3 mm). Line art becomes engraved lines. | Blacken with brass black / Jax-type antiquing, let it dry, then polish the high points with fine pads (fine steel wool, 1000+ grit). |
| **relief** | The centre is sculpted from a Depth Anything map (0.6 mm range) inside a recessed lettering ring. | Antique, then polish, so the depth reads clearly. |

**Coin Export** saves:
- `coin_*_depth.png`: grayscale with DPI embedded (imports at true size), black = deepest;
- `coin_*.svg`: `engrave_stepN` fill layers (run each with your depth settings for stepped 2.5D depth), plus hidden `enamel_N_<hex>` layers for reference;
- `coin_*_info.txt`: the enamel colour list.

**Coin Jig** saves:
- `*_JIG_diode_cut.svg`: holes = coin + 0.25 mm, each with a finger notch. Cut it from ply as thick as the coin, then glue it onto a plain sheet of the same size;
- `*_batch_engrave.png`: the coin repeated at every hole on one 200 × 200 mm sheet;
- `*_positions.json`: the hole centres.

Put the jig against a fixed corner stop and line up the sheet image's top-left corner with the jig's. One job then engraves every coin.

Coin tips:
- **Measure your blanks** with calipers and set `diameter_mm` exactly (1.75 in = 44.45 mm, 2 in = 50.8 mm). Test-cut one jig hole before the full jig.
- Back side: flip each coin left-to-right in its hole, then run the back batch file. Front and back must use the same diameter, rim and band settings.
- Run a test coin first. Dial in depth per pass on a scrap blank, and clean with isopropyl alcohol before patina or enamel.
- To add fonts, drop `.ttf`/`.otf` files into `CraftLab/fonts/` or `ComfyUI/models/fonts/`. Anton, Montserrat and Crimson Text are bundled (SIL OFL).
- For the agent, process `coin_enamel` asks H3-Image for thick-outline flat-colour art; `coin_patina` asks for woodcut-style line work. Neither includes text or a border, because the generator adds those.

## Install

```bash
cd ComfyUI/custom_nodes
cp -r /path/to/ComfyUI-CraftLab .
pip install -r ComfyUI-CraftLab/requirements.txt   # use ComfyUI's python/venv
sudo apt install potrace                            # recommended best tracer
```

**Windows:** run pip with ComfyUI's own Python, for example
`python_embeded\python.exe -m pip install -r ComfyUI\custom_nodes\ComfyUI-CraftLab\requirements.txt`
(portable build). The ComfyUI Desktop app and Manager installs handle this for you.
For potrace, download `potrace-1.16.win64.zip` from https://potrace.sourceforge.net/, unzip it, and copy
`potrace.exe` into `ComfyUI-CraftLab\bin\`. No PATH changes are needed. Restart ComfyUI.

You need **ComfyUI 0.45.0 or newer** for the native MiniMax H3-Image nodes and `TextGenerateV2`. Update ComfyUI first, then restart it and drag a workflow JSON onto the canvas.

### Model files (same files as Comfy-Org's official H3-Image templates)

| File | Folder | Size | HF repo |
|---|---|---|---|
| `minimax_h3_image_pruned_int8_convrot.safetensors` | `models/diffusion_models/` | 21 GB | Comfy-Org/MiniMax-H3-Image |
| `qwen3vl_32b_minimax_h3_int8_convrot.safetensors` | `models/text_encoders/` | 25 GB | Comfy-Org/MiniMax-H3 |
| `minimax_h3_image_vae_fp16.safetensors` | `models/vae/` | 1.2 GB | Comfy-Org/MiniMax-H3-Image |
| `qwen3.5_9b_w4a8_gptq.safetensors` (craft agent) | `models/text_encoders/` | 7.3 GB | Comfy-Org/Qwen3.5 |

Easiest path: open ComfyUI's **Templates → MiniMax H3 Image** once and let it fetch the missing models.
Alternatively, use `hf download <repo> <path-in-repo> --local-dir ComfyUI/models`. Check each repo's *Files* tab for the exact path; these repos keep files under `diffusion_models/`, `text_encoders/` and `vae/`.

Community FP8, NVFP4 and GGUF quants exist (see MiniMax-AI/awesome-minimax-h3-integration). To use one, just pick it in the UNET loader.

The helper models download themselves on first use into `models/craftlab/`:
BiRefNet (~0.9 GB) and Depth-Anything-V2-Small (~0.1 GB). After that you can set `HF_HUB_OFFLINE=1`.

### Hardware

The H3 weights above total about 55 GB on disk. ComfyUI loads and offloads them in turn: the agent LLM, then the H3 text encoder, then the diffusion model.
Plan on a 24 GB+ GPU and plenty of system RAM (64 GB+ is comfortable). This is an estimate, not a measured figure.

If you're short on memory:
- turn `use_agent` off;
- generate at 2–4 MP (the `megapixels` widget). Laser work rarely needs 16 MP;
- set the background-removal / depth `keep_loaded` options to off (the default).

## Tips

- The **Craft agent** (TextGenerateV2) node starts collapsed, because its live output keeps growing the box while it thinks. Its reasoning appears in the scrollable **Agent thinking** box once it finishes. Click the node's dot to expand it and change settings. Set `thinking` to false for faster runs; the agent still returns valid JSON.

- **Processes** are editable "recipes" in `agent.py` (`PROCESSES`). Add your own (a coaster, an ornament, a puzzle and so on) with a style string, rules and tips.
- Set `width_mm` in Vectorize/Cut Outline to your real part width. SVGs import at true size into xTool Studio, LightBurn and Inkscape.
- `kerf_mm` ≈ 0.1–0.2 for a diode or 10 W laser on 3 mm plywood or acrylic.
- Dithering: Jarvis or Stucki for photos on wood; halftone + invert on slate. Error-diffusion runs in pure Python unless `numba` is installed (then it takes milliseconds).
- `source = mask` in Vectorize traces the silhouette (a cut-out). `dark_pixels` traces the line art (score or engrave vector).
- Relief: `levels` 8–16 gives a stepped 2.5D carve. The STL `max_height_mm`/`base_mm` sets slab thickness for 3D printing or a crystal engraving import.

## Licences (check before selling products)

- CraftLab code: MIT (see LICENSE).
- **MiniMax H3-Image**: open weights under MiniMax's licence. ComfyUI's H3 docs note that commercial use of locally generated outputs requires a MiniMax commercial licence. Read the model card's licence before selling.
- Redraw models in the comparison workflow: Qwen-Image-Edit-2511 Apache 2.0; Qwen-Image 2.1 research licence (commercial use needs permission); FLUX 3 Image Klein free commercial use under $5M/yr revenue; Ideogram 4.6 Dev free commercial use under $1M/yr revenue.
- BiRefNet: MIT. Depth-Anything-V2-**Small**: Apache-2.0. Base/Large: CC-BY-NC-4.0 (non-commercial).
- potrace: GPL (it runs as a separate program; that's fine for personal or business use of its output).

## Regenerating the workflows

`python tools/build_workflows.py` rebuilds the JSON from the node definitions, so widget order always matches the code.
