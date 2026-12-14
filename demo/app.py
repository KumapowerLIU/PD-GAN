"""PD-GAN Studio. Run from a source checkout or a Gradio Space."""

from __future__ import annotations

import base64
import json
import os
import random
import sys
import time
from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from secrets import randbelow, token_hex

import gradio as gr
import numpy as np
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
ROOT = HERE if (HERE / "src").is_dir() else HERE.parent
sys.path.insert(0, str(ROOT / "src"))

SIZE = (256, 256)
MAX_SEED = 2**32 - 8
PNG = "data:image/png;base64,"
MODELS = {"general": "General", "face": "Face"}
START = "Upload an image or pick a sample below."
WHITE = (255, 255, 255)
DEFAULT_SEED = 42

CSS = """
.gradio-container { max-width: 1230px !important; margin: 0 auto !important;
  padding: 22px clamp(12px, 3vw, 40px) 32px !important; }
.gradio-container > .main { padding: 0 !important; }
.gradio-container .html-container { padding: 0; }
#pd-hero { display: flex; align-items: center; justify-content: space-between; gap: 16px;
  padding: 24px 30px; background: #122e36; color: white; border-radius: 20px; }
#pd-hero small { display: block; font-size: 11px; font-weight: 700; letter-spacing: .16em;
  color: #97e3d0; }
#pd-hero h1 { line-height: 1.06; margin: 7px 0; font-size: clamp(32px, 5vw, 52px);
  letter-spacing: -.055em; font-weight: 740; color: white; }
#pd-hero p { margin: 0; color: #ceeaee; font-size: 15px; line-height: 1.5; }
#pd-hero nav { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 15px; }
#pd-hero a { display: inline-block; text-decoration: none; color: #f1f7fa;
  font-size: 13px; font-weight: 600; border: 1px solid #55828a; border-radius: 30px;
  padding: 5px 13px; }
#pd-hero a:hover, #pd-hero a:focus-visible { background: #26545d; border-color: #97e3d0; }
#pd-hero svg { width: min(26vw, 255px); height: auto; }
.pd-card { box-sizing: border-box; padding: 16px; background: var(--block-background-fill);
  border: 1px solid var(--border-color-primary); border-radius: 18px; }
.pd-card h2 { margin: 0 0 2px; font-size: 20px !important; letter-spacing: -.03em; }
.pd-card fieldset label:has(input[type=radio]) { padding-inline: 6px; }
.pd-muted { opacity: .8; }
.pd-muted p { font-size: 13px; color: var(--body-text-color); line-height: 1.5; }
#pd-paint .tools, #pd-paint label { display: flex; flex-wrap: wrap; gap: 7px;
  align-items: center; margin-bottom: 10px; }
#pd-paint label, #pd-paint button { font-size: 13px; color: var(--body-text-color); }
#pd-paint button { background: var(--background-fill-secondary); font-weight: 600;
  padding: 6px 10px; border: 1px solid var(--border-color-primary); border-radius: 8px; }
#pd-paint button[aria-pressed=true], #pd-go { color: white; background: #067569; }
#pd-paint button:not(:disabled):hover, #pd-go:not(:disabled):hover { filter: brightness(1.1); }
#pd-paint button:disabled { opacity: .55; }
#pd-paint button[data-undo] { margin-left: auto; }
#pd-paint input { flex: 1; margin: 0 6px; accent-color: #067569; min-width: 75px; }
#pd-paint output { font-variant-numeric: tabular-nums; width: 42px; text-align: right; }
#pd-paint .well { background: var(--background-fill-secondary); border-radius: 12px;
  border: 1px dashed var(--border-color-primary); overflow: hidden; }
#pd-paint .stage { position:relative; margin-inline: auto; width: min(100%, 368px); }
#pd-paint canvas { display: block; width: 100%; height: auto; touch-action: none; }
#pd-paint [data-empty] { position: absolute; inset: 0; display: grid; place-items: center;
  text-align: center; pointer-events: none; padding: 18px; font-size: 14px;
  color: var(--body-text-color-subdued); }
#pd-paint [data-ring] { position: absolute; border-radius: 50%; border: 1px solid #fff;
  transform: translate(-50%, -50%); box-shadow: 0 0 0 1px #122e36; pointer-events: none; }
#pd-paint [hidden] { display: none; }
#pd-go, #pd-again { min-height: 43px; font-weight: 700; }
#pd-samples .grid-wrap, #pd-results .grid-wrap { max-height: none; min-height: 0;
  overflow: visible; padding: 0; }
#pd-samples .grid-container, #pd-results .grid-container { gap: 8px; grid-template-rows: none; }
#pd-samples .thumbnail-item, #pd-results .thumbnail-item { width: 100%; height: auto;
  border-radius: 10px; aspect-ratio: auto; }
#pd-samples .thumbnail-item img, #pd-results .thumbnail-item img { display: block;
  width: 100%; height: auto; aspect-ratio: 1; object-fit: contain; }
#pd-samples .caption-label, #pd-results .caption-label { position: static;
  text-align: left; width: 100%; max-width: 100%; font-size: 12px;
  white-space: normal; overflow-wrap: anywhere; }
#pd-samples .grid-container { grid-template-columns: repeat(auto-fit, minmax(min(100%, 155px), 1fr)); }
#pd-results .grid-container { grid-template-columns: repeat(2, minmax(0, 1fr));
  max-width: 520px; margin-inline: auto; }
#pd-results .grid-container:has(.gallery-item:nth-child(5)) {
  grid-template-columns: repeat(4, minmax(0, 1fr)); max-width: 100%; }
#pd-results .empty { min-height: 300px; flex-direction: column; gap: 12px;
  border: 1px dashed var(--border-color-primary); border-radius: 12px;
  background: var(--background-fill-secondary); }
#pd-results .empty::after { content: "Your variations will appear here.";
  font-size: 14px; color: var(--body-text-color-subdued); }
@media (max-width: 700px) {
  .gradio-container { padding: 10px !important; }
  #pd-hero { padding: 18px; }
  #pd-hero nav { gap: 6px; }
  #pd-hero a { padding: 4px 10px; }
  #pd-hero svg { display: none; }
  .pd-card { padding: 10px; }
  #pd-results .grid-container:has(.gallery-item:nth-child(5)), #pd-samples .grid-container {
    grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
"""

HERO = """
<header id="pd-hero">
  <div>
    <small>CVPR 2021 &nbsp;·&nbsp; DIVERSE IMAGE INPAINTING</small>
    <h1>PD-GAN Studio</h1>
    <p>Paint one mask. Explore different ways to fill it.</p>
    <nav aria-label="Project resources">
      <a href="https://openaccess.thecvf.com/content/CVPR2021/papers/Liu_PD-GAN_Probabilistic_Diverse_GAN_for_Image_Inpainting_CVPR_2021_paper.pdf" target="_blank" rel="noopener noreferrer">Paper ↗</a>
      <a href="https://github.com/KumapowerLIU/PD-GAN" target="_blank" rel="noopener noreferrer">GitHub ↗</a>
      <a href="https://huggingface.co/KumaPower/PD-GAN" target="_blank" rel="noopener noreferrer">Weights ↗</a>
    </nav>
  </div>
  <svg viewBox="0 0 252 140" aria-hidden="true" fill="none">
    <g stroke-width="2" stroke-linejoin="round">
      <g stroke="#659198" transform="translate(7 44)">
        <rect width="115" height="86" rx="10" fill="#143943"/>
        <path d="M1 67 29 44 55 73 83 55 114 70"/><circle cx="29" cy="20" r="7"/>
      </g>
      <g stroke="#82c9c3" transform="translate(65 27)">
        <rect width="115" height="86" rx="10" fill="#184c50"/>
        <path d="M1 65 36 29 75 69 95 48 115 68"/><circle cx="80" cy="24" r="8"/>
      </g>
      <g stroke="#9eedd8" transform="translate(123 10)">
        <rect width="115" height="86" rx="10" fill="#16685f"/>
        <path d="M1 66 22 45 39 61 75 25 114 66"/><circle cx="25" cy="23" r="8" fill="#9eedd8"/>
      </g>
    </g>
  </svg>
</header>
"""

EDITOR = """
<div class="tools" role="group" aria-label="Mask tools">
  <button type="button" data-brush aria-pressed="true" disabled>Brush</button>
  <button type="button" data-erase aria-pressed="false" disabled>Erase</button>
  <button type="button" data-undo disabled>Undo</button>
  <button type="button" data-clear disabled>Clear</button>
</div>
<label>Brush size <input data-diameter type="range" min="1" max="80" value="18" disabled>
  <output data-pixels>18 px</output>
</label>
<div class="well">
  <div class="stage">
    <canvas width="256" height="256" aria-label="Paint the area to fill"></canvas>
    <span data-empty>Upload an image or pick a sample below.</span>
    <span data-ring hidden></span>
  </div>
</div>
"""


@dataclass(frozen=True)
class Sample:
    label: str
    image: Image.Image
    mask: Image.Image
    model: str
    seed: int


def read_image(data: bytes, *, mask: bool = False) -> Image.Image:
    """Only accept uploaded image content. All canvas coordinates are 256²."""
    if not isinstance(data, bytes) or len(data) > 16 * 1024**2:
        raise ValueError("Choose an image up to 16 MB.")
    try:
        with Image.open(BytesIO(data), formats=["PNG", "JPEG", "WEBP", "BMP"]) as src:
            if src.width * src.height > 24_000_000:
                raise ValueError("Choose an image under 24 megapixels.")
            image = ImageOps.exif_transpose(src)
            if mask:
                rgba = image.convert("RGBA")
                mat = Image.new("L", image.size)
                mat.paste(rgba.convert("L"), mask=rgba.getchannel("A"))
                return mat.resize(SIZE, Image.Resampling.NEAREST).point(
                    lambda x: 255 if x > 127 else 0
                )
            return image.convert("RGB").resize(SIZE, Image.Resampling.BICUBIC)
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Choose a PNG, JPEG, WebP or BMP image.") from exc


def check_mask(mask: Image.Image) -> Image.Image:
    if mask.getextrema() != (0, 255):
        raise ValueError("Paint an area to fill and leave some of the image visible.")
    return mask


def read_samples(directory: Path) -> list[Sample]:
    def read_file(name: str) -> bytes:
        path = (directory / name).resolve()
        if not path.is_relative_to(directory.resolve()):
            raise ValueError("Sample paths must stay inside the examples directory.")
        return path.read_bytes()

    samples = []
    for item in json.loads(read_file("index.json")):
        seed = item.get("seed", DEFAULT_SEED)
        if type(seed) is not int or not 0 <= seed <= MAX_SEED or item["model"] not in MODELS:
            raise ValueError("Invalid sample model or seed.")
        samples.append(
            Sample(
                item["label"],
                read_image(read_file(item["image"])),
                check_mask(read_image(read_file(item["mask"]), mask=True)),
                item["model"],
                seed,
            )
        )
    return samples


def png_url(image: Image.Image) -> str:
    with BytesIO() as data:
        image.save(data, format="PNG")
        return PNG + base64.b64encode(data.getvalue()).decode("ascii")


def canvas_value(image: Image.Image, mask: Image.Image, revision: str) -> str:
    layer = Image.new("RGBA", SIZE, WHITE)
    layer.putalpha(mask)
    return json.dumps({"background": png_url(image), "mask": png_url(layer), "revision": revision})


def painted_mask(value: str, revision: str) -> Image.Image:
    error = "Could not read the mask. Try loading the image again."
    if not isinstance(value, str) or len(value) > 800_000:
        raise ValueError(error)
    try:
        payload = json.loads(value)
    except (json.JSONDecodeError, RecursionError) as exc:
        raise ValueError(error) from exc
    if not isinstance(payload, dict) or not revision or payload.get("revision") != revision:
        raise ValueError("Wait for the current image to open before generating.")
    data = payload.get("mask")
    if not isinstance(data, str) or not data.startswith(PNG):
        raise ValueError(error)
    try:
        png_bytes = base64.b64decode(data[len(PNG) :], validate=True)
        with Image.open(BytesIO(png_bytes), formats=["PNG"]) as overlay:
            if overlay.size != SIZE or overlay.mode != "RGBA":
                raise ValueError(error)
            alpha = overlay.getchannel("A")
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise ValueError(error) from exc
    return check_mask(alpha.point(lambda x: 255 if x >= 128 else 0))


def sample_mask(model: str, rng: random.Random) -> Image.Image:
    from pdgan_pconv.face_masks import FaceGeometry, face_mask
    from pdgan_pconv.masks import random_mask

    if model == "face":
        # Centered portrait template. No detector or face data is sent to a third party.
        template = FaceGeometry(
            (0.26, 0.12, 0.74, 0.80),
            ((0.40, 0.40), (0.60, 0.40), (0.50, 0.51), (0.43, 0.63), (0.57, 0.63)),
        )
        hole = face_mask(*SIZE, rng, template)
    else:
        hole = random_mask(*SIZE, rng, min_fraction=0.1, max_fraction=0.2)
    return Image.fromarray(hole[0].numpy().astype(np.uint8) * 255)


@lru_cache(maxsize=2)
def get_model(name: str):
    from pdgan import load_model

    return load_model(name, device="cpu")


def infer(image, mask, model, seed, count):
    if model not in MODELS or count not in (4, 8):
        raise ValueError("Choose a model and either 4 or 8 results.")
    if type(seed) not in (float, int) or not 0 <= seed <= MAX_SEED or int(seed) != seed:
        raise ValueError(f"Choose a whole seed from 0 to {MAX_SEED:,}.")
    images = get_model(model).generate(image, mask, seed=int(seed), count=int(count))
    return [(output, f"Seed {int(seed) + i}") for i, output in enumerate(images)]


def build_demo(samples: list[Sample]):
    theme = gr.themes.Soft(
        primary_hue="teal", neutral_hue="slate", font=["system-ui", "sans-serif"]
    ).set(
        checkbox_label_background_fill_selected="*primary_700",
        checkbox_label_background_fill_selected_dark="*primary_700",
        block_label_text_color="*primary_900",
        block_label_background_fill_dark="*primary_800",
    )
    with gr.Blocks(
        title="PD-GAN Studio", analytics_enabled=False, delete_cache=(3600, 3600)
    ) as studio:
        source = gr.State()
        revision = gr.State()
        gr.HTML(HERO)
        with gr.Row(equal_height=False):
            with gr.Column(scale=5, min_width=310, elem_classes="pd-card"):
                gr.Markdown("## Mask editor")
                with gr.Row():
                    upload = gr.UploadButton(
                        "Upload image",
                        type="binary",
                        file_types=["image"],
                        size="sm",
                        min_width=104,
                    )
                    upload_mask = gr.UploadButton(
                        "Upload mask",
                        type="binary",
                        file_types=["image"],
                        size="sm",
                        min_width=104,
                    )
                    randomize = gr.Button("Random mask", size="sm", min_width=110)
                canvas = gr.HTML(
                    value="",
                    elem_id="pd-paint",
                    html_template=EDITOR,
                    apply_default_css=False,
                    js_on_load=HERE.joinpath("mask_canvas.js").read_text(encoding="utf-8"),
                )
                gr.Markdown(
                    "Paint in white to fill. Black pixels in an uploaded mask keep the original image. "
                    "Use **Random mask** for a fresh, editable starting point.",
                    elem_classes="pd-muted",
                )
            with gr.Column(scale=7, min_width=310, elem_classes="pd-card"):
                gr.Markdown("## Variations")
                with gr.Row():
                    model = gr.Radio(
                        [(v, k) for k, v in MODELS.items()],
                        value="general",
                        label="Model",
                        scale=2,
                        min_width=185,
                    )
                    count = gr.Radio([4, 8], value=4, label="Results", min_width=128)
                    seed = gr.Number(
                        value=DEFAULT_SEED,
                        label="First seed",
                        precision=0,
                        minimum=0,
                        maximum=MAX_SEED,
                        min_width=136,
                    )
                gr.Markdown(
                    "Use **General** for scenes or **Face** for a centered portrait. "
                    "All inputs and outputs are 256 × 256.",
                    elem_classes="pd-muted",
                )
                with gr.Row():
                    generate = gr.Button(
                        "Generate",
                        variant="primary",
                        elem_id="pd-go",
                        scale=2,
                        min_width=120,
                    )
                    again = gr.Button("Resample", elem_id="pd-again", min_width=105)
                status = gr.Markdown(
                    "Use **Generate** to keep the seed or **Resample** to pick a new one."
                )
                results = gr.Gallery(
                    show_label=False,
                    format="png",
                    elem_id="pd-results",
                    object_fit="contain",
                    columns=2,
                    fit_columns=False,
                    allow_preview=True,
                    interactive=False,
                    buttons=["download", "download_all", "fullscreen"],
                )
                gr.Markdown(
                    "Open a result to save it as a PNG. Each tile shows its seed.",
                    elem_classes="pd-muted",
                )

        if samples:
            with gr.Column(elem_classes="pd-card"):
                gr.Markdown("## Try a sample")
                gr.Markdown(
                    "Choose a thumbnail to load its image, editable mask, model and seed.",
                    elem_classes="pd-muted",
                )
                items = [
                    (
                        Image.composite(Image.new("RGB", SIZE, WHITE), item.image, item.mask),
                        f"{item.label} · {MODELS[item.model]}",
                    )
                    for item in samples
                ]
                gallery = gr.Gallery(
                    items,
                    elem_id="pd-samples",
                    format="png",
                    show_label=False,
                    object_fit="contain",
                    columns=min(6, len(items)),
                    fit_columns=False,
                    interactive=False,
                    allow_preview=False,
                    buttons=[],
                )

        def reset(image, hole, note):
            version = token_hex(12)
            return image, version, canvas_value(image, hole, version), None, note

        def open_image(data):
            try:
                image = read_image(data)
            except ValueError as exc:
                raise gr.Error(str(exc)) from exc
            return reset(image, Image.new("L", SIZE), "Paint the part of the image to replace.")

        def open_mask(data, image):
            if image is None:
                raise gr.Error(START)
            try:
                mask = check_mask(read_image(data, mask=True))
            except ValueError as exc:
                raise gr.Error(str(exc)) from exc
            return reset(image, mask, "Mask loaded. Refine it with the brush or eraser.")

        def random_hole(image, choice):
            if image is None:
                raise gr.Error(START)
            hole = sample_mask(choice, random.Random())
            note = (
                "Centered portrait mask. Adjust it to fit your face."
                if choice == "face"
                else "New mask ready. Edit it or generate variations."
            )
            return reset(image, hole, note)

        def choose(event: gr.SelectData):
            if type(event.index) is not int or not 0 <= event.index < len(samples):
                raise gr.Error("Choose a sample thumbnail.")
            item = samples[event.index]
            info = f"**{item.label}** · Ready to generate. You can also edit the mask."
            return (*reset(item.image, item.mask, info), item.model, item.seed)

        def run(image, version, value, choice, first_seed, amount):
            if image is None:
                raise gr.Error(START)
            try:
                mask = painted_mask(value, version)
                start = time.perf_counter()
                variants = infer(image, mask, choice, first_seed, amount)
            except ValueError as exc:
                raise gr.Error(str(exc)) from exc
            elapsed = time.perf_counter() - start
            return (
                variants,
                (
                    f"**{MODELS[choice]}** · {len(variants)} results · "
                    f"{np.asarray(mask).mean() / 255:.1%} masked · {elapsed:.1f} s"
                ),
                first_seed,
            )

        def resample(image, version, value, choice, last_seed, amount):
            next_seed = randbelow(MAX_SEED + 1)
            if last_seed == next_seed:
                next_seed = (next_seed + 1) % (MAX_SEED + 1)
            return run(image, version, value, choice, next_seed, amount)

        editor_outputs = [source, revision, canvas, results, status]
        upload.upload(open_image, upload, editor_outputs, api_visibility="private")
        upload_mask.upload(
            open_mask, [upload_mask, source], editor_outputs, api_visibility="private"
        )
        randomize.click(random_hole, [source, model], editor_outputs, api_visibility="private")
        if samples:
            gallery.select(
                choose,
                outputs=[*editor_outputs, model, seed],
                api_visibility="private",
                scroll_to_output=True,
            )
        model.input(
            lambda: (None, "Model changed. Generate a new set with the same mask."),
            outputs=[results, status],
            api_visibility="private",
        )
        for button, callback in ((generate, run), (again, resample)):
            button.click(
                callback,
                [source, revision, canvas, model, seed, count],
                [results, status, seed],
                api_visibility="private",
                concurrency_limit=1,
                concurrency_id="generation",
            )
    return studio.queue(max_size=8), theme


def main():
    import torch

    torch.set_num_threads(2)
    studio, theme = build_demo(read_samples(ROOT / "examples"))
    studio.launch(
        server_name="0.0.0.0" if os.environ.get("SPACE_ID") else "127.0.0.1",
        server_port=int(os.environ.get("PORT", "7860")),
        theme=theme,
        css=CSS,
        share=False,
        max_file_size="16mb",
        show_error=False,
        footer_links=["settings"],
    )


if __name__ == "__main__":
    main()
