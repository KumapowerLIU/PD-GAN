<div align="center">

# PD-GAN

### Probabilistic Diverse GAN for Image Inpainting

**CVPR 2021** · PyTorch

Hongyu Liu · Ziyu Wan · Wei Huang · Yibing Song · Xintong Han · Jing Liao

[**Live demo**](https://huggingface.co/spaces/KumaPower/PD-GAN-Studio) · [Paper](https://openaccess.thecvf.com/content/CVPR2021/papers/Liu_PD-GAN_Probabilistic_Diverse_GAN_for_Image_Inpainting_CVPR_2021_paper.pdf) · [Models](https://huggingface.co/KumaPower/PD-GAN) · [Quick start](#quick-start) · [Architecture](#architecture) · [Training](#training) · [Data](docs/data.md) · [Original code](https://github.com/KumapowerLIU/PD-GAN/tree/legacy)

</div>

![Four consecutive completions of a mountain ridge, a sandstone arch and two masked portraits](docs/assets/pdgan-preview.png)

*Each row keeps the image and mask fixed. In HDTF #454, the mask covers the whole face (17.8% of the image), so both the eyes and mouth can change. In Side light, only the area around the lips changes. [Images, masks, seeds and credits](examples/README.md).*

PD-GAN fills a missing region in several plausible ways. It keeps the visible pixels fixed and uses a random vector to vary the content inside the hole. This release includes two trained models, an interactive editor, and the training and inference code for both models.

## Try it in your browser

Open [**PD-GAN Studio**](https://huggingface.co/spaces/KumaPower/PD-GAN-Studio) and choose a thumbnail under **Try a sample**, or upload a square image. Paint the missing region in white, upload a mask, or try **Random mask**. Click **Generate** for four or eight completions. **Resample** keeps the image and mask and picks a new starting seed.

| Model | Best suited to | EMA step | Download |
| --- | --- | ---: | --- |
| **General** | Scenes, objects and mixed photographs | 29,000 | [pdgan-general.safetensors](https://huggingface.co/KumaPower/PD-GAN/resolve/main/pdgan-general.safetensors) |
| **Face** | Centered, roughly frontal portraits | 21,500 | [pdgan-face.safetensors](https://huggingface.co/KumaPower/PD-GAN/resolve/main/pdgan-face.safetensors) |

Each file is **1.01 GB** and includes the EMA generator and frozen CSA prior. Download just the model you need. Face works best on an already aligned portrait. The editor resizes the whole image and does not detect or align faces.

## Quick start

Use Python 3.10+ and a [PyTorch build](https://pytorch.org/get-started/locally/) for your device. The default command runs on CPU.

```bash
git clone https://github.com/KumapowerLIU/PD-GAN.git
cd PD-GAN
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .

pdgan infer --model general \
  --image examples/ridge.png --mask examples/ridge-mask.png \
  --seed 1404 --count 4 --output outputs/ridge
```

The first run downloads and verifies the chosen weights. The example writes four PNGs for seeds 1404–1407. Add `--device cuda` for GPU inference. To work offline, use `--model /path/to/pdgan-general.safetensors` or point `PDGAN_WEIGHTS_DIR` to the folder containing the named files.

**White fills, black keeps.** Supply an image and mask with matching dimensions. The model resizes RGB to 256 × 256 with bicubic interpolation and the mask with nearest-neighbor interpolation. Values of 128 or higher mark holes. The output copies every visible pixel from that resized RGB input.

<details>
<summary><strong>Python API and local demo</strong></summary>

```python
from PIL import Image
from pdgan import load_model

model = load_model("face", device="cpu")
image = Image.open("examples/hdtf-454.png")
mask = Image.open("examples/hdtf-454-mask.png")
for seed, result in enumerate(model.generate(image, mask, seed=45506, count=4), 45506):
    result.save(f"portrait-{seed}.png")
```

The API accepts 1–8 samples. It draws each latent on CPU using a separate generator seeded with the starting seed plus the sample index. Pixel values may differ slightly between hardware and software versions.

```bash
python -m pip install -e '.[demo]'
python demo/app.py
```

Open [localhost:7860](http://127.0.0.1:7860) in a browser.

</details>

## Architecture

[![PD-GAN pipeline with a frozen CSA prior, seven decoder blocks, multi-scale latent injection, hard and soft SPDNorm, and three generated samples](docs/assets/pdgan-pipeline.png)](docs/assets/pdgan-pipeline.svg)

*The sunset ridge example follows a single mask through the network. The diagram shows the coarse prediction composited for display. Each decoder block receives the raw prediction and the visibility mask. [Full-size vector figure](docs/assets/pdgan-pipeline.svg).*

1. **Predict the structure.** A frozen [CSA stage-one network](https://github.com/KumapowerLIU/CSA-inpainting) at step 156,181 estimates a coarse RGB image once per masked input.
2. **Sample a completion.** A 128-dimensional Gaussian vector initializes an 8 × 8 feature map. Seven residual blocks bring it to 256 × 256. The same vector also modulates features inside the hole at 16, 32 and 64 pixels.
3. **Balance context and variation.** Hard SPDNorm reduces the influence of the coarse prediction as distance from the visible boundary increases. Soft SPDNorm learns a confidence map on the shortcut. The final composite restores the observed pixels exactly.

The [generator](src/pdgan_stage2/networks.py) implements both paths. To rebuild the figures, run [the sample renderer](scripts/make_assets.py) followed by [the vector drawing script](scripts/draw_pipeline.mjs).

## Training

Both recipes use **one NVIDIA H100 80 GB**, a **256-image effective batch** accumulated in 64 microbatches of 4, and BF16 autocast. The PD-GAN generator and discriminators start from scratch. The training loader reads only the frozen CSA prior from the inference bundle.

| Recipe | Training data | Masks |
| --- | --- | --- |
| [General](configs/general.json) | Unsplash, half of Places365-Standard and sampled HDTF portraits | Rectangles and free-form strokes covering 10–40% of the image |
| [Face](configs/face.json) | 30,071 aligned HDTF frames | Eyes, nose, mouth, half face or full face |

The generator learns from a conditional two-scale PatchGAN, a global discriminator with R1 regularization, and a diversity hinge. LPIPS compares **two generated completions of the same input**. There is no ground-truth reconstruction term in this stage.

After [preparing the image lists](docs/data.md), run the General recipe from the repository root.

```bash
python -m pip install -e '.[train]'
python scripts/prepare_weights.py
pdgan train --config configs/general.json --output runs/general
```

[**Training guide**](docs/training.md) covers both recipes, a one-update check, optimizer settings, loss equations, checkpoint retention, resume and export. [**Data and masks**](docs/data.md) lists the source projects, sampling proportions and portrait annotation commands.

## Limitations

Large masks can produce implausible geometry or facial details. Small holes may look similar across seeds. Generated facial features are guesses and can change identity. The examples above are selected qualitative results from the released weights.

## Citation

```bibtex
@inproceedings{liu2021pd,
  title     = {{PD-GAN}: Probabilistic Diverse GAN for Image Inpainting},
  author    = {Liu, Hongyu and Wan, Ziyu and Huang, Wei and Song, Yibing and Han, Xintong and Liao, Jing},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages     = {9371--9381},
  year      = {2021}
}
```

[License](LICENSE) · [Research use and credits](NOTICES.md) · [Original CVPR release](https://github.com/KumapowerLIU/PD-GAN/tree/legacy)
