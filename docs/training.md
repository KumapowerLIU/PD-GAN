# Train PD-GAN

[Overview](../README.md) · [Data and masks](data.md) · [Generator](../src/pdgan_stage2/networks.py) · [Training loop](../src/pdgan_stage2/trainer.py)

Both models learn to sample completions at **256 × 256**. Each run starts with a pretrained, frozen [CSA](https://github.com/KumapowerLIU/CSA-inpainting) stage-one network at step 156,181. The PD-GAN generator and both discriminators start from random weights.

| Recipe | Training images | Holes | Updates to released EMA |
| --- | --- | --- | ---: |
| [General](../configs/general.json) | Scenes, objects and portraits | Random regions covering 10–40% of a frame | 29,000 |
| [Face](../configs/face.json) | Aligned HDTF frames | Facial features, half face or full face | 21,500 |

The training jobs originally allowed up to 100,000 updates at constant learning rates. The public recipes stop at the EMA snapshots selected for release.

## Setup

Use a Linux machine with an NVIDIA GPU. Install a compatible PyTorch and torchvision pair using the [PyTorch selector](https://pytorch.org/get-started/locally/), then run the following commands from the repository root.

```bash
python -m pip install -e ".[train]"
python scripts/prepare_weights.py
```

For **Face**, install `".[train,face]"` and pass `--face` to the preparation script. The script verifies the SHA-256 of the [AlexNet backbone](https://download.pytorch.org/models/alexnet-owt-7be5be79.pth), the [LPIPS v0.1 calibration](https://github.com/richzhang/PerceptualSimilarity) bundled with `lpips==0.1.4` and, optionally, the YuNet detector. These files go in `weights/`.

[Prepare the two manifests](data.md) for the chosen recipe. Paths in each JSON configuration are resolved from the current working directory. Use at least one effective training batch and one validation image.

On the first run, `prior_checkpoint` selects a [published bundle](https://huggingface.co/KumaPower/PD-GAN). Both bundles contain the same coarse network. The trainer loads only the frozen CSA tensors. To run offline, copy the prepared `weights/` directory and set `prior_checkpoint` to a local `.safetensors` bundle, or point `PDGAN_WEIGHTS_DIR` to a directory containing the named bundle.

## Start a run

Choose one recipe. Each command uses the first GPU visible to the process.

```bash
# General
CUDA_VISIBLE_DEVICES=0 python -m pdgan_stage2.completed_train \
  --config configs/general.json --output runs/general
```

```bash
# Face
CUDA_VISIBLE_DEVICES=0 python -m pdgan_stage2.completed_train \
  --config configs/face.json --output runs/face
```

Append `--max-updates 1` for a one-update check. It runs the entire effective batch, applies R1 on the first update and leaves a resumable checkpoint. Check `state.json` for the completed step and `metrics.jsonl` for losses and peak allocated GPU memory.

### Batch size and memory

| Setting | Released recipe |
| --- | --- |
| Hardware | Single NVIDIA H100 80 GB per run |
| Effective batch | 256 images, accumulated as 64 microbatches of 4 |
| Precision | BF16 autocast for G and D, FP32 for CSA, LPIPS, R1 and validation |
| Generator Adam | Learning rate 0.0001, β₁ = 0, β₂ = 0.9 |
| Both discriminator Adam optimizers | Learning rate 0.0004, same betas |
| EMA half-life | 10,000 training images |
| Latent | 128 independent standard normal coordinates per draw |

The JSON field `learning_rate` is the base rate. The generator uses half and each discriminator uses twice this value. Each update uses a pair of latent vectors per input for G and a fresh pair for D. The discriminators share the same real images and generated completions.

The default `memory_budget_gib` of 30 is a per-process PyTorch allocator cap. The launcher checks for an additional 1 GiB of free space. Actual use depends on the runtime. To reduce peak memory, lower `microbatch_size` and `global_d.group_size` together, for example to 2. Changing the group size changes the minibatch statistics seen by the global discriminator. Keep `batch_size` divisible by `microbatch_size` and both `microbatch_size` and `global_d.r1_images` divisible by `global_d.group_size`. The R1 subset must fit in one effective batch.

## What is optimized

For each image, the frozen CSA network predicts a rough RGB image using the masked input. The generator receives this raw prediction, a visibility mask and a latent vector. Hard and soft SPDNorm condition all seven residual blocks. The same latent vector also modulates features inside the hole at 16, 32 and 64 pixels.

For a visibility mask $V$ with 1 on observed pixels, target RGB $I$ and generator output $G_z$, define the completed image

$$
C_z = V \odot I + (1 - V) \odot G_z.
$$

All RGB values in this expression are in $[-1, 1]$. Both discriminator branches and the diversity term operate on completed images. Copying the visible context blocks gradients to the generated pixels outside the hole.

| Term | How it works |
| --- | --- |
| [Patch adversarial](../src/pdgan_stage2/completed_hinge.py) | A two-scale conditional PatchGAN sees the coarse RGB and the real or completed image. D uses hinge loss. G minimizes the negative mean fake logit. |
| [Global adversarial](../src/pdgan_stage2/completed_global.py) | A residual discriminator sees RGB plus the hole mask and predicts one logit. D uses logistic loss and trains from the first update. G uses the non-saturating loss with weight zero for 250 updates, then a linear ramp to 1 over 250 updates. |
| Global R1 | Every 16 updates, penalize the real-image input gradient on 64 images with γ = 10. The lazy penalty includes the interval multiplier. |
| [Diversity](../src/pdgan_stage2/completed_hinge.py) | Compare two completions of the same input, normalize by hole fraction and apply the per-image hinge below. Both samples receive gradients. |

Let $f$ be the fraction of missing pixels. The diversity weight is 1.

$$
L_{\mathrm{div}} = \mathbb{E}\left[\max\left(0,\ 0.19 - \frac{\operatorname{LPIPS}(C_a,C_b)}{f}\right)\right].
$$

The hinge stops rewarding additional distance once a pair reaches the margin. LPIPS compares two generated samples. The second-stage objective has no target reconstruction, feature matching or total variation terms.

## Save, resume and evaluate

Use Ctrl+C or SIGTERM to request a clean stop. The trainer finishes the current update before saving. Resume with the same configuration, source files, manifests and prepared LPIPS weights.

```bash
CUDA_VISIBLE_DEVICES=0 python -m pdgan_stage2.completed_train \
  --config configs/general.json --output runs/general \
  --resume runs/general/latest.pt
```

For Face, use `configs/face.json`, `runs/face` and `runs/face/latest.pt`. The checkpoint restores the generator, EMA, both discriminators, three optimizer states, frozen prior, loss state, random-number states and dataset cursor. The trainer checks the manifest hashes on resume. Keep the referenced image files unchanged as well.

| Run artifact | Contents |
| --- | --- |
| `config.json`, `run.json` | Resolved settings, architecture, source digests and data counts |
| `metrics.jsonl`, `state.json` | Per-step losses, gradient norms, memory and progress |
| `checkpoint-*.pt`, `latest.pt` | Full state after step 1, every 500 steps and on clean stop. The two latest snapshots are retained. |
| `evaluations/step-*/` | EMA previews and per-image metrics every 500 updates on up to 16 fixed validation images, each with four latent samples |

The evaluator reports the first sample, mean across samples and oracle best of four separately. The diversity diagnostic measures mean pairwise RGB L1 inside the hole. Save an extra copy outside the run directory to keep a particular checkpoint beyond the retention window.

## Export an inference bundle

The exporter accepts a full-width training checkpoint. It packs the EMA and frozen CSA network into a single `.safetensors` file. Keep the original `.pt` checkpoint for resuming training.

```bash
python scripts/export_release.py runs/general/latest.pt outputs/my-general.safetensors --domain general
pdgan infer --model outputs/my-general.safetensors \
  --image image.png --mask mask.png --seed 42 --count 4 --output outputs/samples
```

For a face model use `--domain face`. The image and mask must share dimensions. Paint the missing region white and the visible region black.
