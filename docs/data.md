# Data and masks

[Overview](../README.md) · [Training](training.md) · [General recipe](../configs/general.json) · [Face recipe](../configs/face.json)

The trainer takes two local JSONL manifests, one for training and one for validation. It reads RGB images from disk and draws a new hole for each training sample. No paired masks or precomputed CSA predictions are required.

## Data used for the released weights

| Model | Source | Training entries | Selection |
| --- | --- | ---: | --- |
| General | [Unsplash photographs](https://unsplash.com/data) | 296,145 | Photographs from a local collection |
| General | [Places365-Standard](https://github.com/CSAILVision/places365) | 901,730 | Half of the training archive |
| General | [HDTF](https://github.com/MRzzm/HDTF) | 299,469 | 30,128 frames sampled 9 or 10 times each |
| Face | [HDTF](https://github.com/MRzzm/HDTF) | 30,071 | Aligned, single-face frames with detected landmarks |

**General** has 1,497,344 training entries from 1,228,003 distinct source records. Portraits account for about 20% of the samples. Validation uses 2,000 separate Unsplash photographs. **Face** uses a separate set of 455 validation frames.

The links above lead to the source projects. See the [Unsplash dataset schema and access instructions](https://github.com/unsplash/datasets) and the [HDTF preprocessing instructions](https://github.com/MRzzm/HDTF) before preparing the images. We distribute the code, trained weights and [six sample inputs](../examples/README.md), including two resized HDTF validation frames. The full datasets and local split manifests are not bundled. Different selections will change training results.

## Prepare a General dataset

Install the [training dependencies](training.md#setup) and run the following commands from the repository root. Each tree can contain nested directories.

```bash
python scripts/index_images.py --root /path/to/train --output data/general/train.jsonl
python scripts/index_images.py --root /path/to/validation --output data/general/validation.jsonl
```

The indexer checks the files, sorts paths and writes one row per image. Repeat `--root` to concatenate multiple collections in the given order. Choose fresh output names when rebuilding an index. JPEG, PNG, WebP, BMP and TIFF are supported up to 64 MiB per file.

```json
{"format":"image","path":"/datasets/train/street.jpg"}
```

Each line counts once per epoch before dropping the last incomplete batch. To match the portrait sampling rate in a custom General dataset, repeat the portrait rows until their count is approximately one quarter of the remaining entries. Keep all copies on the training side. An index contains absolute paths, so build it on the training machine or on a shared filesystem mounted at the same location.

## Prepare a Face dataset

Start from roughly frontal portraits cropped to a similar framing. Split videos before extracting frames to keep adjacent frames out of separate splits. For identity-disjoint evaluation, also split by person.

The annotation script uses CPU [OpenCV YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) to locate one face in each image. It preserves the existing crop. Use the commands below for already aligned images.

```bash
python -m pip install -e ".[train,face]"
python scripts/prepare_weights.py --face

for split in train validation; do
  python scripts/index_images.py \
    --root "/path/to/portraits/$split" \
    --output "data/face/raw-$split.jsonl"
  python scripts/annotate_face_masks.py \
    --input "data/face/raw-$split.jsonl" \
    --output "data/face/$split.jsonl" \
    --yunet weights/face_detection_yunet_2023mar.onnx
done
```

Check `*.report.json` and `*.rejected.jsonl` alongside the accepted rows. The default detector threshold is 0.85. Missing, ambiguous, very small or invalid faces are skipped. You can also supply `face_geometry` yourself. It contains 14 normalized values in the EXIF-oriented image, ordered as the box corners `x0 y0 x1 y1`, followed by five `x y` pairs for the right eye, left eye, nose, right mouth corner and left mouth corner.

```json
{"format":"image","path":"/datasets/faces/frame.jpg","face_geometry":[0.2,0.1,0.8,0.8,0.4,0.36,0.6,0.36,0.5,0.49,0.42,0.62,0.58,0.62]}
```

## What the loader does

1. Apply EXIF orientation, convert to RGB and resize the full frame to 256 × 256 with bicubic interpolation. Prepare square crops beforehand to avoid stretching.
2. During training, flip the image horizontally with probability 0.5 and mirror the landmarks with it.
3. Draw a mask using the recipe below. The seed depends on the manifest row and epoch. Validation disables flips and fixes the epoch.

| Recipe | Online mask distribution |
| --- | --- |
| [General](../src/pdgan_data/masks.py) | Rectangles, free-form strokes or both. Accept holes covering 10–40% of the frame. |
| [Face](../src/pdgan_data/face_masks.py) | Equal probability for eyes, nose, mouth, half face and full face. Jitter and clip each shape to the face oval. |

The mask samplers return `True` inside the hole. The dataset inverts this once so that `valid=True` means an observed pixel throughout the model. The original visible pixels are copied into every completion.

[Continue to training →](training.md#start-a-run)
