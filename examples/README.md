# Sample gallery

Each entry in [index.json](index.json) pairs a 256 × 256 RGB image with a binary mask, model and starting seed. White marks the missing region. The gallery opens each mask for editing. To reproduce the preview, keep the mask and generate four consecutive seeds.

| Example | Model | Seeds | Image source |
| --- | --- | --- | --- |
| Coastline | General | 120–123 | [MEDFE and CSA sample gallery](https://huggingface.co/spaces/KumaPower/MEDFE-Inpainting-Studio/tree/main) |
| Coffee | General | 42–45 | [Rachel Michetti, courtesy of Pikolo Espresso Bar](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.coffee) · CC0 |
| Village | General | 11–14 | MEDFE and CSA sample gallery |
| Tree frog | General | 120–123 | MEDFE and CSA sample gallery |
| Portrait | Face | 27–30 | MEDFE and CSA sample gallery |
| Astronaut | Face | 145–148 | [NASA photograph of Eileen Collins](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut) · public domain |

The coffee and astronaut images are square crops of the [scikit-image v0.25.2 assets](https://github.com/scikit-image/scikit-image/tree/v0.25.2/skimage/data). Generated portraits are synthetic edits. No endorsement by the person pictured or NASA is implied.

The selected examples illustrate sampling behavior. They have no role in scoring the models.
