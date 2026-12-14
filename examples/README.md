# Sample gallery

Select a thumbnail in [PD-GAN Studio](https://huggingface.co/spaces/KumaPower/PD-GAN-Studio) to load the photograph, editable mask, model and starting seed. Keep the mask and choose **4** outputs to reproduce the listed sequence. White marks the area to fill.

| Input and mask | Model | Seeds | Photograph and credit |
| --- | --- | --- | --- |
| [Sunset ridge](ridge.png) · [Mask](ridge-mask.png) | General | 1404–1407 | [Dune and Cleveland Peak at sunset](https://commons.wikimedia.org/wiki/File:Dune_and_Cleveland_Peak_at_Sunset_-_Flickr_-_Great_Sand_Dunes_National_Park_and_Preserve.jpg) · NPS / Patrick Myers |
| [Sandstone arch](arch.png) · [Mask](arch-mask.png) | General | 8024–8027 | [Delicate Arch](https://commons.wikimedia.org/wiki/File:Delicate_Arch_in_Arches_National_Park._NPS-Damon_Joyce_%2818686376391%29.jpg) · NPS / Damon Joyce |
| [Waterfall](falls.png) · [Mask](falls-mask.png) | General | 500–503 | [Lower Falls of the Yellowstone](https://commons.wikimedia.org/wiki/File:Lower_Falls_of_the_Yellowstone_%287437713224%29.jpg) · NPS / Jim Peaco |
| [Iceberg Lake](lake.png) · [Mask](lake-mask.png) | General | 632–635 | [Iceberg Lake](https://commons.wikimedia.org/wiki/File:Iceberg_Lake_Glacier_National_Park_USA.jpg) · National Park Service |
| [HDTF #454](hdtf-454.png) · [Mask](hdtf-454-mask.png) | Face | 45506–45509 | [HDTF](https://github.com/MRzzm/HDTF#processing-of-hdtf-dataset) · Zhimeng Zhang, Lincheng Li, Yu Ding and Changjie Fan · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [Side light](sidelight.png) · [Mask](sidelight-mask.png) | Face | 4005–4008 | [Anne McClain](https://commons.wikimedia.org/wiki/File:NASA_astronaut_Anne_McClain%2C_SpaceX_Crew-10_Commander_and_Expedition_73_Flight_Engineer_%28jsc2024e066730_alt%29.jpg) · NASA / Bill Stafford and Helen Arase Vargas |

The [manifest](index.json) also drives the [README preview](../docs/assets/pdgan-preview.png). We selected the images, masks and starting seeds after reviewing model output. Each row shows four consecutive samples with no retouching. These examples illustrate sampling behavior and are not a benchmark.

**HDTF #454** uses frame `02584` of [`WRA_MikeCrapo_000`](https://github.com/MRzzm/HDTF/blob/main/HDTF_dataset/WRA_video_url.txt#L19), resized to 256 × 256 from the aligned HDTF crop. The number refers to our local validation index. The ellipse hides the entire face, covering 11,696 of 65,536 pixels. PD-GAN generates new facial features and expressions. These are synthetic and can change identity.

The other five inputs are 256 × 256 crops of U.S. public domain photographs from the National Park Service and NASA. **Side light** uses a smaller mask around the lips. No endorsement by the people pictured, the dataset authors or the agencies is implied.
