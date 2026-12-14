# Sample gallery

Select a thumbnail in [PD-GAN Studio](https://huggingface.co/spaces/KumaPower/PD-GAN-Studio) to load the photograph, editable mask, model and starting seed. Keep the mask and choose **4** outputs to reproduce the listed sequence. White marks the area to fill.

| Input and mask | Model | Seeds | Photograph and credit |
| --- | --- | --- | --- |
| [Sunset ridge](ridge.png) · [Mask](ridge-mask.png) | General | 1404–1407 | [Dune and Cleveland Peak at sunset](https://commons.wikimedia.org/wiki/File:Dune_and_Cleveland_Peak_at_Sunset_-_Flickr_-_Great_Sand_Dunes_National_Park_and_Preserve.jpg) · NPS / Patrick Myers |
| [Sandstone arch](arch.png) · [Mask](arch-mask.png) | General | 8024–8027 | [Delicate Arch](https://commons.wikimedia.org/wiki/File:Delicate_Arch_in_Arches_National_Park._NPS-Damon_Joyce_%2818686376391%29.jpg) · NPS / Damon Joyce |
| [Waterfall](falls.png) · [Mask](falls-mask.png) | General | 500–503 | [Lower Falls of the Yellowstone](https://commons.wikimedia.org/wiki/File:Lower_Falls_of_the_Yellowstone_%287437713224%29.jpg) · NPS / Jim Peaco |
| [Iceberg Lake](lake.png) · [Mask](lake-mask.png) | General | 632–635 | [Iceberg Lake](https://commons.wikimedia.org/wiki/File:Iceberg_Lake_Glacier_National_Park_USA.jpg) · National Park Service |
| [HDTF #454](hdtf-454.png) · [Mask](hdtf-454-mask.png) | Face | 45506–45509 | [HDTF](https://github.com/MRzzm/HDTF#processing-of-hdtf-dataset) · Zhimeng Zhang, Lincheng Li, Yu Ding and Changjie Fan · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [HDTF #387](hdtf-387.png) · [Mask](hdtf-387-mask.png) | Face | 39208–39211 | [HDTF](https://github.com/MRzzm/HDTF#processing-of-hdtf-dataset) · Zhimeng Zhang, Lincheng Li, Yu Ding and Changjie Fan · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |

The [manifest](index.json) also drives the [README preview](../docs/assets/pdgan-preview.png). We selected the images, masks and starting seeds after reviewing model output. Each row shows four consecutive samples with no retouching. These examples illustrate sampling behavior and are not a benchmark.

The portrait numbers refer to our local HDTF validation split. We resized both aligned crops to 256 × 256. Only the pixels inside each white ellipse change.

- **HDTF #454** uses frame `02584` of [`WRA_MikeCrapo_000`](https://github.com/MRzzm/HDTF/blob/main/HDTF_dataset/WRA_video_url.txt#L19). The mask covers the whole face (11,696 pixels, 17.8%).
- **HDTF #387** uses frame `02295` of [`WDA_VeronicaEscobar1_000`](https://github.com/MRzzm/HDTF/blob/main/HDTF_dataset/WDA_video_url.txt#L26). The mask covers the lips and mouth corners (1,578 pixels, 2.4%).

The four landscapes are 256 × 256 crops of U.S. public domain photographs from the National Park Service. The generated faces and expressions are synthetic and can change identity. No endorsement by the people pictured, the dataset authors or the agency is implied.
