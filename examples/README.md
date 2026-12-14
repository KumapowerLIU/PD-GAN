# Sample gallery

Select a thumbnail in [PD-GAN Studio](https://huggingface.co/spaces/KumaPower/PD-GAN-Studio) to load the photograph, editable mask, model and starting seed. Keep the mask and choose **4** outputs to reproduce the listed sequence. White marks the area to fill.

| Input and mask | Model | Seeds | Photograph and credit |
| --- | --- | --- | --- |
| [Sunset ridge](ridge.png) · [Mask](ridge-mask.png) | General | 1404–1407 | [Dune and Cleveland Peak at sunset](https://commons.wikimedia.org/wiki/File:Dune_and_Cleveland_Peak_at_Sunset_-_Flickr_-_Great_Sand_Dunes_National_Park_and_Preserve.jpg) · NPS / Patrick Myers |
| [Sandstone arch](arch.png) · [Mask](arch-mask.png) | General | 8024–8027 | [Delicate Arch](https://commons.wikimedia.org/wiki/File:Delicate_Arch_in_Arches_National_Park._NPS-Damon_Joyce_%2818686376391%29.jpg) · NPS / Damon Joyce |
| [Waterfall](falls.png) · [Mask](falls-mask.png) | General | 500–503 | [Lower Falls of the Yellowstone](https://commons.wikimedia.org/wiki/File:Lower_Falls_of_the_Yellowstone_%287437713224%29.jpg) · NPS / Jim Peaco |
| [Iceberg Lake](lake.png) · [Mask](lake-mask.png) | General | 632–635 | [Iceberg Lake](https://commons.wikimedia.org/wiki/File:Iceberg_Lake_Glacier_National_Park_USA.jpg) · National Park Service |
| [A smile](smile.png) · [Mask](smile-mask.png) | Face | 7148–7151 | [Leroy Chiao](https://commons.wikimedia.org/wiki/File:Leroy_Chiao_Astronaut.jpg) · NASA |
| [Side light](sidelight.png) · [Mask](sidelight-mask.png) | Face | 4005–4008 | [Anne McClain](https://commons.wikimedia.org/wiki/File:NASA_astronaut_Anne_McClain%2C_SpaceX_Crew-10_Commander_and_Expedition_73_Flight_Engineer_%28jsc2024e066730_alt%29.jpg) · NASA / Bill Stafford and Helen Arase Vargas |

The [manifest](index.json) also drives the [README preview](../docs/assets/pdgan-preview.png). We selected the images, masks and starting seeds after reviewing model output. Each row shows four consecutive samples with no retouching. These examples illustrate sampling behavior and are not a benchmark.

The images are 256 × 256 crops of U.S. public domain photographs from the National Park Service (NPS) and NASA. Portraits are centered on the face. Their masks cover the mouth so you can compare expressions. Generated features are synthetic. No endorsement by the people pictured, NASA or NPS is implied.
