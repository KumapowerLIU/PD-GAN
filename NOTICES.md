# Research use and credits

The [official PD-GAN repository](https://github.com/KumapowerLIU/PD-GAN/tree/legacy) includes the MIT license and a separate academic research use notice. Both are retained here. See [LICENSE](LICENSE) for the code notice. For commercial inquiries, please contact [the authors](mailto:kumapower@hnu.edu.cn).

The coarse network and its weights come from [Coherent Semantic Attention for Image Inpainting](https://github.com/KumapowerLIU/CSA-inpainting) by Hongyu Liu, Bin Jiang, Yi Xiao and Chao Yang (ICCV 2019). Each inference bundle includes the frozen CSA stage-one network. Its [attribution and noncommercial research terms](https://github.com/KumapowerLIU/CSA-inpainting/blob/master/LICENSE.md) apply. This release grants no additional rights to third-party materials.

The decoder layout draws on [SPADE](https://github.com/NVlabs/SPADE). Training uses [LPIPS](https://github.com/richzhang/PerceptualSimilarity) with an AlexNet backbone. Preparing the optional portrait annotations uses [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet). Their pretrained files are obtained separately and are not part of the inference bundles.

The [gallery](https://github.com/KumapowerLIU/PD-GAN/blob/main/examples/README.md) includes public domain photographs from the National Park Service. HDTF #454 and #387 are aligned frames resized to 256 × 256 from [HDTF](https://github.com/MRzzm/HDTF#processing-of-hdtf-dataset) by Zhimeng Zhang, Lincheng Li, Yu Ding and Changjie Fan (CVPR 2021, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). The preview shows synthetic completions of the masked face and mouth. No endorsement by the people pictured, the dataset authors or the agency is implied.
