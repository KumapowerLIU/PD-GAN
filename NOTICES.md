# Research use and credits

The [official PD-GAN repository](https://github.com/KumapowerLIU/PD-GAN/tree/legacy) includes the MIT license and a separate academic research use notice. Both are retained here. See [LICENSE](LICENSE) for the code notice. For commercial inquiries, please contact [the authors](mailto:kumapower@hnu.edu.cn).

The coarse network and its weights come from [Coherent Semantic Attention for Image Inpainting](https://github.com/KumapowerLIU/CSA-inpainting) by Hongyu Liu, Bin Jiang, Yi Xiao and Chao Yang (ICCV 2019). Each inference bundle includes the frozen CSA stage-one network. Its [attribution and noncommercial research terms](https://github.com/KumapowerLIU/CSA-inpainting/blob/master/LICENSE.md) apply. This release grants no additional rights to third-party materials.

The decoder layout draws on [SPADE](https://github.com/NVlabs/SPADE). Training uses [LPIPS](https://github.com/richzhang/PerceptualSimilarity) with an AlexNet backbone. Preparing the optional portrait annotations uses [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet). Their pretrained files are obtained separately and are not part of the inference bundles.

[Sample image credits](https://github.com/KumapowerLIU/PD-GAN/blob/codex/modern-pytorch/examples/README.md) include the public CSA and MEDFE demo galleries, Rachel Michetti and NASA. Generated faces illustrate possible completions and do not establish a person's appearance.
