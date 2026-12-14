# Data and model sources

## Pasture photographs

The photographs and dry weights come from the [CSIRO Image2Biomass competition](https://www.kaggle.com/competitions/csiro-biomass/data).
The experiment used the [Isekai-Creation mirror, revision 2a469e78](https://huggingface.co/datasets/Isekai-Creation/CSIRO-Image2Biomass/tree/2a469e78).
`data-sha256.txt` identifies the 357 JPEGs and the original label table. CSV checksums use LF line endings.

`sample.jpg` is an unmodified copy of `train/ID554314721.jpg` (New South Wales, 15 January 2015).
The second photograph in the case study is `train/ID384648061.jpg`. The figure script resizes
both photographs for display. The photographs and their resized versions are distributed under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Credit: CSIRO, Q. Liao et al.,
[Estimating Pasture Biomass from Top-View Images: A Dataset for Precision Agriculture](https://arxiv.org/abs/2510.22916), 2025.

## Frozen image encoders

The DINOv2 model is [ViT-S/14](https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m)
from timm, based on [Oquab et al.](https://arxiv.org/abs/2304.07193).
The ResNet comparison uses the [torchvision ImageNet-1K V1 checkpoint](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)
for [ResNet-18](https://arxiv.org/abs/1512.03385), with the classification layer removed.

## Fitted models

`models/regressor.joblib` contains the scalers and ridge coefficients for the two DINOv2 blocks.
`models/comparison_heads.joblib` contains the training means and the six other fitted regressors.
Both files refer to the same 217 photographs in `split_manifest.csv`.

SHA-256 checksums of the four model files, relative to `models/`:

```text
bdcfc611f1d5d7ba2d8ec8d2fe83724ce09196da9849f31c5b34800b485784a1  regressor.joblib
647a23757a3178a92eb9375c9aafe99f9825badb0f953473d7341656ff11b38c  comparison_heads.joblib
04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081  dinov2-small.safetensors
f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec  resnet18-f37072fd.pth
```
