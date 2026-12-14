# Estimating pasture biomass from a photograph

Given one overhead photograph, the model estimates green vegetation, clover, dead material,
green dry matter and total dry matter in grams. It uses a frozen DINOv2 ViT-S/14 encoder
and a ridge regressor fitted on 217 photographs from the CSIRO Image2Biomass dataset.

<img src="sample.jpg" alt="Overhead view of the NSW pasture plot used in the example" width="560">

**Example:** `python biomass.py --predict sample.jpg` estimates **43.65 g** of total dry matter.
The measured total was **53.60 g**. This photograph, `ID554314721`, came from the NSW
validation set. [Image credit and model sources](SOURCES.md).

## Software Requirements

Run the commands from the directory containing `biomass.py`. We used Python 3.12
and PyTorch on a CPU. The scripts use four PyTorch threads and require no GPU.

With Conda on Windows or Linux:

```sh
conda create -n pasture python=3.12 pip
conda activate pasture
python -m pip install -r requirements.txt
```

Alternatively, use `py -3.12 -m venv .venv` and `.\.venv\Scripts\Activate.ps1` in
PowerShell, or `python3.12 -m venv .venv` and `source .venv/bin/activate` in Bash.
Then run the same pip command. Use the listed scikit-learn version when loading
the fitted models.

## Pretrained Models

All four model files are included in [models/](models/). Once the dependencies are
installed, you can run the sample directly. No training or separate weight download is needed.

- Single-image prediction uses [DINOv2 ViT-S/14](models/dinov2-small.safetensors) and
  [the fitted ridge regressor](models/regressor.joblib).
- The full comparison also uses [ResNet-18](models/resnet18-f37072fd.pth) and
  [the baseline models](models/comparison_heads.joblib).

See [SOURCES.md](SOURCES.md) for SHA-256 checksums. If a pretrained weight file is
missing, download it from the original source and save it at the path shown:

- [DINOv2 ViT-S/14](https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m/resolve/4610ca143709d58a633b6397a74412c2c3842454/model.safetensors) → `models/dinov2-small.safetensors`
- [ResNet-18](https://download.pytorch.org/models/resnet18-f37072fd.pth) → `models/resnet18-f37072fd.pth`

## Preparation for Testing

### Predict one photograph

```sh
python biomass.py --predict sample.jpg
```

Example CPU output in grams, rounded to four decimals. The last few digits can
vary between machines.

```json
{
  "Dry_Green_g": 14.6932,
  "Dry_Clover_g": 18.1213,
  "Dry_Dead_g": 10.8316,
  "GDM_g": 32.8146,
  "Dry_Total_g": 43.6462
}
```

Replace `sample.jpg` with a path to another overhead photograph. A 2:1 image matches
the training format. The model processes each half at 336 × 336 pixels. It averages
the two CLS tokens and, separately, all 1,152 patch tokens. The two 384-dimensional
blocks are scaled with training statistics and concatenated. The regressor estimates
three nonnegative component masses after clipping. GDM is green plus clover;
total dry matter is GDM plus dead material.

### Reproduce the validation results

Download the labeled [CSIRO competition data](https://www.kaggle.com/competitions/csiro-biomass/data)
or the [snapshot used in the experiment](https://huggingface.co/datasets/Isekai-Creation/CSIRO-Image2Biomass/tree/2a469e78).
Place `train.csv` and the 357 original JPEGs under `original/` as follows:

```text
original/
  train.csv
  train/
    ID1011485656.jpg
    ...
```

With both encoders and both fitted files in `models/`, run:

```sh
python fixed_split.py original fixed_data
python biomass.py --evaluate fixed_data
python audit_split.py fixed_data
python make_figures.py fixed_data figures
```

Run the first command once, using a new output directory. It checks the original
files against `data-sha256.txt` and copies each photograph to the partition in
`split_manifest.csv`. The `train/` folder inside each partition preserves the
original relative paths. The outer folder determines which split the image belongs to.

Evaluation writes `results/metrics.csv` and `results/holdout_predictions.csv`.
To check the included results before replacing them, run the audit immediately
after preparing the split. The audit compares decoded images across groups and
checks the fitted models, per-image labels, aggregate predictions and scores.
The figure script writes `scatter.pdf`, `cases.pdf` and `cases.csv` under `figures/`.

## Results

The training set contains 217 photographs from 17 dates in Tasmania, Victoria
and Western Australia. The later visits cover five more dates in Tasmania and
Victoria (65 photographs). All 75 NSW photographs form the regional holdout.
The model receives no date, state or field measurements as input.

| Representation | Later MAE (g) | NSW MAE (g) | Later weighted R² | NSW weighted R² |
| --- | ---: | ---: | ---: | ---: |
| Training means | 24.07 | 38.85 | 0.062 | −0.281 |
| Histograms | 20.32 | 35.12 | 0.404 | −0.185 |
| ResNet-18 | 18.83 | 30.87 | 0.470 | 0.032 |
| Histograms + ResNet-18 | 17.23 | 30.96 | 0.531 | −0.013 |
| DINOv2 CLS | 14.51 | 24.24 | 0.624 | 0.329 |
| DINOv2 CLS + patches | 13.27 | 21.67 | 0.677 | 0.392 |

MAE in this table refers to total dry matter. Weighted R² pools all five targets
within each holdout using a common weighted mean and weights of 0.1, 0.1, 0.1,
0.2 and 0.5 in the order shown in the JSON example.

Adding patch features reduced total-mass error on 40 of 65 later photographs and
57 of 75 NSW photographs. In NSW, clover MAE increased from 7.80 to 8.79 g.
In both sets, the model underestimated every plot in the highest measured-mass quartile.

- [All eight comparisons](results/metrics.csv): the five target columns contain MAE in grams.
  The `_raw` variants use ordinary standardization without the 0.01 histogram scale floor.
- [Individual predictions](results/holdout_predictions.csv): one row per photograph and method.
- [Two case photographs](results/cases.csv): ranks 70 and 140 by absolute total-mass error.

## Fitting the regressors separately

The evaluation above uses the supplied models. To repeat the original fitting step,
use a separate working copy with both encoders and the prepared split. Running
`python biomass.py --train fixed_data/train` replaces both `.joblib` files in that copy.
It fits the training means, feature scalers and ridge regressors (α = 1) while keeping
both encoders frozen.
