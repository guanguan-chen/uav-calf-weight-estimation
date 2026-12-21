# UAV Calf Weight Estimation

Code and data for the paper *Estimating dairy calf body weight from UAV top-view images with monocular depth estimation* (Kuan-Ling Chen, Lorenzo Palazzetti, Enrico Casella; manuscript under review).

Body weight of dairy calves is estimated from top-view images taken with a lightweight drone. Each input has three channels: grayscale appearance, depth estimated with Depth Anything V2, and a segmentation mask. A pretrained convolutional backbone predicts weight in kg, optionally using calf age and birth weight.

## Repository structure

```
codes/
  loao_14.py             # backbone and metadata experiments
  loao_14_ablation.py    # input-channel ablation
src/
  full_original_measures_weights_distance.csv   # scale weights
  birth_date_weight_v2.csv                      # birth date and birth weight
```

## Data
The images are archived on Zenodo: **DOI: [10.5281/zenodo.25427853](https://doi.org/10.5281/zenodo.25427853)**

| Archive     | Content                   | Size    |
|-------------|---------------------------|---------|
| `rgb.zip`   | RGB frames                | 8.0 GB  |
| `depth.zip` | 16-bit depth maps (PNG)   | 1.5 GB  |
| `masks.zip` | Binary segmentation masks | 35.3 MB |

Download the three archives into the repository root and extract them:

```bash
unzip rgb.zip
unzip depth.zip
unzip masks.zip
```

This adds `src/rgb/`, `src/depth/`, and `src/masks/` next to the CSV files.

Files are named `<date>_<calf_id>_<frame>.png`, with the suffixes `_depth` and `_mask` for the matching depth map and mask, for example:

```
20251024_3842_drone15.png
20251024_3842_drone15_depth.png
20251024_3842_drone15_mask.png
```

Images without a mask or a depth map, or with a nearly empty mask, are skipped by the scripts.

| CSV file | Columns used |
|----------|--------------|
| `full_original_measures_weights_distance.csv` | `date`, `calf_id`, `weight_kg` |
| `birth_date_weight_v2.csv` | `calf_id`, `birth_date`, `birth_weight_kg` |

## Requirements

The experiments were run with PyTorch 2.10.0, torchvision 0.25.0, and CUDA 12.8 on an NVIDIA A100 GPU.

```bash
pip install torch==2.10.0 torchvision==0.25.0 numpy pandas scikit-learn pillow tqdm
```

ImageNet weights are downloaded by torchvision on first use, which requires internet access.

## Usage

Run from the repository root, after setting these environment variables:

```bash
export CALF_BASE_DIR=$(pwd)              # folder containing src/
export PYTHONHASHSEED=42
export CUBLAS_WORKSPACE_CONFIG=:4096:8   # needed for deterministic mode on GPU
```

### Backbones and metadata

```bash
python codes/loao_14.py <alpha> <lr> [backbone] [aug_level] [mode] [logtarget]

# Example: MobileNetV3-Small with age and birth weight
python codes/loao_14.py 0.5 1e-4 mobilenet_v3_small mild 3 0
```

| Argument    | Value used in the paper | Description |
|-------------|-------------------------|-------------|
| `alpha`     | `0.5`  | Loss asymmetry; `0.5` is a symmetric squared error |
| `lr`        | `1e-4` | Learning rate |
| `backbone`  | see below | Default `resnet18` |
| `aug_level` | `mild` | `off`, `mild`, `medium`, or `strong` |
| `mode`      | `0`–`3` | `0` image only, `1` + age, `2` + birth weight, `3` + both |
| `logtarget` | `0`    | `1` predicts log(weight) |

Backbones: `resnet18`, `resnet34`, `resnet50`, `efficientnet_b0`, `efficientnet_b1`, `efficientnet_b2`, `efficientnet_b3`, `efficientnet_b4`, `mobilenet_v3_small`, `mobilenet_v3_large`.

### Input-channel ablation

```bash
python codes/loao_14_ablation.py <alpha> <lr> <combo> [backbone] [aug_level]

# Example: depth and mask channels
python codes/loao_14_ablation.py 0.5 1e-4 mask_depth efficientnet_b2 mild
```

| `combo`      | Name in the paper | Input channels |
|--------------|-------------------|----------------|
| `gray`       | Y   | grayscale, 0, 0 |
| `mask`       | S   | 0, 0, mask |
| `depth`      | D   | 0, depth, 0 |
| `gray_mask`  | YS  | grayscale, 0, mask |
| `gray_depth` | YD  | grayscale, depth, 0 |
| `mask_depth` | SD  | 0, depth, mask |
| `full`       | YSD | grayscale, depth, mask |
| `rgb`        | RGB | red, green, blue |

## Evaluation protocol

Leave-one-animal-out cross-validation over 14 calves. In each fold, one calf is the test animal, three of the other 13 are used for early stopping, and the remaining calves are used for training. The other 14 calves in the dataset, which were only partially monitored, are used for training only.

Predictions for the same calf and day are combined by taking the median, and MAPE, MAE, RMSE, and R² are computed on these daily values.

## Outputs

Each run creates a folder in `experiments/` containing:

- `statistical_summary.txt`: pooled and per-animal metrics, and timing
- `per_animal_metrics.csv`
- `aggregated_predictions_all.csv`: one prediction per calf per day
- `animal_predictions/`: per-image predictions
- `loss_curves/`: training logs and best checkpoints

## Ethics

All animal procedures were approved by the Penn State Institutional Animal Care and Use Committee (protocol PROTO202503038).

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

## Contact

K. -l Chen, kqc5963@psu.edu
L. Palazzetti, ljp5812@psu.edu
E. Casella, casella@psu.edu
