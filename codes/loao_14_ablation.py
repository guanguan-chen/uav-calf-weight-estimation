"""
Input-channel ablation for loao_14.py: the same Leave-One-Animal-Out (LOAO)
evaluation, with the 3-channel input built from a chosen combination of
modalities.

Gray, depth, and mask keep the same channel position in every combination, and
absent channels are filled with zeros. The "full" combination uses the same
input as loao_14.py with mode 0.

Usage: python loao_14_ablation.py <alpha> <lr> <combo> [backbone] [aug_level]
  e.g. python loao_14_ablation.py 0.5 1e-4 gray_depth resnet18 mild
"""

import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error, mean_absolute_percentage_error
from tqdm import tqdm
from datetime import datetime
import sys
import time

# ==================== CLI VALIDATION ====================
SUPPORTED_BACKBONES = ["mobilenet_v3_small", "mobilenet_v3_large",
                       "resnet18", "resnet34", "resnet50",
                       "efficientnet_b0", "efficientnet_b1", "efficientnet_b2",
                       "efficientnet_b3", "efficientnet_b4"]
AUG_LEVELS = ["off", "mild", "medium", "strong"]
# Each combo lists the sources of the 3 input channels; 'black' is a zero channel.
# 'rgb' is the color image; the other combos use gray -> ch0, depth -> ch1,
# mask -> ch2.
COMBOS = {
    "full":       ["gray", "depth", "mask"],  # baseline
    "rgb":        ["r", "g", "b"],
    "gray_mask":  ["gray", "black", "mask"],
    "gray_depth": ["gray", "depth", "black"],
    "mask_depth": ["black", "depth", "mask"],
    "gray":       ["gray", "black", "black"],
    "mask":       ["black", "black", "mask"],
    "depth":      ["black", "depth", "black"],
}
if not (4 <= len(sys.argv) <= 6):
    print("Usage: python loao_14_ablation.py <alpha> <learning_rate> <combo> [backbone] [aug_level]")
    print("  alpha:     float between 0 and 1 (0.5 = symmetric MSE)")
    print("  combo:     one of " + ", ".join(COMBOS.keys()))
    print("  backbone:  one of " + ", ".join(SUPPORTED_BACKBONES) + " (default resnet18)")
    print("  aug_level: one of off/mild/medium/strong (default mild)")
    print("  (seed is fixed at 42 in Config; mode fixed to 0 image-only)")
    print("  e.g. python loao_14_ablation.py 0.5 1e-4 gray_depth resnet18 mild")
    sys.exit(1)
try:
    _alpha_check = float(sys.argv[1])
    assert 0 < _alpha_check < 1, f"alpha must be between 0 and 1, got {_alpha_check}"
    float(sys.argv[2])
    _combo_check = sys.argv[3]
    assert _combo_check in COMBOS, f"combo must be one of {list(COMBOS.keys())}, got {_combo_check}"
    _bb_check = sys.argv[4] if len(sys.argv) > 4 else "resnet18"
    assert _bb_check in SUPPORTED_BACKBONES, f"backbone must be one of {SUPPORTED_BACKBONES}, got {_bb_check}"
    _aug_check = sys.argv[5] if len(sys.argv) > 5 else "mild"
    assert _aug_check in AUG_LEVELS, f"aug_level must be one of {AUG_LEVELS}, got {_aug_check}"
except (ValueError, AssertionError) as e:
    print(f"Argument error: {e}")
    sys.exit(1)

# ==================== REPRODUCIBILITY ====================
def seed_everything(seed=42):
    # PYTHONHASHSEED must be set in the shell before Python starts.
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)

# ==================== CONFIGURATION ====================
class Config:
    BASE_DIR = os.environ.get("CALF_BASE_DIR", ".")  # folder containing src/ and experiments/
    SRC_DIR = os.path.join(BASE_DIR, "src")
    EXP_BASE_DIR = os.path.join(BASE_DIR, "experiments")

    IMAGE_DIR = os.path.join(SRC_DIR, "rgb")
    DEPTH_DIR = os.path.join(SRC_DIR, "depth")
    MASK_DIR = os.path.join(SRC_DIR, "masks")

    BIRTH_CSV = os.path.join(SRC_DIR, "birth_date_weight_v2.csv")
    WEIGHT_AGE_CSV = os.path.join(SRC_DIR, "full_original_measures_weights_distance.csv")

    TARGET_COL = "weight_kg"

    # Fixed hyperparameters
    LEARNING_RATE = float(sys.argv[2])  # from command line
    FREEZE_EPOCHS = 0
    WEIGHT_DECAY = 0
    BATCH_SIZE = 32
    NUM_EPOCHS = 100
    EARLY_STOP_PATIENCE = 20

    # Number of animals held out for early stopping in each fold
    N_VAL   = 3

    # Command-line arguments
    ALPHA = float(sys.argv[1])
    SPLIT_SEED = 42  # fixed seed for validation selection and weight initialization
    COMBO = sys.argv[3]  # channel ablation combo
    CHANNELS = COMBOS[COMBO]  # list of 3 channel sources
    BACKBONE = sys.argv[4] if len(sys.argv) > 4 else "resnet18"
    AUG_LEVEL = sys.argv[5] if len(sys.argv) > 5 else "mild"
    AUGMENT   = AUG_LEVEL != "off"
    MODE = 0  # image only, no metadata
    LOGTARGET = 0  # predict weight directly

    # Min-max scaling bounds for metadata
    AGE_MIN, AGE_MAX = 0.0, 80.0    # days
    BW_MIN,  BW_MAX  = 25.0, 50.0   # kg

    # Training augmentation. No scaling or cropping, because the apparent size
    # of the calf carries weight information.
    AUG_FLIP_P     = 0.5     # horizontal flip probability
    AUG_VFLIP_P    = 0.5  # valid for a top-down view
    AUG_TRANSLATE  = 0.05  # fraction of image size
    if AUG_LEVEL == "strong":
        AUG_ROT_DEG    = 180.0
        AUG_BRIGHTNESS = 0.3
        AUG_CONTRAST   = 0.3
    elif AUG_LEVEL == "medium":
        AUG_ROT_DEG    = 30.0   
        AUG_BRIGHTNESS = 0.25
        AUG_CONTRAST   = 0.25
    else:
        AUG_ROT_DEG    = 10.0
        AUG_BRIGHTNESS = 0.2
        AUG_CONTRAST   = 0.2

    # Animals used for validation and testing
    ALL_IDS = [
        '4701', '4703', '4704', '3836', '3837',
        '4705', '3838', '3839', '4706', '3840', '4710', '4711', '3841', '3842'
    ]

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _lr_tag = f"lr{LEARNING_RATE:.0e}".replace("+", "")
    now = datetime.now().strftime("%Y%m%d_%H%M%S")
    BATCH_NAME = (f"Run_{BACKBONE}_loao14-ablation_{COMBO}_fixedpos_{_lr_tag}"
                  f"_aug-{AUG_LEVEL}_{now}")
    OUTPUT_DIR = os.path.join(EXP_BASE_DIR, BATCH_NAME)
    ANIMAL_DIR = os.path.join(OUTPUT_DIR, "animal_predictions")
    os.makedirs(ANIMAL_DIR, exist_ok=True)

config = Config()

# ==================== LOAO VAL SELECTION ====================
def pick_val_ids(test_id: str, seed: int) -> list:
    """
    Pick N_VAL validation animals, excluding the test animal. The choice is
    seeded by the animal ID, so it is reproducible.
    """
    candidates = [a for a in config.ALL_IDS if a != test_id]
    rng = random.Random(seed + int(test_id))
    return rng.sample(candidates, config.N_VAL)


# ==================== EARLY STOPPING ====================
class EarlyStopping:
    def __init__(self, patience=10, path='best_ckpt.pt'):
        self.patience = patience
        self.path = path
        self.counter = 0
        self.best_score = float('inf')
        self.best_epoch = 1
        self.early_stop = False

    def __call__(self, val_score, model, epoch, count_patience=True):
        if val_score < self.best_score:
            self.best_score = val_score
            self.best_epoch = epoch
            self.counter = 0
            torch.save(model.state_dict(), self.path)
        else:
            if count_patience:
                self.counter += 1
                if self.counter >= self.patience:
                    self.early_stop = True

# ==================== METRICS HELPER ====================
def calculate_metrics(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    mape = mean_absolute_percentage_error(y_true, y_pred) * 100
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    try:
        r2 = r2_score(y_true, y_pred)
    except Exception:
        r2 = np.nan
    return {"MAPE": mape, "MAE": mae, "RMSE": rmse, "R2": r2}

# ==================== LOSS FUNCTION ====================
def asymmetric_mse(pred, target, alpha):
    """
    Asymmetric MSE loss.
    alpha < 0.5 penalizes under-estimation more; alpha > 0.5 penalizes
    over-estimation more; alpha = 0.5 is symmetric.
    """
    diff = pred - target
    weight = torch.where(diff > 0,
                         torch.full_like(diff, alpha),
                         torch.full_like(diff, 1.0 - alpha))
    return (weight * diff ** 2).mean()

# ==================== DATA CLEANING & MERGING ====================
def load_and_merge_csvs():
    df1 = pd.read_csv(config.WEIGHT_AGE_CSV)
    df2 = pd.read_csv(config.BIRTH_CSV)

    df1 = df1[['date', 'calf_id', 'weight_kg']].copy()
    df1 = df1.dropna(subset=['weight_kg'])

    df1['img_date'] = pd.to_datetime(df1['date'])
    df2['birth_date'] = pd.to_datetime(df2['birth_date'])
    for df in [df1, df2]:
        df['calf_id'] = pd.to_numeric(df['calf_id'], errors='coerce').fillna(0).astype(int).astype(str)

    n_missing = df2['birth_weight_kg'].isna().sum()
    if n_missing > 0:
        if config.MODE in (2, 3):
            # Keep NaN; these rows are dropped later since birth weight is an input
            print(f"  [MODE={config.MODE}] {n_missing} animal(s) missing birth_weight_kg "
                  f"— rows will be dropped (not imputed)")
        else:
            mean_bw = round(df2['birth_weight_kg'].mean(), 1)
            df2['birth_weight_kg'] = df2['birth_weight_kg'].fillna(mean_bw)
            print(f"  WARNING: {n_missing} animal(s) missing birth_weight_kg "
                  f"— filled with mean ({mean_bw} kg)")

    merged = df1.merge(df2, on='calf_id', how='left')
    merged['age'] = (merged['img_date'] - merged['birth_date']).dt.days.fillna(0).astype(int)
    merged['img_date'] = pd.to_datetime(merged['date']).dt.strftime('%Y%m%d')
    merged['birth_date'] = pd.to_datetime(merged['birth_date']).dt.strftime('%Y%m%d')
    merged = merged.sort_values(['calf_id', 'img_date'])
    return merged

# ==================== DATASET ====================
def _to_16_9(img: Image.Image, interpolation) -> Image.Image:
    """Resize to a 16:9 aspect ratio."""
    w, h = img.size
    target_ratio = 16 / 9
    cur_ratio = w / h
    if cur_ratio > target_ratio:
        new_w, new_h = w, round(w / target_ratio)
    elif cur_ratio < target_ratio:
        new_w, new_h = round(h * target_ratio), h
    else:
        return img
    return transforms.functional.resize(img, [new_h, new_w], interpolation=interpolation)


def _load_and_resize(path: str, mode: str, resize_fn) -> torch.Tensor:
    """
    Load one image, resize to 16:9, pad to a square, resize again, and return a
    float tensor in [0, 1].

    mode is a PIL mode ('L', 'RGB') or 'D' for depth. Depth PNGs are 16-bit, so
    they are scaled by 65535 instead of using convert('L'), which would clip.
    """
    if mode == 'D':
        arr = np.asarray(Image.open(path))
        arr = arr.astype(np.float32) / (65535.0 if arr.dtype == np.uint16 else 255.0)
        img = Image.fromarray(arr, mode='F')
        pil_mode = 'F'
    else:
        img = Image.open(path).convert(mode)
        pil_mode = mode
    img = _to_16_9(img, resize_fn.interpolation)
    w, h = img.size
    if w != h:
        s = max(w, h)
        bg = Image.new(pil_mode, (s, s), 0)
        bg.paste(img, ((s - w) // 2, (s - h) // 2))
        img = bg
    return transforms.ToTensor()(resize_fn(img)).clamp(0.0, 1.0)


# ==================== TRAIN-TIME AUGMENTATION ====================
def _channel_roles():
    """
    Return (mask_channels, photo_channels) for the current combo. Only photo
    channels (gray / r / g / b) get brightness/contrast jitter.
    """
    chans = config.CHANNELS
    mask_chs  = [i for i, c in enumerate(chans) if c == "mask"]
    photo_chs = [i for i, c in enumerate(chans) if c in ("gray", "r", "g", "b")]
    return mask_chs, photo_chs


def augment_stack(x):
    """
    Apply random flips, rotation, and translation to all channels together so
    they stay aligned, plus brightness/contrast jitter on photo channels only.
    """
    x = x.clone()
    mask_chs, photo_chs = _channel_roles()

    if random.random() < config.AUG_FLIP_P:
        x = torch.flip(x, dims=[2])
    if random.random() < config.AUG_VFLIP_P:
        x = torch.flip(x, dims=[1])

    angle = random.uniform(-config.AUG_ROT_DEG, config.AUG_ROT_DEG)
    H, W = x.shape[1], x.shape[2]
    tx = int(round(random.uniform(-config.AUG_TRANSLATE, config.AUG_TRANSLATE) * W))
    ty = int(round(random.uniform(-config.AUG_TRANSLATE, config.AUG_TRANSLATE) * H))
    if angle != 0.0 or tx != 0 or ty != 0:
        masks_before = {c: x[c:c + 1].clone() for c in mask_chs}
        x = transforms.functional.affine(
            x, angle=angle, translate=[tx, ty], scale=1.0, shear=[0.0, 0.0],
            interpolation=transforms.InterpolationMode.BILINEAR, fill=0.0)
        for c, mb in masks_before.items():  # nearest keeps the mask binary
            x[c:c + 1] = transforms.functional.affine(
                mb, angle=angle, translate=[tx, ty], scale=1.0, shear=[0.0, 0.0],
                interpolation=transforms.InterpolationMode.NEAREST, fill=0.0)

    for c in photo_chs:
        b   = random.uniform(1.0 - config.AUG_BRIGHTNESS, 1.0 + config.AUG_BRIGHTNESS)
        con = random.uniform(1.0 - config.AUG_CONTRAST,   1.0 + config.AUG_CONTRAST)
        ch   = x[c] * b
        mean = ch.mean()
        x[c] = ((ch - mean) * con + mean).clamp(0.0, 1.0)
    return x


def _meta_vector(row):
    """Normalized metadata for the current MODE (empty when MODE is 0)."""
    meta = []
    if config.MODE in (1, 3):
        meta.append(float(np.clip(
            (row['age'] - config.AGE_MIN) / (config.AGE_MAX - config.AGE_MIN), 0.0, 1.0)))
    if config.MODE in (2, 3):
        meta.append(float(np.clip(
            (row['birth_weight_kg'] - config.BW_MIN) / (config.BW_MAX - config.BW_MIN), 0.0, 1.0)))
    return torch.tensor(meta, dtype=torch.float32)


class CalfDataset(Dataset):
    def __init__(self, dataframe, augment=False):
        self.augment = augment
        self.df = dataframe.reset_index(drop=True)
        img_size = (448, 448)
        resize_img  = transforms.Resize(img_size, interpolation=transforms.InterpolationMode.BICUBIC)
        resize_mask = transforms.Resize(img_size, interpolation=transforms.InterpolationMode.NEAREST)

        print(f"  Caching {len(self.df)} images as combo '{config.COMBO}' "
              f"{config.CHANNELS}...", flush=True)
        H, W = img_size
        need_color = any(c in ("r", "g", "b") for c in config.CHANNELS)
        self.tensors = []
        for _, row in self.df.iterrows():
            # Load only the sources this combo needs
            src = {}
            if "gray" in config.CHANNELS:
                src["gray"] = _load_and_resize(row['rgb_path'], 'L', resize_img)
            if need_color:
                rgb3 = _load_and_resize(row['rgb_path'], 'RGB', resize_img)
                src["r"], src["g"], src["b"] = rgb3[0:1], rgb3[1:2], rgb3[2:3]
            if "depth" in config.CHANNELS:
                src["depth"] = _load_and_resize(row['depth_path'], 'D', resize_img)
            if "mask" in config.CHANNELS:
                src["mask"] = _load_and_resize(row['mask_path'], 'L', resize_mask)
            black = torch.zeros(1, H, W)
            chans = [black if c == "black" else src[c] for c in config.CHANNELS]
            self.tensors.append(torch.cat(chans, dim=0))

        self.targets    = []
        self.metas      = []
        self.img_fnames = self.df['rgb_fname'].tolist()
        for _, row in self.df.iterrows():
            self.targets.append(torch.tensor([row['target_scaled']], dtype=torch.float32))
            self.metas.append(_meta_vector(row))

    def __len__(self): return len(self.df)

    def __getitem__(self, idx):
        x = self.tensors[idx]
        if self.augment:
            x = augment_stack(x)
        return x, self.metas[idx], self.targets[idx], self.img_fnames[idx]

# ==================== MODEL ====================
def build_backbone(name):
    """
    Load a pretrained torchvision backbone without its classification head.
    Returns (backbone, feature_dim).
    """
    if name == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT); m.fc = nn.Identity()
    elif name == "resnet34":
        m = models.resnet34(weights=models.ResNet34_Weights.DEFAULT); m.fc = nn.Identity()
    elif name == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.DEFAULT); m.fc = nn.Identity()
    elif name == "mobilenet_v3_small":
        m = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT); m.classifier = nn.Identity()
    elif name == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT); m.classifier = nn.Identity()
    elif name == "efficientnet_b1":
        m = models.efficientnet_b1(weights=models.EfficientNet_B1_Weights.DEFAULT); m.classifier = nn.Identity()
    elif name == "efficientnet_b2":
        m = models.efficientnet_b2(weights=models.EfficientNet_B2_Weights.DEFAULT); m.classifier = nn.Identity()
    elif name == "efficientnet_b3":
        m = models.efficientnet_b3(weights=models.EfficientNet_B3_Weights.DEFAULT); m.classifier = nn.Identity()
    elif name == "efficientnet_b4":
        m = models.efficientnet_b4(weights=models.EfficientNet_B4_Weights.DEFAULT); m.classifier = nn.Identity()
    elif name == "mobilenet_v3_large":
        m = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.DEFAULT); m.classifier = nn.Identity()
    else:
        raise ValueError(f"Unsupported backbone: {name}")
    # Get the feature dimension with a dummy forward pass
    m.eval()
    with torch.no_grad():
        feat_dim = m(torch.zeros(1, 3, 224, 224)).shape[1]
    return m, feat_dim


class CalfWeightModel(nn.Module):
    def __init__(self, backbone_name, meta_dim=0):
        super().__init__()
        self.backbone, feat_dim = build_backbone(backbone_name)
        self.regressor = nn.Sequential(
            nn.Linear(feat_dim + meta_dim, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.4), nn.Linear(256, 1)
        )

    def forward(self, x, meta):
        return self.regressor(torch.cat([self.backbone(x), meta], dim=1))

# ==================== HELPERS ====================
class SimpleScaler:
    """Z-score the target (in log space if LOGTARGET). inverse() returns kg."""
    def __init__(self): self.m, self.s = 0, 1
    def fit(self, v):
        lv = np.log(v) if config.LOGTARGET else v
        self.m, self.s = lv.mean(), (lv.std() if lv.std() > 0 else 1.0)
    def transform(self, v):
        lv = np.log(v) if config.LOGTARGET else v
        return (lv - self.m) / self.s
    def inverse(self, v):
        z = (v * self.s) + self.m
        return np.exp(z) if config.LOGTARGET else z

def run_epoch(model, loader, criterion, device, optimizer=None):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()
    losses = []
    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for imgs, metas, targets, _ in loader:
            imgs, metas, targets = imgs.to(device), metas.to(device), targets.to(device)
            if is_train:
                optimizer.zero_grad()
            loss = criterion(model(imgs, metas), targets)
            if is_train:
                loss.backward()
                optimizer.step()
            losses.append(loss.item())
    return float(np.mean(losses))

# ==================== PREDICTION HELPERS ====================
def predict(model, loader, scaler, device):
    model.eval()
    preds, truths, fnames = [], [], []
    with torch.no_grad():
        for imgs, metas, targets, img_fnames in loader:
            out = model(imgs.to(device), metas.to(device))
            preds.extend(scaler.inverse(out.cpu().numpy()).flatten())
            truths.extend(scaler.inverse(targets.cpu().numpy()).flatten())
            fnames.extend(img_fnames)
    return preds, truths, fnames

def evaluate_val(model, loader, scaler, device):
    """Metrics on validation predictions in kg."""
    p, t, _ = predict(model, loader, scaler, device)
    return calculate_metrics(t, p)

# ==================== AGGREGATION HELPER ====================
def aggregate_predictions(csv_path: str):
    """
    Take the median prediction per (calf, date), then compute per-animal and
    global metrics.
    """
    df = pd.read_csv(csv_path)

    def parse_fname(fname):
        parts = os.path.basename(fname).replace('.png', '').split('_')
        return (parts[0] if len(parts) > 0 else None,
                parts[1] if len(parts) > 1 else None)

    parsed = df['rgb_fname'].apply(
        lambda f: pd.Series(parse_fname(f), index=['date', 'calf_id'])
    )
    df = pd.concat([df, parsed], axis=1)

    agg = (
        df.groupby(['calf_id', 'date'])
        .agg(
            truth=('truth', 'median'),
            prediction_median=('prediction', 'median'),
            n_images=('prediction', 'count'),
        )
        .reset_index()
    )
    agg['abs_error'] = np.abs(agg['prediction_median'] - agg['truth'])
    agg['mape'] = agg['abs_error'] / agg['truth'] * 100

    stats_cols = ["MAPE", "MAE", "RMSE", "R2"]
    per_animal = []
    for calf_id, grp in agg.groupby('calf_id'):
        if len(grp) < 2:
            print(f"  [warn] calf {calf_id} has only {len(grp)} day(s) — R2 will be NaN")
        m = calculate_metrics(grp['truth'], grp['prediction_median'])
        m['calf_id'] = calf_id
        m['n_days'] = len(grp)
        per_animal.append(m)
    pa_df = pd.DataFrame(per_animal)

    global_metrics = calculate_metrics(agg['truth'], agg['prediction_median'])
    return agg, pa_df, global_metrics

# ==================== ONE LOAO FOLD ====================
def run_one_animal(test_id, master_df, seed):
    """Train and evaluate one fold with test_id held out. Returns a dict of
    test metrics, or None if the fold cannot be evaluated."""
    val_ids = pick_val_ids(test_id, seed)
    holdout = set([test_id] + val_ids)

    test_df  = master_df[master_df['calf_id'] == test_id].copy()
    val_df   = master_df[master_df['calf_id'].isin(val_ids)].copy()
    train_df = master_df[~master_df['calf_id'].isin(holdout)].copy()

    print(f"\n{'='*70}\nLOAO test={test_id}   val={sorted(val_ids)}\n{'='*70}")
    print(f"  Images — train: {len(train_df)}  val: {len(val_df)}  test: {len(test_df)}")
    if len(test_df) == 0 or len(val_df) == 0:
        print(f"  [skip] test={test_id}: {len(test_df)} test / {len(val_df)} val images — cannot evaluate.")
        return None

    # Fit the target scaler on training data only
    scaler = SimpleScaler()
    scaler.fit(train_df[config.TARGET_COL])
    for d in (train_df, val_df, test_df):
        d['target_scaled'] = scaler.transform(d[config.TARGET_COL])

    # BatchNorm fails on a batch of size 1
    _drop_last = (len(train_df) % config.BATCH_SIZE == 1)
    train_loader = DataLoader(CalfDataset(train_df, augment=config.AUGMENT),
                              batch_size=config.BATCH_SIZE, shuffle=True, drop_last=_drop_last)
    val_loader   = DataLoader(CalfDataset(val_df,  augment=False), batch_size=config.BATCH_SIZE)
    test_loader  = DataLoader(CalfDataset(test_df, augment=False), batch_size=config.BATCH_SIZE)

    n_meta = {0: 0, 1: 1, 2: 1, 3: 2}[config.MODE]
    model = CalfWeightModel(config.BACKBONE, meta_dim=n_meta).to(config.DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY)
    criterion = lambda pred, target: asymmetric_mse(pred, target, config.ALPHA)

    loss_dir = os.path.join(config.OUTPUT_DIR, "loss_curves")
    os.makedirs(loss_dir, exist_ok=True)
    ckpt_path = os.path.join(loss_dir, f"best_{test_id}.pt")
    early_stopping = EarlyStopping(patience=config.EARLY_STOP_PATIENCE, path=ckpt_path)

    epochs_log = []
    for epoch in range(config.NUM_EPOCHS):
        t0 = time.perf_counter()
        tr_loss = run_epoch(model, train_loader, criterion, config.DEVICE, optimizer)
        va_loss = run_epoch(model, val_loader,   criterion, config.DEVICE)
        val_m   = evaluate_val(model, val_loader, scaler, config.DEVICE)
        epoch_time = time.perf_counter() - t0

        early_stopping(val_m['MAPE'], model, epoch + 1)
        epochs_log.append({'epoch': epoch + 1, 'train_loss': tr_loss, 'val_loss': va_loss,
                           'val_mape': val_m['MAPE'], 'val_r2': val_m['R2'],
                           'epoch_time_sec': epoch_time})
        if (epoch + 1) % 5 == 0:
            print(f"  Epoch {epoch+1:3d}  train {tr_loss:.4f}  val {va_loss:.4f}"
                  f"  vMAPE {val_m['MAPE']:.2f}%  vR2 {val_m['R2']:.3f}  {epoch_time:.1f}s"
                  f"  best {early_stopping.best_epoch}  ES {early_stopping.counter}/{config.EARLY_STOP_PATIENCE}")
        if early_stopping.early_stop:
            print(f"  Early stopping at epoch {epoch + 1}")
            break

    # Run inference with the best checkpoint
    model.load_state_dict(torch.load(ckpt_path, weights_only=True))
    t_inf = time.perf_counter()
    best_p, test_t, test_fnames = predict(model, test_loader, scaler, config.DEVICE)
    inference_time = time.perf_counter() - t_inf

    # Save the training log
    pd.DataFrame(epochs_log).to_csv(os.path.join(loss_dir, f"loss_log_{test_id}.csv"), index=False)

    # Save per-image predictions
    pred_path = os.path.join(config.ANIMAL_DIR, f"calf_{test_id}_preds.csv")
    pred = np.array(best_p); truth = np.array(test_t)
    pd.DataFrame({
        'rgb_fname': test_fnames, 'truth': test_t, 'prediction': best_p,
        'abs_error': np.abs(pred - truth), 'mape': np.abs(pred - truth) / truth * 100,
    }).to_csv(pred_path, index=False)

    # Per-image metrics
    img_m = calculate_metrics(test_t, best_p)
    # Metrics on the daily median predictions
    _, pa_df, _ = aggregate_predictions(pred_path)
    am = pa_df.iloc[0].to_dict()
    epoch_times = [e['epoch_time_sec'] for e in epochs_log]
    print(f"  [test {test_id}] agg MAPE={am['MAPE']:.2f}%  R2={am['R2']:.3f}  "
          f"(per-image MAPE={img_m['MAPE']:.2f}%)  "
          f"best_epoch={early_stopping.best_epoch}  infer={inference_time:.2f}s")
    return {
        'calf_id': test_id, 'MAPE': am['MAPE'], 'MAE': am['MAE'], 'RMSE': am['RMSE'],
        'R2': am['R2'],
        'img_MAPE': img_m['MAPE'], 'img_MAE': img_m['MAE'],
        'img_RMSE': img_m['RMSE'], 'img_R2': img_m['R2'],
        'n_days': int(am['n_days']), 'n_images': len(test_fnames),
        'best_epoch': early_stopping.best_epoch, 'n_epochs': len(epochs_log),
        'epoch_time_mean': float(np.mean(epoch_times)),
        'inference_time_sec': inference_time, '_epoch_times': epoch_times,
    }

# ==================== MAIN ====================
def main():
    seed_everything(config.SPLIT_SEED)

    # Match each weight record with its RGB, depth, and mask images
    merged_df = load_and_merge_csvs()
    rgb_files   = set(os.listdir(config.IMAGE_DIR))
    depth_files = set(os.listdir(config.DEPTH_DIR))
    mask_files  = set(os.listdir(config.MASK_DIR))

    matched_data = []
    skipped_masks = []
    for _, row in tqdm(merged_df.iterrows(), total=len(merged_df), desc="Matching files"):
        date_str, cid = row['img_date'], row['calf_id']
        prefix = f"{date_str}_{cid}_"
        rgb_matches = [
            f for f in rgb_files
            if f.startswith(prefix) and not f.endswith(('_mask.png', '_depth.png'))
        ]
        for rgb_fname in rgb_matches:
            stem = rgb_fname.replace('.png', '')
            mask_fname  = f"{stem}_mask.png"
            depth_fname = f"{stem}_depth.png"
            if mask_fname in mask_files and depth_fname in depth_files:
                mask_arr = np.array(
                    Image.open(os.path.join(config.MASK_DIR, mask_fname))
                    .convert('L')
                    .resize((448, 448), Image.NEAREST)
                )
                if (mask_arr > 127).sum() < 100:
                    skipped_masks.append(mask_fname)
                    continue
                row_dict = row.to_dict()
                row_dict.update({
                    'rgb_fname':  rgb_fname,
                    'rgb_path':   os.path.join(config.IMAGE_DIR, rgb_fname),
                    'mask_path':  os.path.join(config.MASK_DIR, mask_fname),
                    'depth_path': os.path.join(config.DEPTH_DIR, depth_fname),
                })
                matched_data.append(row_dict)

    if skipped_masks:
        print(f"\n  [warn] Skipped {len(skipped_masks)} near-zero mask(s).")
    if not matched_data:
        print("Error: 0 matches found.")
        return
    master_df = pd.DataFrame(matched_data)
    master_df = master_df.sort_values('rgb_fname').reset_index(drop=True)

    # MODE 2/3 needs birth weight as an input
    if config.MODE in (2, 3):
        before = len(master_df)
        master_df = master_df.dropna(subset=['birth_weight_kg'])
        if before - len(master_df):
            print(f"  [MODE={config.MODE}] dropped {before - len(master_df)} row(s) missing birth_weight_kg")

    # Run all folds
    print(f"\n{'#'*70}\nLOAO-ABLATION over {len(config.ALL_IDS)} animals  "
          f"backbone={config.BACKBONE}  combo={config.COMBO} {config.CHANNELS}  "
          f"aug={config.AUG_LEVEL}  seed={config.SPLIT_SEED}\n{'#'*70}")
    results = []
    for i, test_id in enumerate(config.ALL_IDS):
        print(f"\n########## Fold {i+1}/{len(config.ALL_IDS)} ##########")
        r = run_one_animal(test_id, master_df, config.SPLIT_SEED)
        if r is not None:
            results.append(r)
    if not results:
        print("Error: no evaluable animals.")
        return

    res_df = pd.DataFrame([{k: v for k, v in r.items() if k != '_epoch_times'} for r in results])
    res_df.to_csv(os.path.join(config.OUTPUT_DIR, "per_animal_metrics.csv"), index=False)

    # Global metrics on daily median predictions
    pooled = pd.concat(
        [aggregate_predictions(os.path.join(config.ANIMAL_DIR, f"calf_{r['calf_id']}_preds.csv"))[0]
         for r in results],
        ignore_index=True)
    pooled.to_csv(os.path.join(config.OUTPUT_DIR, "aggregated_predictions_all.csv"), index=False)
    global_metrics = calculate_metrics(pooled['truth'], pooled['prediction_median'])

    # Global metrics on individual images
    pooled_img = pd.concat(
        [pd.read_csv(os.path.join(config.ANIMAL_DIR, f"calf_{r['calf_id']}_preds.csv"))
         for r in results],
        ignore_index=True)
    img_global = calculate_metrics(pooled_img['truth'], pooled_img['prediction'])

    # Timing
    all_epoch_times = [t for r in results for t in r['_epoch_times']]
    inf_times = [r['inference_time_sec'] for r in results]
    metric_cols = ["MAPE", "MAE", "RMSE", "R2"]

    summary_path = os.path.join(config.OUTPUT_DIR, "statistical_summary.txt")
    with open(summary_path, "w") as f:
        f.write(f"=== LOAO-ABLATION SUMMARY: {config.BATCH_NAME} ===\n")
        f.write(f"backbone={config.BACKBONE}  alpha={config.ALPHA}  lr={config.LEARNING_RATE}  "
                f"combo={config.COMBO} {config.CHANNELS}  aug_level={config.AUG_LEVEL}  "
                f"mode={config.MODE}  seed={config.SPLIT_SEED}\n")
        f.write(f"n_animals={len(results)}\n\n")

        f.write("=== HEADLINE (aggregated median per animal-day) ===\n")
        f.write(f"  Global (pooled over all {len(pooled)} animal-days):\n")
        for k in metric_cols:
            f.write(f"    {k}: {global_metrics[k]:.4f}\n")
        f.write("  Per-animal mean +/- sd (across the held-out animals):\n")
        for k in metric_cols:
            f.write(f"    {k}: {res_df[k].mean():.4f} +/- {res_df[k].std():.4f}\n")

        f.write("\n=== PER-IMAGE (no median aggregation) ===\n")
        f.write(f"  Global (pooled over all {len(pooled_img)} test images):\n")
        for k in metric_cols:
            f.write(f"    {k}: {img_global[k]:.4f}\n")
        f.write("  Per-animal mean +/- sd (across the held-out animals):\n")
        for k in metric_cols:
            f.write(f"    {k}: {res_df['img_' + k].mean():.4f} +/- {res_df['img_' + k].std():.4f}\n")

        f.write("\n=== TIMING ===\n")
        f.write(f"  epoch runtime (s) over {len(all_epoch_times)} epochs: "
                f"{np.mean(all_epoch_times):.3f} +/- {np.std(all_epoch_times):.3f}\n")
        f.write(f"  inference time per test animal (s) over {len(inf_times)} animals: "
                f"{np.mean(inf_times):.3f} +/- {np.std(inf_times):.3f}\n")
        f.write(f"  total epochs trained: {int(res_df['n_epochs'].sum())}\n")

        f.write("\n=== PER-ANIMAL DETAIL (agg = median per day; img = per-image) ===\n")
        f.write(f"{'calf_id':<9}{'n_days':>7}{'n_img':>7}{'aggMAPE':>9}{'aggR2':>8}"
                f"{'imgMAPE':>9}{'imgR2':>8}{'MAE':>8}{'RMSE':>8}{'best_ep':>8}{'inf_s':>8}\n")
        f.write("-" * 92 + "\n")
        for _, row in res_df.iterrows():
            f.write(f"{str(row['calf_id']):<9}{int(row['n_days']):>7}{int(row['n_images']):>7}"
                    f"{row['MAPE']:>9.2f}{row['R2']:>8.3f}"
                    f"{row['img_MAPE']:>9.2f}{row['img_R2']:>8.3f}"
                    f"{row['MAE']:>8.2f}{row['RMSE']:>8.2f}"
                    f"{int(row['best_epoch']):>8}{row['inference_time_sec']:>8.2f}\n")

    print(f"\n{'='*70}")
    print(f"LOAO global aggregated  MAPE: {global_metrics['MAPE']:.4f}   R2: {global_metrics['R2']:.4f}")
    print(f"LOAO global per-image   MAPE: {img_global['MAPE']:.4f}   R2: {img_global['R2']:.4f}")
    print(f"per-animal MAPE mean+/-sd: {res_df['MAPE'].mean():.4f} +/- {res_df['MAPE'].std():.4f}")
    print(f"epoch {np.mean(all_epoch_times):.2f}s   inference/animal {np.mean(inf_times):.3f}s")
    print(f"Results saved to: {config.OUTPUT_DIR}\n{'='*70}")

if __name__ == "__main__":
    main()
