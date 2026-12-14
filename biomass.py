"""Train and evaluate on labeled CSIRO photos or predict for one RGB image."""
import argparse
import json
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import torch
import timm
from safetensors.torch import load_file
from torchvision.models import resnet18
from torchvision.transforms.functional import normalize, pil_to_tensor

from fixed_split import ROOT, manifest, sha256

TARGETS = ["Dry_Green_g", "Dry_Clover_g", "Dry_Dead_g", "GDM_g", "Dry_Total_g"]
WEIGHTS = np.array([0.1, 0.1, 0.1, 0.2, 0.5])
# The raw variants use the same bins but omit the scale floor in design().
FEATURES = {
    "mean": (),
    "appearance_raw": ("appearance",),
    "fusion_raw": ("appearance", "resnet"),
    "appearance": ("appearance",),
    "resnet": ("resnet",),
    "fusion": ("appearance", "resnet"),
    "dino_cls": ("dino_cls",),
    "dino_pooled": ("dino_cls", "dino_patch"),
}
ROUTES = list(FEATURES)
DEPLOYED = "dino_pooled"


def score(actual, predicted):
    """Compute one weighted R² per split, with a common mean for all five targets."""
    center = np.average(actual.mean(axis=0), weights=WEIGHTS)
    residual = np.sum(WEIGHTS * (actual - predicted) ** 2)
    total = np.sum(WEIGHTS * (actual - center) ** 2)
    return 1 - residual / total


def components_to_five(predicted):
    # Clip each component before summing so GDM and total agree with the reported masses.
    base = np.maximum(predicted, 0)
    return np.column_stack([base, base[:, :2].sum(axis=1), base.sum(axis=1)])


def encoder():
    model = resnet18()
    model.load_state_dict(torch.load(ROOT / "models/resnet18-f37072fd.pth", map_location="cpu", weights_only=True))
    model.fc = torch.nn.Identity()
    return model.eval()


def describe(image):
    """Summarize color and edge strength without using field metadata."""
    thumb = image.resize((256, 128), Image.Resampling.BILINEAR)
    hsv = np.asarray(thumb.convert("HSV"), dtype=float) / 255
    rgb = np.asarray(thumb, dtype=float) / 255
    gray = np.asarray(thumb.convert("L"), dtype=float) / 255
    dy, dx = np.gradient(gray)
    channels = [*hsv.transpose(2, 0, 1), 2*rgb[:, :, 1]-rgb[:, :, 0]-rgb[:, :, 2], np.hypot(dx, dy)]
    bounds = [(0, 1), (0, 1), (0, 1), (-2, 2), (0, 1)]
    histograms = [np.histogram(c, bins=12, range=span)[0]/c.size for c, span in zip(channels, bounds)]
    return np.concatenate(histograms)


def half_views(photo, size):
    """Split the 2:1 field photograph before resizing to avoid squeezing the leaves."""
    w, h = photo.size
    result = []
    for left, right in [(0, w // 2), (w // 2, w)]:
        view = photo.crop((left, 0, right, h)).resize((size, size), Image.Resampling.BILINEAR)
        result.append(normalize(pil_to_tensor(view).float() / 255,
                                [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]))
    return torch.stack(result)


@torch.inference_mode()
def features(paths, routes):
    """Share one encoder pass per photo across all routes that use that encoder."""
    required = {key for route in routes for key in FEATURES[route]}
    output = {key: [] for key in required}
    residual = encoder() if "resnet" in required else None
    transformer = None
    if "dino_cls" in required:
        transformer = timm.create_model("vit_small_patch14_dinov2.lvd142m",
                                        pretrained=False, dynamic_img_size=True)
        transformer.load_state_dict(load_file(str(ROOT / "models/dinov2-small.safetensors")))
        transformer.eval()
    for path in paths:
        with Image.open(path) as source:
            photo = source.convert("RGB")
        if "appearance" in required:
            output["appearance"].append(describe(photo))
        if residual is not None:
            output["resnet"].append(residual(half_views(photo, 224)).mean(0).numpy())
        if transformer is not None:
            tokens = transformer.forward_features(half_views(photo, 336))
            output["dino_cls"].append(tokens[:, 0].mean(0).numpy())
            if "dino_patch" in required:
                # Only spatial tokens belong to the 24 x 24 grid in each half.
                # Average over both halves and all patches, keeping 384 channels.
                patches = tokens[:, transformer.num_prefix_tokens:]
                output["dino_patch"].append(patches.mean(dim=(0, 1)).numpy())
    return {key: np.asarray(values, dtype=float) for key, values in output.items()}


def design(blocks, route, scalers=None):
    """Fit one scaler per block during training and reuse it for both holdouts."""
    selected = [blocks[key] for key in FEATURES[route]]
    if scalers is None:
        scalers = [StandardScaler().fit(x) for x in selected]
        if route in ("appearance", "fusion"):
            # A one-percentage-point floor limits amplification of nearly empty bins.
            scalers[0].scale_ = np.maximum(scalers[0].scale_, 0.01)
    # Dividing by sqrt(width) keeps a wide block from dominating by size alone.
    x = np.column_stack([
        scaler.transform(block) / np.sqrt(block.shape[1])
        for block, scaler in zip(selected, scalers, strict=True)
    ])
    return x, scalers


def fit(blocks, y, route):
    if route == "mean":
        # The baseline uses the recorded mean of each target, including both totals.
        return {"route": route, "mean": y.mean(axis=0)}
    x, scalers = design(blocks, route)
    model = Ridge(alpha=1.0).fit(x, y[:, :3])
    return {"route": route, "scalers": scalers, "regression": model}


def predict(model, blocks):
    if model["route"] == "mean":
        return np.tile(model["mean"], (len(next(iter(blocks.values()))), 1))
    x, _ = design(blocks, model["route"], model["scalers"])
    return components_to_five(model["regression"].predict(x))


def records(folder, part):
    """Align all five measurements per photo with the manifest and verify each JPEG."""
    locked = manifest()
    allowed = locked[locked.partition.eq(part)]
    rows = pd.read_csv(folder / "labels.csv")
    metadata = allowed.reindex(rows.image_path)
    for field in ("State", "Sampling_Date"):
        if not np.array_equal(rows[field].to_numpy(), metadata[field].to_numpy()):
            raise ValueError(f"Unexpected image or {field} in {part}")
    wide = rows.pivot(index="image_path", columns="target_name", values="target").sort_index()
    if set(wide.columns) != set(TARGETS) or not wide.index.equals(allowed.index) or wide.isna().any().any():
        raise ValueError(f"Records do not match the locked {part} partition")
    for name in wide.index:
        if sha256(folder / name) != allowed.at[name, "sha256"]:
            raise ValueError(f"Unexpected image bytes in {part}: {name}")
    return allowed, wide[TARGETS].to_numpy()


def train(folder):
    start = time.perf_counter()
    training, y = records(folder, "train")
    blocks = features([folder / name for name in training.index], ROUTES)
    models = {route: fit(blocks, y, route) for route in ROUTES}
    for model in models.values():
        model["training_images"] = training.index.tolist()
        model["training_sha256"] = training.sha256.tolist()
    # Single-image inference needs only the pooled DINOv2 regressor.
    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump(models.pop(DEPLOYED), ROOT / "models/regressor.joblib")
    joblib.dump(models, ROOT / "models/comparison_heads.joblib")
    print(json.dumps({"training_images": len(y), "deployed": DEPLOYED,
                      "fit_seconds": time.perf_counter() - start}, indent=2))


def load_models():
    """Match every saved regression head to the same training photographs."""
    models = joblib.load(ROOT / "models/comparison_heads.joblib")
    models[DEPLOYED] = joblib.load(ROOT / "models/regressor.joblib")
    training = manifest().query("partition == 'train'")
    if set(models) != set(ROUTES):
        raise ValueError("Saved model set does not match the eight feature routes")
    for route, model in models.items():
        if model["route"] != route:
            raise ValueError(f"Wrong regression head for {route}")
        if model["training_images"] != training.index.tolist() or model["training_sha256"] != training.sha256.tolist():
            raise ValueError("Saved estimator has incompatible training provenance")
        scalers = model.get("scalers", [])
        if len(scalers) != len(FEATURES[route]) or any(s.n_samples_seen_ != len(training) for s in scalers):
            raise ValueError(f"Unexpected feature scalers for {route}")
    return models


def evaluate(split_root):
    models = load_models()
    metrics, predictions = [], []
    for part in ("late_dates", "new_state"):
        folder = split_root / part
        test, y = records(folder, part)
        blocks = features([folder / name for name in test.index], ROUTES)
        for route, model in models.items():
            pred = predict(model, blocks)
            metrics.append({"split": part, "route": route, "weighted_r2": score(y, pred),
                            **dict(zip(TARGETS, np.abs(y - pred).mean(axis=0)))})
            rows = test[["State", "Sampling_Date"]].assign(split=part, route=route)
            for i, target in enumerate(TARGETS):
                rows["actual_" + target] = y[:, i]
                rows["pred_" + target] = pred[:, i]
            predictions.append(rows)
    (ROOT / "results").mkdir(exist_ok=True)
    table = pd.DataFrame(metrics)
    table.to_csv(ROOT / "results/metrics.csv", index=False)
    pd.concat(predictions).to_csv(ROOT / "results/holdout_predictions.csv")
    print(table.to_string(index=False))


if __name__ == "__main__":
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--train", type=Path, metavar="TRAIN_ONLY_DIR")
    action.add_argument("--evaluate", type=Path, metavar="SPLIT_ROOT")
    action.add_argument("--predict", type=Path, metavar="JPEG")
    args = parser.parse_args()
    if args.train:
        train(args.train)
    elif args.evaluate:
        evaluate(args.evaluate)
    else:
        model = joblib.load(ROOT / "models/regressor.joblib")
        output = predict(model, features([args.predict], [model["route"]]))[0]
        print(json.dumps(dict(zip(TARGETS, output)), indent=2))
