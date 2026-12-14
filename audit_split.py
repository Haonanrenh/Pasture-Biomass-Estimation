"""Check the field splits and recompute the reported scores from individual predictions."""
import argparse
import hashlib
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.testing import assert_allclose
from PIL import Image
from sklearn.metrics import r2_score

from biomass import ROUTES, TARGETS, WEIGHTS, load_models, records
from fixed_split import PARTS, ROOT, manifest


def check_pixels(source, table):
    # Different JPEG metadata can give identical pixels different file hashes.
    seen = {}
    for name, part in table.partition.items():
        with Image.open(source / part / name) as image:
            digest = hashlib.sha256(image.convert("RGB").tobytes()).digest()
        if seen.setdefault(digest, part) != part:
            raise ValueError(f"Duplicate pixels across partitions: {name}")


def check_scores(groups, results):
    predictions = pd.read_csv(results / "holdout_predictions.csv")
    metrics = pd.read_csv(results / "metrics.csv").set_index(["split", "route"])
    if not metrics.index.is_unique:
        raise ValueError("Duplicate split and route in metrics.csv")
    expected = set(product(PARTS[1:], ROUTES))
    # Iterating only over the saved rows would miss an entirely absent route.
    by_model = predictions.groupby(["split", "route"], dropna=False)
    if set(metrics.index) != expected or set(by_model.groups) != expected:
        raise ValueError("Expected one result for each of eight routes on both holdouts")

    for key, rows in by_model:
        part, route = key
        photos, y = groups[part]
        rows = rows.set_index("image_path").sort_index()
        if not rows.index.is_unique:
            raise ValueError(f"Duplicate prediction for {part}/{route}")
        if not rows.index.equals(photos.index):
            raise ValueError(f"Wrong image list for {part}/{route}")
        for field in ("State", "Sampling_Date"):
            if not rows[field].equals(photos[field]):
                raise ValueError(f"Wrong {field} for {part}/{route}")
        actual = rows[["actual_" + t for t in TARGETS]].to_numpy()
        pred = rows[["pred_" + t for t in TARGETS]].to_numpy()
        assert_allclose(actual, y, rtol=0, atol=1e-10)
        if not np.isfinite(pred).all() or (pred < 0).any():
            raise ValueError(f"Invalid predicted mass for {part}/{route}")
        if route != "mean":
            assert_allclose(pred[:, :2].sum(axis=1), pred[:, 3])
            assert_allclose(pred[:, :3].sum(axis=1), pred[:, 4])

        # Flatten in photo order so each set of five weights applies to one plot.
        score = r2_score(y.ravel(), pred.ravel(), sample_weight=np.tile(WEIGHTS, len(y)))
        assert_allclose(score, metrics.at[key, "weighted_r2"], atol=1e-10)
        assert_allclose(np.abs(y - pred).mean(axis=0), metrics.loc[key, TARGETS])
    return len(metrics), len(predictions)


def main(source):
    table = manifest()
    groups = {part: records(source / part, part) for part in PARTS}
    check_pixels(source, table)
    for part in PARTS[1:]:
        try:
            records(source / part, "train")
        except ValueError:
            continue
        raise ValueError(f"Training loader accepted {part}")
    models = load_models()
    n_scores, n_predictions = check_scores(groups, ROOT / "results")
    print(f"Verified {len(table)} photos and {len(models)} models.")
    print(f"Recomputed {n_scores} metric rows from {n_predictions} predictions.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split_root", type=Path)
    main(parser.parse_args().split_root)
