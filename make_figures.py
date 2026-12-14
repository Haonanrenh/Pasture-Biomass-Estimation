"""Plot total biomass and select two field photographs by prediction error."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from biomass import ROOT, DEPLOYED

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("split_root", type=Path)
parser.add_argument("out", type=Path)
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=True)
results = ROOT / "results"
all_predictions = pd.read_csv(results / "holdout_predictions.csv")
samples = all_predictions.loc[all_predictions.route.eq(DEPLOYED)].copy()
actual, pred = "actual_Dry_Total_g", "pred_Dry_Total_g"
samples["error"] = (samples[actual] - samples[pred]).abs()
colors = {"late_dates": "#247459", "new_state": "#9D6432"}
labels = {"late_dates": "Late dates", "new_state": "New South Wales"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.constrained_layout.use": True, "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(3.55, 2.65))
for part, group in samples.groupby("split"):
    ax.scatter(group[actual], group[pred], s=15, alpha=.72, lw=0, c=colors[part],
               marker="o" if part == "late_dates" else "^", label=labels[part])
limit = 10 * np.ceil(samples[[actual, pred]].to_numpy().max() / 10)
ax.plot([0, limit], [0, limit], ls="--", lw=.9, color="#666666")
ax.set(xlabel="Measured total dry matter (g)", ylabel="Predicted total dry matter (g)",
       xlim=(0, limit+3), ylim=(0, limit+3))
ax.legend(loc="upper left", frameon=False, fontsize=8)
fig.savefig(args.out / "scatter.pdf")
plt.close(fig)

# Use the lower middle rank for an even sample and break ties by image ID.
ranked = samples.sort_values(["error", "image_path"])
cases = ranked.iloc[[(len(ranked)-1)//2, -1]]
fig, axes = plt.subplots(2, 1, figsize=(3.55, 3.7))
for ax, (rank, (_, row)) in zip(axes, zip(["Central", "Largest"], cases.iterrows())):
    with Image.open(args.split_root / row["split"] / row.image_path) as im:
        ax.imshow(im.resize((640, 320)))
    ax.axis("off")
    ax.set_title(f"{rank} error    Measured {row[actual]:.1f} g    Predicted {row[pred]:.1f} g", fontsize=8.7)
fig.savefig(args.out / "cases.pdf", dpi=170)
plt.close(fig)
cases.to_csv(args.out / "cases.csv", index=False)
print(cases[["image_path", "split", "State", actual, pred, "error"]].to_string(index=False))
cls = all_predictions.loc[all_predictions.route.eq("dino_cls")].set_index("image_path")
for part, group in samples.groupby("split"):
    # Match photographs by ID before comparing the two DINOv2 representations.
    group = group.set_index("image_path")
    baseline = cls.loc[group.index]
    gain = (baseline[pred] - group[actual]).abs() - group.error
    by_date = gain.groupby(group.Sampling_Date).mean()
    print(f"{part}: smaller absolute error on {(gain > 0).sum()}/{len(group)} photos; "
          f"lower MAE on {(by_date > 0).sum()}/{len(by_date)} dates")
    print("Change in total MAE by date (CLS minus pooled, g):")
    print(by_date.round(2).to_string())
    absent = group.actual_Dry_Clover_g.eq(0)
    print(f"Mean clover prediction for {absent.sum()} plots without clover (CLS, pooled): "
          f"{baseline.loc[absent, 'pred_Dry_Clover_g'].mean():.2f}, "
          f"{group.loc[absent, 'pred_Dry_Clover_g'].mean():.2f} g")
    # Define heavy plots from measured mass, independent of the prediction.
    threshold = group[actual].quantile(.75)
    heavy = group[group[actual] >= threshold]
    print(part, "upper-quartile cutoff, count, mean signed error (g) for CLS and pooled:",
          threshold, len(heavy), (baseline.loc[heavy.index, pred] - heavy[actual]).mean(),
          (heavy[pred] - heavy[actual]).mean())
    print("Underestimates in this quartile:", (heavy[pred] < heavy[actual]).sum())
