"""Group CSIRO photographs and their labels by state and sampling date."""
import argparse
import hashlib
import shutil
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
PARTS = ("train", "late_dates", "new_state")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest():
    """Each field visit stays in one partition, even when it spans several photos."""
    m = pd.read_csv(ROOT / "split_manifest.csv").set_index("image_path").sort_index()
    if not m.index.is_unique or not m.sha256.is_unique or set(m.partition) != set(PARTS):
        raise ValueError("Image paths and content hashes must identify unique records")
    dates = pd.to_datetime(m.Sampling_Date, format="%Y/%m/%d")
    if m.groupby(dates).partition.nunique().max() != 1:
        raise ValueError("A sampling date crosses partitions")
    if not m.State.eq("NSW").equals(m.partition.eq("new_state")):
        raise ValueError("The regional holdout must contain exactly the NSW images")
    if dates[m.partition.eq("train")].max() >= dates[m.partition.eq("late_dates")].min():
        raise ValueError("Training dates must precede the late-date holdout")
    return m


def prepare(source, dest):
    m = manifest()
    lines = (ROOT / "data-sha256.txt").read_text().splitlines()
    hashes = {name: digest for digest, name in (line.split(maxsplit=1) for line in lines)}
    # Windows archives may use CRLF. Only the text file gets this conversion.
    raw = (source / "train.csv").read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != hashes.pop("train.csv"):
        raise ValueError("Original label table differs from the reference release")
    if hashes != m.sha256.to_dict():
        raise ValueError("Image hashes differ between the manifest and the original release")
    labels = pd.read_csv(source / "train.csv")
    if set(labels.image_path) != set(m.index):
        raise ValueError("Labelled photos differ from the locked manifest")
    if dest.exists():
        raise FileExistsError(f"Choose a new output directory: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Publish the split only after all three groups pass their image checks.
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        staging = Path(tmp) / "split"
        for part in PARTS:
            paths = m[m.partition.eq(part)].index
            folder = staging / part
            folder.mkdir(parents=True)
            labels[labels.image_path.isin(paths)].to_csv(folder / "labels.csv", index=False)
            for name in paths:
                if sha256(source / name) != m.at[name, "sha256"]:
                    raise ValueError(f"Image checksum mismatch: {name}")
                target = folder / name
                target.parent.mkdir(exist_ok=True)
                shutil.copyfile(source / name, target)
        staging.rename(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.dest)
