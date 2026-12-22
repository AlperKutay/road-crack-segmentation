"""Dataset access: DeepCrack (train / val / test), CrackForest (CFD, test only) and Crack500 (official crops).

Every loader returns (name, bgr uint8 HxWx3, mask bool HxW).
"""
from pathlib import Path
import random

import cv2
import numpy as np
import scipy.io as sio

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
VAL_FRACTION = 0.10
SPLIT_SEED = 0
# Crack500 photographs that are in two splits, as copies rotated by 90 or 180 degrees. The official
# test crops stay as they are; the copies are left out of training and validation.
CRACK500_IN_TEST = {"20160328_154452", "20160328_154454", "20160329_103609", "20160329_103800", "20160329_111111", "20160329_103807"}
CRACK500_VAL_IN_TRAIN = {"20160328_151244", "20160328_151057"}


def crack500_photo(name):
    """Name of the photograph a crop was cut from: <photo>_<x>_<y>."""
    return name.rsplit("_", 2)[0]


def _crack500_names(split):
    names = sorted(p.stem for p in (DATA / "Crack500" / split).glob("*.jpg"))
    drop = {"train": CRACK500_IN_TEST, "val": CRACK500_IN_TEST | CRACK500_VAL_IN_TRAIN, "test": set()}[split]
    return [n for n in names if crack500_photo(n) not in drop]


def _deepcrack_names(split):
    folder = "train" if split in ("train", "val", "trainval") else "test"
    names = sorted(p.stem for p in (DATA / "DeepCrack" / f"{folder}_img").glob("*.jpg"))
    if folder == "test" or split == "trainval":
        return folder, names
    # fixed 90 / 10 split of the official training set
    shuffled = names[:]
    random.Random(SPLIT_SEED).shuffle(shuffled)
    n_val = round(len(shuffled) * VAL_FRACTION)
    val = sorted(shuffled[:n_val])
    train = sorted(shuffled[n_val:])
    return folder, (val if split == "val" else train)


def list_items(dataset, split="test"):
    """Names of the images in a split. dataset: 'deepcrack' | 'cfd' | 'crack500'."""
    if dataset == "crack500":
        return _crack500_names(split)
    if dataset == "deepcrack":
        return _deepcrack_names(split)[1]
    if dataset == "cfd":
        # 118 images have a ground truth; the image folder also holds unlabelled extras
        return sorted(p.stem for p in (DATA / "CFD" / "groundTruth").glob("*.mat"))
    raise ValueError(dataset)


def load(dataset, name, split="test"):
    if dataset == "crack500":
        f = DATA / "Crack500" / split / name
        return cv2.imread(f"{f}.jpg"), cv2.imread(f"{f}.png", cv2.IMREAD_GRAYSCALE) > 127
    if dataset == "deepcrack":
        folder = "train" if split in ("train", "val", "trainval") else "test"
        img = cv2.imread(str(DATA / "DeepCrack" / f"{folder}_img" / f"{name}.jpg"))
        lab = cv2.imread(str(DATA / "DeepCrack" / f"{folder}_lab" / f"{name}.png"), cv2.IMREAD_GRAYSCALE)
        return img, lab > 127
    if dataset == "cfd":
        img = cv2.imread(str(DATA / "CFD" / "image" / f"{name}.jpg"))
        seg = sio.loadmat(str(DATA / "CFD" / "groundTruth" / f"{name}.mat"))["groundTruth"][0, 0]["Segmentation"]
        # region ids: 1 = pavement, 2 = crack; 3/4 (22 files) are mostly pavement islands enclosed by a crack
        return img, seg == 2
    raise ValueError(dataset)


def iter_split(dataset, split="test"):
    for name in list_items(dataset, split):
        img, mask = load(dataset, name, split)
        yield name, img, mask
