"""Per-image mean F1 / IoU of every method, from the saved predictions.

Some papers average the score of each image instead of pooling the pixels of the whole test set.
The two numbers differ, so both are stored; summarize.py adds these as f1_img / iou_img.

    python per_image.py
"""
import json
from pathlib import Path

import cv2
import numpy as np

from crack import data

RES = Path(__file__).resolve().parent / "results"


def scores(pred, gt):
    tp = float((pred & gt).sum())
    fp, fn = float((pred & ~gt).sum()), float((~pred & gt).sum())
    return 2 * tp / (2 * tp + fp + fn + 1e-12), tp / (tp + fp + fn + 1e-12)


def main():
    out = {}
    gts = {ds: {n: data.load(ds, n, "test")[1] for n in data.list_items(ds, "test")} for ds in ("deepcrack", "cfd")}
    for d in sorted(p for p in (RES / "pred").iterdir() if p.is_dir()):
        binary = d.name.startswith("classical_")
        out[d.name] = {}
        for ds, masks in gts.items():
            f1s, ious = [], []
            for n, gt in masks.items():
                p = cv2.imread(str(d / ds / f"{n}.png"), cv2.IMREAD_GRAYSCALE)
                f1, iou = scores(p > 127 if binary else p >= 127.5, gt)     # deep maps: probability >= 0.5
                f1s.append(f1)
                ious.append(iou)
            out[d.name][ds] = {"f1_img": float(np.mean(f1s)), "iou_img": float(np.mean(ious))}
    (RES / "per_image.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        print(f"{k:24s} deepcrack F1 {v['deepcrack']['f1_img']:.3f} IoU {v['deepcrack']['iou_img']:.3f}   "
              f"cfd F1 {v['cfd']['f1_img']:.3f} IoU {v['cfd']['iou_img']:.3f}")


if __name__ == "__main__":
    main()
