"""How much do shared photographs between DeepCrack train and test change the test score?

Twelve official test images are not independent of the official training set (checked by file name, by
correlation of 32x32 thumbnails and by eye): the eleven crops 11289-* come from a photograph that also has crops in
the training set, and 11216 is the same picture as training image 11158. This script scores every method
again without them, from the saved predictions. Writes results/report/leakage.json.
"""
import json
import re
from pathlib import Path

import cv2
import numpy as np

from crack import data, metrics

RES = Path(__file__).resolve().parent.parent / "results"
SHARED = [n for n in data.list_items("deepcrack", "test") if n.startswith("11289-")] + ["11216"]


def main():
    names = data.list_items("deepcrack", "test")
    gts = {n: data.load("deepcrack", n, "test")[1] for n in names}
    out = {"shared": SHARED, "n_clean": len(names) - len(SHARED), "f1": {}}
    for d in sorted(p for p in (RES / "pred").iterdir() if (p / "deepcrack").is_dir()):
        cut = 128 if d.name.startswith("classical_") else 127.5
        pred = {n: cv2.imread(str(d / "deepcrack" / f"{n}.png"), cv2.IMREAD_GRAYSCALE) >= cut for n in names}
        f1 = lambda keep: metrics.binary_report([pred[n] for n in keep], [gts[n] for n in keep], tols=(0,))["f1"]
        out["f1"][d.name] = {"all": f1(names), "clean": f1([n for n in names if n not in SHARED])}
    photo = lambda n: re.sub(r"-\d+$", "", n)                    # 11289-1 -> 11289
    train_photos = {photo(n) for n in data.list_items("deepcrack", "train")}
    val = data.list_items("deepcrack", "val")
    out["val_shared"], out["n_val"] = sum(photo(n) in train_photos for n in val), len(val)
    out["crack500"] = {s: {"n": len(data.list_items("crack500", s)), "official": len(list((data.DATA / "Crack500" / s).glob("*.jpg"))),
                           "photos": len({data.crack500_photo(n) for n in data.list_items("crack500", s)}),
                           "crack": float(np.mean([m.mean() for _, _, m in data.iter_split("crack500", s)]))} for s in ("train", "val", "test")}
    out["crack500"]["in_test"], out["crack500"]["val_in_train"] = len(data.CRACK500_IN_TEST), len(data.CRACK500_VAL_IN_TRAIN)
    (RES / "report").mkdir(exist_ok=True)
    (RES / "report" / "leakage.json").write_text(json.dumps(out, indent=1))
    for k, v in out["f1"].items():
        print(f"{k:24s} all {v['all']:.4f}  clean {v['clean']:.4f}  {100 * (v['clean'] - v['all']):+.2f}")


if __name__ == "__main__":
    main()
