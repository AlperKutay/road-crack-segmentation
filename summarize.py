"""Collect every experiment into results/summary.json (the single source of the main tables).

    python summarize.py
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

RES = Path(__file__).resolve().parent / "results"
METRICS = ["precision", "recall", "f1", "iou", "miou", "accuracy", "f1_tol2", "f1_tol5",
           "precision_tol5", "recall_tol5", "ods", "ois", "ods_precision", "ods_recall", "ods_threshold",
           "sec_per_image"]
NAMES = {"unet": "U-Net (ResNet-34)", "deeplabv3plus": "DeepLabV3+ (ResNet-34)", "segformer": "SegFormer (MiT-B0)"}
ENH = {"frangi": "Frangi", "gabor": "Gabor bank", "blackhat": "Black-hat", "sobel": "Sobel", "none": "Intensity",
       "canny": "Canny"}


def extra_kinds(extra):
    return [] if extra == "none" else extra.split("+")


def device_label(run):
    """Name of the device a run was trained on (older run files only have the device type)."""
    fallback = {"mps": "Apple GPU (MPS)", "cuda": "CUDA GPU", "cpu": "CPU"}
    return run.get("device_name") or fallback.get(run["device"].split(":")[0], run["device"])


def main():
    cl = json.loads((RES / "classical.json").read_text())
    best = json.loads((RES / "classical_best.json").read_text())
    per_img = json.loads((RES / "per_image.json").read_text())
    methods = []
    for enh, per_ds in cl["enhancers"].items():
        cfg = best["enhancers"][enh]
        thr = "" if enh == "canny" else " + " + {"sauvola": "Sauvola", "otsu": "Otsu", "fixed": "fixed threshold"}[cfg["threshold"]]
        row = {"id": f"classical_{enh}", "family": "classical", "name": f"{ENH[enh]}{thr}", "enhancer": enh,
               "n_runs": 1, "params_million": 0.0, "is_main": enh in cl["ablated"]}
        for ds, rep in per_ds.items():
            row[ds] = {m: {"mean": rep[m], "std": 0.0} for m in METRICS + ["score_sec_per_image"] if m in rep}
            row[ds].update({k: {"mean": v, "std": 0.0} for k, v in per_img[f"classical_{enh}"][ds].items()})
            row[ds]["sec_per_image_total"] = row[ds]["sec_per_image"]
            row[ds]["pr_curve"] = rep["pr_curve"]
        methods.append(row)

    groups = defaultdict(list)
    for f in sorted((RES / "runs").glob("*.json")):
        r = json.loads(f.read_text())
        groups[(r["arch"], r["extra"])].append(r)
    order = {"unet": 0, "deeplabv3plus": 1, "segformer": 2}
    for (arch, extra), runs in sorted(groups.items(), key=lambda kv: (order[kv[0][0]], kv[0][1] != "none", kv[0][1])):
        name = NAMES[arch] + ("" if extra == "none" else " + " + " + ".join(ENH[e] for e in extra.split("+")))
        row = {"id": f"{arch}_{extra.replace('+', '-')}", "family": "hybrid" if extra != "none" else "deep",
               "name": name, "n_runs": len(runs), "seeds": [r["seed"] for r in runs],
               "runs": [r["run"] for r in runs],
               "params_million": runs[0]["params_million"], "device": runs[0]["device"],
               "devices": sorted({device_label(r) for r in runs}),
               "train_minutes": float(np.mean([r["train_minutes"] for r in runs])),
               "epochs": runs[0]["args"]["epochs"]}
        for ds in ("deepcrack", "cfd"):
            sd = lambda v: float(np.std(v, ddof=1)) if len(v) > 1 else 0.0       # sample std over seeds
            row[ds] = {m: {"mean": float(np.mean([r[ds][m] for r in runs])), "std": sd([r[ds][m] for r in runs])}
                       for m in METRICS}
            for k in ("f1_img", "iou_img"):
                v = [per_img[r["run"]][ds][k] for r in runs]
                row[ds][k] = {"mean": float(np.mean(v)), "std": sd(v)}
            # a hybrid model also needs its classical input channels (CPU, one core) before the forward pass
            extra_sec = sum(cl["enhancers"][e][ds]["score_sec_per_image"] for e in extra_kinds(extra))
            row[ds]["sec_per_image_total"] = {"mean": row[ds]["sec_per_image"]["mean"] + extra_sec, "std": 0.0}
            row[ds]["pr_curve"] = runs[0][ds]["pr_curve"]
        methods.append(row)

    devices = sorted({d for m in methods for d in m.get("devices", [])})
    out = {"methods": methods, "compute": {"devices": devices, "cpu": cl.get("cpu")},
           "ablation": cl["ablation"], "classical_main": cl["main"],
           "classical_ablated": cl["ablated"], "classical_configs": best["enhancers"],
           "tuned_on": {k: best["tuned_on"][k] for k in ("dataset", "n", "seed")}, "tune_scores": cl["tune_scores"]}
    (RES / "summary.json").write_text(json.dumps(out, indent=1))

    for ds in ("deepcrack", "cfd"):
        print(f"\n== {ds} ==\n{'method':44s} n   P      R      F1            IoU    F1@2px F1@5px ODS    OIS    ms")
        for m in methods:
            d = m[ds]
            g = lambda k: d[k]["mean"] if k in d else float("nan")
            print(f"{m['name']:44s} {m['n_runs']}  {g('precision'):.3f}  {g('recall'):.3f}  "
                  f"{g('f1'):.3f}±{d['f1']['std']:.3f}  {g('iou'):.3f}  {g('f1_tol2'):.3f}  {g('f1_tol5'):.3f}  "
                  f"{g('ods'):.3f}  {g('ois'):.3f}  {g('sec_per_image') * 1000:.0f}")
    print("\n== ablation (F1) ==")
    for enh, variants in cl["ablation"].items():
        for label, per_ds in variants.items():
            print(f"{enh:9s} {label:36s} deepcrack {per_ds['deepcrack']['f1']:.3f}   cfd {per_ds['cfd']['f1']:.3f}"
                  + (f"   {per_ds['change']}" if per_ds.get("change") else ""))


if __name__ == "__main__":
    main()
