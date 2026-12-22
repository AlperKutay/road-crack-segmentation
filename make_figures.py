"""Figures, generated from saved predictions (nothing is drawn by hand).

    python make_figures.py

Example images are chosen by rule, not by eye: the rows of the qualitative figures are the test
images at the 90th / 50th / 10th percentile of the per-image F1 of the reference U-Net.
"""
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from crack import classical, data, metrics

ROOT = Path(__file__).resolve().parent
RES, FIG = ROOT / "results", ROOT / "figures"
INK, MUTED = "#1F2933", "#6B7280"
C_TP, C_FP, C_FN = (255, 255, 255), (232, 93, 4), (58, 134, 255)      # RGB
SERIES = {"classical": "#E85D04", "deep": "#1F2933", "hybrid": "#0A9396"}
plt.rcParams.update({"font.family": "Arial", "font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": INK})


def rgb(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def error_map(pred, gt):
    out = np.zeros((*gt.shape, 3), dtype=np.uint8)
    out[pred & gt], out[pred & ~gt], out[~pred & gt] = C_TP, C_FP, C_FN
    return out


def f1_image(pred, gt):
    return metrics.prf(*metrics.counts(pred, gt)[:4])[2]


def load_pred(method_dir, ds, name, binary):
    p = cv2.imread(str(RES / "pred" / method_dir / ds / f"{name}.png"), cv2.IMREAD_GRAYSCALE)
    return p > 127 if binary else p >= 127.5


def landscape(a):
    return np.rot90(a) if a.shape[0] > a.shape[1] else a


def panel(ax, img, title=None, sub=None):
    ax.imshow(landscape(img), cmap="gray", vmin=0, vmax=255 if img.dtype == np.uint8 else 1)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title, fontsize=12, fontweight="bold", pad=6)
    if sub:
        ax.set_xlabel(sub, fontsize=10.5, color=MUTED, labelpad=4)


def fig_datasets():
    picks = [("deepcrack", "train", 3), ("deepcrack", "test", 3), ("cfd", "test", 3)]
    cols = []
    for ds, split, k in picks:
        names = data.list_items(ds, split)
        step = len(names) // (k + 1)
        cols += [(ds, split, names[(i + 1) * step]) for i in range(k)]      # evenly spaced, not hand-picked
    fig, axes = plt.subplots(2, len(cols), figsize=(len(cols) * 2.0, 3.55))
    labels = {("deepcrack", "train"): "DeepCrack train", ("deepcrack", "test"): "DeepCrack test", ("cfd", "test"): "CrackForest"}
    for j, (ds, split, name) in enumerate(cols):
        img, gt = data.load(ds, name, split)
        panel(axes[0, j], rgb(img), labels[(ds, split)] if j % 3 == 1 else None)
        panel(axes[1, j], gt.astype(np.uint8) * 255, sub=f"{100 * gt.mean():.1f}% crack pixels")
    fig.tight_layout(pad=0.4, w_pad=0.5)
    fig.savefig(FIG / "datasets.png", dpi=220)
    plt.close(fig)


def fig_pipeline(summary, main):
    cfg = summary["classical_configs"][main]
    names = data.list_items("deepcrack", "test")
    f1s = []
    for n in names:
        _, gt = data.load("deepcrack", n, "test")
        f1s.append(f1_image(load_pred(f"classical_{main}", "deepcrack", n, True), gt))
    name = names[int(np.argsort(f1s)[len(names) // 2])]      # the median image of this pipeline
    img, gt = data.load("deepcrack", name, "test")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    pre = classical.preprocess(gray, cfg)
    den = classical.denoise(pre, cfg)
    score = classical.enhance(den, cfg)
    thr = classical.threshold(score, cfg)
    post = classical.postprocess(thr, cfg)
    stages = [
        (rgb(img), "Input", ""),
        (pre, "1 Pre-processing", {"clahe": "CLAHE", "gamma": f"gamma {cfg['gamma']}", "equalize": "hist. equalisation",
                                   "none": "grayscale only"}[cfg["pre"]]),
        (den, "2 Noise reduction", f"{cfg['denoise']} {cfg['denoise_size']}×{cfg['denoise_size']}" if cfg["denoise"] != "none" else "none"),
        ((score * 255).astype(np.uint8), "3 Enhancement", {"blackhat": f"black-hat, {cfg['blackhat_size']} px disk", "none": "inverted intensity",
                                                             "frangi": "Frangi", "gabor": "Gabor bank", "sobel": "Sobel"}[main]),
        (thr.astype(np.uint8) * 255, "4 Thresholding", {"sauvola": f"Sauvola, {cfg['sauvola_window']} px window", "otsu": "Otsu",
                                                        "fixed": f"fixed {cfg['fixed_t']}"}[cfg["threshold"]]),
        (post.astype(np.uint8) * 255, "5 Post-processing", "closing + shape filter"),
        (error_map(post, gt), "vs. ground truth", f"F1 {f1_image(post, gt):.2f}"),
    ]
    fig, axes = plt.subplots(1, len(stages), figsize=(len(stages) * 2.25, 2.3))
    for ax, (im, title, sub) in zip(axes, stages):
        panel(ax, im, title, sub)
    fig.tight_layout(pad=0.4, w_pad=0.6)
    fig.savefig(FIG / f"pipeline_{main}.png", dpi=220)
    plt.close(fig)
    out = FIG / f"pipeline_{main}_steps"                      # the same stages one by one
    out.mkdir(exist_ok=True)
    for i, (im, _, _) in enumerate(stages):
        big = cv2.resize(np.asarray(im), None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC if i < 4 else cv2.INTER_NEAREST)
        cv2.imwrite(str(out / f"{i}.png"), big if big.ndim == 2 else cv2.cvtColor(big, cv2.COLOR_RGB2BGR))
    return {"name": name, "f1": f1_image(post, gt), "width": img.shape[1], "height": img.shape[0]}


def fig_qualitative(ref_run, columns, pcts=(75, 25)):
    """Rows: for each test set, the images at the given percentiles of the reference U-Net's per-image F1."""
    rows = []
    for ds, label in (("deepcrack", "DeepCrack"), ("cfd", "CrackForest")):
        names = data.list_items(ds, "test")
        f1s = np.array([f1_image(load_pred(ref_run, ds, n, False), data.load(ds, n, "test")[1]) for n in names])
        order = np.argsort(f1s)
        rows += [(ds, label, p, names[order[min(len(names) - 1, int(p / 100 * len(names)))]]) for p in pcts]
    fig, axes = plt.subplots(len(rows), len(columns) + 2, figsize=((len(columns) + 2) * 2.3, len(rows) * 1.78))
    for i, (ds, label, p, n) in enumerate(rows):
        img, gt = data.load(ds, n, "test")
        panel(axes[i, 0], rgb(img), "Image" if i == 0 else None)
        axes[i, 0].set_ylabel(f"{label}\nP{p}", fontsize=10.5, color=MUTED)
        panel(axes[i, 1], gt.astype(np.uint8) * 255, "Ground truth" if i == 0 else None)
        for j, (title, mdir, binary) in enumerate(columns):
            pred = load_pred(mdir, ds, n, binary)
            panel(axes[i, j + 2], error_map(pred, gt), title if i == 0 else None, f"F1 {f1_image(pred, gt):.2f}")
    fig.tight_layout(pad=0.4, w_pad=0.5, h_pad=0.5)
    fig.savefig(FIG / "qualitative.png", dpi=220)
    plt.close(fig)
    return [{"dataset": r[0], "percentile": r[2], "name": r[3]} for r in rows]


def fig_hero():
    """Title picture: one DeepCrack test image, the right half with the ground-truth mask painted on."""
    names = data.list_items("deepcrack", "test")
    img, gt = data.load("deepcrack", names[len(names) // 2], "test")
    if img.shape[0] > img.shape[1]:
        img, gt = np.rot90(img).copy(), np.rot90(gt).copy()
    out = rgb(img).copy()
    half = out.shape[1] // 2
    sel = gt.copy(); sel[:, :half] = False
    out[sel] = C_FP
    cv2.imwrite(str(FIG / "hero.png"), cv2.cvtColor(out, cv2.COLOR_RGB2BGR))


def dataset_stats():
    out = {}
    for ds, split in (("deepcrack", "train"), ("deepcrack", "val"), ("deepcrack", "test"), ("cfd", "test")):
        fr = [m.mean() for _, _, m in data.iter_split(ds, split)]
        out[f"{ds}_{split}"] = {"n": len(fr), "crack_pixel_fraction": float(np.mean(fr))}
    return out


def fig_pr(summary):
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.9), sharey=True)
    styles = {"classical": "--", "deep": "-", "hybrid": "-"}
    for ax, ds, title in zip(axes, ("deepcrack", "cfd"), ("DeepCrack test (237 images)", "CrackForest, unseen (118 images)")):
        for m in summary["methods"]:
            if m["id"] == "classical_canny":
                continue
            pr = m[ds]["pr_curve"]
            p, r = np.array(pr["precision"]), np.array(pr["recall"])
            ok = (p > 0) | (r > 0)
            ax.plot(r[ok], p[ok], styles[m["family"]], color=SERIES[m["family"]],
                    lw=2.2 if m.get("is_main") or m["id"] in ("unet_none", "unet_frangi") else 1.1,
                    alpha=1.0 if m.get("is_main") or m["id"] in ("unet_none", "unet_frangi") else 0.45)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel("Recall"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.grid(color="#E5E7EB", lw=0.8); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("Precision")
    handles = [plt.Line2D([], [], color=SERIES[k], ls=styles[k], lw=2.2) for k in ("classical", "deep", "hybrid")]
    fig.tight_layout(pad=0.6, rect=(0, 0.08, 1, 1))      # the legend sits below the axes, clear of the curves
    fig.legend(handles, ["Classical score maps", "Deep (RGB)", "Hybrid (RGB + classical channel)"], frameon=False,
               loc="lower center", ncol=3, fontsize=10.5)
    fig.savefig(FIG / "pr_curves.png", dpi=220)
    plt.close(fig)


def main():
    FIG.mkdir(exist_ok=True)
    summary = json.loads((RES / "summary.json").read_text())
    ids = {m["id"]: m for m in summary["methods"]}
    columns = [(ids[f"classical_{e}"]["name"], f"classical_{e}", True) for e in summary["classical_ablated"]]
    columns.append(("U-Net", ids["unet_none"]["runs"][0], False))
    if "unet_frangi" in ids:
        columns.append(("U-Net + Frangi", ids["unet_frangi"]["runs"][0], False))
    info = {"stats": dataset_stats(), "pipeline_example": {}}
    fig_hero()
    fig_datasets()
    for e in summary["classical_ablated"]:
        ex = fig_pipeline(summary, e)
        info["pipeline_example"][e] = ex.pop("name")
        info.setdefault("pipeline_steps", {})[e] = ex
    info["qualitative"] = fig_qualitative(ids["unet_none"]["runs"][0], columns)
    fig_pr(summary)
    (FIG / "figures.json").write_text(json.dumps(info, indent=1))
    print(info)


if __name__ == "__main__":
    main()
