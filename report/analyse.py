"""Numbers and the figure of the extra experiments of the report -> results/report/report.json.

1. Training data, tested on CrackForest: 270 DeepCrack images; + 237 more from DeepCrack; + 237 crops from Crack500.
2. Training on DeepCrack and all of Crack500, tested on the three test sets.
3. Crack500 as a second unseen test set for everything that was tuned or trained on DeepCrack only.
4. Hybrid inputs: RGB + Gabor and RGB + Frangi + Gabor.

    PYTHONPATH=. python report/analyse.py            (after both report queues, eval_crack500.py and tune_both.py)
"""
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from crack import data

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
MODELS = [("unet", "none", "U-Net"), ("unet", "frangi", "U-Net + Frangi"), ("deeplabv3plus", "none", "DeepLabV3+"),
          ("segformer", "none", "SegFormer")]
KEYS = ("f1", "precision", "recall", "iou", "ods", "f1_tol2")
INK, MUTED, ORANGE = "#1F2933", "#6B7280", "#E85D04"


def load():
    """{(arch, extra, train set, steps per epoch): {seed: run}} from the main runs and the report runs."""
    out = {}
    for f in [*sorted((RES / "runs").glob("*.json")), *sorted((RES / "report" / "runs").glob("*.json"))]:
        r = json.loads(f.read_text())
        a = r["args"]
        k = (r["arch"], r["extra"], a.get("train_set", "train"), a.get("steps_per_epoch", 0))
        assert r["seed"] not in out.setdefault(k, {}), f"two runs for {k} seed {r['seed']}"
        assert a["epochs"] == 50 and a["batch"] == 8 and a["lr"] == 3e-4 and a["crop"] == 320
        out[k][r["seed"]] = r
    return out


def ms(v):
    return {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)), "values": [float(x) for x in v]}


def paired(a, b):
    """b - a over the common seeds: mean, 95% confidence interval and p of a paired t-test."""
    d = np.array(b) - np.array(a)
    n, se = len(d), np.std(d, ddof=1) / np.sqrt(len(d))
    h = stats.t.ppf(0.975, n - 1) * se
    return {"mean": float(d.mean()), "lo": float(d.mean() - h), "hi": float(d.mean() + h), "n": n,
            "p": float(stats.ttest_1samp(d, 0).pvalue), "n_up": int((d > 0).sum()), "values": d.tolist()}


ARMS = {"base": ("train", 0), "same_source": ("all", 67), "other_source": ("c500sub", 67), "same_source_epochs": ("all", 0),
        "both": ("both", 134)}
EXPECTED = {"base": 5, "same_source": 5, "other_source": 5, "same_source_epochs": 3, "both": 3}
N_TRAIN = {"base": 270, "same_source": 507, "other_source": 507, "same_source_epochs": 507, "both": 2130}


def arm(runs, arch, extra, name, seeds):
    r = runs.get((arch, extra, *ARMS[name]), {})
    assert set(seeds) <= set(r), f"missing runs: {arch} {extra} {name}, have seeds {sorted(r)}"
    assert all(r[s].get("n_train", 270) == N_TRAIN[name] for s in seeds)
    return [r[s] for s in seeds]


def compare(runs, label, ds, against="base"):
    """Per model and for the mean of the four models (one value per seed): arm `label` minus arm `against` on test set ds."""
    seeds, rows = list(range(EXPECTED[label])), []
    for arch, extra, name in MODELS:
        a, b = arm(runs, arch, extra, against, seeds), arm(runs, arch, extra, label, seeds)
        get = lambda rs, k: [r[ds][k] for r in rs]
        rows.append({"name": name, "id": f"{arch}_{extra}", **{k: {"from": ms(get(a, k)), "to": ms(get(b, k)), "diff": paired(get(a, k), get(b, k))} for k in KEYS}})
    x, y = (np.mean([r["f1"][k]["values"] for r in rows], axis=0) for k in ("from", "to"))
    updates = {r["steps_per_epoch"] * r["args"]["epochs"] for m in MODELS for r in arm(runs, m[0], m[1], label, seeds)}
    assert len(updates) == 1
    return {"updates": updates.pop(), "models": rows, "mean": {"from": ms(x), "to": ms(y), "diff": paired(x, y)}, "n_seeds": len(seeds)}


def with_crack500(runs):
    """Attach the Crack500 scores of the DeepCrack-only runs (seeds 0-2), which eval_crack500.py computed later."""
    extra = json.loads((RES / "report" / "crack500.json").read_text())
    for group in runs.values():
        for r in group.values():
            if r["run"] in extra and "crack500" not in r:
                r["crack500"] = extra[r["run"]]
    return {k: v for k, v in extra.items() if k.startswith("classical_")}


def hybrids(runs):
    rows, base = [], runs[("unet", "none", "train", 0)]
    for extra, name in (("none", "RGB"), ("frangi", "RGB + Frangi"), ("gabor", "RGB + Gabor"), ("frangi+gabor", "RGB + Frangi + Gabor")):
        r = {s: v for s, v in runs.get(("unet", extra, "train", 0), {}).items() if s < 3}      # seeds 0-2, as in the main table
        if len(r) < 3:
            continue
        row = {"name": name, "extra": extra}
        for ds in ("deepcrack", "cfd"):
            row[ds] = {k: ms([r[s][ds][k] for s in sorted(r)]) for k in KEYS}
            row[ds]["diff"] = paired([base[s][ds]["f1"] for s in sorted(r)], [r[s][ds]["f1"] for s in sorted(r)]) if extra != "none" else None
        rows.append(row)
    return rows


def frangi_all_seeds(runs):
    """U-Net with and without the Frangi channel over all five baseline seeds."""
    f1 = lambda extra, ds: [runs[("unet", extra, "train", 0)][s][ds]["f1"] for s in range(5)]
    return {ds: {"rgb": ms(f1("none", ds)), "frangi": ms(f1("frangi", ds)), "diff": paired(f1("none", ds), f1("frangi", ds))} for ds in ("deepcrack", "cfd")}


def few_crops(runs):
    """Networks trained with only 237 Crack500 crops, tested on Crack500: per model and the mean of the models per seed."""
    x = {f"{a}_{e}": [r["crack500"]["f1"] for r in arm(runs, a, e, "other_source", range(5))] for a, e, _ in MODELS}
    return {"models": {k: ms(v) for k, v in x.items()}, "mean": ms(np.mean(list(x.values()), axis=0))}


def examples():
    """Crack500 test images at the 75th and 25th percentile of the F1 of the DeepCrack-only U-Net (seed 0)."""
    pred = lambda run, n: cv2.imread(str(RES / "report" / "pred" / run / "crack500" / f"{n}.png"), cv2.IMREAD_GRAYSCALE) >= 128
    names, f1 = data.list_items("crack500", "test"), []
    for n in names:
        p, g = pred("unet_none_s0", n), data.load("crack500", n, "test")[1]
        f1.append(2 * (p & g).sum() / (p.sum() + g.sum()))
    order = np.argsort(f1)
    picks = [names[order[round(q * (len(names) - 1))]] for q in (0.75, 0.25)]
    cols = [("Photograph", None), ("Label", None), ("Black-hat", "classical_blackhat"), ("U-Net", "unet_none_s0"), ("SegFormer", "segformer_none_s0"),
            ("U-Net, trained with\nCrack500", "unet_none_s0_both_134")]
    ratio = [data.load("crack500", n, "test")[1].shape for n in picks]
    fig, axes = plt.subplots(2, len(cols), figsize=(7.8, 7.8 / len(cols) * sum(h / w for h, w in ratio) + 0.42), height_ratios=[h / w for h, w in ratio])
    for i, (row, n) in enumerate(zip(axes, picks)):
        bgr, g = data.load("crack500", n, "test")
        for ax, (title, run) in zip(row, cols):
            if title == "Photograph":
                im = bgr[..., ::-1]
            else:
                p = g if run is None else pred(run, n)
                im = np.zeros((*g.shape, 3), np.uint8)
                im[p & g], im[p & ~g], im[~p & g] = 255, (232, 93, 4), (37, 119, 220)
            ax.imshow(im); ax.set_axis_off()
            if i == 0:
                ax.set_title(title, fontsize=8.5, color=INK, pad=3)
    fig.tight_layout(pad=0.3)
    fig.savefig(ROOT / "figures" / "crack500_examples.png", dpi=200)
    plt.close(fig)
    return {"names": picks, "f1": sorted(float(f1[names.index(n)]) for n in picks)}


def figure(same, other):
    plt.rcParams.update({"font.family": "Arial", "font.size": 10.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": MUTED})
    fig, axes = plt.subplots(1, len(MODELS), figsize=(7.8, 3.4), sharey=True)
    for ax, m, o in zip(axes, same["models"], other["models"]):
        cols = [m["f1"]["from"], m["f1"]["to"], o["f1"]["to"]]
        for vals in zip(*(c["values"] for c in cols)):
            ax.plot(range(3), [100 * v for v in vals], "-o", color=MUTED, lw=0.9, ms=3.5, alpha=0.5)
        ax.plot(range(3), [100 * c["mean"] for c in cols], "-o", color=ORANGE, lw=2.4, ms=7, zorder=5)
        ax.set_title(m["name"], fontsize=11, fontweight="bold", color=INK)
        ax.set_xticks(range(3), ["270", "+237\nDC", "+237\nC500"]); ax.set_xlim(-0.35, 2.35)
        ax.grid(axis="y", color="#E5E7EB", lw=0.8); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("F1 on CrackForest (%)")
    handles = [plt.Line2D([], [], color=ORANGE, lw=2.4, marker="o"), plt.Line2D([], [], color=MUTED, lw=0.9, marker="o", ms=3.5)]
    fig.tight_layout(pad=0.5, rect=(0, 0.08, 1, 1))
    fig.legend(handles, ["Mean of five seeds", "One seed"], loc="lower center", ncol=2, frameon=False, fontsize=9.5)
    fig.savefig(ROOT / "figures" / "training_data.png", dpi=220)
    plt.close(fig)


def show(title, c):
    print(f"\n== {title} ==")
    for m in [*c["models"], {"name": "mean of the models", "f1": c["mean"]}]:
        f, d = m["f1"], m["f1"]["diff"]
        print(f"{m['name']:20s} {100*f['from']['mean']:.1f}±{100*f['from']['std']:.1f} -> {100*f['to']['mean']:.1f}±{100*f['to']['std']:.1f}"
              f"   diff {100*d['mean']:+.1f} [{100*d['lo']:+.1f}, {100*d['hi']:+.1f}] p={d['p']:.3f}  up {d['n_up']}/{d['n']}"
              + ("   " + " ".join(f"{k} {100*m[k]['from']['mean']:.1f}->{100*m[k]['to']['mean']:.1f}" for k in KEYS[1:]) if "ods" in m else ""))


def main():
    runs = load()
    classical_c5 = with_crack500(runs)
    out = {"same_source": compare(runs, "same_source", "cfd"), "other_source": compare(runs, "other_source", "cfd"),
           "other_vs_same": compare(runs, "other_source", "cfd", "same_source"),
           "same_source_epochs": compare(runs, "same_source_epochs", "cfd"),
           "other_source_deepcrack": compare(runs, "other_source", "deepcrack"),
           "both": {ds: compare(runs, "both", ds) for ds in ("deepcrack", "cfd", "crack500")},
           "crack500_unseen": classical_c5, "classical_both": json.loads((RES / "report" / "classical_both.json").read_text()),
           "hybrids": hybrids(runs), "frangi_all_seeds": frangi_all_seeds(runs),
           "few_crops": few_crops(runs), "examples": examples()}
    assert len(out["hybrids"]) == 4 and len(out["classical_both"]) == 4 and len(classical_c5) == 6
    for r in list(classical_c5.values()) + [v[ds] for v in out["classical_both"].values() for ds in ("deepcrack", "cfd", "crack500")]:
        r.pop("pr_curve", None)
    (RES / "report" / "report.json").write_text(json.dumps(out, indent=1))
    figure(out["same_source"], out["other_source"])
    for k in ("same_source", "other_source", "other_vs_same", "same_source_epochs", "other_source_deepcrack"):
        show(k, out[k])
    for ds, c in out["both"].items():
        show(f"both, tested on {ds}", c)
    print("\n== classical ==")
    p = lambda r: f"{100*r['f1']:.1f} (P {100*r['precision']:.1f} R {100*r['recall']:.1f})"
    for k, v in classical_c5.items():
        b = out["classical_both"].get(k[10:])
        print(f"{k:20s} crack500 unseen {p(v)}" + (f"   tuned on both: " + "  ".join(f"{ds} {p(b[ds])}" for ds in ("deepcrack", "cfd", "crack500")) if b else ""))
    print("\n== 237 Crack500 crops, tested on Crack500 ==\n", {k: round(100 * v["mean"], 1) for k, v in out["few_crops"]["models"].items()}, out["few_crops"]["mean"], out["examples"])
    print("\n== hybrid inputs (seeds 0-2) ==")
    for r in out["hybrids"]:
        print(f"{r['name']:22s} " + "   ".join(f"{ds} F1 {100*r[ds]['f1']['mean']:.1f}±{100*r[ds]['f1']['std']:.1f} P {100*r[ds]['precision']['mean']:.1f} "
              f"R {100*r[ds]['recall']['mean']:.1f} ODS {100*r[ds]['ods']['mean']:.1f}" for ds in ("deepcrack", "cfd")))


if __name__ == "__main__":
    main()
