"""Writes the result tables into README.md, between <!-- name --> and <!-- /name -->.

Every number comes from results/summary.json and results/report/report.json. The checks stop the script
when new results no longer support the sentences around the tables.
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
S = json.loads((ROOT / "results/summary.json").read_text(encoding="utf-8"))
R = json.loads((ROOT / "results/report/report.json").read_text(encoding="utf-8"))
M = {m["id"]: m for m in S["methods"]}
DEEP = ["unet_none", "unet_frangi", "deeplabv3plus_none", "segformer_none"]


def pct(x):
    return f"{100 * x:.1f}"


def ms(d):
    """mean ± standard deviation over the seeds; no deviation for the classical pipelines"""
    return pct(d["mean"]) + (f" ± {pct(d['std'])}" if d.get("std") else "")


def change(d):
    sign = lambda v: f"{100 * v:+.1f}".replace("-", "−")
    return f"{sign(d['mean'])} [{sign(d['lo'])}, {sign(d['hi'])}]"


def table(head, rows):
    lines = [head, ["---"] + ["---:"] * (len(head) - 1)] + rows
    return "\n".join("| " + " | ".join(r) + " |" for r in lines)


def main_table():
    unseen = {m["id"]: m["f1"]["from"] for m in R["both"]["crack500"]["models"]}
    unseen |= {k: {"mean": v["f1"]} for k, v in R["crack500_unseen"].items() if k.startswith("classical_")}
    rows = []
    for m in S["methods"]:
        dc, cfd = m["deepcrack"], m["cfd"]
        rows.append([m["name"], ms(dc["f1"]), pct(dc["iou"]["mean"]), ms(cfd["f1"]), pct(cfd["f1_tol2"]["mean"]),
                     ms(unseen[m["id"]]), f"{1000 * dc['sec_per_image_total']['mean']:.0f}"])
    return table(["Method", "DeepCrack F1", "DeepCrack IoU", "CrackForest F1", "CrackForest F1, 2 px", "Crack500 F1",
                  "ms / image"], rows)


def findings():
    dc, cfd = (lambda i: M[i]["deepcrack"]["f1"]["mean"]), (lambda i: M[i]["cfd"]["f1"]["mean"])
    simple, bh, unet = "classical_none", "classical_blackhat", "unet_none"
    fr = R["frangi_all_seeds"]["cfd"]
    c5 = {m["id"]: m["f1"]["from"]["mean"] for m in R["both"]["crack500"]["models"]}
    assert 0 < dc(unet) - dc(simple) < 0.03 and cfd(simple) < 0.05
    assert abs(cfd(bh) - cfd(unet)) < 0.02
    assert fr["diff"]["n_up"] == fr["diff"]["n"] == 5 and fr["diff"]["lo"] < 0
    assert c5["unet_frangi"] < c5["unet_none"]
    return "\n".join([
        f"- **On familiar photographs a simple pipeline comes close to the networks.** Dark-pixel thresholding reaches F1 {pct(dc(simple))} on "
        f"DeepCrack, U-Net {pct(dc(unet))}.",
        f"- **It does not transfer.** The same pipeline drops to {pct(cfd(simple))} on CrackForest, where cracks are thin and pale. "
        f"With a black-hat step it scores {pct(cfd(bh))}, level with U-Net ({pct(cfd(unet))}).",
        f"- **A Frangi input channel helps U-Net on CrackForest, but not everywhere.** The change is {change(fr['diff'])} points and "
        f"positive in all 5 seeds, although the interval still touches zero. On Crack500 there is no gain "
        f"({pct(c5['unet_none'])} without, {pct(c5['unet_frangi'])} with).",
    ])


def data_table():
    same, other, both = R["same_source"], R["other_source"], R["both"]
    rows = []
    for a, b, c in zip(same["models"], other["models"], both["cfd"]["models"]):
        assert a["id"] == b["id"] == c["id"]
        rows.append([a["name"], ms(a["f1"]["from"]), ms(a["f1"]["to"]), ms(b["f1"]["to"]), ms(c["f1"]["to"])])
    m = [same["mean"]["from"], same["mean"]["to"], other["mean"]["to"], both["cfd"]["mean"]["to"]]
    rows.append(["**Mean**"] + [f"**{ms(x)}**" for x in m])
    rows.append(["Change [95% CI]", "", change(same["mean"]["diff"]), change(other["mean"]["diff"]),
                 change(both["cfd"]["mean"]["diff"])])
    for x in (same, other, both["cfd"]):
        assert x["mean"]["diff"]["lo"] < 0 < x["mean"]["diff"]["hi"]
    return table(["CrackForest F1", "270 DeepCrack", "+ 237 DeepCrack", "+ 237 Crack500", "+ all Crack500"], rows)


def data_text():
    c5, few = R["both"]["crack500"]["mean"], R["few_crops"]["mean"]
    assert c5["diff"]["lo"] > 0.2 and few["mean"] > 0.9 * c5["to"]["mean"]
    return (f"None of the additions gives a clear gain on CrackForest. On Crack500 itself the picture is different: the mean F1 of the four "
            f"networks goes from {pct(c5['from']['mean'])} to {pct(c5['to']['mean'])} with all Crack500 training crops, and 237 crops are "
            f"already enough for {pct(few['mean'])}. In these experiments the source of the added images mattered more than their number.")


def hybrid_table():
    return table(["U-Net input", "DeepCrack F1", "CrackForest F1"],
                 [[h["name"], ms(h["deepcrack"]["f1"]), ms(h["cfd"]["f1"])] for h in R["hybrids"]])


def ablation_table():
    names = {"none": "Intensity + Sauvola", "blackhat": "Black-hat + Sauvola"}
    f1 = lambda x: pct(x["f1"] if isinstance(x, dict) else x)
    keys = list(S["ablation"]["blackhat"])
    cell = lambda p, k, ds: f1(S["ablation"][p][k][ds]) if k in S["ablation"][p] else "–"
    rows = [[k.replace("- ", "without ", 1) if k.startswith("- ") else k]
            + [cell(p, k, ds) for p in names for ds in ("deepcrack", "cfd")] for k in keys]
    head = ["F1"] + [f"{n}, {d}" for n in names.values() for d in ("DeepCrack", "CrackForest")]
    return table(head, rows)


def main():
    f = ROOT / "README.md"
    text = f.read_text(encoding="utf-8")
    for name, make in dict(main=main_table, findings=findings, data=data_table, data_text=data_text, hybrid=hybrid_table,
                           ablation=ablation_table).items():
        block = f"<!-- {name} -->\n{make()}\n<!-- /{name} -->"
        text, n = re.subn(rf"<!-- {name} -->.*?<!-- /{name} -->", lambda _: block, text, flags=re.S)
        assert n == 1, name
    f.write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
