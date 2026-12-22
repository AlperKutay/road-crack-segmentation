"""Crack500 as a second unseen test set: the models trained on DeepCrack only and the frozen classical pipelines.

No training and no tuning. Before a network is scored on Crack500 its checkpoint is scored on CrackForest again and has
to give the F1 of its run file. Writes results/report/crack500.json and the predictions.

    PYTHONPATH=. python report/eval_crack500.py [classical] [deep]
"""
import json
import sys

import run_classical as rc
import torch
import train
from crack import data

RES = train.RES
OUT = RES / "report" / "crack500.json"


def store(key, rep):
    out = json.loads(OUT.read_text()) if OUT.exists() else {}
    out[key] = rep
    OUT.write_text(json.dumps(out, indent=1))
    print(f"{key:28s} F1 {rep['f1']:.4f} P {rep['precision']:.4f} R {rep['recall']:.4f} ODS {rep['ods']:.4f}", flush=True)


def classical():
    for enh, cfg in json.loads((RES / "classical_best.json").read_text())["enhancers"].items():
        store(f"classical_{enh}", rc.evaluate("crack500", cfg, RES / "report" / "pred" / f"classical_{enh}" / "crack500"))


def deep():
    best, dev = json.loads((RES / "classical_best.json").read_text())["enhancers"], train.device()
    for f in sorted((RES / "runs").glob("*.json")):
        r = json.loads(f.read_text())
        kinds = train_kinds(r["extra"])
        model = train.build(r["arch"], 3 + len(kinds)).to(dev)
        model.load_state_dict(torch.load(RES / "ckpt" / f"{r['run']}.pt", map_location=dev))
        cfgs = {k: best[k] for k in kinds}
        again = train.val_report(model, train.load_split("cfd", "test", kinds, cfgs), dev)["f1"]
        assert abs(again - r["cfd"]["f1"]) < 1e-4, (r["run"], again, r["cfd"]["f1"])
        store(r["run"], train.evaluate(model, train.load_split("crack500", "test", kinds, cfgs), dev, RES / "report" / "pred" / r["run"] / "crack500"))


def train_kinds(extra):
    return [] if extra == "none" else extra.split("+")


if __name__ == "__main__":
    for what in sys.argv[1:] or ["classical", "deep"]:
        {"classical": classical, "deep": deep}[what]()
