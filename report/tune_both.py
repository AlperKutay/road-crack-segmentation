"""Classical pipelines tuned on two datasets: the 100 DeepCrack tuning images plus 100 Crack500 training crops.

Same grids and same coordinate descent as run_classical.py. The score is the mean of the two per-dataset values, like the
epoch choice of the networks trained on both datasets. Then the frozen pipelines run on all three test sets.
Writes results/report/classical_both.json.

    PYTHONPATH=. python report/tune_both.py [none blackhat gabor frangi]
"""
import json
import random
import sys
import time

import numpy as np

import run_classical as rc
from crack import classical, data, metrics

OUT = rc.RES / "report" / "classical_both.json"
PARTS = (slice(0, rc.N_TUNE), slice(rc.N_TUNE, 2 * rc.N_TUNE))


def ods(cfg):
    c, out = np.stack(rc._pool_map(rc._score_counts, cfg, len(rc._IMGS))), []
    for part in PARTS:
        t = c[part].sum(axis=0)
        p, r = t[:, 0] / (t[:, 1] + 1e-12), t[:, 0] / (t[:, 2] + 1e-12)
        out.append((2 * p * r / (p + r + 1e-12)).max())
    return float(np.mean(out))


def f1(cfg):
    c = np.array(rc._pool_map(rc._bin_counts, cfg, len(rc._IMGS)))
    return float(np.mean([metrics.prf(*c[part].sum(axis=0)[:4])[2] for part in PARTS]))


def main():
    dc = json.loads((rc.RES / "classical_best.json").read_text())["tuned_on"]["names"]
    c5 = sorted(random.Random(rc.TUNE_SEED).sample(data.list_items("crack500", "train"), rc.N_TUNE))
    tune = [data.load("deepcrack", n, "train") for n in dc] + [data.load("crack500", n, "train") for n in c5]
    out = json.loads(OUT.read_text()) if OUT.exists() else {}
    for enh in sys.argv[1:] or ["none", "blackhat", "gabor", "frangi"]:
        t0 = time.time()
        rc._IMGS, rc._GTS = [x[0] for x in tune], [x[1] for x in tune]        # evaluate() below replaces them
        grid = dict(rc.STAGE1["common"], **rc.STAGE1[enh])
        if enh == "none":
            grid.pop("norm_percentile")
        cfg, s1 = rc.descend(dict(classical.DEFAULT, enhance=enh), grid, ods, print)
        rc._SCORES = rc._pool_map(rc._score_only, cfg, len(rc._IMGS))
        cfg, s2 = rc.descend(cfg, rc.STAGE2, f1, print)
        out[enh] = {"config": cfg, "tune": {"ods": s1, "f1": s2}, "crack500_names": c5,
                    **{ds: rc.evaluate(ds, cfg) for ds in ("deepcrack", "cfd", "crack500")}}
        OUT.write_text(json.dumps(out, indent=1))
        print(f"[{enh}] {time.time() - t0:.0f}s tune F1 {s2:.4f}  test F1 " + "  ".join(f"{ds} {out[enh][ds]['f1']:.4f}" for ds in ("deepcrack", "cfd", "crack500")), flush=True)


if __name__ == "__main__":
    main()
