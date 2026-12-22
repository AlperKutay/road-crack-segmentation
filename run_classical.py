"""Tune, evaluate and ablate the classical pipeline.

    python run_classical.py

Tuning uses 100 images of the DeepCrack *training* split only (fixed seed). The test sets
(DeepCrack test, CrackForest) are touched exactly once, after all parameters are frozen.

  stage 1  enhancement parameters  -> maximise ODS of the score map (threshold-free)
  stage 2  threshold + post-proc   -> maximise dataset F1 of the binary mask
Both stages are coordinate descent: sweep one parameter at a time, keep the best, two passes.

Outputs: results/classical_best.json (frozen configs), results/classical.json (all metrics),
         results/pred/classical_<enhancer>/<dataset>/<name>.png (+ _score.png)
"""
import json
import multiprocessing as mp
from multiprocessing.pool import ThreadPool
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from crack import classical, data, metrics

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
N_TUNE, TUNE_SEED, PROCS = 100, 0, 12
FORK = "fork" in mp.get_all_start_methods()      # Linux and macOS; Windows has no fork

STAGE1 = {
    "common": {
        "pre": ["none", "clahe", "equalize", "gamma"],
        "denoise": ["none", "gaussian", "median", "bilateral"],
        "denoise_size": [3, 5, 7, 9, 11, 13],
        "norm_percentile": [99.0, 99.5, 99.9],
    },
    "frangi": {"frangi_sigmas": [(1, 2, 3), (1, 2, 3, 4, 5), (2, 4, 6), (2, 4, 6, 8), (3, 5, 7, 9),
                                 (2, 4, 6, 8, 10, 12), (4, 8, 12, 16), (4, 8, 16, 24), (6, 12, 18, 24),
                                 (3, 6, 12, 24), (8, 16, 24, 32)],
               "frangi_beta": [0.25, 0.5, 1.0]},
    "gabor": {"gabor_lambdas": [(8,), (8, 16), (12, 24), (16, 32), (8, 16, 32), (16, 32, 48)]},
    "blackhat": {"blackhat_size": [9, 15, 25, 35, 51, 71]},
    "sobel": {}, "none": {},
    "canny": {"canny_low": [20, 50, 80, 120], "canny_high": [100, 150, 200, 250]},
}
STAGE2 = {
    "threshold": ["fixed", "otsu", "sauvola"],
    "fixed_t": [round(x, 2) for x in np.arange(0.1, 0.95, 0.05)],
    "otsu_scale": [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.4, 1.6, 1.8],
    "sauvola_window": [25, 51, 101, 151],
    "sauvola_k": [0.02, 0.05, 0.1, 0.2, 0.3],
    "hysteresis": [0.0, 0.4, 0.6, 0.8],
    "close": [0, 3, 5, 7, 9],
    "open": [0, 3, 5],
    "min_area": [0, 50, 100, 200, 400, 800],
    "min_elongation": [0.0, 3.0, 5.0, 8.0, 12.0, 20.0],
}

_IMGS, _GTS, _SCORES = [], [], []     # filled before the pools are created


def _pool(n):
    """Workers that see the module globals above. With fork they are processes (copy-on-write).
    Without fork (Windows) they are threads: OpenCV and NumPy release the GIL, the functions are
    pure, so the results are identical and only the speed differs."""
    return mp.get_context("fork").Pool(n) if FORK else ThreadPool(n)


def cpu_name():
    """Name of the CPU that measures the classical timings (recorded with the results)."""
    import platform, subprocess
    try:
        if sys.platform == "win32":
            import winreg
            k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        if sys.platform == "darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or platform.machine()


def _score_counts(args):
    i, cfg = args
    s = classical.score_map(_IMGS[i], cfg)
    return metrics.threshold_counts(s, _GTS[i])


def _score_only(args):
    i, cfg = args
    return classical.score_map(_IMGS[i], cfg)


def _bin_counts(args):
    i, cfg = args
    return metrics.counts(classical.binarize(_SCORES[i], cfg), _GTS[i])


def _pool_map(fn, cfg, n):
    with _pool(PROCS) as pool:
        return pool.map(fn, [(i, cfg) for i in range(n)], chunksize=4)


def ods_of(cfg):
    c = np.stack(_pool_map(_score_counts, cfg, len(_IMGS))).sum(axis=0)
    p, r = c[:, 0] / (c[:, 1] + 1e-12), c[:, 0] / (c[:, 2] + 1e-12)
    return float((2 * p * r / (p + r + 1e-12)).max())


def f1_of(cfg):
    tot = np.sum(_pool_map(_bin_counts, cfg, len(_IMGS)), axis=0)
    return float(metrics.prf(*tot[:4])[2])


def descend(cfg, grid, score_fn, log, passes=2):
    best = score_fn(cfg)
    for _ in range(passes):
        improved = False
        for key, values in grid.items():
            for v in values:
                if cfg[key] == v:
                    continue
                trial = dict(cfg, **{key: v})
                s = score_fn(trial)
                if s > best + 1e-5:
                    best, cfg, improved = s, trial, True
            log(f"    {key:16s} -> {cfg[key]!s:22s} {best:.4f}")
        if not improved:
            break
    return cfg, best


def _segment(args):
    i, cfg = args
    s = classical.score_map(_IMGS[i], cfg)
    return s, classical.binarize(s, cfg)


def _time_segment(cfg, n=60):
    """Seconds per image on one core: (whole pipeline, score map only)."""
    cv2.setNumThreads(1)
    t0 = time.perf_counter()
    for img in _IMGS[:n]:
        classical.segment(img, cfg)
    t1 = time.perf_counter()
    for img in _IMGS[:n]:
        classical.score_map(img, cfg)
    return (t1 - t0) / n, (time.perf_counter() - t1) / n


def _tune_bin_counts(args):
    i, cfg = args
    return metrics.counts(classical.binarize(_SCORES[i], cfg), _GTS[i])


def best_fixed_threshold(cfg, names):
    """Best single global threshold for this pipeline, chosen on the tuning images (never on a test set)."""
    global _IMGS, _GTS, _SCORES
    loaded = [data.load("deepcrack", n, "train") for n in names]
    _IMGS, _GTS = [x[0] for x in loaded], [x[1] for x in loaded]
    _SCORES = _pool_map(_score_only, cfg, len(_IMGS))
    best_t, best_f = None, -1.0
    for t in [round(x, 2) for x in np.arange(0.05, 0.96, 0.05)]:
        trial = dict(cfg, threshold="fixed", fixed_t=t, hysteresis=0.0)
        f = float(metrics.prf(*np.sum(_pool_map(_tune_bin_counts, trial, len(_IMGS)), axis=0)[:4])[2])
        if f > best_f:
            best_t, best_f = t, f
    return best_t


def evaluate(dataset, cfg, save_dir=None, time_it=False):
    """Run the frozen pipeline on a whole test set. All image processing happens in worker
    processes (OpenCV in the parent before a fork deadlocks the children on macOS)."""
    global _IMGS, _GTS
    names = data.list_items(dataset, "test")
    loaded = [data.load(dataset, n, "test") for n in names]
    _IMGS, _GTS = [x[0] for x in loaded], [x[1] for x in loaded]
    sec = None
    if time_it:      # one worker, one image at a time, OpenCV limited to one thread
        with _pool(1) as pool:
            sec, sec_score = pool.apply(_time_segment, (cfg,))
        if not FORK:         # the thread shared this process: give OpenCV its threads back
            cv2.setNumThreads(-1)
    res = _pool_map(_segment, cfg, len(_IMGS))
    scores, preds = [r[0] for r in res], [r[1] for r in res]
    rep = metrics.binary_report(preds, _GTS)
    rep.update(metrics.ods_ois(scores, _GTS))
    if sec is not None:
        rep["sec_per_image"], rep["score_sec_per_image"] = sec, sec_score
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        for n, sc, p in zip(names, scores, preds):
            cv2.imwrite(str(save_dir / f"{n}.png"), p.astype(np.uint8) * 255)
            cv2.imwrite(str(save_dir / f"{n}_score.png"), (sc * 255).round().astype(np.uint8))
    return rep


def main():
    global _IMGS, _GTS, _SCORES
    RES.mkdir(exist_ok=True)
    logf = open(RES / "classical_tuning.log", "a" if "--eval-only" in sys.argv else "w")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    if "--eval-only" in sys.argv:
        saved = json.loads((RES / "classical_best.json").read_text())
        best, tune_scores = saved["enhancers"], saved["tune_scores"]
        log("evaluating frozen configs from classical_best.json")
        return test_phase(best, tune_scores, log, saved["tuned_on"]["names"])

    names = data.list_items("deepcrack", "train")
    tune = sorted(random.Random(TUNE_SEED).sample(names, N_TUNE))
    loaded = [data.load("deepcrack", n, "train") for n in tune]
    _IMGS, _GTS = [x[0] for x in loaded], [x[1] for x in loaded]
    log(f"tuning on {len(tune)} DeepCrack training images")

    best, tune_scores = {}, {}
    for enh in ["frangi", "gabor", "blackhat", "sobel", "none", "canny"]:
        t0 = time.time()
        cfg = dict(classical.DEFAULT, enhance=enh)
        grid1 = dict(STAGE1["common"], **STAGE1[enh])
        if enh == "canny":      # binary detector: no score map, tune everything on F1
            grid1.pop("norm_percentile")
            cfg.update(close=0, min_area=0)
            log(f"[{enh}] single stage (F1)")
            _SCORES = None

            def f1_canny(c):
                global _SCORES
                _SCORES = _pool_map(_score_only, c, len(_IMGS))
                return f1_of(c)
            cfg, f1 = descend(cfg, dict(grid1, close=STAGE2["close"], min_area=STAGE2["min_area"]), f1_canny, log)
            tune_scores[enh] = {"f1": f1}
        else:
            if enh == "none":
                grid1.pop("norm_percentile")
            log(f"[{enh}] stage 1 (ODS of score map)")
            cfg, ods = descend(cfg, grid1, ods_of, log)
            _SCORES = _pool_map(_score_only, cfg, len(_IMGS))
            log(f"[{enh}] stage 2 (F1 of binary mask)")
            cfg, f1 = descend(cfg, STAGE2, f1_of, log)
            tune_scores[enh] = {"ods": ods, "f1": f1}
        best[enh] = cfg
        log(f"[{enh}] done in {time.time() - t0:.0f}s: {tune_scores[enh]}")
        (RES / "classical_best.json").write_text(json.dumps(
            {"tuned_on": {"dataset": "deepcrack/train", "n": N_TUNE, "seed": TUNE_SEED, "names": tune},
             "tune_scores": tune_scores, "enhancers": best}, indent=1))

    test_phase(best, tune_scores, log, tune)


def test_phase(best, tune_scores, log, tune_names):
    # ---- frozen: test sets are used from here on
    out = {"enhancers": {}, "ablation": {}, "tune_scores": tune_scores, "cpu": cpu_name()}
    for enh, cfg in best.items():
        out["enhancers"][enh] = {}
        for ds in ("deepcrack", "cfd"):
            rep = evaluate(ds, cfg, RES / "pred" / f"classical_{enh}" / ds, time_it=True)
            out["enhancers"][enh][ds] = rep
            log(f"TEST {enh:7s} {ds:9s} F1 {rep['f1']:.4f} P {rep['precision']:.4f} R {rep['recall']:.4f} "
                f"IoU {rep['iou']:.4f} F1tol2 {rep['f1_tol2']:.4f} ODS {rep['ods']:.4f} OIS {rep['ois']:.4f} "
                f"{rep['sec_per_image'] * 1000:.0f} ms")

    ranked = sorted((e for e in best if e != "canny"), key=lambda e: -tune_scores[e]["f1"])
    out["main"] = ranked[0]
    out["ablated"] = ranked[:2]            # the two best pipelines on the tuning images
    for enh in ranked[:2]:
        full = best[enh]
        variants = {
            "full pipeline": {},
            "- pre-processing": {"pre": "none"},
            "- noise reduction": {"denoise": "none"},
            "- crack enhancement": {"enhance": "none"},
            "- local threshold (global Otsu)": {"threshold": "otsu", "otsu_scale": 1.0, "hysteresis": 0.0},
            "- local threshold (best fixed)": {"threshold": "fixed", "fixed_t": best_fixed_threshold(full, tune_names),
                                               "hysteresis": 0.0},
            "- hysteresis": {"hysteresis": 0.0},
            "- morphology": {"close": 0, "open": 0},
            "- component filter": {"min_area": 0, "min_elongation": 0.0},
            "- all post-processing": {"close": 0, "open": 0, "min_area": 0, "min_elongation": 0.0},
        }
        out["ablation"][enh] = {}
        for label, change in variants.items():
            if change and all(full[k] == v for k, v in change.items()):
                continue                            # step is not part of this tuned pipeline
            cfg = dict(full, **change)
            out["ablation"][enh][label] = {"change": change}
            for ds in ("deepcrack", "cfd"):
                rep = evaluate(ds, cfg)
                rep.pop("pr_curve")
                out["ablation"][enh][label][ds] = rep
                log(f"ABL  {enh:8s} {label:34s} {ds:9s} F1 {rep['f1']:.4f} IoU {rep['iou']:.4f} ODS {rep['ods']:.4f}")
    (RES / "classical.json").write_text(json.dumps(out, indent=1))
    log("done")


if __name__ == "__main__":
    main()
