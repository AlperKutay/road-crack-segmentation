"""Train and evaluate one deep segmentation model on DeepCrack.

    python train.py --arch unet --extra none --seed 0
    python train.py --arch unet --extra frangi --seed 0        # hybrid: RGB + classical Frangi channel

Trains on the 270-image training split, selects the checkpoint with the best validation F1
(30 images), then evaluates once on the official DeepCrack test set (237) and, without any
further tuning, on CrackForest (118). Writes results/runs/<run>.json and the probability maps.

Data-size experiment: --train-set all adds the 237 DeepCrack test images to the 270 training
images (507; the 30 validation images stay the same). Such a model is tested on CrackForest ONLY.
--train-set c500sub adds 237 random Crack500 crops instead (same size, other source); --train-set both is DeepCrack plus
all Crack500 training crops, half of every batch from each, and picks the epoch by the mean F1 of the two validation sets.
--steps-per-epoch 67 gives it the same number of weight updates as the 270-image runs.
--out keeps these runs apart from results/runs (the main comparison).
Runs on CUDA, Apple MPS or CPU.
"""
import argparse
import hashlib
import json
import os
import platform
import random
import time
from pathlib import Path

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F

from crack import classical, data, metrics

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def device_name(dev):
    if dev.type == "cuda":
        return torch.cuda.get_device_name(dev)
    return "Apple GPU (MPS)" if dev.type == "mps" else "CPU"


def device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build(arch, in_ch):
    if arch == "unet":
        return smp.Unet("resnet34", encoder_weights="imagenet", in_channels=in_ch, classes=1)
    if arch == "deeplabv3plus":
        return smp.DeepLabV3Plus("resnet34", encoder_weights="imagenet", in_channels=in_ch, classes=1)
    if arch == "segformer":
        return smp.Segformer("mit_b0", encoder_weights="imagenet", in_channels=in_ch, classes=1)
    raise ValueError(arch)


def extra_channels(bgr, kinds, cfgs):
    """Classical score maps used as additional input channels (HxWxK float32 in [0,1])."""
    return np.stack([classical.score_map(bgr, cfgs[k]) for k in kinds], axis=-1)


def cached_channel(dataset, split, name, bgr, kind, cfg):
    """One classical score map, stored on disk (float32, lossless): the slow filters run once per image, not once per run."""
    key = hashlib.md5(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:10]
    folder = split if dataset == "crack500" or split == "test" else "train"      # some names are in two folders
    f = RES / "cache" / f"{kind}_{key}" / f"{dataset}_{folder}" / f"{name}.npy"
    if f.exists():
        try:
            return np.load(f)
        except PermissionError:                               # Windows: another run is replacing this file right now
            pass
    x = extra_channels(bgr, [kind], {kind: cfg})[..., 0]
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f"{name}.{os.getpid()}.tmp.npy")
    np.save(tmp, x)
    try:
        os.replace(tmp, f)
    except PermissionError:                                   # another run is reading the same finished file
        tmp.unlink(missing_ok=True)
    return x


def to_input(bgr, extra):
    rgb = (cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0 - MEAN) / STD
    if extra is not None:
        rgb = np.concatenate([rgb, (extra - 0.5) / 0.5], axis=-1)
    return np.ascontiguousarray(rgb.transpose(2, 0, 1))


def load_split(dataset, split, kinds, cfgs, only=None):
    items = []
    for name in data.list_items(dataset, split):
        if only is not None and name not in only:
            continue
        bgr, mask = data.load(dataset, name, split)
        extra = np.stack([cached_channel(dataset, split, name, bgr, k, cfgs[k]) for k in kinds], axis=-1) if kinds else None
        items.append((name, bgr, extra, mask))
    return items


def crop_batches(n_images, crops_per_image, batch, rng):
    """Endless batches of image indices: every image crops_per_image times per pass, incomplete batch dropped."""
    while True:
        order = rng.permutation(np.repeat(np.arange(n_images), crops_per_image))
        for s in range(len(order) // batch):
            yield order[s * batch:(s + 1) * batch]


def balanced_batches(n_first, n_second, batch, rng):
    """Endless batches with one half from images 0..n_first-1 and the other half from the following n_second."""
    a, b = crop_batches(n_first, 1, batch // 2, rng), crop_batches(n_second, 1, batch // 2, rng)
    while True:
        yield np.concatenate([next(a), n_first + next(b)])


def augment(bgr, extra, mask, rng, crop):
    h, w = mask.shape
    y, x = rng.integers(0, h - crop + 1), rng.integers(0, w - crop + 1)
    bgr, mask = bgr[y:y + crop, x:x + crop], mask[y:y + crop, x:x + crop]
    extra = None if extra is None else extra[y:y + crop, x:x + crop]
    k = int(rng.integers(0, 4))
    flip = rng.random() < 0.5
    def geo(a):
        a = np.rot90(a, k)
        return a[:, ::-1] if flip else a
    bgr, mask = geo(bgr), geo(mask)
    extra = None if extra is None else geo(extra)
    # brightness / contrast jitter on the photograph only
    alpha, beta = rng.uniform(0.75, 1.25), rng.uniform(-25, 25)
    bgr = np.clip(bgr.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    return to_input(bgr, extra), np.ascontiguousarray(mask, dtype=np.float32)[None]


def loss_fn(logits, target):
    bce = F.binary_cross_entropy_with_logits(logits, target)
    prob = torch.sigmoid(logits)
    inter = (prob * target).sum(dim=(1, 2, 3))
    dice = 1 - (2 * inter + 1) / (prob.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + 1)
    return bce + dice.mean()


@torch.no_grad()
def predict(model, items, dev):
    """Probability maps for full-resolution images. Also returns s/image.
    Crack500 crops are padded to a multiple of 32 and cut back; DeepCrack and CrackForest already are multiples of 32."""
    model.eval()
    probs, t_total = [], 0.0
    for _, bgr, extra, _ in items:
        x = torch.from_numpy(to_input(bgr, extra))[None].to(dev)
        h, w = x.shape[-2:]
        if h % 32 or w % 32:
            x = F.pad(x, (0, -w % 32, 0, -h % 32), mode="reflect")
        if dev.type == "mps":
            torch.mps.synchronize()
        t0 = time.perf_counter()
        p = torch.sigmoid(model(x))[0, 0, :h, :w]
        if dev.type == "cuda":
            torch.cuda.synchronize()
        p = p.float().cpu().numpy()   # forces completion on MPS
        t_total += time.perf_counter() - t0
        probs.append(p)
    return probs, t_total / len(items)


def evaluate(model, items, dev, save_dir=None):
    probs, sec = predict(model, items, dev)
    gts = [it[3] for it in items]
    rep = metrics.binary_report([p >= 0.5 for p in probs], gts)
    rep.update(metrics.ods_ois(probs, gts))
    rep["sec_per_image"] = sec
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        for it, p in zip(items, probs):
            cv2.imwrite(str(save_dir / f"{it[0]}.png"), (p * 255).round().astype(np.uint8))
    return rep


def val_report(model, items, dev):
    """F1 and IoU only: the tolerance and ODS numbers are not needed to choose an epoch."""
    return metrics.binary_report([p >= 0.5 for p in predict(model, items, dev)[0]], [it[3] for it in items], tols=(0,))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="unet", choices=["unet", "deeplabv3plus", "segformer"])
    ap.add_argument("--extra", default="none", help="none | frangi | gabor | frangi+gabor")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--crop", type=int, default=320)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--crops-per-image", type=int, default=2)
    ap.add_argument("--train-set", default="train", choices=["train", "all", "c500sub", "both"],
                    help="train = 270 images; all = 270 + the 237 test images (then not tested on them); "
                         "c500sub = 270 + 237 Crack500 crops; both = 270 + all Crack500 training crops")
    ap.add_argument("--steps-per-epoch", type=int, default=0, help="0 = one pass over the training images")
    ap.add_argument("--out", default="", help="folder under results/ for this run (default: results/ itself)")
    ap.add_argument("--save-preds", action="store_true")
    args = ap.parse_args()

    run = f"{args.arch}_{args.extra.replace('+', '-')}_s{args.seed}"
    if args.train_set != "train" or args.steps_per_epoch:
        run += f"_{args.train_set}_{args.steps_per_epoch or 'pass'}"
    if args.train_set != "train" and not args.out:
        ap.error("--train-set other than train needs --out: these runs must not mix with results/runs")
    out_dir = RES / args.out
    kinds = [] if args.extra == "none" else args.extra.split("+")
    cfgs = {}
    if kinds:
        best = json.loads((RES / "classical_best.json").read_text())
        cfgs = {k: best["enhancers"][k] for k in kinds}

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = device()
    print(f"[{run}] device={dev}", flush=True)

    train = load_split("deepcrack", "train", kinds, cfgs)
    if args.train_set == "all":
        train += load_split("deepcrack", "test", kinds, cfgs)
    elif args.train_set == "c500sub":        # another random subset for every seed
        names = set(random.Random(args.seed).sample(data.list_items("crack500", "train"), 237))
        train += load_split("crack500", "train", kinds, cfgs, names)
    elif args.train_set == "both":
        train += load_split("crack500", "train", kinds, cfgs)
    vals = {"deepcrack": load_split("deepcrack", "val", kinds, cfgs)}
    if args.train_set == "both":
        vals["crack500"] = load_split("crack500", "val", kinds, cfgs)
    model = build(args.arch, 3 + len(kinds)).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps_per_epoch = args.steps_per_epoch or (len(train) * args.crops_per_image) // args.batch
    batches = balanced_batches(270, len(train) - 270, args.batch, rng) if args.train_set == "both" else \
        crop_batches(len(train), args.crops_per_image, args.batch, rng)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * steps_per_epoch,
                                                pct_start=0.1)
    ckpt = out_dir / "ckpt" / f"{run}.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    history, best_f1, best_epoch = [], -1.0, -1
    t_start = time.time()
    for epoch in range(args.epochs):
        model.train()
        running = 0.0
        for s in range(steps_per_epoch):
            batch = [augment(train[i][1], train[i][2], train[i][3], rng, args.crop)
                     for i in next(batches)]
            x = torch.from_numpy(np.stack([b[0] for b in batch])).to(dev)
            y = torch.from_numpy(np.stack([b[1] for b in batch])).to(dev)
            loss = loss_fn(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            running += loss.item()
        per_val = {k: val_report(model, it, dev) for k, it in vals.items()}
        v = {k: float(np.mean([r[k] for r in per_val.values()])) for k in ("f1", "iou")}
        history.append({"epoch": epoch + 1, "loss": running / steps_per_epoch, "val_f1": v["f1"], "val_iou": v["iou"],
                        **({"val_f1_each": {k: r["f1"] for k, r in per_val.items()}} if len(vals) > 1 else {})})
        if v["f1"] > best_f1:
            best_f1, best_epoch = v["f1"], epoch + 1
            torch.save(model.state_dict(), ckpt)
        print(f"[{run}] epoch {epoch + 1:3d}/{args.epochs} loss {running / steps_per_epoch:.4f} "
              f"val F1 {v['f1']:.4f} IoU {v['iou']:.4f}  ({time.time() - t_start:.0f}s)", flush=True)
    train_minutes = (time.time() - t_start) / 60

    model.load_state_dict(torch.load(ckpt, map_location=dev))
    out = {
        "run": run, "arch": args.arch, "extra": args.extra, "seed": args.seed, "args": vars(args),
        "params_million": n_params / 1e6, "device": str(dev), "device_name": device_name(dev), "machine": platform.processor() or platform.machine(),
        "torch": torch.__version__, "train_minutes": train_minutes,
        "train_set": args.train_set, "n_train": len(train), "n_val": sum(len(it) for it in vals.values()), "steps_per_epoch": steps_per_epoch,
        "best_epoch": best_epoch, "val_f1": best_f1, "history": history,
    }
    # the DeepCrack test images are training data when --train-set all: no score on them
    for ds in {"train": ("deepcrack", "cfd"), "all": ("cfd",)}.get(args.train_set, ("deepcrack", "cfd", "crack500")):
        items = load_split(ds, "test", kinds, cfgs)
        save = out_dir / "pred" / run / ds if args.save_preds else None
        out[ds] = evaluate(model, items, dev, save)
        print(f"[{run}] {ds}: F1 {out[ds]['f1']:.4f} IoU {out[ds]['iou']:.4f} ODS {out[ds]['ods']:.4f} "
              f"OIS {out[ds]['ois']:.4f}", flush=True)
    (out_dir / "runs").mkdir(parents=True, exist_ok=True)
    (out_dir / "runs" / f"{run}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
