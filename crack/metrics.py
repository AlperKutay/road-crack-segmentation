"""Crack-class metrics. All of them are computed from pixel counts, so every number in
the results can be traced back to TP / FP / FN.

Binary maps
    precision, recall, F1, IoU(crack)  - counts summed over the whole dataset (micro average)
    mIoU                               - mean of crack IoU and background IoU (as in the DeepCrack paper)
    *_tol{k}                           - a predicted pixel is correct if a GT pixel lies within k px,
                                         a GT pixel is found if a predicted pixel lies within k px
Score maps in [0, 1]
    ODS  - best dataset-level F1 over one shared threshold
    OIS  - mean over images of the best per-image F1
"""
import cv2
import numpy as np

THRESHOLDS = np.linspace(0.01, 0.99, 99)
EPS = 1e-12


def _dist_to(mask):
    """Euclidean distance of every pixel to the nearest True pixel of mask."""
    if not mask.any():
        return np.full(mask.shape, np.inf, dtype=np.float32)
    return cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5)


def counts(pred, gt, tol=0, gt_dist=None):
    """Returns (tp_p, n_pred, tp_g, n_gt, n_pix). With tol=0, tp_p == tp_g == |pred & gt|."""
    n_pred, n_gt = int(pred.sum()), int(gt.sum())
    if tol == 0:
        tp = int((pred & gt).sum())
        return tp, n_pred, tp, n_gt, pred.size
    if gt_dist is None:
        gt_dist = _dist_to(gt)
    tp_p = int((pred & (gt_dist <= tol)).sum())
    tp_g = int((gt & (_dist_to(pred) <= tol)).sum())
    return tp_p, n_pred, tp_g, n_gt, pred.size


def prf(tp_p, n_pred, tp_g, n_gt):
    p = tp_p / (n_pred + EPS)
    r = tp_g / (n_gt + EPS)
    f = 2 * p * r / (p + r + EPS)
    return p, r, f


def binary_report(preds, gts, tols=(0, 2, 5)):
    """preds / gts: lists of bool arrays. Returns a flat dict of dataset-level metrics."""
    out = {}
    for tol in tols:
        tot = np.zeros(5, dtype=np.float64)
        for pred, gt in zip(preds, gts):
            tot += counts(pred, gt, tol)
        p, r, f = prf(*tot[:4])
        sfx = "" if tol == 0 else f"_tol{tol}"
        out[f"precision{sfx}"], out[f"recall{sfx}"], out[f"f1{sfx}"] = p, r, f
        if tol == 0:
            tp, n_pred, _, n_gt, n_pix = tot
            fp, fn = n_pred - tp, n_gt - tp
            tn = n_pix - tp - fp - fn
            iou_c = tp / (tp + fp + fn + EPS)
            iou_b = tn / (tn + fp + fn + EPS)
            out["iou"] = iou_c
            out["miou"] = (iou_c + iou_b) / 2
            out["accuracy"] = (tp + tn) / n_pix
    return out


def threshold_counts(score, gt, thresholds=THRESHOLDS):
    """(T, 3) array of tp, n_pred, n_gt for every threshold, via a histogram (exact, fast)."""
    bins = np.concatenate([thresholds, [np.inf]])
    idx_all = np.searchsorted(thresholds, score.ravel(), side="right")  # number of thresholds <= score
    T = len(thresholds)
    hist_all = np.bincount(idx_all, minlength=T + 1)
    hist_pos = np.bincount(idx_all[gt.ravel()], minlength=T + 1)
    # pred at threshold t_k  <=>  score >= t_k  <=>  idx >= k + 1
    n_pred = hist_all[::-1].cumsum()[::-1][1:]
    tp = hist_pos[::-1].cumsum()[::-1][1:]
    del bins
    return np.stack([tp, n_pred, np.full(T, gt.sum())], axis=1).astype(np.float64)


def ods_ois(scores, gts, thresholds=THRESHOLDS):
    per_img = np.stack([threshold_counts(s, g, thresholds) for s, g in zip(scores, gts)])  # (N, T, 3)

    def f_of(c):
        tp, n_pred, n_gt = c[..., 0], c[..., 1], c[..., 2]
        p = tp / (n_pred + EPS)
        r = tp / (n_gt + EPS)
        return 2 * p * r / (p + r + EPS), p, r

    f_ds, p_ds, r_ds = f_of(per_img.sum(axis=0))
    k = int(f_ds.argmax())
    f_im, _, _ = f_of(per_img)
    return {
        "ods": float(f_ds[k]),
        "ods_threshold": float(thresholds[k]),
        "ods_precision": float(p_ds[k]),
        "ods_recall": float(r_ds[k]),
        "ois": float(f_im.max(axis=1).mean()),
        "pr_curve": {"precision": p_ds.tolist(), "recall": r_ds.tolist(), "f1": f_ds.tolist()},
    }
