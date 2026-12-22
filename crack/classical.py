"""Classical crack segmentation pipeline (no learning, CPU only).

    gray -> [1 pre-processing] -> [2 noise reduction] -> [3 crack enhancement] -> score map in [0, 1]
         -> [4 thresholding] -> [5 morphology + connected-component shape filter] -> binary mask

Every step is switched by a key of the config dict, so the ablation study is just a
config with one key changed.
"""
import cv2
import numpy as np
from skimage.filters import apply_hysteresis_threshold, frangi, threshold_otsu, threshold_sauvola
from skimage.measure import label, regionprops

DEFAULT = dict(
    # 1 pre-processing: 'none' | 'equalize' | 'clahe' | 'gamma'
    pre="clahe", clahe_clip=2.0, clahe_tile=8, gamma=0.7,
    # 2 noise reduction: 'none' | 'gaussian' | 'median' | 'bilateral'
    denoise="median", denoise_size=5,
    # 3 enhancement: 'none' (inverted intensity) | 'sobel' | 'canny' | 'gabor' | 'frangi' | 'blackhat'
    enhance="frangi", blackhat_size=25,
    frangi_sigmas=(1, 2, 3, 4, 5), frangi_beta=0.5,
    gabor_lambdas=(8, 16), gabor_orientations=8,
    canny_low=50, canny_high=150,
    norm_percentile=99.9,
    # 4 thresholding: 'fixed' | 'otsu' | 'sauvola'
    threshold="otsu", fixed_t=0.3, otsu_scale=1.0, sauvola_window=51, sauvola_k=0.2,
    hysteresis=0.0,  # 0 = off; otherwise low threshold = hysteresis * high threshold
    # 5 post-processing
    close=3, open=0, min_area=100, min_elongation=0.0,
)


# ---------------------------------------------------------------- steps 1-3
def preprocess(gray, cfg):
    kind = cfg["pre"]
    if kind == "none":
        return gray
    if kind == "equalize":
        return cv2.equalizeHist(gray)
    if kind == "clahe":
        t = cfg["clahe_tile"]
        return cv2.createCLAHE(clipLimit=cfg["clahe_clip"], tileGridSize=(t, t)).apply(gray)
    if kind == "gamma":
        lut = (255.0 * (np.arange(256) / 255.0) ** cfg["gamma"]).round().astype(np.uint8)
        return cv2.LUT(gray, lut)
    raise ValueError(kind)


def denoise(gray, cfg):
    kind, k = cfg["denoise"], cfg["denoise_size"]
    if kind == "none":
        return gray
    if kind == "gaussian":
        return cv2.GaussianBlur(gray, (k, k), 0)
    if kind == "median":
        return cv2.medianBlur(gray, k)
    if kind == "bilateral":
        return cv2.bilateralFilter(gray, k, 50, k)
    raise ValueError(kind)


def _gabor_bank(lambdas, n_orient):
    bank = []
    for lam in lambdas:
        sigma = 0.5 * lam
        size = int(2 * round(1.5 * lam) + 1)
        for i in range(n_orient):
            # even-symmetric (psi = 0) kernel: a bright bar, the detector of a line of width ~lambda/2
            k = cv2.getGaborKernel((size, size), sigma, np.pi * i / n_orient, lam, 0.5, 0, ktype=cv2.CV_32F)
            k -= k.mean()                  # zero DC: flat regions give zero response
            k /= np.abs(k).sum()
            bank.append(k)
    return bank


_BANKS = {}


def enhance(gray, cfg):
    """Returns a float32 score map in [0, 1]; high = crack-like. Cracks are darker than pavement."""
    kind = cfg["enhance"]
    f = gray.astype(np.float32) / 255.0
    if kind == "none":
        resp = 1.0 - f
        return resp  # absolute darkness, deliberately not normalised
    if kind == "sobel":
        gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)
        resp = cv2.magnitude(gx, gy)
    elif kind == "canny":
        return (cv2.Canny(gray, cfg["canny_low"], cfg["canny_high"]) > 0).astype(np.float32)
    elif kind == "gabor":
        key = (tuple(cfg["gabor_lambdas"]), cfg["gabor_orientations"])
        if key not in _BANKS:
            _BANKS[key] = _gabor_bank(*key)
        inv = 1.0 - f
        resp = np.zeros_like(f)
        for k in _BANKS[key]:
            np.maximum(resp, cv2.filter2D(inv, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT), out=resp)
    elif kind == "blackhat":
        # grey-level closing minus image: keeps dark structures narrower than the structuring element
        se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg["blackhat_size"],) * 2)
        resp = cv2.morphologyEx(f, cv2.MORPH_BLACKHAT, se)
    elif kind == "frangi":
        resp = frangi(f, sigmas=cfg["frangi_sigmas"], beta=cfg["frangi_beta"], black_ridges=True).astype(np.float32)
    else:
        raise ValueError(kind)
    scale = np.percentile(resp, cfg["norm_percentile"])
    return np.clip(resp / (scale + 1e-8), 0, 1)


def score_map(bgr, cfg):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return enhance(denoise(preprocess(gray, cfg), cfg), cfg)


# ---------------------------------------------------------------- steps 4-5
def threshold(score, cfg):
    kind = cfg["threshold"]
    if cfg["enhance"] == "canny":
        return score > 0.5
    if kind == "fixed":
        t = cfg["fixed_t"]
    elif kind == "otsu":
        t = threshold_otsu(score) * cfg["otsu_scale"] if score.max() > score.min() else 1.0
    elif kind == "sauvola":
        # Sauvola finds dark text on a bright page, so it is applied to the inverted score map
        inv = 1.0 - score
        return inv < threshold_sauvola(inv, window_size=cfg["sauvola_window"], k=cfg["sauvola_k"])
    else:
        raise ValueError(kind)
    if cfg["hysteresis"] > 0:
        return apply_hysteresis_threshold(score, t * cfg["hysteresis"], t)
    return score > t


def postprocess(binary, cfg):
    b = binary.astype(np.uint8)
    if cfg["close"] > 0:
        b = cv2.morphologyEx(b, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg["close"],) * 2))
    if cfg["open"] > 0:
        b = cv2.morphologyEx(b, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg["open"],) * 2))
    if cfg["min_area"] <= 0 and cfg["min_elongation"] <= 0:
        return b.astype(bool)
    lab = label(b, connectivity=2)
    keep = np.zeros(lab.max() + 1, dtype=bool)
    for reg in regionprops(lab):
        if reg.area < cfg["min_area"]:
            continue
        if cfg["min_elongation"] > 0:
            # elongation = (bounding-box diagonal)^2 / area: ~2 for a blob, large for a thin curve
            h, w = reg.bbox[2] - reg.bbox[0], reg.bbox[3] - reg.bbox[1]
            if (h * h + w * w) / reg.area < cfg["min_elongation"]:
                continue
        keep[reg.label] = True
    return keep[lab]


def binarize(score, cfg):
    return postprocess(threshold(score, cfg), cfg)


def segment(bgr, cfg=DEFAULT):
    """Full pipeline. Returns (score map float32 in [0,1], binary mask bool)."""
    score = score_map(bgr, cfg)
    return score, binarize(score, cfg)
