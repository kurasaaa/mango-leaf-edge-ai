"""OpenCV leaf segmentation (background separation).

Assumption (matches both the dataset and the recommended capture set-up): ONE leaf lying on
a plain, lighter background (white/grey/light-blue paper). The method does not rely on the
leaf being green, so brown (die-back) and white-coated (powdery mildew) leaves also work.

Pipeline
  1. resize so the longest side = work_size
  2. background colour model: k-means (k=2) on a border strip in CIE-Lab; the lighter
     cluster is taken as background (the leaf may touch the border)
  3. per-pixel colour distance to the background: sqrt((0.5 dL)^2 + da^2 + db^2)
     (lightness is down-weighted so soft shadows are not taken as leaf)
  4. Otsu threshold on the distance map (floored at min_background_distance); regions clearly bluer
     than the background (cloth, panels, screens) are set aside as clutter and the threshold is
     recomputed without them
  5. morphological open/close, hole filling, connected components
  6. best-scoring component (size x centrality x colour x little border contact) = leaf; other
     components scoring >= secondary_component_ratio x the leaf's score count as additional leaves

If the background cannot be seen (leaf fills the frame) or no plausible leaf is found,
the result has ok=False and a reason - callers must then report severity as unavailable.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from . import config


@dataclass
class SegmentationResult:
    ok: bool
    reason: str | None
    mask: np.ndarray | None = field(default=None, repr=False)  # uint8 {0,255} at work size
    work_image: np.ndarray | None = field(default=None, repr=False)  # BGR at work size
    leaf_fraction: float = 0.0
    n_significant_components: int = 0
    background_lab: list[float] | None = None
    threshold: float | None = None
    clutter_fraction: float = 0.0  # share of the image set aside as non-leaf clutter
    components: list = field(default_factory=list, repr=False)  # per-component stats (diagnostics)

    def summary(self) -> dict:
        return {"ok": self.ok, "reason": self.reason, "leaf_fraction": round(self.leaf_fraction, 4),
                "n_significant_components": self.n_significant_components,
                "clutter_fraction": round(self.clutter_fraction, 4)}


def _resize(bgr: np.ndarray, work_size: int) -> np.ndarray:
    h, w = bgr.shape[:2]
    s = work_size / max(h, w)
    if abs(s - 1) < 1e-3:
        return bgr.copy()
    return cv2.resize(bgr, (max(8, round(w * s)), max(8, round(h * s))),
                      interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
    return filled


def segment_leaf(bgr: np.ndarray, scfg: dict | None = None, qcfg: dict | None = None) -> SegmentationResult:
    cfg = config.get_config()
    scfg = scfg or cfg["segmentation"]
    qcfg = qcfg or cfg["quality"]
    img = _resize(bgr, scfg["work_size"])
    h, w = img.shape[:2]
    blur = cv2.GaussianBlur(img, (5, 5), 0)
    lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB).astype(np.float32)

    b = max(2, int(round(min(h, w) * scfg["border_fraction"])))
    border = np.concatenate([lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3),
                             lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)])
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
    cv2.setRNGSeed(0)
    _, labels, centers = cv2.kmeans(border, 2, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    labels = labels.ravel()
    if np.linalg.norm(centers[0] - centers[1]) < 10:  # uniform border: one background colour
        bg, share = np.median(border, axis=0), 1.0
    else:
        bg_k = int(np.argmax(centers[:, 0]))  # lighter cluster = background
        bg = np.median(border[labels == bg_k], axis=0)
        share = float(np.mean(labels == bg_k))

    # Background not visible: the "background" colour looks like leaf tissue, i.e. dark or
    # clearly green, or the light cluster covers only a small part of the border.
    bg_chroma_green = (bg[1] < 118) and (bg[2] > 138)  # OpenCV Lab: a<128 green, b>128 yellow
    if bg[0] < 90 or bg_chroma_green or share < 0.2:
        return SegmentationResult(False, "Background not visible - the leaf fills the frame or the background is "
                                  "too dark. Move the camera back / use a light plain background.",
                                  work_image=img, background_lab=bg.tolist())

    d = np.sqrt((0.5 * (lab[..., 0] - bg[0])) ** 2 + (lab[..., 1] - bg[1]) ** 2 + (lab[..., 2] - bg[2]) ** 2)
    k = scfg["morph_kernel"]

    def components(valid: np.ndarray):
        """Otsu threshold on the distance map over `valid` pixels -> cleaned mask -> connected components."""
        d8 = np.clip(d[valid] * 2, 0, 255).astype(np.uint8)  # 0.5 distance units per grey level
        otsu, _ = cv2.threshold(d8.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        t = max(otsu / 2.0, scfg["min_background_distance"])
        m = ((d > t) & valid).astype(np.uint8) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))
        m = _fill_holes(m) & valid.astype(np.uint8) * 255
        return t, cv2.connectedComponentsWithStats(m, connectivity=8)

    valid = np.ones((h, w), bool)
    thr, (n, cc, stats, _) = components(valid)
    # Objects clearly BLUER than the background (dark cloth/panels, screens, keyboards) are not leaf tissue:
    # green, yellow, brown, black-sooty and white-mildew leaves are never bluer than a light background
    # (validation split: min b-shift -6.0). They are set aside and the threshold is recomputed without them,
    # otherwise a large dark object drags the Otsu threshold up and the real leaf is only partly segmented.
    max_blue = scfg.get("max_blue_shift", -7.0)
    clutter = np.zeros((h, w), bool)
    for _ in range(3):  # a lower threshold can expose further parts of the same object, so repeat
        new = np.zeros((h, w), bool)
        for i in range(1, n):
            region = cc == i
            if lab[..., 2][region].mean() - bg[2] < max_blue:
                new |= region
        if not new.any():
            break
        clutter |= new
        valid = ~cv2.dilate(clutter.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(bool)
        thr, (n, cc, stats, _) = components(valid)
    if n <= 1:
        return SegmentationResult(False, "No leaf detected in the capture area.", work_image=img,
                                  background_lab=bg.tolist(), threshold=float(thr))
    areas = stats[1:, cv2.CC_STAT_AREA]
    # Prefer large AND central components: a leaf placed in the guide is central, whereas
    # vignetting / background edges form off-centre regions along the border.
    cy, cx = (h - 1) / 2, (w - 1) / 2
    half_diag = np.hypot(cx, cy)
    scores, comps = [], []
    for i in range(1, n):
        ys, xs = np.nonzero(cc == i)
        r = np.hypot(xs.mean() - cx, ys.mean() - cy) / half_diag
        # A leaf on a light background is not lighter than the background. Brighter regions
        # arise from vignetting / uneven light (the border then looks darker than the centre).
        brighter = lab[ys, xs, 0].mean() > bg[0] + 12
        # Shading/vignetting is colour-neutral and hugs the image border; leaf tissue is
        # chromatic (green, yellow, brown) and touches the border only locally.
        chroma = np.hypot(lab[ys, xs, 1].mean() - bg[1], lab[ys, xs, 2].mean() - bg[2])
        on_border = np.count_nonzero((ys == 0) | (ys == h - 1) | (xs == 0) | (xs == w - 1)) / (2.0 * (h + w))
        f_chroma = float(np.clip(chroma / 10.0, 0.2, 1.0))
        f_border = max(0.1, 1.0 - 2.0 * on_border)
        s = areas[i - 1] * (1.0 - 0.8 * min(r, 1.0)) * f_chroma * f_border
        scores.append(0.0 if brighter else s)
        sides = int((ys.min() == 0) + (ys.max() == h - 1) + (xs.min() == 0) + (xs.max() == w - 1))
        comps.append({"area": int(areas[i - 1]), "on_border": round(float(on_border), 3), "sides": sides,
                      "chroma": round(float(chroma), 1), "L": round(float(lab[ys, xs, 0].mean()), 1),
                      "b_shift": round(float(lab[ys, xs, 2].mean() - bg[2]), 1), "score": round(float(scores[-1]), 1)})
    if max(scores) <= 0:
        return SegmentationResult(False, "Uneven lighting - the image centre is brighter than its border (vignetting). "
                                  "Use diffuse, even lighting.", work_image=img, background_lab=bg.tolist(),
                                  threshold=float(thr))
    largest = int(np.argmax(scores)) + 1
    # "Another leaf" = a component that is nearly as LEAF-LIKE as the chosen one (same score: size, centrality,
    # colour, little border contact), not merely as large. Background edges (table, dark corners) are large but
    # score low: on 2026-10-01 webcam captures they scored 0.04-0.32 of the leaf, two real leaves 0.98 vs 1.0.
    significant = int(np.sum(np.array(scores) >= qcfg["secondary_component_ratio"] * max(scores)))
    leaf = (cc == largest).astype(np.uint8) * 255
    frac = float(leaf.mean() / 255)
    res = SegmentationResult(True, None, mask=leaf, work_image=img, leaf_fraction=frac,
                             n_significant_components=significant, background_lab=bg.tolist(), threshold=float(thr),
                             clutter_fraction=float(clutter.mean()), components=comps)
    if frac < qcfg["min_leaf_fraction"]:
        res.ok, res.reason = False, "Leaf too small or not detected - move the leaf into the guide / camera closer."
    elif frac > qcfg["max_leaf_fraction"]:
        res.ok, res.reason = False, "Segmented region covers almost the whole image - background separation failed."
    return res


def leaf_crop(bgr: np.ndarray, seg: SegmentationResult, margin: float = 0.12) -> np.ndarray | None:
    """Square crop centred on the segmented leaf (+margin), in the coordinates of `bgr`.

    Used to classify webcam captures: dataset leaves fill most of the frame, whereas in a webcam capture the
    leaf may cover only a part of the guide area, and the surrounding table/paper edges lowered confidence and
    pulled the CNN's attention off the leaf. Out-of-frame parts are filled by edge replication.
    Returns None if there is no usable leaf mask."""
    if not seg.ok or seg.mask is None or not seg.mask.any():
        return None
    H, W = bgr.shape[:2]
    mh, mw = seg.mask.shape
    ys, xs = np.nonzero(seg.mask)
    sx, sy = W / mw, H / mh
    x1, x2, y1, y2 = xs.min() * sx, (xs.max() + 1) * sx, ys.min() * sy, (ys.max() + 1) * sy
    side = max(x2 - x1, y2 - y1) * (1 + 2 * margin)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    x1, y1 = int(round(cx - side / 2)), int(round(cy - side / 2))
    s = max(16, int(round(side)))
    pad = max(0, -x1, -y1, x1 + s - W, y1 + s - H)
    src = cv2.copyMakeBorder(bgr, pad, pad, pad, pad, cv2.BORDER_REPLICATE) if pad else bgr
    return src[y1 + pad:y1 + pad + s, x1 + pad:x1 + pad + s].copy()


def overlay(seg: SegmentationResult, affected: np.ndarray | None = None) -> np.ndarray:
    """Visualisation: leaf outline in green, estimated affected pixels in red/magenta."""
    img = seg.work_image.copy()
    if seg.mask is None:
        cv2.putText(img, "segmentation failed", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        return img
    if affected is not None:
        tint = img.copy()
        tint[affected > 0] = (255, 0, 255)
        img = cv2.addWeighted(tint, 0.55, img, 0.45, 0)
    contours, _ = cv2.findContours(seg.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(img, contours, -1, (0, 255, 0), 2)
    return img
