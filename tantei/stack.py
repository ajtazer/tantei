"""Multi-frame super-resolution: follow a region from frame to frame, align it sub-pixel,
and merge. Each frame samples the scene at a slightly different offset, so averaging
aligned frames recovers detail and kills compression noise that no single frame has.

Only frames that show the same thing as the reference are merged. Correlation can't tell:
a plate with one digit changed still scores 0.99. So every letter-sized spot is compared
too, against what that frame's own noise can explain."""
from pathlib import Path

import cv2
import numpy as np

from .enhance import crop
from .provenance import imread

MARGIN = 6  # source px of real context around the region, so warps don't invent border pixels
BAND = 5    # source px along the edge of the region that are not compared: they show moving background


def _gray(im):
    return cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)


def _soft(gray, scale, size):
    """~1.5 source px of blur, back at source resolution: the noise goes, the letters stay."""
    return cv2.resize(cv2.GaussianBlur(gray, (0, 0), 1.5 * scale), size, interpolation=cv2.INTER_AREA)


def _ncc(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-9))


def _worst_spot(ref, im, seen):
    """How far apart two aligned soft patches are at their worst spot, and where that is.

    The unit is the disagreement that exposure, sensor noise and codec ringing explain:
    the same content scores 1-4, a changed digit 5-20.
    """
    h, w = ref.shape
    by, bx = min(BAND, h // 4), min(BAND, w // 4)
    inner = np.s_[by:h - by, bx:w - bx]
    contrast = (cv2.GaussianBlur(ref * ref, (0, 0), 5) - cv2.GaussianBlur(ref, (0, 0), 5) ** 2).clip(0)[inner]
    ref, im, seen = ref[inner], im[inner], seen[inner]
    gain, offset = np.polyfit(im[seen], ref[seen], 1)
    diff = np.where(seen, np.abs(gain * im + offset - ref), 0).astype(np.float32)
    # Noise is the median disagreement, overall and within 10 px of each spot. One changed letter
    # can't move a median, but the ringing a codec leaves around strong edges does.
    pad = cv2.copyMakeBorder((diff * 8).clip(0, 255).astype(np.uint8), 10, 10, 10, 10, cv2.BORDER_REFLECT)
    noise = np.maximum(cv2.medianBlur(pad, 21)[10:-10, 10:-10] / 8, np.median(diff[seen])) / 0.6745
    floor = np.clip(0.1 * ref.std(), 0.5, 2)
    z = diff / np.sqrt(noise ** 2 + 0.05 ** 2 * contrast + floor ** 2)
    y, x = np.unravel_index(z.argmax(), z.shape)
    return float(z[y, x]), (int(x) + bx, int(y) + by)


def stack(frames, roi, ref=None, scale=4, motion="affine", search=80,
          min_score=0.9, method="mean", max_diff=4.5):
    """Follow `roi` (x, y, w, h in the reference frame) through the frames, align and merge.

    Returns (merged image at `scale`x, list of per-frame dicts). A frame is left out, with the
    reason in `why`, if it correlates below `min_score` once noise is blurred away, if any spot
    differs from the reference by more than `max_diff`, or if its pixels repeat an earlier frame.
    """
    ref = len(frames) // 2 if ref is None else ref
    x, y, w, h = roi
    patch = crop(imread(frames[ref]), roi)
    ref_up = cv2.resize(patch, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    size = (ref_up.shape[1], ref_up.shape[0])
    ref_g = _gray(ref_up).astype(np.float32)
    ref_soft = _soft(ref_g, scale, (w, h))
    mode = {"translation": cv2.MOTION_TRANSLATION, "euclidean": cv2.MOTION_EUCLIDEAN,
            "affine": cv2.MOTION_AFFINE, "homography": cv2.MOTION_HOMOGRAPHY}[motion]
    apply = cv2.warpPerspective if mode == cv2.MOTION_HOMOGRAPHY else cv2.warpAffine
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-5)

    def align(im, last, reach, turn):
        """Find the region within `reach` px of `last` and warp it onto the reference.

        `turn` is the 2x2 zoom/rotation the object had when last seen, so look for it like that."""
        r = {"ncc": 0.0, "ecc": 0.0, "score": 0.0, "diff": 0.0}
        middle = np.array([w, h]) / 2
        look = cv2.warpAffine(_gray(patch), np.column_stack([turn, middle - turn @ middle]), (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        x0, y0 = max(last[0] - reach, 0), max(last[1] - reach, 0)
        win = _gray(im[y0:last[1] + h + reach, x0:last[0] + w + reach])
        if win.shape[0] < h or win.shape[1] < w:
            return {**r, "why": "left the frame"}
        _, r["ncc"], _, at = cv2.minMaxLoc(cv2.matchTemplate(win, look, cv2.TM_CCOEFF_NORMED))
        lx, ly = r["loc"] = (x0 + at[0], y0 + at[1])
        mx, my = np.ceil(MARGIN + (np.abs(turn) @ middle - middle).clip(0)).astype(int)
        px, py = max(lx - mx, 0), max(ly - my, 0)
        up = cv2.resize(im[py:ly + h + my, px:lx + w + mx], None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        warp = np.eye(3 if mode == cv2.MOTION_HOMOGRAPHY else 2, 3, dtype=np.float32)
        warp[:2, :2], warp[:2, 2] = turn, (middle + (lx - px, ly - py) - turn @ middle) * scale
        try:
            r["ecc"], warp = cv2.findTransformECC(ref_g, _gray(up).astype(np.float32), warp, mode, crit, None, 5)
        except cv2.error:
            return {**r, "why": "could not be aligned"}
        r["turn"] = warp[:2, :2]
        r["im"] = apply(up, warp, size, flags=cv2.INTER_CUBIC + cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        r["real"] = apply(np.ones(up.shape[:2], np.uint8), warp, size, flags=cv2.INTER_NEAREST + cv2.WARP_INVERSE_MAP) > 0
        r["soft"] = _soft(_gray(r["im"]).astype(np.float32), scale, (w, h))
        # the blur reaches ~4 px, so a spot that close to missing pixels can't be compared
        r["seen"] = cv2.erode(cv2.resize(r["real"].astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST), np.ones((9, 9))) > 0
        if r["seen"].mean() < 0.5:
            return {**r, "why": "mostly outside the frame"}
        r["score"] = _ncc(r["soft"][r["seen"]], ref_soft[r["seen"]])
        if not r["score"] >= min_score:
            return {**r, "why": "low score"}
        r["diff"], spot = _worst_spot(ref_soft, r["soft"], r["seen"])
        r["why"] = f"content differs near {x + spot[0]},{y + spot[1]}" if r["diff"] > max_diff else ""
        r["pixels"] = im[ly:ly + h, lx:lx + w].copy()
        return r

    def repeats(im, r):
        (ox, oy), pixels = r["loc"], r["pixels"]
        return np.array_equal(im[oy:oy + h, ox:ox + w], pixels)

    rows = {ref: {"ncc": 1.0, "ecc": 1.0, "score": 1.0, "diff": 0.0, "why": "", "loc": (x, y), "turn": np.eye(2), "pixels": patch,
                  "im": ref_up, "real": np.ones(size[::-1], bool), "soft": ref_soft, "seen": np.ones((h, w), bool)}}
    kept = [ref]
    for order in (range(ref + 1, len(frames)), range(ref - 1, -1, -1)):
        seen_in = ref  # the last frame that showed the object itself
        for i in order:
            im = imread(frames[i])
            twin = next((j for j in kept if repeats(im, rows[j])), None)
            if twin is not None:
                rows[i] = {**rows[twin], "why": f"duplicate of {Path(frames[twin]).name}"}
                seen_in = i
                continue
            near = rows[seen_in]["loc"], search * abs(i - seen_in)  # the search widens while the object is lost
            r = align(im, *near, rows[seen_in]["turn"])
            if r["why"] and seen_in != ref:  # not turned as last seen: maybe back to how the reference shows it
                r = min(r, align(im, *near, np.eye(2)), key=lambda r: (r["why"] != "", -r["score"]))
            rows[i] = r
            if not r["why"]:
                kept.append(i)
                seen_in = i
    kept.sort()

    # Noise can hide a changed letter in every single frame, and the merge would still blend it in.
    # So look again at each frame averaged with its neighbours, which cuts the noise in half.
    def pooled(k):
        first = max(min(k - 2, len(kept) - 5), 0)
        near = [rows[i] for i in kept[first:first + 5]]
        return np.mean([r["soft"] for r in near], 0), np.all([r["seen"] for r in near], 0)

    base = pooled(kept.index(ref))[0]
    for k, i in enumerate(kept):
        im, seen = pooled(k)
        if i != ref and seen.mean() >= 0.5:
            diff, spot = _worst_spot(base, im, seen)
            if diff > max_diff:
                rows[i].update(diff=diff, why=f"content differs near {x + spot[0]},{y + spot[1]} (averaged with neighbours)")

    kept = [r for r in rows.values() if not r["why"]]
    if method == "median":
        merged = np.nanmedian([np.where(r["real"][..., None], r["im"], np.float32(np.nan)) for r in kept], 0)
    else:
        merged = sum(r["im"] * r["real"][..., None].astype(np.float32) for r in kept) / sum(r["real"].astype(np.float32) for r in kept)[..., None]
    report = [{"frame": str(f), "ncc": round(rows[i]["ncc"], 3), "ecc": round(rows[i]["ecc"], 3),
               "score": round(rows[i]["score"], 3), "diff": round(rows[i]["diff"], 1), "kept": not rows[i]["why"],
               "why": "reference" if i == ref else rows[i]["why"]} for i, f in enumerate(frames)]
    return merged.clip(0, 255).round().astype(np.uint8), report


def save_report(report, path):
    cols = list(report[0])
    lines = ["\t".join(cols)] + ["\t".join(str(Path(r[c]).name if c == "frame" else r[c]) for c in cols) for r in report]
    Path(path).write_text("\n".join(lines) + "\n")
