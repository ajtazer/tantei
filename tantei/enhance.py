"""Classic, non-generative enhancement. Nothing here invents pixels."""
import cv2
import numpy as np


def crop(im, roi):
    x, y, w, h = roi
    if min(x, y) < 0 or min(w, h) < 1 or x + w > im.shape[1] or y + h > im.shape[0]:
        raise SystemExit(f"ROI {x},{y},{w},{h} does not fit inside the {im.shape[1]}x{im.shape[0]} image")
    return im[y:y + h, x:x + w]


def straighten(im, corners):
    """Flatten a tilted rectangle (a screen, sign or page) from its 4 corners, given in any order.
    How wide it is for its height is an estimate from the longer sides."""
    c = np.float32(corners).reshape(4, 2)
    dx, dy = (c - c.mean(0)).T
    c = c[np.argsort(np.arctan2(dy, dx))]  # top left, top right, bottom right, bottom left; never mirrored
    top, right, bottom, left = np.linalg.norm(c - np.roll(c, -1, 0), axis=1)
    w, h = round(max(top, bottom)), round(max(left, right))
    flat = cv2.getPerspectiveTransform(c, np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
    return cv2.warpPerspective(im, flat, (w, h), flags=cv2.INTER_CUBIC)


def zoom(im, factor, nearest=False):
    interp = cv2.INTER_NEAREST if nearest else cv2.INTER_LANCZOS4
    return cv2.resize(im, None, fx=factor, fy=factor, interpolation=interp)


def unsharp(im, amount=0.8, radius=3.0):
    f = im.astype(np.float32)
    blur = cv2.GaussianBlur(f, (0, 0), radius)
    return cv2.addWeighted(f, 1 + amount, blur, -amount, 0).clip(0, 255).astype(np.uint8)


def clahe(im, clip=3.0, grid=4):
    """Local contrast boost on luminance; good for faint text and dark regions."""
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clip, (grid, grid)).apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def denoise(im, strength=5):
    return cv2.fastNlMeansDenoisingColored(im, None, strength, strength, 7, 21)


def deblur(im, length, angle, steps=30):
    """Undo straight motion blur of `length` px at `angle` degrees (0 = sideways, 90 = up and down),
    by Richardson-Lucy. The two values are an assumption: wrong ones give wrong shapes, so report them."""
    soft = max(0.055 * length, 0.3)  # real streaks have soft ends
    c = int(length / 2 + 3 * soft) + 2
    streak = np.zeros((2 * c + 1, 2 * c + 1), np.float32)
    streak[c] = np.clip(length / 2 + 0.5 - np.abs(np.arange(-c, c + 1)), 0, 1)
    streak = cv2.warpAffine(streak, cv2.getRotationMatrix2D((c, c), angle, 1), streak.shape)
    streak = cv2.GaussianBlur(streak, (0, 0), soft)
    streak /= streak.sum()
    seen = (im.astype(np.float32) / 255) ** 2.2 + 1e-3  # light adds up linearly, pixel values don't
    out = seen.copy()
    for _ in range(steps):
        out *= cv2.filter2D(seen / np.maximum(cv2.filter2D(out, -1, streak), 1e-3), -1, streak)
    return (out.clip(0, 1) ** (1 / 2.2) * 255).round().astype(np.uint8)


def deblur_guesses(im, lengths, angles, width=400):
    """The image deblurred with every pair of values, each tile labelled with them. Shrunk first, to be quick."""
    f = min(width / im.shape[1], 1)
    small = gray(cv2.resize(im, None, fx=f, fy=f, interpolation=cv2.INTER_AREA))
    rows = []
    for angle in angles:
        tiles = [cv2.copyMakeBorder(deblur(small, length * f, angle), 22, 4, 2, 2, cv2.BORDER_CONSTANT) for length in lengths]
        for tile, length in zip(tiles, lengths):
            cv2.putText(tile, f"{length:g},{angle:g}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        rows.append(np.hstack(tiles))
    return np.vstack(rows)


def gray(im):
    return cv2.cvtColor(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
