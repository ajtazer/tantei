"""tantei: get more truth out of low-quality footage."""
import argparse
import glob
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from .provenance import imread, read_tag, save


def _roi(s):
    try:
        x, y, w, h = (int(v) for v in s.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError("ROI must be x,y,w,h")
    return x, y, w, h


def _corners(s):
    if not re.fullmatch(r"-?[\d.]+(,-?[\d.]+){7}", s):
        raise argparse.ArgumentTypeError("must be the 4 corners: x1,y1,x2,y2,x3,y3,x4,y4")
    return [float(n) for n in s.split(",")]


def _count(s):
    if not s.isdecimal() or int(s) < 1:
        raise argparse.ArgumentTypeError("must be a whole number, 1 or more")
    return int(s)


def _deblur(s):
    """"44,20" is one length and one angle; "20-60,0-160" are ranges, returned as evenly spaced values."""
    m = re.fullmatch(r"([\d.]+)(?:-([\d.]+))?,([\d.]+)(?:-([\d.]+))?", s)
    if not m or float(m[1]) < 1:
        raise argparse.ArgumentTypeError("must be LENGTH,ANGLE like 44,20, or ranges like 20-60,0-160 for a sheet of guesses")
    return tuple(np.linspace(float(lo), float(hi), n).round(1) if hi else [float(lo)] for lo, hi, n in ((m[1], m[2], 5), (m[3], m[4], 9)))


def _png(s):
    if not s.lower().endswith(".png"):
        raise argparse.ArgumentTypeError("must end in .png, because the evidence record is stored inside the PNG")
    return s


def _frames(src):
    p = Path(src)
    if p.is_dir():
        files = [f for f in p.iterdir() if f.suffix.lower() in (".png", ".jpg", ".jpeg")]
    else:
        files = [Path(f) for f in glob.glob(src) if not f.endswith(".tsv")]
    if not files:
        raise SystemExit(f"no frames found at {src}")
    # by number, so frame_9999 comes before frame_10000: tracking and --ref rely on time order
    return sorted(files, key=lambda f: [int(t) if t.isdecimal() else t for t in re.split(r"(\d+)", str(f))])


def cmd_probe(a):
    from .extract import probe
    if rec := read_tag(a.file):
        return print(json.dumps(rec, indent=2))
    if a.file.lower().endswith(".png"):
        return print(f"no tantei record in {a.file}: made elsewhere, or its metadata was stripped")
    for k, v in probe(a.file).items():
        print(f"{k:10} {v:.3f}" if isinstance(v, float) else f"{k:10} {v}")


def cmd_extract(a):
    from .extract import extract
    extract(a.video, a.out, a.start, a.end, a.every, a.force)


def cmd_sheet(a):
    from .extract import contact_sheet
    frames = _frames(a.frames)
    save(a.out, contact_sheet(frames, a.cols, a.width), frames)


def cmd_stack(a):
    from .stack import stack, save_report
    frames, tsv = _frames(a.frames), Path(a.out).with_suffix(".tsv")
    if a.ref and a.ref > len(frames):
        raise SystemExit(f"--ref {a.ref}, but {a.frames} has only {len(frames)} frames")
    tsv.parent.mkdir(parents=True, exist_ok=True)
    merged, report = stack(frames, a.roi, a.ref - 1 if a.ref else None, a.scale, a.motion, a.search,
                           a.min_score, a.method, a.max_diff)
    save_report(report, tsv)
    kept = [i for i, r in enumerate(report, 1) if r["kept"]]
    left_out = Counter(re.split(" near | of ", r["why"])[0] for r in report if not r["kept"])
    print(f"merged {len(kept)} distinct frames of {len(report)}"
          + "".join(f", {n} {why}" for why, n in left_out.most_common()) + f" (details in {tsv})")
    if len(kept) < 2:
        raise SystemExit("Only the reference frame is left, and one enlarged frame is not a stack, so no image was "
                         "written.\nIf the frames really show the same thing, try --motion homography (it tilts), "
                         "another --ref, a tighter --roi or a higher --max-diff.\n"
                         "To enlarge a single frame use `enhance --zoom`.")
    save(a.out, merged, frames, merged_frames=kept)


def cmd_pick(a):
    im = imread(a.image)
    h, w = im.shape[:2]
    f = min(1400 / w, 800 / h)  # small frames are enlarged, so you can hit the right pixel
    view = cv2.resize(im, None, fx=f, fy=f, interpolation=cv2.INTER_NEAREST if f > 1 else cv2.INTER_AREA)
    title, points = "tantei pick", []
    try:
        if a.corners:
            print("click the 4 corners, Esc to stop")
            cv2.imshow(title, view)
            cv2.setMouseCallback(title, lambda event, x, y, *_: event == cv2.EVENT_LBUTTONDOWN and points.append((x, y)))
            while len(points) < 4 and cv2.waitKey(30) != 27:
                pass
        else:
            print("drag a box, then press Enter")
            bx, by, bw, bh = cv2.selectROI(title, view, showCrosshair=False)
            points = [(bx, by), (bx + bw, by + bh)] if bw and bh else []
        cv2.destroyAllWindows()
    except cv2.error:
        raise SystemExit("this OpenCV can't open a window (opencv-python-headless can't): install opencv-contrib-python, "
                         "or read the coordinates off in an image viewer")
    if len(points) < (4 if a.corners else 2):
        raise SystemExit("nothing picked")
    if a.corners:
        return print("--corners " + ",".join(f"{v / f:.0f}" for p in points for v in p))
    (x0, y0), (x1, y1) = points
    x, y = int(x0 / f), int(y0 / f)
    print(f"--roi {x},{y},{min(math.ceil(x1 / f), w) - x},{min(math.ceil(y1 / f), h) - y}")


def cmd_enhance(a):
    from . import enhance as e
    im = imread(a.image)
    if a.corners:
        im = e.straighten(im, a.corners)
    if a.roi:
        im = e.crop(im, a.roi)
    if a.deblur:
        lengths, angles = a.deblur
        if len(lengths) == len(angles) == 1:
            im = e.deblur(im, lengths[0], angles[0])
            print(f"deblurred assuming {lengths[0]:g} px of motion at {angles[0]:g} degrees: report these values")
        else:
            im = e.deblur_guesses(im, lengths, angles)
            print("each tile assumes the LENGTH,ANGLE on it: narrow the ranges around the one that makes sense")
    if a.denoise:
        im = e.denoise(im, a.denoise)
    if a.clahe:
        im = e.clahe(im, a.clahe)
    if a.gray:
        im = e.gray(im)
    if a.zoom > 1:
        im = e.zoom(im, a.zoom, a.nearest)
    if a.sharpen:
        im = e.unsharp(im, a.sharpen)
    save(a.out, im, [a.image])


def cmd_upscale(a):
    from .upscale import load, upscale
    try:
        model, dev = load(a.model)
    except ModuleNotFoundError as e:
        raise SystemExit(f"upscale needs the AI packages ({e.name} is missing): pip install torch spandrel")
    print(f"{model.architecture.name} x{model.scale} on {dev}")
    for src in a.images:
        out = Path(a.out) / f"{Path(src).stem}_{Path(a.model).stem}.png"
        save(out, upscale(imread(src), model, dev, a.tile), [src, a.model], generative=True)


def cmd_mosaic(a):
    from .mosaic import mosaic
    frames = _frames(a.frames)
    pano, tried, used = mosaic(frames, a.mode, a.step, a.max_width, a.max_frames)
    print(f"stitched {len(used)} frames, {len(tried) - len(used)} did not fit "
          f"(tried {len(tried)} of {len(frames)}, see --step and --max-frames)")
    save(a.out, pano, used)


def cmd_compare(a):
    from .compare import side_by_side
    labels = a.labels.split(",") if a.labels else None
    save(a.out, side_by_side(a.images, a.height, labels), a.images)


def cmd_report(a):
    from .report import report
    page = report(a.images, a.title, Path(a.notes).read_text(encoding="utf-8") if a.notes else "")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(page, encoding="utf-8")
    print(f"-> {a.out} (open it in a browser; print it from there to get a PDF)")


def main():
    p = argparse.ArgumentParser(prog="tantei", description=__doc__)
    sub = p.add_subparsers(required=True)

    s = sub.add_parser("probe", help="video metadata, or how a tantei PNG was made")
    s.add_argument("file")
    s.set_defaults(fn=cmd_probe)

    s = sub.add_parser("extract", help="dump frames from a time window as PNG")
    s.add_argument("video")
    s.add_argument("-o", "--out", default="frames")
    s.add_argument("--start", type=float, default=0.0, help="seconds")
    s.add_argument("--end", type=float, help="seconds")
    s.add_argument("--every", type=_count, default=1, help="keep every Nth frame")
    s.add_argument("--force", action="store_true", help="replace the frames already in the output folder")
    s.set_defaults(fn=cmd_extract)

    s = sub.add_parser("sheet", help="numbered contact sheet of frames")
    s.add_argument("frames", help="folder or glob")
    s.add_argument("-o", "--out", type=_png, default="sheet.png")
    s.add_argument("--cols", type=_count, default=8)
    s.add_argument("--width", type=_count, default=200, help="thumbnail width")
    s.set_defaults(fn=cmd_sheet)

    s = sub.add_parser("pick", help="mark a region with the mouse and get its coordinates")
    s.add_argument("image")
    s.add_argument("--corners", action="store_true", help="click the 4 corners of a tilted screen or sign instead of a box")
    s.set_defaults(fn=cmd_pick)

    s = sub.add_parser("stack", help="multi-frame super-resolution of a region")
    s.add_argument("frames", help="folder or glob")
    s.add_argument("--roi", type=_roi, required=True, help="x,y,w,h in the reference frame")
    s.add_argument("--ref", type=_count, help="1-based reference frame (default: middle)")
    s.add_argument("--scale", type=_count, default=4)
    s.add_argument("--motion", choices=["translation", "euclidean", "affine", "homography"], default="affine")
    s.add_argument("--search", type=int, default=80, help="px to search around the last place the object was seen")
    s.add_argument("--min-score", type=float, default=0.9, help="correlation a frame needs once noise is blurred away, 0-1")
    s.add_argument("--max-diff", type=float, default=4.5,
                   help="leave out frames where any letter-sized spot differs from the reference by more than this "
                        "many times what noise explains")
    s.add_argument("--method", choices=["mean", "median"], default="mean")
    s.add_argument("-o", "--out", type=_png, default="stacked.png")
    s.set_defaults(fn=cmd_stack)

    s = sub.add_parser("enhance", help="straighten / crop / deblur / denoise / CLAHE / zoom / sharpen (non-generative)")
    s.add_argument("image")
    s.add_argument("--corners", type=_corners, metavar="X1,Y1,...,X4,Y4",
                   help="flatten the tilted screen, sign or page with these 4 corners (see `tantei pick --corners`)")
    s.add_argument("--roi", type=_roi, help="x,y,w,h; after --corners, in the straightened image")
    s.add_argument("--deblur", type=_deblur, metavar="LENGTH,ANGLE",
                   help="undo motion blur of that many px in that direction (0 = sideways, 90 = up and down); "
                        "ranges like 20-60,0-160 give a sheet of guesses")
    s.add_argument("--denoise", type=int, default=0)
    s.add_argument("--clahe", type=float, default=0, help="clip limit, e.g. 3")
    s.add_argument("--gray", action="store_true")
    s.add_argument("--zoom", type=float, default=1)
    s.add_argument("--nearest", action="store_true", help="zoom without interpolation (see raw pixels)")
    s.add_argument("--sharpen", type=float, default=0, help="unsharp amount, e.g. 0.8")
    s.add_argument("-o", "--out", type=_png, default="enhanced.png")
    s.set_defaults(fn=cmd_enhance)

    s = sub.add_parser("upscale", help="AI upscale with any spandrel-supported model (generative!)")
    s.add_argument("images", nargs="+")
    s.add_argument("-m", "--model", required=True, help=".pth/.safetensors, see scripts/fetch_models.sh")
    s.add_argument("--tile", type=_count, default=256)
    s.add_argument("-o", "--out", default="upscaled")
    s.set_defaults(fn=cmd_upscale)

    s = sub.add_parser("mosaic", help="stitch overlapping frames into one wide view")
    s.add_argument("frames", help="folder or glob")
    s.add_argument("--mode", choices=["panorama", "scans"], default="panorama")
    s.add_argument("--step", type=_count, default=3, help="use every Nth frame")
    s.add_argument("--max-frames", type=_count, default=30,
                   help="if there are more, take this many evenly spaced ones (60 can already take minutes)")
    s.add_argument("--max-width", type=int, default=0, help="shrink the result to this width (default: full size)")
    s.add_argument("-o", "--out", type=_png, default="mosaic.png")
    s.set_defaults(fn=cmd_mosaic)

    s = sub.add_parser("compare", help="side-by-side panel of images")
    s.add_argument("images", nargs="+")
    s.add_argument("--labels", help="comma-separated")
    s.add_argument("--height", type=_count, default=900)
    s.add_argument("-o", "--out", type=_png, default="compare.png")
    s.set_defaults(fn=cmd_compare)

    s = sub.add_parser("report", help="case report: images, how they were made, and a check of every file's hash")
    s.add_argument("images", nargs="+", help="PNGs made by tantei")
    s.add_argument("--title", default="Case report")
    s.add_argument("--notes", help="text file with your findings and how sure you are of them")
    s.add_argument("-o", "--out", default="report.html")
    s.set_defaults(fn=cmd_report)

    a = p.parse_args()
    try:
        a.fn(a)
    except (OSError, cv2.error) as e:
        sys.exit(f"tantei: {e}")


if __name__ == "__main__":
    main()
