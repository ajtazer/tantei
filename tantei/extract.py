"""Pull frames out of a video and build contact sheets for quick scanning."""
import json
import math
import re
import subprocess
from pathlib import Path

import cv2
import numpy as np

from .provenance import imread, log, read_tag, record, tagged

INTERLACED = "each frame mixes two moments, so moving edges look combed; deinterlace first (ffmpeg -vf bwdif)"


def probe(video):
    """Prefer ffprobe (handles HEVC/phone codecs pip OpenCV can't decode)."""
    Path(video).stat()
    try:
        r = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
             "-show_streams", "-show_format", "-of", "json", str(video)],
            check=True, capture_output=True, text=True)
        d = json.loads(r.stdout)
        s = d["streams"][0]
        num, den = s["r_frame_rate"].split("/")
        fps, n = int(num) / int(den), int(s["nb_read_packets"])
        info = {"codec": s["codec_name"], "fps": fps, "frames": n, "width": s["width"], "height": s["height"],
                "duration": float(d["format"].get("duration") or n / fps)}  # raw .h264 dumps have none
        turn = int(next((x["rotation"] for x in s.get("side_data_list", []) if "rotation" in x),
                        s.get("tags", {}).get("rotate", 0)))
        if turn % 180:  # players and extracted frames are upright, so report the size an ROI will use
            info["width"], info["height"] = s["height"], s["width"]
        if turn % 360:
            info["rotated"] = f"{turn} degrees (stored as {s['width']}x{s['height']}, frames come out upright)"
        if s.get("field_order", "progressive") not in ("progressive", "unknown"):
            info["interlaced"] = f"{s['field_order']}: {INTERLACED}"
        return info
    except (FileNotFoundError, subprocess.CalledProcessError, LookupError, ValueError, ZeroDivisionError):
        pass
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"{video}: no video stream found")
    info = {
        "fps": cap.get(cv2.CAP_PROP_FPS),
        "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    info["duration"] = info["frames"] / info["fps"] if info["fps"] else 0
    cap.release()
    return info


def extract(video, out_dir, start=0.0, end=None, every=1, force=False):
    """Write every `every`-th frame between start and end (seconds) as lossless PNG.

    Uses ffmpeg when available (accurate seek, no re-encode loss), else OpenCV. Each frame
    carries its true time in the source, which (n - 1) / fps gets wrong on variable-rate video.
    """
    if end is not None and end <= start:
        raise SystemExit(f"--end {end} is not after --start {start}")
    rec, out = record([video]), Path(out_dir)
    if out.is_dir() and not force and any(not p.name.startswith(".") for p in out.iterdir()):
        raise SystemExit(f"{out} is not empty, and leftover frames would be stacked as if they came from "
                         f"{video}. Use another -o, or --force to replace the frames in it.")
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("frame_*.png"):
        old.unlink()
    try:
        times = _extract_ffmpeg(video, out, start, end, every)
    except FileNotFoundError:
        times = _extract_cv(video, out, start, end, every)
    if not times:
        raise SystemExit(f"no frames in that window of {video} (tantei probe shows its duration)")
    if (n := len(list(out.glob("frame_*.png")))) != len(times):
        raise SystemExit(f"{n} frames written but {len(times)} times reported, so the times can't be trusted")
    files = [out / f"frame_{k:04d}.png" for k in range(1, len(times) + 1)]
    for f, t in zip(files, times):
        f.write_bytes(tagged(f.read_bytes(), {**rec, "source_time": round(t, 4)}))
    (out / "frames.tsv").write_text("file\tsource_time\n" + "".join(f"{f.name}\t{t:.3f}\n" for f, t in zip(files, times)))
    log(out, frames=len(files), **rec)
    print(f"{len(files)} frames, {times[0]:.3f}s to {times[-1]:.3f}s -> {out}")
    return files


def _extract_ffmpeg(video, out, start, end, every, seek=None):
    # .ts and .mpg can only seek to between two keyframes and lose everything up to the next one,
    # so start up to 10 s early and trim to the exact window.
    seek = max(int(start) - 10, 0) if seek is None else seek
    vf = f"trim={start - seek}" + (f":{end - seek}" if end is not None else "")
    if every > 1:
        vf += f",select=not(mod(n\\,{every}))"
    r = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-v", "info", "-y", *(["-ss", str(seek)] if seek else []),
         "-i", str(video), "-vsync", "0", "-vf", vf + ",showinfo", str(out / "frame_%04d.png")],
        capture_output=True, text=True, errors="replace")
    if seek and "could not seek" in r.stderr:  # raw .h264 dumps: decode from the beginning
        return _extract_ffmpeg(video, out, start, end, every, seek=0)
    if r.returncode:
        raise SystemExit(f"ffmpeg could not read {video}: {r.stderr.strip().splitlines()[-1]}")
    shown = re.findall(r"^\[Parsed_showinfo.* pts_time:(\S+).* i:(\w)", r.stderr, re.M)
    if any(field != "P" for _, field in shown):
        print(f"warning: interlaced video, {INTERLACED}")
    if re.search(r"^Input #0, (h264|hevc|m4v|mjpeg),", r.stderr, re.M):
        print("warning: raw stream without timestamps, so the times assume a constant frame rate")
    return [seek + float(t) for t, _ in shown]


def _extract_cv(video, out, start, end, every):
    # ponytail: decodes from the beginning, because OpenCV's seek can land on the wrong frame. Install ffmpeg for speed.
    cap = cv2.VideoCapture(str(video))
    times, n = [], 0
    while cap.grab():
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if end is not None and t >= end:
            break
        if t >= start:
            if n % every == 0:
                times.append(t)
                cv2.imwrite(str(out / f"frame_{len(times):04d}.png"), cap.retrieve()[1])
            n += 1
    cap.release()
    return times


def contact_sheet(images, cols=8, thumb_w=200):
    """Tile images into one numbered grid, with source times, so you can pick frames by eye."""
    tiles = []
    for idx, p in enumerate(images, 1):
        im, tag = imread(p), read_tag(p)
        if not tiles:
            h = max(1, round(im.shape[0] * thumb_w / im.shape[1]))
        t = cv2.resize(im, (thumb_w, h), interpolation=cv2.INTER_AREA)  # keep only the thumbnail in memory
        text = ("AI " if tag.get("generative") else "") + str(idx)
        if "source_time" in tag:
            text += f"  {tag['source_time']:.3f}s"
        w = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0]
        cv2.rectangle(t, (0, 0), (w + 8, 22), (0, 0, 200) if tag.get("generative") else (0, 0, 0), -1)
        cv2.putText(t, text, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        tiles.append(t)
    rows = math.ceil(len(tiles) / cols)
    tiles += [np.zeros_like(tiles[0])] * (rows * cols - len(tiles))
    return np.vstack([np.hstack(tiles[r * cols:(r + 1) * cols]) for r in range(rows)])
