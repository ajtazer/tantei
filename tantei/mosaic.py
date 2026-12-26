"""Stitch overlapping frames from a panning / moving camera into one wide view
("the bigger picture" no single frame shows)."""
import cv2
import numpy as np

from .provenance import imread


def mosaic(frames, mode="panorama", step=1, max_width=0, max_frames=30):
    """Returns (stitched image, frames tried, frames that fit in).

    Stitching compares every pair of frames, so if there are more than `max_frames` after
    `step`, evenly spaced ones are taken: 75 frames can run for ten minutes and more.
    """
    tried = frames[::step]
    if len(tried) > max_frames:
        tried = [tried[i] for i in np.linspace(0, len(tried) - 1, max_frames).round().astype(int)]
    if len(tried) < 2:
        raise SystemExit("need at least 2 frames")
    st = cv2.Stitcher_create(cv2.Stitcher_SCANS if mode == "scans" else cv2.Stitcher_PANORAMA)
    status, pano = st.stitch([imread(p) for p in tried])
    if status != cv2.Stitcher_OK:
        names = {1: "not enough overlap/features", 2: "homography estimation failed",
                 3: "camera parameter adjustment failed"}
        raise SystemExit(f"stitch failed: {names.get(status, status)} - try another --step, --mode scans or a shorter stretch of the clip")
    if pano.shape[1] > max_width > 0:
        pano = cv2.resize(pano, (max_width, int(pano.shape[0] * max_width / pano.shape[1])),
                          interpolation=cv2.INTER_AREA)
    return pano, tried, [tried[i] for i in st.component()]
