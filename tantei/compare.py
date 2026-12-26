"""Side-by-side panels, so every enhancement is judged against the raw pixels."""
import cv2
import numpy as np

from .provenance import imread, read_tag


def side_by_side(images, height=900, labels=None):
    if labels and len(labels) != len(images):
        raise SystemExit(f"{len(images)} images but {len(labels)} labels")
    out = []
    for i, p in enumerate(images):
        im = imread(p)
        small = im.shape[0] < height / 3
        w = max(1, int(im.shape[1] * height / im.shape[0]))
        t = cv2.resize(im, (w, height), interpolation=cv2.INTER_NEAREST if small else cv2.INTER_AREA)
        ai = read_tag(p).get("generative")  # stamped whatever the label claims
        text = " | ".join((["AI-GENERATED DETAIL"] if ai else []) + ([labels[i]] if labels else []))
        if text:
            cv2.rectangle(t, (0, 0), (w, 28), (0, 0, 200) if ai else (0, 0, 0), -1)
            cv2.putText(t, text, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        out.append(t)
    return np.hstack(out)
