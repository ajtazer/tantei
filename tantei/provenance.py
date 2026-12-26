"""Evidence trail: how each image was made, stored inside the PNG itself (a tEXt chunk named
"tantei") and in tantei-log.jsonl next to it.

A record holds the command, the SHA-256 of every input, and a `generative` flag. The flag is
inherited: whatever is made from an AI-upscaled image is marked too, no matter what it is called.

It is a record, not a signature. Sites that re-encode uploads drop it and anyone can edit it,
so keep the original footage and its hash."""
import hashlib
import json
import struct
import sys
import time
import zlib
from pathlib import Path

import cv2

from . import __version__


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def imread(path):
    """cv2.imread, except that a missing or broken file is an error instead of None."""
    Path(path).stat()
    im = cv2.imread(str(path))
    if im is None:
        raise SystemExit(f"{path}: not an image OpenCV can read")
    return im


def read_tag(path):
    """The record inside a PNG tantei wrote, or {} (any other file, or the metadata was stripped)."""
    with open(path, "rb") as f:
        if f.read(8) != b"\x89PNG\r\n\x1a\n":
            return {}
        while len(head := f.read(8)) == 8:
            size, kind = struct.unpack(">I4s", head)
            if kind == b"tEXt" and (data := f.read(size)).startswith(b"tantei\0"):
                return json.loads(data[7:])
            f.seek(4 if kind == b"tEXt" else size + 4, 1)
    return {}


def tagged(png, rec):
    """The PNG bytes with `rec` added right after the 33-byte signature + IHDR. Pixels are untouched."""
    chunk = b"tEXttantei\0" + json.dumps(rec).encode()
    return png[:33] + struct.pack(">I", len(chunk) - 4) + chunk + struct.pack(">I", zlib.crc32(chunk)) + png[33:]


def record(inputs, generative=False, **info):
    def tidy(s):  # outputs get published: keep the analyst's user name out of them
        return str(s).replace(str(Path.home()), "~")
    return {"tool": f"tantei {__version__}", "args": [tidy(a) for a in sys.argv[1:]],
            "inputs": {tidy(p): sha256(p) for p in inputs},
            "generative": generative or any(read_tag(p).get("generative") for p in inputs), **info}


def log(out, **rec):
    line = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "out": Path(out).name, **rec}
    with open(Path(out).parent / "tantei-log.jsonl", "a") as f:
        f.write(json.dumps(line) + "\n")


def save(out, im, inputs, generative=False, **info):
    """The only way a result leaves tantei: tagged, logged, and an error if it could not be written."""
    out, rec = Path(out), record(inputs, generative, **info)
    data = tagged(cv2.imencode(".png", im)[1].tobytes(), rec)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)
    log(out, sha256=hashlib.sha256(data).hexdigest(), **rec)
    print(f"-> {out} {im.shape[1]}x{im.shape[0]}"
          + (" [AI-GENERATED detail: for viewing, not evidence]" if rec["generative"] else ""))
