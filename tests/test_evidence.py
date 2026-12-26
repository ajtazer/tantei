"""The promises that make an output usable as evidence. No real footage or ffmpeg needed.

    python tests/test_evidence.py [part of a test name]        (pytest works too)
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tantei.provenance import read_tag, save, sha256  # noqa: E402

ROI = "198,118,84,32"  # the plate that clip() draws at size 1, with a little margin


def tantei(*args, ok=True):
    r = subprocess.run([sys.executable, "-m", "tantei", *map(str, args)], cwd=ROOT, capture_output=True, text=True)
    assert (r.returncode == 0) == ok, f"exit {r.returncode}: {r.stdout}{r.stderr}"
    assert "Traceback" not in r.stderr, r.stderr
    return r.stdout + r.stderr


def clip(folder, plates, noise=6, step=0.0, sizes=None):
    """One frame per plate text. The plate moves `step` px per frame and has the given sizes."""
    rng = np.random.default_rng(1)
    folder.mkdir(parents=True)
    for k, text in enumerate(plates):
        big = np.full((270 * 4, 480 * 4, 3), 110, np.uint8)
        s = sizes[k] if sizes is not None else 1
        x, y = round((240 + step * k - 38 * s) * 4), round((134 - 12 * s) * 4)
        cv2.rectangle(big, (x, y), (x + round(304 * s), y + round(96 * s)), (225, 225, 225), -1)
        cv2.putText(big, text, (x + round(14 * s), y + round(68 * s)), cv2.FONT_HERSHEY_SIMPLEX, 1.7 * s, (30, 30, 30),
                    round(5 * s), cv2.LINE_AA)
        im = cv2.resize(big, (480, 270), interpolation=cv2.INTER_AREA) + rng.normal(0, noise, (270, 480, 3))
        cv2.imwrite(str(folder / f"frame_{k + 1:04d}.png"), im.clip(0, 255).astype(np.uint8))
    return folder


def kept(tsv):
    rows = [line.split("\t") for line in Path(tsv).read_text().splitlines()]
    col = rows[0].index("kept")
    return [i for i, r in enumerate(rows[1:], 1) if r[col] == "True"]


def test_ai_flag_survives_editing(d):
    im = np.full((60, 200, 3), 128, np.uint8)
    save(d / "ai.png", im, [], generative=True)
    save(d / "raw.png", im, [])
    tantei("enhance", d / "ai.png", "--sharpen", 1, "-o", d / "a.png")
    (d / "a.png").rename(d / "stacked.png")  # an innocent name must not help
    tantei("enhance", d / "stacked.png", "--zoom", 2, "-o", d / "b.png")
    assert read_tag(d / "b.png")["generative"] is True
    tantei("compare", d / "raw.png", d / "b.png", "--labels", "raw,stacked", "-o", d / "panel.png")
    assert read_tag(d / "panel.png")["generative"] is True
    b, g, r = cv2.split(cv2.imread(str(d / "panel.png")).astype(int))
    red = (r - np.maximum(b, g) > 80).any(0)
    assert not red[:len(red) // 2 - 9].any() and red[len(red) // 2 + 9:].any(), "only the AI half gets the red stamp"
    tantei("enhance", d / "raw.png", "--sharpen", 1, "-o", d / "c.png")
    assert read_tag(d / "c.png")["generative"] is False


def test_stack_leaves_out_a_changed_plate(d):
    same, other = "KA05 2231", "KA05 2281"
    for name, plates, noise in [("few", [same] * 8 + [other] * 5, 6), ("most", [same] * 4 + [other] * 10, 6),
                                ("noisy", [same] * 8 + [other] * 5, 15)]:
        tantei("stack", clip(d / name, plates, noise), "--roi", ROI, "--ref", 1, "-o", d / f"{name}.png")
        assert kept(d / f"{name}.tsv") == [i for i, p in enumerate(plates, 1) if p == same], name
        assert read_tag(d / f"{name}.png")["merged_frames"] == kept(d / f"{name}.tsv")


def test_stack_of_one_is_an_error(d):
    out = tantei("stack", clip(d / "f", ["KA05 2231"] + ["MH12 8890"] * 6), "--roi", ROI, "--ref", 1, "-o", d / "o.png", ok=False)
    assert "no image was written" in out and not (d / "o.png").exists()


def test_stack_keeps_noisy_and_moving_frames(d):
    tantei("stack", clip(d / "noisy", ["KA05 2231"] * 10, noise=30), "--roi", ROI, "-o", d / "noisy.png")
    assert len(kept(d / "noisy.tsv")) == 10
    tantei("stack", clip(d / "car", ["KA05 2231"] * 20, step=7.3), "--roi", ROI, "--ref", 1, "-o", d / "car.png")
    assert len(kept(d / "car.tsv")) == 20
    sizes = [*np.linspace(1, 1.5, 12), 1]  # comes closer, then is suddenly as far away as before
    tantei("stack", clip(d / "near", ["KA05 2231"] * 13, sizes=sizes), "--roi", ROI, "--ref", 1, "-o", d / "near.png")
    assert len(kept(d / "near.tsv")) == 13


def test_repeated_frames_count_once(d):
    frames = sorted(clip(d / "f", ["KA05 2231"] * 5).iterdir())
    for f in frames:
        (d / "f" / f"{f.stem}b.png").write_bytes(f.read_bytes())
    assert "merged 5 distinct frames of 10" in tantei("stack", d / "f", "--roi", ROI, "--ref", 1, "-o", d / "o.png")


def test_extract_never_mixes_two_clips(d):
    for name, n in (("long.mp4", 30), ("short.mp4", 12)):
        v = cv2.VideoWriter(str(d / name), cv2.VideoWriter_fourcc(*"mp4v"), 10, (160, 120))
        for k in range(n):
            v.write(np.full((120, 160, 3), 5 * k, np.uint8))
        v.release()
    tantei("extract", d / "long.mp4", "-o", d / "frames")
    assert "--force" in tantei("extract", d / "short.mp4", "-o", d / "frames", ok=False)
    assert len(list((d / "frames").glob("*.png"))) == 30
    tantei("extract", d / "short.mp4", "-o", d / "frames", "--force")
    assert len(list((d / "frames").glob("*.png"))) == 12
    assert abs(read_tag(d / "frames" / "frame_0006.png")["source_time"] - 0.5) < 0.01


def test_deblur_brings_letters_back(d):
    sharp = np.full((120, 400), 40, np.uint8)
    cv2.putText(sharp, "KA05 2231", (60, 75), cv2.FONT_HERSHEY_SIMPLEX, 1.6, 230, 4, cv2.LINE_AA)
    light = [np.roll((sharp / 255) ** 2.2, (-k, k), (0, 1)) for k in range(-8, 9)]  # 17 steps of 1.4 px, up to the right
    save(d / "in.png", (np.mean(light, 0) ** (1 / 2.2) * 255).astype(np.uint8), [])

    def likeness(png):
        return np.corrcoef(cv2.imread(str(png), 0).ravel(), sharp.ravel())[0, 1]
    for name, guess in (("right", "24,45"), ("wrong", "24,135")):
        assert "report these values" in tantei("enhance", d / "in.png", "--deblur", guess, "-o", d / f"{name}.png")
    assert likeness(d / "right.png") > 0.85 > likeness(d / "in.png") > likeness(d / "wrong.png")
    tantei("enhance", d / "in.png", "--deblur", "10-40,0-160", "-o", d / "sheet.png")
    assert cv2.imread(str(d / "sheet.png")).shape[:2] == (9 * (120 + 26), 5 * 404)


def test_straighten_a_tilted_screen(d):
    flat = np.full((150, 300, 3), 200, np.uint8)
    cv2.putText(flat, "EXIT 7", (30, 95), cv2.FONT_HERSHEY_SIMPLEX, 2, (20, 20, 20), 5, cv2.LINE_AA)
    corners = np.float32([[80, 40], [370, 70], [350, 235], [60, 180]])
    tilt = cv2.getPerspectiveTransform(np.float32([[0, 0], [300, 0], [300, 150], [0, 150]]), corners)
    save(d / "in.png", cv2.warpPerspective(flat, tilt, (420, 280)), [])
    for order in ([0, 1, 2, 3], [2, 0, 3, 1]):  # must not matter: a mirrored plate would be worse than a tilted one
        tantei("enhance", d / "in.png", "--corners", ",".join(str(int(v)) for v in corners[order].ravel()), "-o", d / "out.png")
        out = cv2.resize(cv2.imread(str(d / "out.png")), (300, 150))
        assert np.corrcoef(out.ravel(), flat.ravel())[0, 1] > 0.95


def test_pick_gives_coordinates_of_the_original(d):
    """The window itself needs a person, so only the arithmetic is tested, on a small and a large frame."""
    from argparse import Namespace
    from unittest.mock import patch
    from tantei.cli import cmd_pick
    for size, shown, want in (((480, 270), (290, 145, 58, 29), "--roi 99,49,21,11"), ((2800, 1000), (100, 50, 30, 20), "--roi 200,100,60,40")):
        save(d / "f.png", np.zeros((size[1], size[0], 3), np.uint8), [])
        with patch("cv2.selectROI", return_value=shown), patch("cv2.destroyAllWindows"), patch("builtins.print") as out:
            cmd_pick(Namespace(image=str(d / "f.png"), corners=False))
        assert out.call_args.args[0] == want, out.call_args


def test_report_goes_back_to_the_clip(d):
    v = cv2.VideoWriter(str(d / "cctv <1>.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (480, 270))
    for f in sorted(clip(d / "raw", ["KA05 2231"] * 6).iterdir()):
        v.write(cv2.imread(str(f)))
    v.release()
    tantei("extract", d / "cctv <1>.mp4", "-o", d / "frames")
    tantei("stack", d / "frames", "--roi", ROI, "-o", d / "stacked.png")
    save(d / "ai.png", cv2.imread(str(d / "stacked.png")), [d / "stacked.png"], generative=True)
    tantei("report", d / "stacked.png", d / "ai.png", "-o", d / "r.html")
    page = (d / "r.html").read_text()
    assert page.count(sha256(d / "cctv <1>.mp4")) == 2 and "cctv &lt;1&gt;.mp4" in page and "<1>" not in page
    assert page.count("AI-GENERATED") == 1 and "CHANGED" not in page and "0.000 to 0.500 s into the clip" in page
    assert "(6 of them merged)" in page
    (d / "frames" / "frame_0002.png").write_bytes((d / "frames" / "frame_0001.png").read_bytes())
    tantei("report", d / "stacked.png", "-o", d / "r.html")
    assert "CHANGED" in (d / "r.html").read_text()


def test_bad_output_path_is_an_error(d):
    save(d / "in.png", np.zeros((40, 40, 3), np.uint8), [])
    tantei("enhance", d / "in.png", "-o", d / "new" / "folder" / "out.png")
    assert (d / "new" / "folder" / "out.png").exists()
    tantei("enhance", d / "in.png", "-o", d / "in.png" / "out.png", ok=False)


if "pytest" in sys.modules:
    import pytest

    @pytest.fixture
    def d(tmp_path):
        return tmp_path

if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_") and all(a in name for a in sys.argv[1:]):
            with tempfile.TemporaryDirectory() as tmp:
                test(Path(tmp))
            print("ok", name)
