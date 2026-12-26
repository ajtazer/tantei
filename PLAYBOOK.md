# tantei playbook

A field method for pulling reliable detail out of low-quality video. The steps go from **most trustworthy** to **least**. Report findings from the highest step that supports them.

## 0. Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install .                            # gives you the `tantei` command
python scripts/selftest.py               # synthetic check, no real footage needed

pip install ".[ai]"                      # only for step 6: adds torch and spandrel, a large download
./scripts/fetch_models.sh                # only for step 6: 4x-UltraSharp, RealESRGAN_x4plus
```

`ffmpeg` on PATH is strongly recommended. Phone footage is often HEVC, which pip-installed OpenCV can't decode.

## 1. Preserve and probe

- Work on a **copy**. Hash the original (`shasum -a 256 clip.mp4`) and write the hash down.
- Always get the **highest-quality source** you can. The original upload beats a screen recording, which beats a re-share. Going from 480p to 1080p doubles every dimension, which is more than any algorithm can recover.

```bash
tantei probe clip.mp4          # codec, fps, frame count, resolution; warns if rotated or interlaced
```

### The evidence trail

Every PNG tantei writes holds its own record: the command, the SHA-256 of every input, the source time of a frame, and whether AI was involved. `tantei probe stacked.png` prints it. The same record goes into `tantei-log.jsonl` next to the image, with the date.

- **The AI mark is inherited.** Sharpen, crop or rename an AI-upscaled image and the result is still marked. `compare` and `sheet` show the mark in red, whatever label you give the image.
- **It is a record, not a signature.** Anyone can edit it, and sites that re-encode uploads drop it. Keep the original clip and its hash.
- **It names your files.** Look at the record before you publish an image. If you strip the metadata, the AI mark goes with it, so say it in the caption.

## 2. Find the moment

```bash
tantei extract clip.mp4 --every 6 -o scan         # whole clip, sparse
tantei sheet scan --cols 10 -o scan.png           # eyeball it
tantei extract clip.mp4 --start 12 --end 13 -o frames   # every frame in the window
tantei sheet frames -o frames.png
```

The contact sheet is numbered, so you can refer to frames by index: `--ref 9` means the 9th frame in the folder. Each tile also shows its time in the clip, and `frames.tsv` in the folder lists them all. Quote those times. Index ÷ fps is wrong for most phone clips, whose frame rate varies.

`extract` refuses a folder that already has something in it, so frames of two clips never mix. Use a new folder, or `--force` to replace the old frames.

## 3. Look at the raw pixels first

```bash
tantei enhance frames/frame_0009.png --roi 200,120,140,100 --zoom 6 --nearest -o raw_zoom.png
```

Nearest-neighbour zoom shows exactly how many pixels your target spans. As a rough guide:

| Target height in source | What's realistic |
|---|---|
| ≥ 12 px per text line | readable from a single frame |
| 6–12 px | often readable after stacking |
| 3–6 px | word shapes and layout only; letters rarely |
| < 3 px | presence only |

## 4. Stack (multi-frame super-resolution)

The core technique. Pick a reference frame where the target is sharp and fully in frame. Then mark a box around it, with a little margin. `tantei pick` opens the frame, you drag the box, and it prints the `--roi x,y,w,h` to use.

```bash
tantei pick frames/frame_0009.png
tantei stack frames --roi 220,140,90,60 --ref 9 --scale 4 -o stacked.png
```

- The object is followed from frame to frame, starting at the reference, also while it moves, grows or turns. Each frame is then aligned sub-pixel with ECC and merged.
- **The reference decides what counts as the same.** Every letter-sized spot is compared with it, so a look-alike plate, a clock that ticked over or a hand in front is left out, not blended in. Pick a reference you are sure about.
- `stacked.tsv` says for every frame whether it was merged, and if not, why. `content differs near 231,133` is a position in the reference frame: go and look at it.
- `merged 12 distinct frames of 24` means 12 different pictures. Repeated frames add nothing, so they count once.
- If only the reference is left, there is no stack: no image is written and the exit code is 1.
- Frames thrown out although they show the same thing? Try `--motion homography` if it tilts. Otherwise raise `--max-diff` (default 4.5), or lower `--min-score` (default 0.9) for blurred ones, and check the result against the raw zoom.
- Leave at least 5 px between the text and the edge of the box. That border shows moving background, so it is not compared.
- `--motion homography` for flat things seen at changing angles (screens, documents, signs). Use `translation` when little moves.
- `--method median` resists occluders passing through (a hand, a car).
- More good frames means a cleaner result. 6–15 well-aligned frames usually beats 40 sloppy ones.
- What it can't catch: a swap between look-alikes such as 0/8 or 8/B in letters under about 14 px tall (20 px in noisy footage). In very noisy footage a frame or two right at the moment of a change can slip in. If something may have changed, cut the window (`--start`, `--end`) to a stretch where it didn't.

## 5. Enhance (non-generative)

```bash
tantei enhance stacked.png --clahe 3 --sharpen 0.8 -o stacked_enh.png
tantei enhance stacked.png --gray --clahe 4 --zoom 2 -o text_pass.png   # faint text
```

CLAHE brings out faint text and dark regions. Denoise (`--denoise 5`) helps single frames. It's rarely needed after stacking.

### A tilted screen, sign or page

Click its four corners and flatten it. Stack first with `--motion homography`, then straighten the result.

```bash
tantei pick stacked.png --corners                                       # prints --corners x1,y1,...
tantei enhance stacked.png --corners 80,40,370,70,350,235,60,180 -o flat.png
```

Its width for its height is an estimate, so don't measure in a flattened image.

### Motion blur

If everything is smeared in one direction, the smear can be undone, but you have to say how long it is and which way it points. Start with a sheet of guesses, then narrow it down:

```bash
tantei enhance stacked.png --deblur 20-60,0-160 -o guesses.png   # 5 lengths x 9 angles, each tile labelled
tantei enhance stacked.png --deblur 35-50,10-30 -o guesses.png   # closer, around the tile that makes sense
tantei enhance stacked.png --deblur 44,20 -o deblurred.png       # LENGTH,ANGLE of the best one
```

- The length is in pixels of the image you pass in, so 11 px of blur in the clip is 44 px after a 4x stack. 0 degrees is sideways, 20 rises to the right, 90 is straight up and down.
- Stack first. Deblurring makes noise stronger too.
- Leave a margin of half the length around the text. The edges of the box come out as dark and bright bars.
- **The two values are your assumption, so report them.** A wrong guess gives wrong shapes. Trust a character only if it stays the same in the neighbouring tiles.

## 6. AI upscale (generative, viewing aid only)

```bash
tantei upscale stacked.png -m models/4x-UltraSharp.safetensors -o up
tantei upscale stacked.png -m models/RealESRGAN_x4plus.pth -o up
```

- **4x-UltraSharp** is conservative. It sharpens edges and rarely invents structure. Its licence allows non-commercial use only.
- **Real-ESRGAN x4plus** is aggressive. It turns noise into crisp shapes, including **fake letters**.
- Diffusion restorers (SUPIR and similar) go further still. They produce beautiful and confidently wrong fine detail, and need 12 GB+ of GPU memory.
- Use the lower `--tile` values on 8 GB machines.

**Never** treat characters, digits or facial features that appear *only* in an AI-upscaled output as findings.

## 7. Stitch the bigger picture

When the camera pans, no single frame shows the whole scene. A mosaic does.

```bash
tantei extract clip.mp4 --every 3 -o pan
tantei mosaic pan --step 2 -o scene.png              # rotating/handheld camera
tantei mosaic pan --step 2 --mode scans -o scene.png # sliding / flat scene
```

It tells you how many frames were stitched and how many did not fit. At most 30 frames are tried (`--max-frames`), evenly spaced, because the time grows steeply with more. The result keeps its full size unless you set `--max-width`.

If stitching fails, try another `--step` (more or less motion between frames) or `--mode scans`. Moving people will ghost. Stitch a short window where the scene is static.

## 8. Compare and report

```bash
tantei compare raw_zoom.png stacked.png stacked_enh.png up/stacked_4x-UltraSharp.png \
  --labels raw,stacked,enhanced,ai-upscale -o panel.png
```

```bash
tantei report raw_zoom.png stacked.png panel.png --title "Gate camera" --notes findings.txt -o report.html
```

This makes a single HTML file with your notes, the images, the commands behind them back to the original clip, and a check that every file still has the hash that was recorded. Run it in the folder where you ran the other commands, so it finds the files. To get a PDF, print it from the browser.

For each finding, write:
1. **What** you observed.
2. **Which step** first shows it (raw / stacked / enhanced / AI).
3. **Confidence:** high if raw or stacked shows it, low if it appears only after AI upscaling.
4. **Frames used**, with the `.tsv` and `tantei-log.jsonl` attached, plus the source hash.

## Worked pattern: "what's on that screen?"

1. Take the sheet. Find frames where the screen is steady and unobstructed.
2. Run a raw zoom to measure the text height in pixels (see the table in step 3).
3. Stack with `--motion homography --method median`. If the screen is tilted, flatten the result (`--corners`).
4. Do a `--gray --clahe 4` pass.
5. If the lines are still under ~5 px, report layout only, e.g. "sign with two lines of text, layout visible, characters unreadable". Ask for a better source instead of upscaling harder.

## Ethics

Use this on material you're authorised to analyse. Blur faces and personal data of bystanders before you share outputs, and keep the chain of custody. Enhancement increases how much a viewer trusts an image faster than it increases how accurate the image is, so report honestly.
