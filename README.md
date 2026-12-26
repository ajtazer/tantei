<img src="https://media1.tenor.com/m/VXDCRP3Lr_oAAAAC/chika-detective.gif" alt="Detective Chika, the tantei mascot" width="360">

# tantei 探偵

**Get more truth out of bad footage.**

tantei is a small command-line kit for OSINT and investigations. It takes blurry, low-resolution, compressed video (phone clips, CCTV, re-shared social media) and pulls out as much real detail as the pixels actually hold:

- **Find the moment:** dump frames and scan them on a numbered contact sheet.
- **Stack frames:** follow an object from frame to frame, align it to within a fraction of a pixel and merge. You get a cleaner view than any single frame has. Frames that show something else, like a look-alike plate or a clock that ticked over, are left out and listed.
- **Stitch the bigger picture:** join overlapping frames from a panning camera into one wide view of the scene.
- **Enhance honestly:** crop, straighten, denoise, boost local contrast, sharpen and undo motion blur, all without inventing anything.
- **AI upscale:** run 4x-UltraSharp, Real-ESRGAN or any model spandrel can load, clearly marked as generative.
- **Compare:** put every result side by side with the raw pixels, so nobody mistakes model guesses for evidence.
- **Keep the trail:** every image carries its own record inside the PNG: the command, the SHA-256 of every input, the source time, and whether AI was involved. The AI mark is inherited by everything made from that image, and `compare` stamps it in red. `report` turns it all into one page.

```bash
pip install .            # from a clone; `pip install ".[ai]"` if you also want AI upscaling
tantei extract clip.mp4 --start 12 --end 13 -o frames
tantei sheet frames -o sheet.png
tantei stack frames --roi 220,140,90,60 --ref 9 -o stacked.png
tantei probe stacked.png # how this image was made
```

You need Python 3.11 or newer, and `ffmpeg` on your PATH for most phone footage.

The full method is in **[PLAYBOOK.md](PLAYBOOK.md)**: which step to use when, how to pick a region, and how to report findings without overclaiming.

> **The one rule:** stacking and classic enhancement recover real signal. AI upscalers make up plausible detail. Never read text, numbers or faces off an AI-upscaled image unless the stacked or raw version supports it.

## Roadmap

- [x] **Follow the object** through the clip while it moves, grows or turns.
- [x] **Pick the region with the mouse** instead of typing coordinates.
- [x] **Deblur** motion blur of a length and direction you state (Richardson–Lucy), with a sheet of guesses to find them.
- [ ] **Estimate the blur** from a streak instead of guessing it.
- [ ] **Burst super-resolution models** (e.g. BSRT, BIPNet) as a learned upgrade over mean stacking.
- [ ] **OCR with confidence:** run OCR on raw, stacked and enhanced versions, and flag characters that only appear after AI upscaling.
- [ ] **Face and plate modules** with built-in "hallucination risk" overlays.
- [x] **Provenance:** hashes of every input and intermediate, kept inside each image.
- [ ] **Metadata:** EXIF/container dump, re-encode detection.
- [x] **Straighten** a tilted screen, sign or page from its four corners.
- [ ] **Reflection analysis.**
- [ ] **Video panorama with moving objects:** background mosaic plus object layers (a "where was everyone" frame).
- [ ] **Geolocation helpers:** skyline/landmark crops ready for reverse-image search.
- [ ] **Web UI:** drag in a clip, draw a box, get a report.
- [x] **Case report:** images, notes, the method behind each image and a hash check, as one HTML file you can print to PDF.

## License

MIT. The optional AI weights have their own licences: 4x-UltraSharp is [CC BY-NC-SA 4.0](https://huggingface.co/Kim2091/UltraSharp), so **non-commercial use only**; RealESRGAN_x4plus is BSD-3-Clause.
