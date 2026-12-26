"""One-page case report as a single HTML file: each image, how it was made all the way back to the
original footage, and whether the files on disk still match the recorded hashes."""
import base64
import json
import shlex
from html import escape
from pathlib import Path

from .provenance import read_tag, sha256

STYLE = """body{font:15px/1.5 system-ui,sans-serif;max-width:960px;margin:2em auto;padding:0 1em;color:#111;background:#fff}
img{max-width:100%;border:1px solid #999}code{background:#eee;padding:.1em .3em;overflow-wrap:anywhere}
section{break-inside:avoid;margin:2em 0}.bad{color:#fff;background:#c00;padding:.2em .5em;font-weight:bold}
pre{white-space:pre-wrap;font:inherit}ul{padding-left:1.4em}"""


def _origin(inputs):
    """The inputs of one step as a nested list. Frames of one clip share an entry instead of filling pages."""
    groups = {}
    for name, sha in inputs.items():
        f = Path(name).expanduser()
        rec = read_tag(f) if f.is_file() else {}
        state = "file not found, not checked" if not f.is_file() else "unchanged" if sha256(f) == sha else "CHANGED since then"
        groups.setdefault((state, json.dumps([rec.get("args"), rec.get("inputs")])), []).append((f.name, sha, rec))
    items = []
    for (state, _), files in groups.items():
        name, sha, rec = files[0]
        text = escape(name) if len(files) == 1 else f"{len(files)} files, {escape(name)} to {escape(files[-1][0])}"
        times = [r["source_time"] for _, _, r in files if "source_time" in r]
        if times:
            text += f", {min(times):.3f} to {max(times):.3f} s into the clip"
        text += f": <span class={'bad' if state.startswith('CHANGED') else 'ok'}>{state}</span>"
        if not rec:
            text += f"<br>SHA-256 <code>{sha}</code>" if len(files) == 1 else ""
        items.append(f"<li>{text}{_made(rec)}</li>")
    return f"<ul>{''.join(items)}</ul>"


def _made(rec):
    if not rec:
        return ""
    merged = f" ({len(rec['merged_frames'])} of them merged)" if "merged_frames" in rec else ""
    return (f"<br>made with <code>tantei {escape(shlex.join(rec['args']))}</code> ({escape(rec['tool'])}), "
            f"from{merged}:{_origin(rec['inputs'])}")


def report(images, title, notes=""):
    parts = []
    for p in images:
        rec = read_tag(p)
        mark = "<p class=bad>AI-GENERATED DETAIL: for viewing, not evidence</p>" if rec.get("generative") else ""
        data = base64.b64encode(Path(p).read_bytes()).decode()
        parts.append(f"<section><h2>{escape(Path(p).name)}</h2>{mark}<img src='data:image/png;base64,{data}' alt=''>"
                     f"<p>SHA-256 <code>{sha256(p)}</code>{_made(rec) or '<br>no tantei record: made elsewhere, or its metadata was stripped'}</p></section>")
    return (f"<!doctype html><meta charset=utf-8><title>{escape(title)}</title><style>{STYLE}</style><h1>{escape(title)}</h1>"
            f"<pre>{escape(notes)}</pre>{''.join(parts)}")
