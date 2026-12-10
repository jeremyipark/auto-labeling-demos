"""The cross-view fill as one picture, from one frame of the 4-camera run.

    python diagram.py      # -> data/output/<timestamp>-flowchart/diagram_low_060.png (1920x1080)

1. SAM 3.1 on this camera alone. 2. Qwen's boxes for what the other cameras see and this one
has no mask for. 3. The final labels. Everything comes from main.py's cache: run that first.
Chrome (headless) renders the PNG; set CHROME if it isn't in the default macOS place.
"""

from __future__ import annotations

import base64
import contextlib
import copy
import io
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from src import autolabel as al
import main as mv

VIEW, FRAME, CROP = 1, 60, "0.3,0,1,0.7"   # low camera, 2 s in: SAM misses the cereal box behind the bowl
OUT = al.OUT
CHROME = __import__("os").getenv("CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
WIDTH, HEIGHT = 1920, 1080
COLORS = {1: "#2563eb", 2: "#7c3aed", 3: "#16a34a"}


def b64(img: np.ndarray, width: int, q: int = 90) -> str:
    h, w = img.shape[:2]
    img = cv2.resize(img, (width, int(h * width / w)), interpolation=cv2.INTER_AREA if w > width else cv2.INTER_CUBIC)
    return "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1]).decode()


def bgr(cls: str) -> tuple:
    return al.PALETTE[mv.COLORS[cls]]


def draw(img: np.ndarray, dets: dict, f: int, scale: int = 2, only: set | None = None) -> np.ndarray:
    """Masks and name tags, as in the video, at *scale* x the 640x360 frame."""
    out = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    ov, tags = out.copy(), []
    for cls in mv.PROMPTS:
        if only is not None and cls not in only:
            continue
        for d in dets[cls].get(f, []):
            mk = cv2.resize(d["mask"].astype(np.uint8), (out.shape[1], out.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
            if not mk.any():
                continue
            ov[mk] = bgr(cls)
            cnts, _ = cv2.findContours(mk.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            ys, xs = np.nonzero(mk)
            tags.append((cls, cnts, (xs.min(), ys.min())))
    out = cv2.addWeighted(ov, al.FILL_ALPHA, out, 1 - al.FILL_ALPHA, 0)
    for cls, cnts, _ in tags:
        cv2.drawContours(out, cnts, -1, (255, 255, 255), 4, cv2.LINE_AA)
        cv2.drawContours(out, cnts, -1, bgr(cls), 2, cv2.LINE_AA)
    return pills(out, [(cls, x, y) for cls, _, (x, y) in tags])


def pills(img: np.ndarray, items: list) -> np.ndarray:
    im = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).convert("RGBA")
    layer = Image.new("RGBA", im.size, (0, 0, 0, 0))
    dr, fnt = ImageDraw.Draw(layer), al.font(46)
    for cls, x, y in items:
        l, _, r, _ = dr.textbbox((0, 0), cls, font=fnt)
        tx = min(max(4, int(x)), im.width - (r - l) - 30)
        ty = y - 64 if y > 70 else y + 8
        c = bgr(cls)
        al.pill(dr, (tx, int(ty)), cls, fnt, (c[2], c[1], c[0], 240), pad=(14, 6), radius=12)
    return cv2.cvtColor(np.asarray(Image.alpha_composite(im, layer).convert("RGB")), cv2.COLOR_RGB2BGR)


def dashed(img: np.ndarray, box, color, scale: int = 2, th: int = 5) -> None:
    H, W = img.shape[:2]
    x0, y0, x1, y1 = int(box[0] * W), int(box[1] * H), int(box[2] * W), int(box[3] * H)
    for a, b in [((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))]:
        L = int(np.hypot(b[0] - a[0], b[1] - a[1]))
        for s in range(0, L, 26):
            t0, t1 = s / max(L, 1), min(s + 15, L) / max(L, 1)
            cv2.line(img, (int(a[0] + (b[0] - a[0]) * t0), int(a[1] + (b[1] - a[1]) * t0)),
                     (int(a[0] + (b[0] - a[0]) * t1), int(a[1] + (b[1] - a[1]) * t1)), color, th, cv2.LINE_AA)


def thumb(img: np.ndarray, mask: np.ndarray, cls: str, side: int = 300) -> np.ndarray:
    """A square crop around one object's mask in another camera, outlined in its colour."""
    H, W = mask.shape
    ys, xs = np.nonzero(mask)
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    s = int(min(max(xs.max() - xs.min(), ys.max() - ys.min()) * 1.6 + 24, H))
    x0, y0 = int(min(max(0, cx - s / 2), W - s)), int(min(max(0, cy - s / 2), H - s))
    out = img.copy()
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.drawContours(out, cnts, -1, bgr(cls), 2, cv2.LINE_AA)
    return cv2.resize(out[y0:y0 + s, x0:x0 + s], (side, side), interpolation=cv2.INTER_CUBIC)


def qwen_boxes(label: str, f: int, want: list, vocab: list) -> dict:
    """The boxes Qwen returned for this camera and frame (0-1 xyxy), from cross_view_fill's cache."""
    import hashlib
    import json
    tag = hashlib.sha256(f"{label}|{f}|{','.join(vocab)}|{mv.GROUND_PROMPT}".encode()).hexdigest()[:12]
    g = json.loads((al.CACHE / f"xview.{label.replace(' ', '_')}.{f:03d}.{tag}.json").read_text())
    return {o["name"]: [float(v) / 1000 for v in o["box"]] for o in g["objects"] if o.get("name") in want}


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", type=int, default=VIEW, help="0 overhead, 1 low, 2 left wrist, 3 right wrist")
    ap.add_argument("--frame", type=int, default=FRAME, help="a keyframe (a multiple of main.FILL_EVERY) where the fill added something")
    ap.add_argument("--crop", default=CROP, help="x0,y0,x1,y1 (0-1) to zoom in on, e.g. the table")
    ap.add_argument("--thumbs", action="store_true",
                    help="also show other cameras' SAM masks of the added class (matched by name only, "
                         "so two glasses can get mixed up; Qwen is not shown them)")
    a = ap.parse_args()
    view, f = a.view, a.frame
    stem = f"diagram_{mv.VIEWS[view][2].lower().replace(' ', '_')}_{f:03d}"
    run_dir = OUT / f"{datetime.now():%Y%m%d-%H%M%S}-flowchart"
    run_dir.mkdir(parents=True, exist_ok=True)
    OUT_HTML, OUT_PNG = run_dir / f"{stem}.html", run_dir / f"{stem}.png"
    key = al.api_key()
    runs, raws = [], []
    with contextlib.redirect_stdout(io.StringIO()):
        mv.download()
        for cid, src, label in mv.VIEWS:
            frames, raw, stats = al.label(cid, mv.view_cfg(cid, src), key, False)
            runs.append((label, frames, mv.merge_variants(raw, len(frames)), stats))
            raws.append(raw)
        mv.verify_tracks(runs, raws, key)
        before = copy.deepcopy([r[2] for r in runs])
        vocab = [c for c in mv.CLASSES if any(r[2][c] for r in runs)]   # as cross_view_fill asks Qwen
        mv.cross_view_fill(runs, key, False)
        if mv.BASE.get("passes", 1) > 1:
            mv.smooth_passes(runs)
    label, frames, after, _ = runs[view]
    img = frames[f]
    if a.crop:                     # zoom: crop the frame and every mask at f the same way
        cx0, cy0, cx1, cy1 = (float(v) for v in a.crop.split(","))
        H, W = img.shape[:2]
        X0, Y0, X1, Y1 = int(cx0 * W), int(cy0 * H), int(cx1 * W), int(cy1 * H)
        cut = lambda dd: {c: {f: [dict(d, mask=d["mask"][Y0:Y1, X0:X1]) for d in dd[c].get(f, [])]}
                          for c in mv.PROMPTS}
        after = cut(after)
        before[view] = cut(before[view])
        img = img[Y0:Y1, X0:X1]
    added = [c for c in mv.PROMPTS if after[c].get(f) and not before[view][c].get(f)]
    print(label, "frame", f, "added:", added)

    # 1: SAM on this camera alone
    step1 = draw(img, before[view], f)
    # 2: up to 3 thumbnails of the added objects as the other cameras saw them, then Qwen's boxes here
    seen = {c: [(lab, fr[f], max(before[vi][c][f], key=lambda d: d["mask"].sum())["mask"])
                for vi, (lab, fr, _, _) in enumerate(runs) if vi != view and before[vi][c].get(f)] for c in added}
    thumbs, k = [], 0
    while a.thumbs and len(thumbs) < 3 and any(seen.values()):
        c = added[k % len(added)]; k += 1
        if seen[c]:
            lab, fr, m = seen[c].pop(0)
            thumbs.append((c, lab, thumb(fr, m, c)))
    boxes = qwen_boxes(label, f, added, vocab)
    if a.crop:
        boxes = {c: [(b[0] - cx0) / (cx1 - cx0), (b[1] - cy0) / (cy1 - cy0),
                     (b[2] - cx0) / (cx1 - cx0), (b[3] - cy0) / (cy1 - cy0)] for c, b in boxes.items()}
    step2 = draw(img, before[view], f)
    for cls, bx in boxes.items():
        dashed(step2, bx, (255, 255, 255), th=11)
        dashed(step2, bx, bgr(cls), th=6)
    # 3: final
    step3 = draw(img, after, f)

    W1 = 640
    thumb_html = "".join(
        f'<div class="th"><img src="{b64(t, 200)}"><div class="cap" style="--k:#{bgr(c)[2]:02x}{bgr(c)[1]:02x}{bgr(c)[0]:02x}">'
        f'{c}<span>{lab.lower()}</span></div></div>' for c, lab, t in thumbs)
    css = f"""
*{{box-sizing:border-box;margin:0}}
html,body{{width:{WIDTH}px;height:{HEIGHT}px;background:#f6f7f9;color:#111827;overflow:hidden;
  font:16px/1.4 -apple-system,BlinkMacSystemFont,"Inter","Helvetica Neue",sans-serif}}
.wrap{{height:100%;padding:0 28px;display:flex;flex-direction:column;justify-content:center;gap:96px}}
.take{{display:grid;grid-template-columns:repeat(5,auto);justify-content:center;column-gap:56px;justify-items:center;align-items:center;font-size:58px;font-weight:900;letter-spacing:-.02em;line-height:1.1;white-space:nowrap}}
.take .stack{{text-align:center}}
.take .op{{color:#9ca3af;font-weight:700;font-size:88px;line-height:1}}
.src{{position:absolute;right:28px;bottom:26px;font-weight:700;font-size:19px;color:#374151;
  background:#e5e7eb;border-radius:9px;padding:6px 13px}}
h1{{font-size:72px;font-weight:900;letter-spacing:-.025em;line-height:1}}
.flow{{display:flex;align-items:flex-end}}
.arrow{{flex:0 0 40px;display:flex;justify-content:center;align-self:flex-end;margin-bottom:190px}}  /* level with the frames: card bottom to frame centre */
.arrow svg{{width:40px;height:40px}}
.card{{flex:1 1 0;min-width:0;background:#fff;border-radius:18px;overflow:hidden;display:flex;flex-direction:column;
  box-shadow:0 1px 2px rgba(0,0,0,.06),0 4px 14px rgba(0,0,0,.06)}}
.head{{background:var(--c);color:#fff;padding:15px 18px;display:flex;align-items:center;gap:14px}}
.num{{font-size:40px;font-weight:900;line-height:1}}
.title{{font-size:26px;font-weight:850;text-transform:uppercase;line-height:1.05;letter-spacing:.01em}}
.body{{padding:12px;display:flex;flex-direction:column;justify-content:flex-end;gap:12px;flex:1}}
.body > img{{display:block;width:100%;border-radius:12px}}
.thumbs{{display:flex;gap:12px;justify-content:center}}
.th img{{display:block;width:170px;height:170px;border-radius:10px}}
.cap{{margin-top:6px;text-align:center;font-weight:800;font-size:20px;color:var(--k)}}
.cap span{{display:block;font-weight:500;font-size:15px;color:#6b7280}}
.down{{display:flex;justify-content:center}}
.down svg{{width:30px;height:30px}}
.chip{{align-self:flex-start;font:700 15px ui-monospace,Menlo,monospace;color:var(--c);
  background:color-mix(in srgb,var(--c) 11%,white);border-radius:7px;padding:5px 10px}}
"""
    arrow = ('<div class="arrow"><svg viewBox="0 0 24 24"><path d="M4 12h13m-5-6 6 6-6 6" fill="none" '
             'stroke="#9ca3af" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/></svg></div>')
    down = ('<div class="down"><svg viewBox="0 0 24 24"><path d="M12 4v13m-6-5 6 6 6-6" fill="none" '
            'stroke="#9ca3af" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/></svg></div>')
    card = lambda k, title, body: (f'<div class="card" style="--c:{COLORS[k]}"><div class="head"><div class="num">{k}</div>'
                                   f'<div class="title">{title}</div></div><div class="body">{body}</div></div>')
    c1 = card(1, "SAM 3.1 initial segmentation", f'<img src="{b64(step1, W1)}"><div class="chip">facebook/sam3.1</div>')
    c2 = card(2, "Qwen locates what's missing", (f'<div class="thumbs">{thumb_html}</div>{down}' if thumbs else '') + f'<img src="{b64(step2, W1)}">'
              f'<div class="chip">qwen/qwen3.8-27b</div>')
    c3 = card(3, "SAM updates using Qwen's box", f'<img src="{b64(step3, W1)}"><div class="chip">facebook/sam3.1</div>')
    OUT_HTML.write_text(f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Multi-camera auto-labeling</title>
<style>{css}</style></head><body><div class="wrap">
<h1>Auto-labeling for Robotics</h1>
<div class="flow">{c1}{arrow}{c2}{arrow}{c3}</div>
<div class="take"><span class="stack" style="color:{COLORS[1]}">Initial SAM<br>segmentation</span><span class="op">+</span><span class="stack" style="color:{COLORS[2]}">Qwen bbox on<br>missed object</span><span class="op">→</span><span class="stack" style="color:{COLORS[3]}">Updated SAM<br>segmentation</span></div>
</div><div class="src">FineART dataset</div></body></html>""")
    print(OUT_HTML)
    with tempfile.TemporaryDirectory() as profile:
        subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars", f"--user-data-dir={profile}",
                        "--force-device-scale-factor=1", f"--window-size={WIDTH},{HEIGHT}",
                        f"--screenshot={OUT_PNG}", OUT_HTML.as_uri()], check=True, capture_output=True, timeout=120)
    print(OUT_PNG)


if __name__ == "__main__":
    main()
