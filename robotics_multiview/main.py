"""Auto-label four time-synced robot cameras with SAM 3.1 + Qwen, one colour per class in every view.

    python main.py                      # download the clips if missing, label, render the 2x2 video
    python main.py --stills 0,240,479   # PNG previews of these frames instead of the video
    python main.py --fresh              # ignore cached gateway replies

FineART (lerobot/FineART, LeRobot v3) records cam_high, cam_low, cam_left_wrist and
cam_right_wrist on the same clock: each episode's four videos share from/to timestamps and
frame count, so frame i of one view is frame i of the others. Each view goes through
src/autolabel.label() (same prompts, cached per view), and the render keeps a class's colour
fixed across views, so the cup the left wrist reaches for is the same colour as the cup seen
from overhead.
"""

from __future__ import annotations

import argparse
import subprocess
from datetime import datetime

import cv2
import numpy as np
from PIL import Image, ImageDraw

from src import autolabel as al

# One FineART episode file (breakfast table), the same file index in each camera's folder.
HF = "https://huggingface.co/datasets/lerobot/FineART/resolve/main/videos/observation.images.{cam}/chunk-029/file-919.mp4"
# Seconds 22-38 at the source's 30 fps; the model sees 640 px. The apple is ~25 px from overhead, so there
# it's tracked on a grid of overlapping tiles over the table, each upscaled 4x (run_zoom).
# passes=2: SAM tracks the even and the odd frames as two 15 fps clips (see pass_plan).
BASE = dict(trim=(22, 38), fps=30, passes=2, infer=640,
            zoom={"red fruit": dict(region=(0.15, 0.2, 0.85, 1.0), grid=(3, 2), scale=4, single=True)})
# Replies are cached per frame rate: frame i at 15 fps is not frame i at 30 fps.
al.CACHE = al.CACHE / f"{BASE['fps']}fps"
al.PREP = al.CACHE / "prepared"
# Each class, and the words SAM 3.1 is asked with: a match on any of them counts. Wording
# matters per camera (at 15 fps): "robot arm" found the arm in 0 of 240 left-wrist frames,
# "robotic arm" in 63; "glass" found the glass in 216, "cup" in 87. "claw" and "gripper" find nothing.
CLASSES = {
    "robot arm": ["robot arm", "robotic arm", "black robot arm"],
    "toaster": ["toaster", "silver toaster"],
    "plate": ["orange plate", "plate"],
    "bowl": ["bowl"],
    "cereal box": ["cereal box"],
    "cup": ["cup", "glass"],
    "bread": ["bread", "slice of bread", "toast"],
    "spoon": ["spoon"],
    "apple": ["red fruit", "apple"],
}
PROMPTS = list(CLASSES)                        # drawn back to front, big things first
NAMES: dict[str, str] = {}
COLORS = {"robot arm": 0, "toaster": 9, "plate": 2, "bowl": 3, "cereal box": 8, "cup": 6, "bread": 10,
          "spoon": 1, "apple": 4}

# id, raw file, label on the tile.
VIEWS = [
    ("fineart_breakfast", "fineart_breakfast_high.mp4", "Overhead"),
    ("fineart_breakfast_low", "fineart_breakfast_low.mp4", "Low"),
    ("fineart_breakfast_lwrist", "fineart_breakfast_left_wrist.mp4", "Left wrist"),
    ("fineart_breakfast_rwrist", "fineart_breakfast_right_wrist.mp4", "Right wrist"),
]
CAMS = {"fineart_breakfast_high.mp4": "cam_high", "fineart_breakfast_low.mp4": "cam_low",
        "fineart_breakfast_left_wrist.mp4": "cam_left_wrist",
        "fineart_breakfast_right_wrist.mp4": "cam_right_wrist"}


def download() -> None:
    """The four camera files from Hugging Face into data/input/, if they aren't there."""
    import urllib.request
    al.RAW.mkdir(parents=True, exist_ok=True)
    for name, cam in CAMS.items():
        dst = al.RAW / name
        if not dst.is_file():
            print(f"  downloading {cam} -> {dst.relative_to(al.HERE)}")
            tmp = dst.with_suffix(".part")
            urllib.request.urlretrieve(HF.format(cam=cam), tmp)
            tmp.rename(dst)

SIZE, HEADER, FOOTER, GAP = 1080, 200, 150, 6
DOTS_W = 32             # legend: the 2x2 camera dots plus the gap before the name
TITLE = "Auto-labeling for Robotics"
TITLE_DY = 20           # title nudged down toward the grid


def view_cfg(cid: str, src: str) -> dict:
    variants = list(dict.fromkeys(v for vs in CLASSES.values() for v in vs))
    # "cup" and "glass" on one glass are two words for one class: merge_variants() settles it
    c = dict(BASE, src=src, prompts=variants)
    if cid != "fineart_breakfast":     # the apple is only ~25 px from overhead; up close it's big
        c.pop("zoom", None)
    return c


def iou(a: np.ndarray | None, b: np.ndarray | None) -> float:
    if a is None or b is None:
        return 0.0
    return (a & b).sum() / max(1, (a | b).sum())


def merge_variants(raw: dict, n: int) -> dict:
    """Every wording's masks pooled into its class; the same object found twice kept once."""
    out = {}
    for cls, vs in CLASSES.items():
        out[cls] = {}
        for f in range(n):
            keep = []
            for d in sorted((d for v in vs for d in raw.get(v, {}).get(f, [])
                             if d["mask"] is not None and not d.get("rejected")),
                            key=lambda d: -d["score"]):
                if all(iou(d["mask"], k["mask"]) < 0.5 for k in keep):
                    keep.append(d)
            if keep:
                out[cls][f] = keep
    return out


# ── cross-view fill ──────────────────────────────────────────────────────────
# The four cameras share one clock and one table, so what one sees tells the others what to
# look for. FineART ships no camera calibration, so a mask can't be projected from one view
# into another; instead, on keyframes, a VLM is told which objects the other cameras see and
# boxes the ones visible here, and SAM 3.1 looks for each by name in a zoomed crop of its box.

FILL_EVERY = BASE["fps"] // 3     # keyframe step (3 Hz); a filled mask covers the frames around it
HALF = FILL_EVERY // 2
span = lambda f, n: range(max(0, f - HALF), min(n, f - HALF + FILL_EVERY))
GROUND_MODEL = "qwen/qwen3.8-27b"
GROUND_PROMPT = (
    "This is a frame from the {view} camera of a two-armed robot setting a breakfast table. "
    "Which of these objects can you see in it: {objs}? Give one tight box for each object you can "
    "clearly see (even partly, or cut off at the edge), with the one name from the list that fits it "
    "best; one object gets one name. Do not box this camera's own black gripper fingers. Leave out "
    "anything you are not sure of. "
    'Reply only with JSON: {{"objects": [{{"name": "<one of the names above>", "box": [x0, y0, x1, y1]}}]}} '
    "with integer coordinates from 0 to 1000 relative to the image width and height.")
# The VLM gets the whole object list, not only what this camera is missing: asked only for the
# missing names, it put them on things SAM had already named or skipped (a glass seen from above
# became a "bowl"). Telling it "the other cameras see a bowl" pushed it the same way.


def _cached_call(cache, fn):
    import json
    if cache.is_file():
        return json.loads(cache.read_text())
    rec = fn()
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(rec))
    return rec


def ground(client, view: str, img: np.ndarray, objs: list[str]) -> dict:
    import json
    r = client.chat.completions.create(
        model=GROUND_MODEL, temperature=0, response_format={"type": "json_object"},
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        messages=[{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": al._jpeg_url(img)}},
            {"type": "text", "text": GROUND_PROMPT.format(view=view.lower(), objs=", ".join(objs))}]}])
    try:
        found = json.loads(r.choices[0].message.content).get("objects") or []
    except (ValueError, AttributeError):
        found = []
    return dict(objects=found, cost=float(((r.usage.model_dump() if r.usage else {}) or {}).get("cost") or 0))


# Big objects can't hide in a slot or behind a hand, so when SAM can't name one even in the
# close-up (the right wrist's toaster, the far arm), the VLM's box is trusted and SAM masks it
# by box. Small ones (toast, apple, spoon, cup) are where a box on an empty slot comes back
# as "bread": SAM must find those by name.
BOX_OK = {"toaster", "robot arm", "bowl", "plate", "cereal box"}


def segment_box(client, img: np.ndarray, box01: list[float]) -> dict:
    import json
    H, W = img.shape[:2]
    x0, y0, x1, y1 = box01
    r = client.chat.completions.create(
        model=al.MODEL, response_format={"type": "json_object"},
        messages=[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": al._jpeg_url(img)}}]}],
        extra_body={"method": "segment_box", "method_params": {
            "bbox_xywh": [x0, y0, x1 - x0, y1 - y0], "polygons": True, "mask_format": "none"}})
    content = json.loads(r.choices[0].message.content)
    items = (content.get("content") or content).get("items") or []
    best = max(items, key=lambda it: float(it.get("score") or 0), default=None)
    ring = None
    if best:
        rings = [np.asarray(q, float) * [W, H] for q in (best.get("polys_xy") or []) if len(q) >= 3]
        if rings:
            ring = max(rings, key=lambda q: cv2.contourArea(q.astype(np.float32))).round(1).tolist()
    return dict(ring=ring, score=float(best.get("score") or 0) if best else 0.0,
                cost=float(((r.usage.model_dump() if r.usage else {}) or {}).get("cost") or 0))


def segment_text_in_box(client, img: np.ndarray, box01: list[float], prompts: list[str]) -> dict:
    """SAM 3.1 by text, on a zoomed crop around the VLM's box. A box prompt (segment_box)
    masks whatever is in the box, so a box the VLM put on an empty toaster slot came back as
    "bread"; by text, SAM has to find the object there itself, and the close-up lets it."""
    import json
    H, W = img.shape[:2]
    x0, y0, x1, y1 = box01[0] * W, box01[1] * H, box01[2] * W, box01[3] * H
    pw, ph = max(32, 0.5 * (x1 - x0)), max(32, 0.5 * (y1 - y0))      # context around the box
    X0, Y0 = int(max(0, x0 - pw)), int(max(0, y0 - ph))
    X1, Y1 = int(min(W, x1 + pw)), int(min(H, y1 + ph))
    zs = min(4.0, max(1.0, 640 / max(X1 - X0, Y1 - Y0)))
    crop = cv2.resize(img[Y0:Y1, X0:X1], None, fx=zs, fy=zs, interpolation=cv2.INTER_CUBIC)
    ch, cw = crop.shape[:2]
    cost = 0.0
    for prompt in prompts:                       # the class's wordings, until one finds it
        r = client.chat.completions.create(
            model=al.MODEL, response_format={"type": "json_object"},
            messages=[{"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": al._jpeg_url(crop)}}]}],
            extra_body={"method": "segment", "method_params": {"prompt": prompt, "polygons": True,
                                                               "mask_format": "none"}})
        cost += float(((r.usage.model_dump() if r.usage else {}) or {}).get("cost") or 0)
        content = json.loads(r.choices[0].message.content)
        rings = []
        for it in (content.get("content") or content).get("items") or []:
            if float(it.get("score") or 0) < al.MIN_SCORE:
                continue
            for q in it.get("polys_xy") or []:
                if len(q) >= 3:      # crop-normalized -> frame pixels
                    rings.append((float(it["score"]), (np.asarray(q, float) * [cw, ch] / zs + [X0, Y0]).round(1).tolist()))
        if rings:
            return dict(rings=rings, prompt=prompt, cost=cost)
    return dict(rings=[], prompt=None, cost=cost)


VERIFY_PROMPT = (
    "Image 1 is a frame from the {view} camera of a two-armed robot setting a breakfast table, with one "
    "region outlined in green. Image 2 is a close-up of that region. Is the outlined thing a {cls} "
    "(mostly that object, not a window, a person, a tray, the robot's own gripper or the table)? "
    'Reply only with JSON: {{"is_it": true}} or {{"is_it": false}}.')


NAME_PROMPT = (
    "Image 1 is a frame from the {view} camera of a two-armed robot setting a breakfast table, with one "
    "region outlined in green. Image 2 is a close-up of that region. Which one of these is the outlined "
    "thing: {names}? Answer \"none\" if it is none of them (a window, a person, the table, the camera's own "
    "gripper, a blurred patch). "
    'Reply only with JSON: {{"name": "<one of the names, or none>"}}.')


def name_it(client, view: str, img: np.ndarray, mask: np.ndarray, names: list[str], cache) -> dict:
    """The VLM names one mask from the whole list (not a yes/no on one name: asked "is this a
    bowl?" about a glass seen from above, it says yes); cached."""
    def call():
        import json
        vis = img.copy()
        cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, cnts, -1, (0, 255, 0), 2)
        ys, xs = np.nonzero(mask)
        H, W = mask.shape
        pad = int(0.25 * max(xs.max() - xs.min(), ys.max() - ys.min())) + 8
        crop = vis[max(0, ys.min() - pad):min(H, ys.max() + pad), max(0, xs.min() - pad):min(W, xs.max() + pad)]
        z = max(1.0, 256 / max(crop.shape[:2]))
        crop = cv2.resize(crop, None, fx=z, fy=z)
        r = client.chat.completions.create(
            model=GROUND_MODEL, temperature=0, response_format={"type": "json_object"},
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            messages=[{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": al._jpeg_url(vis)}},
                {"type": "image_url", "image_url": {"url": al._jpeg_url(crop)}},
                {"type": "text", "text": NAME_PROMPT.format(view=view.lower(), names=", ".join(names))}]}])
        try:
            name = str(json.loads(r.choices[0].message.content).get("name") or "none").strip().lower()
        except (ValueError, AttributeError):
            name = "none"
        return dict(name=name, cost=float(((r.usage.model_dump() if r.usage else {}) or {}).get("cost") or 0))
    return _cached_call(cache, call)


def verify(client, view: str, img: np.ndarray, mask: np.ndarray, cls: str, cache) -> dict:
    """One yes/no from the VLM on one mask; cached."""
    def call():
        import json
        vis = img.copy()
        cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, cnts, -1, (0, 255, 0), 2)
        ys, xs = np.nonzero(mask)
        H, W = mask.shape
        pad = int(0.25 * max(xs.max() - xs.min(), ys.max() - ys.min())) + 8
        crop = vis[max(0, ys.min() - pad):min(H, ys.max() + pad), max(0, xs.min() - pad):min(W, xs.max() + pad)]
        crop = cv2.resize(crop, None, fx=max(1.0, 256 / max(crop.shape[:2])), fy=max(1.0, 256 / max(crop.shape[:2])))
        r = client.chat.completions.create(
            model=GROUND_MODEL, temperature=0, response_format={"type": "json_object"},
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            messages=[{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": al._jpeg_url(vis)}},
                {"type": "image_url", "image_url": {"url": al._jpeg_url(crop)}},
                {"type": "text", "text": VERIFY_PROMPT.format(view=view.lower(), cls=cls)}]}])
        try:
            ok = bool(json.loads(r.choices[0].message.content).get("is_it"))
        except (ValueError, AttributeError):
            ok = True
        return dict(ok=ok, cost=float(((r.usage.model_dump() if r.usage else {}) or {}).get("cost") or 0))
    return _cached_call(cache, call)


def verify_tracks(runs: list, raws: list, key: str) -> float:
    """Drop SAM tracks from the extra wordings that the VLM says are not their class: one check
    per track, on its biggest mask. "glass" finds the glass, and also windows and a plastic tray."""
    import hashlib
    from concurrent.futures import ThreadPoolExecutor
    from openai import OpenAI
    client = OpenAI(base_url=al.GATEWAY, api_key=key, timeout=600, max_retries=8)
    jobs = []
    for vi, ((label, frames, dets, _), raw) in enumerate(zip(runs, raws)):
        for cls, vs in CLASSES.items():
            tracks: dict = {}
            for v in vs[1:]:                 # the class's own name is trusted
                for f, ds in raw.get(v, {}).items():
                    for d in ds:
                        if d["mask"] is not None and d.get("track", (None, None))[1] is not None:
                            tracks.setdefault((v, d["track"]), []).append((f, d))
            for tk, fds in tracks.items():
                f, d = max(fds, key=lambda fd: fd[1]["mask"].sum())
                h = hashlib.sha256(f"{label}|{cls}|{tk}|{f}|{VERIFY_PROMPT}".encode()).hexdigest()[:12]
                jobs.append((vi, cls, fds, f, d, al.CACHE / f"xview.verify.{label.replace(' ', '_')}.{h}.json"))
    total = 0.0
    with ThreadPoolExecutor(max_workers=8) as ex:
        res = list(ex.map(lambda j: verify(client, runs[j[0]][0], runs[j[0]][1][j[3]], j[4]["mask"], j[1], j[5]), jobs))
    dropped = 0
    for (vi, cls, fds, _, _, _), r in zip(jobs, res):
        total += r["cost"]
        if not r["ok"]:
            for _, d in fds:
                d["rejected"] = True
            dropped += len(fds)
    for vi, raw in enumerate(raws):          # pool again without them, so "cup" keeps a glass "glass" lost
        label, frames, _, stats = runs[vi]
        dets = merge_variants(raw, len(frames))
        al.one_label_per_object(dets, len(frames))      # "bowl" grabbing the plate: one label per spot
        runs[vi] = (label, frames, dets, stats)
    print(f"  verify: {len(jobs)} tracks checked, {sum(not r['ok'] for r in res)} rejected "
          f"({dropped} frame-masks), ${total:.3f}")
    return total


def cross_view_fill(runs: list, key: str, fresh: bool) -> float:
    import hashlib
    from concurrent.futures import ThreadPoolExecutor
    from openai import OpenAI
    client = OpenAI(base_url=al.GATEWAY, api_key=key, timeout=600, max_retries=8)
    n = min(len(r[1]) for r in runs)
    seen_any = lambda cls, f: any(r[2][cls].get(g) for r in runs for g in span(f, n))
    vocab = [cls for cls in CLASSES if any(r[2][cls] for r in runs)]
    jobs = []
    for vi, (label, frames, dets, _) in enumerate(runs):
        for f in range(0, n, FILL_EVERY):
            # look for what this view has no mask of at f, and some view has around f
            # (the arms move; a plate on the table is there all clip, so the whole scene counts)
            miss = [cls for cls in vocab if not dets[cls].get(f)
                    and (seen_any(cls, f) or cls not in ("robot arm",))]
            if miss:
                jobs.append((vi, f, miss))

    def work(job):
        vi, f, miss = job
        label, frames, dets, _ = runs[vi]
        img = frames[f]
        tag = hashlib.sha256(f"{label}|{f}|{','.join(vocab)}|{GROUND_PROMPT}".encode()).hexdigest()[:12]
        g = _cached_call(al.CACHE / f"xview.{label.replace(' ', '_')}.{f:03d}.{tag}.json",
                         lambda: ground(client, label, img, vocab)) if not fresh else ground(client, label, img, vocab)
        cost, got = g["cost"], []
        for o in g["objects"]:
            cls, b = o.get("name"), o.get("box")
            if cls not in miss or not isinstance(b, list) or len(b) != 4:
                continue
            x0, y0, x1, y1 = [min(1.0, max(0.0, float(v) / 1000)) for v in b]
            if x1 - x0 < 0.02 or y1 - y0 < 0.02 or (x1 - x0) * (y1 - y0) > 0.6:
                continue
            bt = hashlib.sha256(f"{label}|{f}|{cls}|{x0:.3f},{y0:.3f},{x1:.3f},{y1:.3f}".encode()).hexdigest()[:12]
            s = _cached_call(al.CACHE / f"xview.text.{label.replace(' ', '_')}.{f:03d}.{bt}.json",
                             lambda: segment_text_in_box(client, img, [x0, y0, x1, y1], CLASSES[cls]))
            cost += s["cost"]
            H, W = img.shape[:2]
            best = None
            for score, ring in s["rings"]:
                m = np.zeros((H, W), np.uint8)
                cv2.fillPoly(m, [np.asarray(ring).round().astype(np.int32)], 1)
                inside = m[int(y0 * H):int(y1 * H) + 1, int(x0 * W):int(x1 * W) + 1].sum()
                # SAM's own find, and where the VLM pointed: most of it inside the box
                if m.sum() >= 30 and inside >= 0.6 * m.sum() and (best is None or inside > best[2]):
                    best = (m.astype(bool), score, inside)
            if best is None and cls in BOX_OK:
                sb = _cached_call(al.CACHE / f"xview.box.{label.replace(' ', '_')}.{f:03d}.{bt}.json",
                                  lambda: segment_box(client, img, [x0, y0, x1, y1]))
                cost += sb["cost"]
                if sb["ring"] and sb["score"] >= al.MIN_SCORE:
                    m = np.zeros((H, W), np.uint8)
                    cv2.fillPoly(m, [np.asarray(sb["ring"]).round().astype(np.int32)], 1)
                    box_area = (x1 - x0) * (y1 - y0) * W * H
                    inside = m[int(y0 * H):int(y1 * H) + 1, int(x0 * W):int(x1 * W) + 1].sum()
                    if m.sum() >= 0.2 * box_area and inside >= 0.7 * m.sum():   # fills the box, stays in it
                        best = (m.astype(bool), sb["score"], inside)
            if best and cls == "robot arm" and "wrist" in label.lower():
                # the camera's own gripper fingers fill the bottom of every wrist frame; the VLM
                # boxes them as "robot arm" despite the prompt (15 of 16 right-wrist fills did)
                if best[0][int(0.7 * H):].sum() > 0.4 * best[0].sum():
                    best = None
            if best:
                got.append((cls, best[0], best[1]))
        return vi, f, got, cost

    def coverage(tag):
        print(f"  coverage {tag} (frames of {n} with a mask):")
        for label, _, dets, _ in runs:
            print(f"    {label:12s} " + "  ".join(f"{c} {sum(bool(dets[c].get(g)) for g in range(n))}" for c in CLASSES))
    coverage("before fill")
    total, added, lone = 0.0, 0, 0
    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(work, jobs))
    found = {}                                   # (view, class, keyframe) -> masks the fill found
    for vi, f, got, cost in results:
        total += cost
        for cls, m, score in got:
            found.setdefault((vi, cls, f), []).append(m)

    def near(m, others, grow=1.0):
        """Another mask whose box, grown by *grow* of its size, overlaps this one's box."""
        ys, xs = np.nonzero(m)
        for o in others:
            oy, ox = np.nonzero(o)
            if not len(oy):
                continue
            gw, gh = grow * (ox.max() - ox.min()), grow * (oy.max() - oy.min())
            if (xs.min() <= ox.max() + gw and xs.max() >= ox.min() - gw
                    and ys.min() <= oy.max() + gh and ys.max() >= oy.min() - gh):
                return True
        return False

    # each fill that the persistence rule below would keep is named again by the VLM, from the
    # whole list, on a close-up of the mask; it stays only if the name is the same
    def check(job):
        vi, f, cls, m = job
        h = hashlib.sha256(f"{runs[vi][0]}|{f}|{cls}|{int(m.sum())}|{np.argwhere(m).mean(0).round(1)}|"
                           f"{NAME_PROMPT}".encode()).hexdigest()[:12]
        r = name_it(client, runs[vi][0], runs[vi][1][f], m, vocab,
                    al.CACHE / f"xview.name.{runs[vi][0].replace(' ', '_')}.{f:03d}.{h}.json")
        return job, r
    todo = [(vi, f, cls, m) for vi, f, got, _ in results for cls, m, _ in got]
    with ThreadPoolExecutor(max_workers=8) as ex:
        named = {(vi, f, cls, id(m)): r for (vi, f, cls, m), r in ex.map(check, todo)}
    renamed = 0
    for vi, f, got, cost in results:
        dets = runs[vi][2]
        for cls, m, score in got:
            r = named[(vi, f, cls, id(m))]
            total += r["cost"]
            if r["name"] != cls:
                renamed += 1
                continue
            # an existing mask of another class on the same spot wins (SAM's own track)
            if any(iou(m, d["mask"]) > 0.5 for c2 in CLASSES for d in dets[c2].get(f, [])):
                continue
            # one keyframe alone is not enough: the object must also be there, near the same
            # place, at the keyframe before or after (found by the fill or by SAM's own track).
            # The one-off finds were blobs on motion-blurred frames and a glass called "bowl".
            support = [o for g in (f - FILL_EVERY, f + FILL_EVERY)
                       for o in found.get((vi, cls, g), []) + [d["mask"] for d in dets[cls].get(g, [])
                                                               if not d.get("filled")]]
            if not near(m, support):
                lone += 1
                continue
            for g in span(f, n):
                if not dets[cls].get(g):
                    dets[cls].setdefault(g, []).append(dict(score=score, mask=m, filled=True))
                    added += 1
    coverage("after fill")
    print(f"  cross-view fill: {len(jobs)} keyframe asks, {added} frame-masks added, "
          f"{lone} one-keyframe finds dropped, {renamed} renamed by the VLM and dropped, ${total:.3f}")
    return total


def smooth_passes(runs: list, min_px: int = 150) -> None:
    """With passes=2 the even and odd frames come from separate SAM calls, and they can
    disagree: one pass covers the whole robot arm, the other half of it, so the mask and its
    tag jump every other frame. Each frame gets the union of its masks and its two neighbors'
    (one from each pass; nothing moves far in 1/30 s), split back into separate objects where
    no single SAM mask joins them, so both passes show the same thing. A one-frame gap is filled along the way."""
    for _, frames, dets, _ in runs:
        n = len(frames)
        for cls in CLASSES:
            d, out = dets[cls], {}
            for f in range(n):
                near = [x for g in (f - 1, f, f + 1) for x in d.get(g, []) if x["mask"] is not None]
                if not d.get(f) and not (d.get(f - 1) and d.get(f + 1)):
                    continue                    # absent here: don't stretch an object's ends
                if not near:
                    out[f] = d.get(f, [])
                    continue
                union = np.logical_or.reduce([x["mask"] for x in near]).astype(np.uint8)
                k, lab, st, _ = cv2.connectedComponentsWithStats(union, connectivity=8)
                keep = [j for j in range(1, k) if st[j, cv2.CC_STAT_AREA] >= min_px]
                # Pieces of one SAM mask stay one object: an arm passing over the cereal box
                # cuts it in two, and that's still one box with one tag.
                group = {j: j for j in keep}
                def root(j):
                    while group[j] != j:
                        j = group[j]
                    return j
                for x in near:
                    hit = [j for j in keep if (x["mask"] & (lab == j)).any()]
                    for j in hit[1:]:
                        group[root(j)] = root(hit[0])
                score = max(x["score"] for x in near)
                out[f] = []
                for r in sorted({root(j) for j in keep}):
                    m = np.isin(lab, [j for j in keep if root(j) == r])
                    ys, xs = np.nonzero(m)
                    out[f].append(dict(score=score, mask=m, track=("smooth", cls),
                                       box=(xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)))
            dets[cls] = out


def draw_tile(img: np.ndarray, dets: dict, i: int, tw: int, th: int, colors: dict) -> tuple[np.ndarray, list]:
    s = tw / img.shape[1]
    out = cv2.resize(img, (tw, th), interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
    overlay, tags = out.copy(), []
    for p in PROMPTS:
        for d in dets[p].get(i, []):
            if d["mask"] is None:
                continue
            mk = cv2.resize(d["mask"].astype(np.float32), (tw, th), interpolation=cv2.INTER_LINEAR) > 0.5
            if not mk.any():
                continue
            overlay[mk] = colors[p]
            cnts, _ = cv2.findContours(mk.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            ys, xs = np.nonzero(mk)
            tags.append((p, cnts, (xs.min(), ys.min())))
    out = cv2.addWeighted(overlay, al.FILL_ALPHA, out, 1 - al.FILL_ALPHA, 0)
    for p, cnts, _ in tags:
        cv2.drawContours(out, cnts, -1, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.drawContours(out, cnts, -1, colors[p], 1, cv2.LINE_AA)
    return out, tags


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--stills", type=lambda v: [int(x) for x in v.split(",")])
    a = ap.parse_args()
    key = al.api_key()
    download()

    runs, raws = [], []
    for cid, src, label in VIEWS:
        print(f"[{cid}] {label}")
        c = view_cfg(cid, src)
        frames, raw, stats = al.label(cid, c, key, a.fresh)
        runs.append((label, frames, merge_variants(raw, len(frames)), stats))
        raws.append(raw)
    fill_cost = verify_tracks(runs, raws, key) + cross_view_fill(runs, key, a.fresh)
    if BASE.get("passes", 1) > 1:
        smooth_passes(runs)
    n = min(len(r[1]) for r in runs)
    print(f"  frames per view: {[len(r[1]) for r in runs]} -> {n}")
    cost = sum(r[3]["cost"] for r in runs) + fill_cost
    fps = BASE["fps"]

    colors = {p: al.PALETTE[COLORS.get(p, k) % len(al.PALETTE)] for k, p in enumerate(PROMPTS)}
    name = lambda p: NAMES.get(p, p)
    tw = (SIZE - GAP) // 2 // 2 * 2
    th = int(round(tw * 9 / 16 / 2) * 2)
    grid_h = 2 * th + GAP
    gy = HEADER + (SIZE - HEADER - FOOTER - grid_h) // 2
    origins = [(0, gy), (tw + GAP, gy), (0, gy + th + GAP), (tw + GAP, gy + th + GAP)]

    f_title, f_sub, f_view, f_tag, f_leg = al.font(54), al.font(28, bold=False), al.font(22), al.font(17), al.font(21)
    base = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 255))
    bd = ImageDraw.Draw(base)
    sub = f"${cost:.2f} for {len(runs) * n / fps:g}s of video ({len(runs)} cameras × {n / fps:g}s) using SAM 3.1 + Qwen3.8"
    l, t, r, b = bd.textbbox((0, 0), TITLE, font=f_title)
    l2, t2, r2, b2 = bd.textbbox((0, 0), sub, font=f_sub)
    ty = (gy - ((b - t) + 16 + (b2 - t2))) // 2 + TITLE_DY   # centred above the grid, then nudged down
    bd.text(((SIZE - (r - l)) // 2 - l, ty - t), TITLE, font=f_title, fill=(255, 255, 255, 255))
    bd.text(((SIZE - (r2 - l2)) // 2 - l2, ty + (b - t) + 16 - t2), sub, font=f_sub, fill=(190, 196, 208, 255))

    run_dir = al.OUT / f"{datetime.now():%Y%m%d-%H%M%S}-multiview"
    run_dir.mkdir(parents=True, exist_ok=True)
    out = run_dir / "fineart_breakfast_multiview_sam31_autolabel.mp4"
    proc = None if a.stills else subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{SIZE}x{SIZE}",
         "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "17", "-preset", "slow", "-pix_fmt", "yuv420p",
         "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
    m, pad = 24, (12, 6)
    for i in (a.stills or range(n)):
        canvas = base.copy()
        layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
        dr = ImageDraw.Draw(layer)
        seen_in = {p: set() for p in PROMPTS}      # which views (0-3, grid order) see each class
        for vi, ((label, frames, dets, _), (ox, oy)) in enumerate(zip(runs, origins)):
            tile, tags = draw_tile(frames[i], dets, i, tw, th, colors)
            canvas.paste(Image.fromarray(cv2.cvtColor(tile, cv2.COLOR_BGR2RGB)), (ox, oy))
            for p in {p for p, _, _ in tags}:
                seen_in[p].add(vi)
            for p, _, (x0, y0) in tags:
                col = colors[p]
                l_, _, r_, _ = dr.textbbox((0, 0), name(p), font=f_tag)
                tx = min(max(2, int(x0)), tw - (r_ - l_) - 14)
                ty_ = y0 - 24 if y0 > 30 else y0 + 4
                al.pill(dr, (ox + tx, oy + int(ty_)), name(p), f_tag, (col[2], col[1], col[0], 235), pad=(6, 3))
            al.pill(dr, (ox + 10, oy + th - 40), label, f_view, (10, 12, 18, 215), pad=(10, 4))
        # footer: legend bottom left (lit when any view sees the class),
        # dataset credit bottom right
        ds = "FineART dataset"
        l, t, r, b = dr.textbbox((0, 0), ds, font=f_leg)
        ds_w, ph = r - l + 2 * pad[0], b - t + 2 * pad[1]
        rows = al.legend_rows(dr, [name(q) for q in PROMPTS], f_leg, pad, SIZE - 3 * m - ds_w)
        # the shorter row on top (4 over 5, not 5 over 4), same order left to right
        sizes = sorted(len(r_) for r_ in rows)
        flat, rows = [name(q) for q in PROMPTS], []
        for k in sizes:
            rows.append(flat[:k]); flat = flat[k:]
        foot_y0 = gy + grid_h
        foot_h = SIZE - foot_y0
        block = len(rows) * ph + (len(rows) - 1) * 8
        y = foot_y0 + (foot_h - block) // 2
        al.pill(dr, (SIZE - m - ds_w, foot_y0 + (foot_h - ph) // 2), ds, f_leg, (34, 36, 44, 255), pad=pad, radius=ph // 2)
        by_name = {name(q): q for q in PROMPTS}
        for row in rows:
            x = m
            for nm in row:
                q = by_name[nm]
                live, col = bool(seen_in[q]), colors[q]
                l, _, r, _ = dr.textbbox((0, 0), nm, font=f_leg)
                _, t, _, b = dr.textbbox((0, 0), "Hg", font=f_leg)   # one baseline for every name
                ww = r - l + 2 * pad[0] + DOTS_W
                dr.rounded_rectangle((x, y, x + ww, y + ph), radius=ph // 2, fill=(34, 36, 44, 255))
                dr.text((x + pad[0] + DOTS_W - l, y + (ph - (b - t)) // 2 - t), nm, font=f_leg,
                        fill=(255, 255, 255, 255 if live else 140))
                # four dots laid out like the grid (overhead, low / left wrist, right wrist):
                # lit where that camera sees the class in this frame
                rgb, dot, step = (col[2], col[1], col[0]), 4.5, 11
                cx, cy = x + pad[0] + 10, y + ph // 2
                for k in range(4):
                    dx, dy = (k % 2 - 0.5) * step, (k // 2 - 0.5) * step
                    on = k in seen_in[q]
                    dr.ellipse((cx + dx - dot, cy + dy - dot, cx + dx + dot, cy + dy + dot),
                               fill=rgb + ((255,) if on else (85,)))
                x += ww + 10
            y += ph + 8
        frame = Image.alpha_composite(canvas, layer).convert("RGB")
        if proc is None:
            frame.save(run_dir / f"still_{i:03d}.png")
            continue
        proc.stdin.write(cv2.cvtColor(np.asarray(frame), cv2.COLOR_RGB2BGR).tobytes())
    if proc:
        proc.stdin.close()
        proc.wait()
        print(f"  → {out}")
    else:
        print(f"  → stills in {run_dir}")


if __name__ == "__main__":
    main()
