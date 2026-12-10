"""SAM 3.1 video labeling through the VLM Run Gateway, one camera at a time.

Each class name is its own SAM 3.1 ``track`` call (128 frames a call), run 8 at a time and
cached in data/cache, so a re-run costs nothing. ``label()`` returns the frames and every
mask per class per frame; main.py pools the four cameras.
"""

from __future__ import annotations

import base64
import hashlib
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
from PIL import ImageFont

HERE = Path(__file__).resolve().parent.parent
RAW = HERE / "data" / "input"
CACHE = HERE / "data" / "cache"
PREP = CACHE / "prepared"
OUT = HERE / "data" / "output"

GATEWAY = "https://gateway.vlm.run/v1/openai"
MODEL = "facebook/sam3.1"
MAX_FRAMES = 128
MIN_SCORE = 0.4
FILL_ALPHA = 0.42

# BGR, saturated enough to read on busy scenes.
PALETTE = [(246, 130, 59), (94, 197, 34), (11, 158, 245), (153, 72, 236), (68, 68, 239),
           (212, 182, 6), (60, 220, 250), (22, 204, 132), (247, 85, 168), (241, 102, 99),
           (14, 64, 146)]   # BGR (Tailwind 500s); the last is amber-800, a toast brown

FONT_MAC = "/System/Library/Fonts/Avenir Next.ttc"   # bold is face 0, medium face 5


def font(size: int, bold=True):
    """Avenir Next on macOS; DejaVu Sans (bundled with matplotlib) elsewhere."""
    try:
        return ImageFont.truetype(FONT_MAC, size, index=0 if bold else 5)
    except OSError:
        pass
    try:
        from matplotlib import font_manager
        path = font_manager.findfont(font_manager.FontProperties(
            family="DejaVu Sans", weight="bold" if bold else "normal"))
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.load_default()


def api_key() -> str:
    import os
    if os.getenv("VLMRUN_API_KEY"):
        return os.environ["VLMRUN_API_KEY"]
    from dotenv import dotenv_values
    for d in [HERE, *HERE.parents]:
        if (d / ".env").is_file():
            k = dotenv_values(d / ".env").get("VLMRUN_API_KEY")
            if k:
                return k
    sys.exit("No VLMRUN_API_KEY: export it or put it in a .env above this folder.")


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *args], check=True)


def prepare(cid: str, c: dict) -> Path:
    """Trim, resample and scale the raw clip to what the model sees."""
    out = PREP / f"{cid}.mp4"
    if out.is_file():
        return out
    PREP.mkdir(parents=True, exist_ok=True)
    trim = ["-ss", str(c["trim"][0]), "-to", str(c["trim"][1])] if c["trim"] else []
    L = c["infer"]
    vf = f"fps={c['fps']},scale='if(gte(iw,ih),{L},-2)':'if(gte(iw,ih),-2,{L})':flags=lanczos"
    ffmpeg(*trim, "-i", str(RAW / c["src"]), "-vf", vf, "-c:v", "libx264", "-crf", "16",
           "-pix_fmt", "yuv420p", "-an", str(out))
    return out


def read_frames(path: Path) -> list[np.ndarray]:
    cap, frames = cv2.VideoCapture(str(path)), []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    return frames


def segments(n: int) -> list[tuple[int, int]]:
    if n <= MAX_FRAMES:
        return [(0, n)]
    k = -(-n // MAX_FRAMES)
    L = -(-n // k)
    return [(i * L, min(L, n - i * L)) for i in range(k)]


def track(key: str, seg_mp4: Path, prompt: str, cache: Path, fresh: bool, fps: float) -> dict:
    if cache.is_file() and not fresh:
        return json.loads(cache.read_text())
    from openai import OpenAI, APIStatusError
    client = OpenAI(base_url=GATEWAY, api_key=key, timeout=1800, max_retries=1)
    b64 = base64.b64encode(seg_mp4.read_bytes()).decode()
    for attempt in range(4):
        try:
            r = client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": [
                    {"type": "text", "text": prompt},
                    {"type": "video_url", "video_url": {"url": f"data:video/mp4;base64,{b64}"}}]}],
                response_format={"type": "json_object"},
                extra_body={"method": "track", "method_params": {
                    "prompt": prompt, "video_fps": fps, "video_max_frames": MAX_FRAMES,
                    "mask_format": "png", "polygons": False}})
            break
        except APIStatusError as e:
            if e.status_code < 500 or attempt == 3:
                raise
            time.sleep(3 * (attempt + 1))
    payload = json.loads(r.choices[0].message.content)
    payload["_usage"] = r.usage.model_dump() if r.usage else None
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(payload))
    payload["_fresh"] = True
    return payload


def drop_specks(mask: np.ndarray) -> np.ndarray | None:
    """Keep the object, not the stray pixels: SAM's label map scatters a few specks of an
    id far from the object, which would stretch its box and pull its tag off it."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 2:
        return mask if n == 2 else None
    areas = st[1:, cv2.CC_STAT_AREA]
    keep = 1 + np.nonzero(areas >= max(50, 0.05 * areas.max()))[0]
    return np.isin(lab, keep)


def decode(payload: dict, offset: int, w: int, h: int, passes: int = 1, phase: int = 0) -> dict[int, list[dict]]:
    """Masks per frame of the clip. With passes > 1 the call saw every passes-th frame from
    *phase*, so its frame i is clip frame phase + passes * (offset + i)."""
    content = payload.get("content") or {}
    items, frames = content.get("items") or [], content.get("frames") or []
    lmaps = {int(f["frame_id"]): f.get("mask") for f in frames}
    cache_lm: dict[int, np.ndarray | None] = {}
    out: dict[int, list[dict]] = {}
    for it in items:
        fid, box, score = it.get("frame_id"), it.get("bbox_xywh"), float(it.get("score") or 0)
        if fid is None or not box or score < MIN_SCORE:
            continue
        fid = int(fid)
        if fid not in cache_lm:
            m = lmaps.get(fid)
            lm = None
            if isinstance(m, dict) and m.get("format") == "png" and isinstance(m.get("data"), str):
                raw = base64.b64decode(m["data"].split(",", 1)[-1])
                lm = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
                if lm is not None and lm.ndim == 3:
                    lm = lm[:, :, 0]
            cache_lm[fid] = lm
        lm, tid = cache_lm[fid], it.get("track_id")
        x, y, bw, bh = box
        mask, used = None, None
        if lm is not None:
            lh, lw = lm.shape
            bx0, by0 = int(x * lw), int(y * lh)
            bx1, by1 = max(bx0 + 1, int((x + bw) * lw)), max(by0 + 1, int((y + bh) * lh))
            if tid is not None:
                mask = lm == int(tid)
                inside = mask[by0:by1, bx0:bx1].sum()
                # The label map's ids can drift from the items' ids on look-alike objects
                # under fast motion: trust the id only if most of its mask sits in the box.
                if not mask.any() or inside < 0.5 * mask.sum():
                    mask = None
                else:
                    used = int(tid)
            if mask is None:
                vals, n = np.unique(lm[by0:by1, bx0:bx1], return_counts=True)
                keep = vals != 0
                if keep.any():
                    v = vals[keep][np.argmax(n[keep])]
                    clip = np.zeros_like(lm, dtype=bool)
                    clip[by0:by1, bx0:bx1] = True
                    mask = (lm == v) & clip
                    if mask.sum() < 0.15 * (by1 - by0) * (bx1 - bx0):
                        mask = None
                    else:
                        used = int(v)
        if mask is not None:
            mask = drop_specks(mask)
        key_ = fid + offset if passes == 1 else phase + passes * (fid + offset)
        out.setdefault(key_, []).append(dict(
            score=score, mask=mask, track=(offset, used) if passes == 1 else (f"{phase}/{offset}", used),
            box=(x * w, y * h, (x + bw) * w, (y + bh) * h)))
    return out


def pass_plan(n: int, passes: int) -> list[tuple[int, int, int]]:
    """(phase, start, length) per SAM call. passes=2 tracks the even frames and the odd frames
    as two clips at half the frame rate: each call still spans 128 frames, but of twice the
    time, so the tracker starts over half as often (a fresh call can take seconds to pick an
    object up)."""
    return [(ph, s, l) for ph in range(passes) for s, l in segments(len(range(ph, n, passes)))]


def cut(src: Path, dst: Path, fps: float, passes: int, phase: int, start: int, length: int) -> Path:
    """One SAM call's clip: frames start..start+length-1 of pass *phase*."""
    if not dst.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        sel = (f"between(n,{start},{start + length - 1})" if passes == 1 else
               f"eq(mod(n,{passes}),{phase})*between(floor(n/{passes}),{start},{start + length - 1})")
        ffmpeg("-i", str(src), "-vf", f"select='{sel}',setpts=N/{fps / passes}/TB",
               "-r", str(fps / passes), "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", "-an", str(dst))
    return dst


def track_split(key: str, cid: str, mp4: Path, p: str, fps: float, P: int, ph: int, start: int,
                length: int, fresh: bool) -> list[tuple[int, dict]]:
    """One SAM call over frames start..start+length-1 of pass *ph*, cached: [(start, payload)].
    If the gateway keeps failing on it, the clip is split in half and each half tried on its
    own: a 30-frame call has failed with 502 every time while both its 15-frame halves worked."""
    tag = "" if P == 1 else f".p{ph}of{P}"
    seg = cut(mp4, CACHE / f"{cid}{tag}.seg{start}_{length}.mp4", fps, P, ph, start, length)
    k = hashlib.sha256(f"{cid}|{p}|{start}|{length}|{seg.stat().st_size}{tag}".encode()).hexdigest()[:12]
    try:
        return [(start, track(key, seg, p, CACHE / f"{cid}.{p.replace(' ', '_')}.{k}.json", fresh, fps / P))]
    except Exception as e:
        if length < 16:
            print(f"  ! {p} @ pass {ph}, frames {start}-{start + length - 1}: {e}")
            return []
        half = length // 2
        return (track_split(key, cid, mp4, p, fps, P, ph, start, half, fresh)
                + track_split(key, cid, mp4, p, fps, P, ph, start + half, length - half, fresh))


def run_sam(cid: str, c: dict, mp4: Path, n: int, w: int, h: int, key: str, fresh: bool):
    fps, P = c["fps"], c.get("passes", 1)
    plan = pass_plan(n, P)
    jobs = [(p, ph, start, length) for ph, start, length in plan for p in c["prompts"]]
    print(f"  {len(jobs)} SAM calls ({len(c['prompts'])} prompts × {len(plan)} segments)")
    dets: dict[str, dict[int, list[dict]]] = {p: {} for p in c["prompts"]}
    cost, fresh_calls = 0.0, 0
    stats_file = CACHE / f"{cid}.stats.json"
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(track_split, key, cid, mp4, p, fps, P, ph, start, length, fresh): (p, ph)
                for p, ph, start, length in jobs}
        for f in as_completed(futs):
            p, ph = futs[f]
            parts = f.result()             # [] only if even the shortest pieces failed
            fresh_calls += bool(parts) and all(pl.pop("_fresh", False) for _, pl in parts)
            for start, payload in parts:
                cost += float((payload.get("_usage") or {}).get("cost") or 0)
                for fid, ds in decode(payload, start, w, h, P, ph).items():
                    dets[p].setdefault(fid, []).extend(ds)
    counts = {p: max((len(v) for v in d.values()), default=0) for p, d in dets.items()}
    # Labeling time = wall clock for every SAM call on the clip (run 8 at a time). Only a run
    # that actually called the gateway for all of them measures it; otherwise reuse the record.
    if fresh_calls == len(jobs):
        stats = dict(cost=cost, seconds=time.perf_counter() - t0, frames=n, calls=len(jobs))
        stats_file.parent.mkdir(parents=True, exist_ok=True)
        stats_file.write_text(json.dumps(stats))
    elif stats_file.is_file():   # cost comes from each cached call's usage, so it follows the prompts
        stats = dict(json.loads(stats_file.read_text()), cost=cost, frames=n, calls=len(jobs))
    else:
        stats = dict(cost=cost, seconds=None, frames=n, calls=len(jobs))
    print(f"  max instances per frame: {counts}")
    print(f"  stats: {stats}")
    return dets, stats


def run_zoom(cid: str, c: dict, prompt: str, cfg: dict, mp4: Path, n: int, w: int, h: int,
             key: str, fresh: bool):
    """Track a small object on overlapping tiles, each upscaled, and map it back to the frame."""
    (rx0, ry0, rx1, ry1), (gc, gr), sc = cfg["region"], cfg["grid"], cfg["scale"]
    ov = 0.3                                            # tile overlap, so the object hands over
    tw = int((rx1 - rx0) * w / (gc - (gc - 1) * ov)) // 2 * 2
    th = int((ry1 - ry0) * h / (gr - (gr - 1) * ov)) // 2 * 2
    tiles = []
    for j in range(gr):
        for i in range(gc):
            x = int(rx0 * w + i * tw * (1 - ov)) // 2 * 2
            y = int(ry0 * h + j * th * (1 - ov)) // 2 * 2
            tiles.append((min(x, w - tw), min(y, h - th)))
    fps, P, jobs = c["fps"], c.get("passes", 1), []
    plan = pass_plan(n, P)
    for t, (x, y) in enumerate(tiles):
        tile = PREP / f"{cid}.zoom{t}.mp4"
        if not tile.is_file():
            ffmpeg("-i", str(mp4), "-vf", f"crop={tw}:{th}:{x}:{y},scale={tw * sc}:{th * sc}:flags=lanczos",
                   "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", "-an", str(tile))
        for ph, start, length in plan:
            tag = "" if P == 1 else f".p{ph}of{P}"
            seg = cut(tile, CACHE / f"{cid}.zoom{t}{tag}.seg{start}_{length}.mp4", fps, P, ph, start, length)
            k = hashlib.sha256(f"{cid}|{prompt}|zoom{t}|{start}|{length}|{seg.stat().st_size}{tag}".encode()).hexdigest()[:12]
            jobs.append((t, (ph, start), seg, CACHE / f"{cid}.zoom.{prompt.replace(' ', '_')}.{k}.json"))
    print(f"  {len(jobs)} SAM calls for '{prompt}' ({len(tiles)} tiles x {sc} zoom × {len(plan)} segments)")
    out: dict[int, list[dict]] = {}
    cost, fresh_calls, t0 = 0.0, 0, time.perf_counter()
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(track, key, seg, prompt, cache, fresh, fps / P): (t, start) for t, start, seg, cache in jobs}
        for f in as_completed(futs):
            t, (ph, start) = futs[f]
            payload = f.result()
            cost += float((payload.get("_usage") or {}).get("cost") or 0)
            fresh_calls += int(payload.pop("_fresh", False))
            x, y = tiles[t]
            for fid, ds in decode(payload, start, tw * sc, th * sc, P, ph).items():
                for d in ds:
                    small = cv2.resize(d["mask"].astype(np.uint8), (tw, th), interpolation=cv2.INTER_AREA) > 0
                    if not small.any():
                        continue
                    full = np.zeros((h, w), bool)
                    full[y:y + th, x:x + tw] = small
                    out.setdefault(fid, []).append(dict(d, mask=full, track=(f"zoom{t}", d.get("track"))))
    # the same object seen by two overlapping tiles: keep the higher score
    for fid, ds in out.items():
        ds.sort(key=lambda d: -d["score"])
        keep = []
        for d in ds:
            if all((d["mask"] & k["mask"]).sum() < 0.3 * min(d["mask"].sum(), k["mask"].sum()) for k in keep):
                keep.append(d)
        out[fid] = keep
    if cfg.get("single"):
        # One object (one apple): follow it frame to frame, so a look-alike elsewhere (the
        # orange plate's rim) never gets the label while the real one is in view.
        last, gap = None, 0
        for fid in range(n):
            ds = out.get(fid)
            if not ds:
                gap += 1
                continue
            cents = [np.argwhere(d["mask"]).mean(0)[::-1] for d in ds]
            if last is None:
                pick = int(np.argmax([d["score"] for d in ds]))
            else:
                dist = [float(np.hypot(*(ct - last))) for ct in cents]
                pick = int(np.argmin(dist))
                if dist[pick] > 40 + 8 * gap:          # nothing near where it was: not it
                    del out[fid]
                    gap += 1
                    continue
            out[fid], last, gap = [ds[pick]], cents[pick], 0
    secs = time.perf_counter() - t0 if fresh_calls == len(jobs) else None
    print(f"  {prompt}: in {len(out)} of {n} frames")
    return out, dict(cost=cost, seconds=secs, calls=len(jobs))


def one_label_per_object(dets: dict[str, dict[int, list[dict]]], n: int) -> int:
    """Two prompts can claim the same object ("bowl" grabbing the plate). Give it the label
    that holds that spot in more frames, so it doesn't flip between classes."""
    def iou(a, b):
        if a is None or b is None:                      # a box-only detection has no mask
            return 0.0
        return (a & b).sum() / max(1, (a | b).sum())
    def votes(p, mask):
        return sum(any(iou(mask, o["mask"]) > 0.5 for o in dets[p].get(f, [])) for f in range(0, n, 3))
    dropped = 0
    names = list(dets)
    for f in range(n):
        for i, p in enumerate(names):
            for q in names[i + 1:]:
                for a in list(dets[p].get(f, [])):
                    for b in list(dets[q].get(f, [])):
                        alive = lambda k, d: any(x is d for x in dets[k].get(f, []))
                        if alive(p, a) and alive(q, b) and iou(a["mask"], b["mask"]) > 0.5:
                            va, vb = votes(p, a["mask"]), votes(q, b["mask"])
                            loser = (q, b) if (va, a["score"]) >= (vb, b["score"]) else (p, a)
                            dets[loser[0]][f] = [d for d in dets[loser[0]][f] if d is not loser[1]]
                            dropped += 1
    return dropped


def _jpeg_url(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def pill(draw, xy, text, fnt, fill, fg=(255, 255, 255), pad=(8, 4), radius=6):
    x, y = xy
    l, t, r, b = draw.textbbox((0, 0), text, font=fnt)
    W, H = r - l + 2 * pad[0], b - t + 2 * pad[1]
    draw.rounded_rectangle((x, y, x + W, y + H), radius=radius, fill=fill)
    draw.text((x + pad[0] - l, y + pad[1] - t), text, font=fnt, fill=fg)
    return W, H


DOT_W = 26       # legend: colour dot plus the gap before its label


def legend_rows(dr, names: list[str], fnt, pad, avail: int, gap: int = 10) -> list[list[str]]:
    """Legend pills in as few rows as fit; when it takes more than one, spread them
    evenly (7 -> 4 + 3, not 6 + 1)."""
    if not names:
        return [[]]
    widths = []
    for p in names:
        l, _, r, _ = dr.textbbox((0, 0), p, font=fnt)
        widths.append(r - l + 2 * pad[0] + DOT_W)
    fits = lambda idx: sum(widths[i] for i in idx) + gap * (len(idx) - 1) <= avail
    n = len(names)
    for k in range(1, n + 1):
        sizes = [n // k + (1 if i < n % k else 0) for i in range(k)]   # first rows get the extra
        rows, i = [], 0
        for sz in sizes:
            rows.append(list(range(i, i + sz))); i += sz
        if all(fits(r) for r in rows):
            return [[names[j] for j in r] for r in rows]
    return [[p] for p in names]


def label(cid: str, c: dict, key: str, fresh: bool = False):
    """Prepare one camera's clip and run SAM 3.1 on every class name: (frames, dets, stats).

    dets is {name: {frame: [dict(score, mask, track, box)]}}. Names in c["zoom"] (the
    apple, ~25 px from overhead) are tracked on upscaled tiles instead, see run_zoom().
    """
    print(f"[{cid}]")
    mp4 = prepare(cid, c)
    frames = read_frames(mp4)
    h, w = frames[0].shape[:2]
    print(f"  {len(frames)} frames {w}x{h} @ {c['fps']} fps")
    zoom = c.get("zoom", {})
    dets, stats = run_sam(cid, dict(c, prompts=[p for p in c["prompts"] if p not in zoom]),
                          mp4, len(frames), w, h, key, fresh)
    for p, cfg in zoom.items():
        dets[p], st = run_zoom(cid, c, p, cfg, mp4, len(frames), w, h, key, fresh)
        stats = dict(stats, cost=stats["cost"] + st["cost"], calls=stats["calls"] + st["calls"],
                     seconds=(stats["seconds"] or 0) + (st["seconds"] or 0) or None)
    return frames, {p: dets[p] for p in c["prompts"]}, stats
