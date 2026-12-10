"""Action Labeling with Qwen 4 + SAM 3.1 on BridgeData V2 (bridge2732_cam0).

Pipeline (run discover_vocab.py first to build the frozen vocabulary):

1. SAM 3.1 object tracks prompted directly from the frozen object vocabulary on frames
   sampled at 5 fps.
2. Track naming: Qwen 4 labels every linked object track from unoccluded crops,
   choosing from the discovered frozen object vocabulary (majority vote across crops).
3. Action labeling: one Qwen 4 pass over timestamped image frames (2.5 fps), constrained
   to the frozen action and object vocabularies. Out-of-vocabulary outputs are counted.
4. Render a 1080x1080 video (30 fps smooth playhead) with mask overlays and a
   full-width Action Timeline.

Dataset: BridgeData V2 (CC BY 4.0). Walke et al., "BridgeData V2: A Dataset for
Robot Learning at Scale" (arXiv:2308.12952, https://rail-berkeley.github.io/bridgedata/).

Run from the repo root:
    python robotics_action_labeling/discover_vocab.py   # once
    python robotics_action_labeling/main.py
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "robotics_multiview"))
from src import autolabel as al        # noqa: E402

# Scope autolabel paths to this project directory
al.RAW = ROOT / "data" / "input"
al.CACHE = ROOT / "data" / "cache"
al.PREP = al.CACHE / "prepared"
al.OUT = ROOT / "data" / "output"
FROZEN_VOCAB = al.CACHE / "vocab" / "frozen_vocab.json"

QWEN = "qwen/qwen4-35b-a3b"
FPS = 5
ACTION_FPS = 2.5
INFER = 640
SIZE = 1080
OUT_FPS = 30

JUDGE_SAMPLES = 9
MIN_TRACK_FRAMES = 8
MIN_STEP_S = 0.5
# Classes drawn in the clean render. Every discovered class is still segmented, labeled, and written
# to the debug render; this only controls what the clean video shows.
DISPLAY_CLASSES = {"robotic arm", "croissant", "bread", "green plate", "metal pot"}
COLORS = {"arm": 0, "bread": 2, "stove": 6}
CROISSANT_BGR = (40, 110, 170)  # golden brown, matches the croissant
PLATE_BGR = (60, 140, 30)  # medium green, matches the green plate
POT_BGR = (128, 128, 128)  # mid gray, matches the metal pot
STRONG_FILL_KEYS = ("plate", "pot")  # classes drawn with a stronger fill
STRONG_FILL_ALPHA = 0.6

NAME_PROMPT = (
    "This is a crop from a fixed camera watching a robot arm work on a tabletop. "
    "The region outlined in white is one object. Pick the best matching label for the outlined object "
    "(not anything resting on top of it or holding it) from this list: {objects}, or other.\n"
    'Reply only with JSON: {{"name": "<label>"}}'
)

# Filled in at runtime from the frozen vocabulary.
ACTION_PALETTE = [
    (59, 130, 246), (239, 68, 68), (245, 158, 11), (168, 85, 247),
    (6, 182, 212), (34, 197, 94), (236, 72, 153), (100, 116, 139),
]
ACTION_COLORS = {"other": (148, 163, 184)}

STEP_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "action_steps",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "steps": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "start_s": {"type": "number"},
                            "end_s": {"type": "number"},
                            "action": {"type": "string"},
                            "object": {"type": "string"},
                            "description": {"type": "string"},
                        },
                        "required": ["start_s", "end_s", "action", "object", "description"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["steps"],
            "additionalProperties": False,
        },
    },
}

ACTION_PROMPT = """You are annotating atomic robot manipulation steps in a {dur:.1f}-second robotics clip shown as {n_frames} consecutive frames sampled at {fps:g} fps (each frame has its exact timestamp in seconds stamped in the top-left corner).
Scene: a single robot arm working on a tabletop.
Objects present (use only these names): {objects}.

Segment the ENTIRE {dur:.1f}s clip into a chronological list of ALL non-overlapping atomic steps covering 0.0 to {dur:.1f}s (typically 6-14 steps). Use the exact frame timestamps where each motion starts and ends — do not divide the clip into equal-length blocks.
Allowed actions ONLY: {actions}.
Allowed objects ONLY: {objects}, or none.

Return strict JSON ONLY with a top-level "steps" array (no markdown, no extra text). Each step has start_s, end_s, action, object, and description (one short plain-English sentence).
"""


def _h(*parts) -> str:
    return hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:12]


def _usage_cost(r_or_usage) -> float:
    u = getattr(r_or_usage, "usage", r_or_usage)
    if not u:
        return 0.0
    d = u.model_dump() if hasattr(u, "model_dump") else dict(u)
    return float(d.get("cost") or 0.0)


def _cached(path: Path, fn, fresh: bool = False):
    if not fresh and path.exists():
        return json.loads(path.read_text())
    val = fn()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(val))
    return val


def load_frozen_vocab() -> dict:
    """Load the frozen action/object vocabulary built by discover_vocab.py."""
    if not FROZEN_VOCAB.exists():
        raise SystemExit(f"missing {FROZEN_VOCAB}; run robotics_action_labeling/discover_vocab.py first")
    v = json.loads(FROZEN_VOCAB.read_text())
    actions, objects = list(v["actions"]), list(v["objects"])
    canon = {}
    for c, raws in v["object_map"].items():
        canon[c] = c
        for r in raws:
            canon[r] = c
    ACTION_COLORS.clear()
    for i, a in enumerate(actions):
        ACTION_COLORS[a] = ACTION_PALETTE[i % len(ACTION_PALETTE)]
    ACTION_COLORS["other"] = (148, 163, 184)
    return {"actions": actions, "objects": objects, "canon": canon, "source": str(FROZEN_VOCAB)}


def obj_color(name: str) -> tuple:
    if "pot" in name:
        return POT_BGR
    if "plate" in name:
        return PLATE_BGR
    if "croissant" in name:
        return CROISSANT_BGR
    for key, idx in COLORS.items():
        if key in name:
            return al.PALETTE[idx % len(al.PALETTE)]
    return al.PALETTE[sum(map(ord, name)) % len(al.PALETTE)]


def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    if not inter:
        return 0.0
    return float(inter / np.logical_or(a, b).sum())


def _link_tracks(A: dict, n: int) -> list[list[tuple[int, dict]]]:
    tracks = []
    for f in range(n):
        dets = [d for c in A for d in A[c].get(f, [])]
        taken = set()
        for d in sorted(dets, key=lambda d: -d["mask"].sum()):
            best, bi = 0.3, None
            for ti, t in enumerate(tracks):
                lf, ld = t[-1]
                if ti in taken or f - lf > 8 or f == lf:
                    continue
                v = _mask_iou(d["mask"], ld["mask"])
                if v > best:
                    best, bi = v, ti
            if bi is not None:
                tracks[bi].append((f, d))
                taken.add(bi)
            else:
                tracks.append([(f, d)])
                taken.add(len(tracks) - 1)
    return tracks


def _crop_mask(img: np.ndarray, mask: np.ndarray, pad=0.6, out=384) -> np.ndarray:
    ys, xs = np.nonzero(mask)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    s = int(max(x1 - x0, y1 - y0) * (1 + 2 * pad)) // 2 * 2
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    X0, Y0 = max(0, min(img.shape[1] - s, cx - s // 2)), max(0, min(img.shape[0] - s, cy - s // 2))
    view = img.copy()
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(view, cs, -1, (255, 255, 255), 2)
    return cv2.resize(view[Y0:Y0 + s, X0:X0 + s], (out, out), interpolation=cv2.INTER_CUBIC)


MERGE_GAP = 8            # max frames between one track's end and the next track's start
MERGE_DIST = 0.25        # max centroid distance, as a fraction of frame width
MERGE_AREA = (0.4, 2.5)  # allowed area ratio between the two boundary masks


def _centroid_area(d) -> tuple[np.ndarray, float]:
    ys, xs = np.nonzero(d["mask"])
    return np.array([xs.mean(), ys.mean()]), float(len(xs))


def merge_tracks(tracks: list, width: int) -> list:
    """Join fragments of one object that the IoU linker split (for example, when the arm moves it).

    Track B joins track A's end when B starts within MERGE_GAP frames after A ends, its first
    mask is close to A's last mask, and the two areas are similar. Overlapping tracks are never
    joined, because two objects can't occupy the same place at once.
    """
    merged: list[list] = []
    for t in sorted([list(t) for t in tracks], key=lambda t: t[0][0]):
        target = None
        for m in merged:
            fa, da = m[-1]
            fb, db = t[0]
            if not (0 < fb - fa <= MERGE_GAP):
                continue
            ca, aa = _centroid_area(da)
            cb, ab = _centroid_area(db)
            if np.linalg.norm(ca - cb) > MERGE_DIST * width:
                continue
            if not (MERGE_AREA[0] <= ab / max(aa, 1.0) <= MERGE_AREA[1]):
                continue
            target = m
            break
        if target is None:
            merged.append(t)
        else:
            target.extend(t)
    return merged


def norm_name(s) -> str:
    if not isinstance(s, str):
        return ""
    s = " ".join(s.strip().lower().strip(".!?,;:").split())
    return s if 0 < len(s.split()) <= 4 else ""


def name_tracks(cid: str, frames: list, A: dict, client, objects: list[str], fresh: bool = False) -> tuple[dict, float, list]:
    """Track naming: every linked object track is labeled from unoccluded crops using the frozen vocabulary.

    Each track takes the majority vote across JUDGE_SAMPLES crops, choosing from the discovered
    frozen object list (or 'other').
    """
    n = len(frames)
    # Short SAM fragments (2-3 frames) get named from almost no evidence, so they are not named.
    tracks = merge_tracks(_link_tracks(A, n), frames[0].shape[1])
    tracks = [t for t in tracks if len(t) >= MIN_TRACK_FRAMES]
    prompt = NAME_PROMPT.format(objects=", ".join(objects))
    tag = hashlib.sha256(prompt.encode()).hexdigest()[:8]
    cdir = al.CACHE / "judge"
    # Prefer frames where no other track's centroid falls inside this track's mask (unoccluded views).
    by_frame: dict[int, list[tuple[int, np.ndarray]]] = {}
    for ti, t in enumerate(tracks):
        for f, d in t:
            c, _ = _centroid_area(d)
            by_frame.setdefault(f, []).append((ti, c))

    jobs = []
    for ti, t in enumerate(tracks):
        clear = []
        for k, (f, d) in enumerate(t):
            mk = d["mask"]
            h, w = mk.shape
            occluded = any(
                oti != ti and 0 <= int(c[1]) < h and 0 <= int(c[0]) < w and mk[int(c[1]), int(c[0])]
                for oti, c in by_frame.get(f, [])
            )
            if not occluded:
                clear.append(k)
        pool = clear if len(clear) >= 3 else list(range(len(t)))
        pick = np.unique(np.linspace(0, len(pool) - 1, min(JUDGE_SAMPLES, len(pool))).round().astype(int))
        jobs += [(ti, pool[int(p)]) for p in pick]

    def ask(img: np.ndarray) -> dict:
        r = client.chat.completions.create(
            model=QWEN,
            temperature=0,
            response_format={"type": "json_object"},
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            messages=[{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": al._jpeg_url(img)}},
                {"type": "text", "text": prompt},
            ]}],
        )
        try:
            name = norm_name(json.loads(r.choices[0].message.content or "{}").get("name"))
        except (ValueError, AttributeError, TypeError):
            name = ""
        return {"name": name, "cost": _usage_cost(r)}

    def run(job):
        ti, k = job
        f, d = tracks[ti][k]
        # Key by mask content, not track index, so a change in the track set cannot reuse the wrong name.
        mkey = _h(f, d["mask"].tobytes())
        return _cached(cdir / f"{cid}_name.{tag}.f{f:03d}.{mkey}.json", lambda: ask(_crop_mask(frames[f], d["mask"])), fresh)

    with ThreadPoolExecutor(max_workers=8) as ex:
        replies = list(ex.map(run, jobs))

    by_t = {ti: [] for ti in range(len(tracks))}
    for (ti, _), r in zip(jobs, replies):
        by_t[ti].append(r)

    valid = set(objects)
    new: dict = {}
    report = []
    for ti, t in enumerate(tracks):
        raw_votes = Counter(r["name"] for r in by_t[ti] if r["name"])
        winner_raw = raw_votes.most_common(1)[0][0] if raw_votes else None
        votes = Counter(r for r in raw_votes.elements() if r in valid)
        span = {"track": ti, "first_f": t[0][0], "last_f": t[-1][0], "raw_votes": dict(raw_votes), "winner_raw": winner_raw}
        if not votes or winner_raw == "other":
            report.append({**span, "name": None})
            continue
        name, cnt = votes.most_common(1)[0]
        for f, d in t:
            new.setdefault(name, {}).setdefault(f, []).append(d)
        report.append({**span, "name": name, "agreement": round(cnt / len(by_t[ti]), 2)})
    return new, sum(r["cost"] for r in replies), report


def build_timestamped_frames(
    frames: list[np.ndarray], src_fps: float, sample_fps: float = ACTION_FPS
) -> tuple[list[dict], int, float]:
    """Sample frames at *sample_fps*, stamp each with its timestamp, and encode as JPEG image_url parts."""
    step = max(1, int(round(src_fps / sample_fps)))
    eff_fps = src_fps / step
    parts: list[dict] = []
    for fi in range(0, len(frames), step):
        t_s = fi / src_fps
        img = cv2.resize(frames[fi], (384, 288), interpolation=cv2.INTER_AREA)
        cv2.rectangle(img, (4, 4), (104, 32), (0, 0, 0), -1)
        cv2.putText(img, f"{t_s:04.1f}s", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
        parts.append({"type": "image_url", "image_url": {"url": al._jpeg_url(img)}})
    return parts, len(parts), eff_fps


def sanitize_steps(raw_steps: list, dur: float, min_step_s: float = MIN_STEP_S) -> list[dict]:
    out = []
    for s in raw_steps or []:
        if not isinstance(s, dict):
            continue
        try:
            a = float(s.get("start_s", s.get("start", 0.0)))
            b = float(s.get("end_s", s.get("end", 0.0)))
        except (TypeError, ValueError):
            continue
        a, b = max(0.0, min(dur, a)), max(0.0, min(dur, b))
        if b <= a:
            continue
        act = str(s.get("action", "other")).strip().lower()
        if act not in ACTION_COLORS:
            act = "other"
        obj = str(s.get("object", "none")).strip().lower()
        desc = str(s.get("description", "")).strip()
        out.append({"start_s": a, "end_s": b, "action": act, "object": obj, "description": desc})
    out.sort(key=lambda x: (x["start_s"], x["end_s"]))
    if not out:
        return out
    # Enforce full contiguous coverage [0, dur].
    out[0]["start_s"] = 0.0
    for i in range(1, len(out)):
        out[i]["start_s"] = out[i - 1]["end_s"]
        if out[i]["end_s"] < out[i]["start_s"]:
            out[i]["end_s"] = out[i]["start_s"]
    out[-1]["end_s"] = dur
    out = [s for s in out if s["end_s"] > s["start_s"]]
    # Merge consecutive steps with the same (action, object).
    merged: list[dict] = []
    for s in out:
        if merged and merged[-1]["action"] == s["action"] and merged[-1]["object"] == s["object"]:
            merged[-1]["end_s"] = s["end_s"]
        else:
            merged.append(s)
    out = merged
    # Merge any block shorter than min_step_s into its neighbor.
    while len(out) > 1:
        short = [i for i, s in enumerate(out) if s["end_s"] - s["start_s"] < min_step_s]
        if not short:
            break
        i = short[0]
        if i == 0:
            out[1]["start_s"] = out[0]["start_s"]
            out.pop(0)
        elif i == len(out) - 1:
            out[-2]["end_s"] = out[-1]["end_s"]
            out.pop()
        else:
            prev_len = out[i - 1]["end_s"] - out[i - 1]["start_s"]
            next_len = out[i + 1]["end_s"] - out[i + 1]["start_s"]
            if prev_len <= next_len:
                out[i - 1]["end_s"] = out[i]["end_s"]
            else:
                out[i + 1]["start_s"] = out[i]["start_s"]
            out.pop(i)
    return out


N_LABEL_RUNS = 3
CONSENSUS_STEP_S = 0.4


def consensus_steps(run_steps: list[list[dict]], dur: float, slice_s: float = CONSENSUS_STEP_S) -> list[dict]:
    """Majority label per time slice across runs, then merge equal neighbours.

    Voting per slice (not per step) avoids aligning step boundaries across runs. Ties go to
    the earliest run. The description comes from the first run that covers the segment's middle.
    """
    segs: list[dict] = []
    t = 0.0
    while t < dur - 1e-9:
        mid = min(dur, t + slice_s / 2)
        votes, first = Counter(), {}
        for i, steps in enumerate(run_steps):
            s = active_step(steps, mid)
            key = (s["action"], s["object"]) if s else ("other", "none")
            votes[key] += 1
            first.setdefault(key, i)
        key = max(votes, key=lambda k: (votes[k], -first[k]))
        end = min(dur, t + slice_s)
        if segs and (segs[-1]["action"], segs[-1]["object"]) == key:
            segs[-1]["end_s"] = end
        else:
            segs.append({"start_s": t, "end_s": end, "action": key[0], "object": key[1], "_mid": mid})
        t = end
    for s in segs:
        # Only use a description from a run that agrees with the consensus label, so caption and label match.
        agree = [
            st for steps in run_steps
            if (st := active_step(steps, s["_mid"])) and (st["action"], st["object"]) == (s["action"], s["object"])
        ]
        s["description"] = agree[0]["description"] if agree else ""
        del s["_mid"]
    return sanitize_steps(segs, dur)


def label_actions(client, frames: list[np.ndarray], src_fps: float, dur: float, vocab: dict,
                  fresh: bool = False, run_idx: int = 0) -> dict:
    """One Qwen 4 pass over timestamped image frames, constrained to the frozen vocabulary.

    The robot arm is excluded from the object list (it is the actor, not a target object).
    Records out-of-vocabulary counts on the raw output (before sanitizing).
    """
    al.CACHE.mkdir(parents=True, exist_ok=True)
    frame_parts, n_sent, eff_fps = build_timestamped_frames(frames, src_fps, ACTION_FPS)
    target_objects = [o for o in vocab["objects"] if not any(w in o for w in ("arm", "gripper", "robot"))]
    text = ACTION_PROMPT.format(
        dur=dur, n_frames=n_sent, fps=eff_fps,
        actions=", ".join(vocab["actions"]), objects=", ".join(target_objects),
    )
    key = al.CACHE / f"action_label.bridge2732_cam0.frozen_frames.{_h(QWEN, n_sent, eff_fps, text, run_idx)}.json"
    if not fresh and key.exists():
        rec = json.loads(key.read_text())
        rec["steps"] = sanitize_steps(rec.get("raw_steps", rec["steps"]), dur)
        return rec
    content = [{"type": "text", "text": text}, *frame_parts]
    t0 = time.time()
    r = client.chat.completions.create(
        model=QWEN,
        temperature=0,
        response_format=STEP_SCHEMA,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        messages=[{"role": "user", "content": content}],
    )
    dt = time.time() - t0
    raw = r.choices[0].message.content or ""
    parsed = json.loads(raw)
    raw_steps = parsed.get("steps", []) if isinstance(parsed, dict) else parsed
    raw_steps = [s for s in raw_steps if isinstance(s, dict)]
    oov_action = sum(1 for s in raw_steps if str(s.get("action", "")).strip().lower() not in vocab["actions"])
    oov_object = sum(1 for s in raw_steps if str(s.get("object", "")).strip().lower() not in target_objects + ["none"])
    steps = sanitize_steps(raw_steps, dur)
    rec = {
        "model": QWEN, "cost": _usage_cost(r), "latency_s": round(dt, 2), "n_frames_sent": n_sent,
        "sample_fps": eff_fps,
        "oov": {"steps": len(raw_steps), "action": oov_action, "object": oov_object},
        "raw": raw, "raw_steps": raw_steps, "steps": steps,
    }
    key.write_text(json.dumps(rec, indent=2))
    return rec


def active_step(steps: list[dict], t: float) -> dict | None:
    for s in steps:
        if s["start_s"] <= t < s["end_s"]:
            return s
    if steps and t >= steps[-1]["start_s"]:
        return steps[-1]
    return None


def ground_objects(steps: list[dict], A: dict, named: set[str], n: int, fps: float) -> list[dict]:
    """Compare each step's object against the nearest non-arm named track (using masks only).

    For every frame in the step's span, take the arm centroid and the centroid of each
    non-arm named object track. Records the nearest track as ``object_nearest`` while
    preserving the labeler's object (or filling it in if the labeler returned 'none').
    """
    def centroid(d):
        ys, xs = np.nonzero(d["mask"])
        return (float(xs.mean()), float(ys.mean())) if len(xs) else None

    arm_keys = {k for k in A if any(w in k for w in ("arm", "gripper", "robot"))}
    targets = named - arm_keys

    out = []
    for s in steps:
        f0 = int(s["start_s"] * fps)
        f1 = min(n, max(f0 + 1, int(round(s["end_s"] * fps))))
        dist: dict[str, list[float]] = {}
        for f in range(f0, f1):
            arms = [c for ak in arm_keys for c in (centroid(d) for d in A.get(ak, {}).get(f, [])) if c]
            if not arms:
                continue
            ax, ay = np.mean(arms, axis=0)
            for name in targets:
                for d in A.get(name, {}).get(f, []):
                    c = centroid(d)
                    if c:
                        dist.setdefault(name, []).append(float(np.hypot(c[0] - ax, c[1] - ay)))
        best = min(dist, key=lambda k: np.mean(dist[k])) if dist else None
        g = dict(s)
        g["object_labeler"] = s["object"]
        g["object_nearest"] = best
        g["grounding_frames"] = max((len(v) for v in dist.values()), default=0)
        out.append(g)
    return out


def draw_masks(img: np.ndarray, dets: dict, fi: int, tw: int, th: int, colors: dict) -> np.ndarray:
    out = cv2.resize(img, (tw, th), interpolation=cv2.INTER_CUBIC)
    overlay, contours = out.copy(), []
    solid = np.zeros(out.shape[:2], bool)
    for p in dets:
        for d in dets[p].get(fi, []):
            mk = cv2.resize(d["mask"].astype(np.float32), (tw, th), interpolation=cv2.INTER_LINEAR) > 0.5
            if not mk.any():
                continue
            overlay[mk] = colors[p]
            if any(k in p for k in STRONG_FILL_KEYS):
                solid |= mk
            cnts, _ = cv2.findContours(mk.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            contours.append((p, cnts))
    base = out
    out = cv2.addWeighted(overlay, al.FILL_ALPHA, base, 1 - al.FILL_ALPHA, 0)
    if solid.any():  # plate and pot get a stronger fill so they stand out from the light scene
        out[solid] = (STRONG_FILL_ALPHA * overlay[solid] + (1 - STRONG_FILL_ALPHA) * base[solid]).astype(np.uint8)
    for p, cnts in contours:
        cv2.drawContours(out, cnts, -1, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.drawContours(out, cnts, -1, colors[p], 1, cv2.LINE_AA)
    return out


def compose_frame(
    vid_bgr: np.ndarray,
    t_now: float,
    dur: float,
    steps: list[dict],
    seg_cost: float,
    action_cost: float,
    fonts: tuple,
) -> Image.Image:
    f_title, f_sub_top, f_hdr, f_sub, f_tick, f_blk, f_read, f_leg, f_badge, f_badge_meta = fonts
    canvas = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 255))
    layer = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
    dr = ImageDraw.Draw(layer)

    # Title & subtitle (airy top spacing)
    title = "Auto-labeling actions with Qwen 4"
    tl, _, tr, _ = dr.textbbox((0, 0), title, font=f_title)
    dr.text(((SIZE - (tr - tl)) // 2 - tl, 38), title, font=f_title, fill=(255, 255, 255, 255))

    total_cost = seg_cost + action_cost
    subtitle = f"${total_cost:.2f} for a {dur:.1f} s video (masks and actions using SAM 3.1 + Qwen 4)"
    sl, _, sr, _ = dr.textbbox((0, 0), subtitle, font=f_sub_top)
    dr.text(((SIZE - (sr - sl)) // 2 - sl, 100), subtitle, font=f_sub_top, fill=(176, 182, 196, 255))

    # Centered 4:3 video (768x576)
    vw, vh = 768, 576
    vx, vy = (SIZE - vw) // 2, 156
    canvas.paste(Image.fromarray(cv2.cvtColor(vid_bgr, cv2.COLOR_BGR2RGB)), (vx, vy))
    dr.rectangle((vx, vy, vx + vw, vy + vh), outline=(42, 46, 58, 255), width=1)

    # Bottom-left real-time action overlay on video (empty floor area)
    cur = active_step(steps, t_now)
    if cur is not None:
        col = ACTION_COLORS.get(cur["action"], ACTION_COLORS["other"])
        ox, oy = vx + 20, vy + vh - 86
        pw, _ = al.pill(dr, (ox, oy), cur["action"], f_badge, col + (245,), pad=(24, 12), radius=14)
        if cur["object"] and cur["object"] != "none":
            al.pill(dr, (ox + pw + 12, oy + 1), cur["object"], f_badge_meta, (16, 18, 24, 225), pad=(22, 12), radius=14)

    # Divider & timeline header
    dr.line([(28, 762), (SIZE - 28, 762)], fill=(40, 44, 56, 255), width=1)
    dr.text((28, 782), "Action Timeline", font=f_hdr, fill=(255, 255, 255, 255))
    ts_txt = f"{t_now:04.1f}s / {dur:.1f}s"
    tl, _, tr, _ = dr.textbbox((0, 0), ts_txt, font=f_sub)
    dr.text((SIZE - 28 - (tr - tl), 788), ts_txt, font=f_sub, fill=(190, 196, 208, 255))

    # Full-width ticks (0s..dur every 2s)
    tx0, tx1 = 28, SIZE - 28
    tw_full = tx1 - tx0
    row_y, row_h = 860, 92
    for sec in range(0, int(dur) + 1, 2):
        tx = tx0 + int(round((sec / dur) * tw_full))
        dr.line([(tx, row_y - 10), (tx, row_y - 3)], fill=(90, 96, 112, 255), width=1)
        lbl = f"{sec}s"
        ll, _, lr, _ = dr.textbbox((0, 0), lbl, font=f_tick)
        lx = min(max(tx0, tx - (lr - ll) // 2), tx1 - (lr - ll))
        dr.text((lx, row_y - 28), lbl, font=f_tick, fill=(140, 146, 162, 255))

    # Full-width tall timeline blocks
    dr.rounded_rectangle((tx0, row_y, tx1, row_y + row_h), radius=10, fill=(24, 26, 34, 255))
    for s in steps:
        x0 = tx0 + int(round((s["start_s"] / dur) * tw_full))
        x1 = tx0 + int(round((s["end_s"] / dur) * tw_full))
        if x1 - x0 < 3:
            continue
        col = ACTION_COLORS.get(s["action"], ACTION_COLORS["other"])
        is_cur = cur is s
        bx0, bx1 = x0 + 1, max(x0 + 2, x1 - 1)
        dr.rounded_rectangle((bx0, row_y + 2, bx1, row_y + row_h - 2), radius=8, fill=col + (255 if is_cur else 205,))
        if is_cur:
            dr.rounded_rectangle((bx0, row_y + 2, bx1, row_y + row_h - 2), radius=8, outline=(255, 255, 255, 255), width=2)
        bw = bx1 - bx0
        txt = s["action"]
        for f_try in (f_blk, al.font(15), al.font(13)):
            l, t, r, b = dr.textbbox((0, 0), txt, font=f_try)
            tw, th = r - l, b - t
            if tw <= bw - 6:
                dr.text((bx0 + (bw - tw) // 2 - l, row_y + (row_h - th) // 2 - t), txt, font=f_try, fill=(255, 255, 255, 255))
                break

    # Playhead
    px = tx0 + int(round((t_now / dur) * tw_full))
    dr.line([(px, row_y - 6), (px, row_y + row_h + 6)], fill=(255, 255, 255, 255), width=2)
    dr.polygon([(px - 6, row_y - 12), (px + 6, row_y - 12), (px, row_y - 4)], fill=(255, 255, 255, 255))

    # Step description
    ry, sx = 982, 88
    dr.text((28, ry), "Step:", font=f_read, fill=(155, 162, 178, 255))
    if cur is None:
        dr.text((sx, ry), "— (no step)", font=f_read, fill=(110, 116, 130, 255))
    else:
        col = ACTION_COLORS.get(cur["action"], ACTION_COLORS["other"])
        # Center the pill on the cap-height midline of the step text, not on its top edge.
        _, ht, _, hb = dr.textbbox((0, 0), "H", font=f_read)
        cap_mid = ry + (ht + hb) / 2
        _, pt, _, pb = dr.textbbox((0, 0), cur["action"], font=f_leg)
        pill_h = (pb - pt) + 2 * 3
        pw, _ = al.pill(dr, (sx, round(cap_mid - pill_h / 2)), cur["action"], f_leg, col + (240,), pad=(10, 3), radius=6)
        meta = cur["object"] if (cur["object"] and cur["object"] != "none") else ""
        if cur.get("description"):
            meta = f"{meta}  —  {cur['description']}" if meta else cur["description"]
        max_w = SIZE - 28 - (sx + pw + 12)
        while meta and dr.textbbox((0, 0), meta, font=f_read)[2] > max_w:
            meta = meta[:-2].rstrip() + "…"
        dr.text((sx + pw + 12, ry), meta, font=f_read, fill=(228, 232, 240, 255))

    # Footer: BridgeData V2 pill bottom-right
    ds_txt = "BridgeData V2"
    dl, _, dr_r, _ = dr.textbbox((0, 0), ds_txt, font=f_leg)
    ds_w = (dr_r - dl) + 24
    al.pill(dr, (SIZE - 28 - ds_w, 1030), ds_txt, f_leg, (34, 36, 44, 255), pad=(12, 4), radius=10)

    return Image.alpha_composite(canvas, layer).convert("RGB")


def main():
    from openai import OpenAI
    key = al.api_key()
    client = OpenAI(base_url=al.GATEWAY, api_key=key, timeout=300, max_retries=2)
    vocab = load_frozen_vocab()
    print(f"[0] frozen vocab: actions={vocab['actions']} | objects={vocab['objects']}")

    cid = "bridge2732_cam0"
    cfg = dict(
        src=f"{cid}.mp4",
        trim=None,
        fps=FPS,
        passes=1,
        infer=INFER,
        prompts=list(vocab["objects"]),
    )
    print(f"[1] SAM 3.1 masks for {cid} ({len(cfg['prompts'])} frozen object prompts) ...")
    frames, A, st = al.label(cid, cfg, key, False)
    al.one_label_per_object(A, len(frames))
    print(f"[2] Track naming (frozen vocabulary) with {QWEN} ...")
    A, name_cost, name_report = name_tracks(cid, frames, A, client, vocab["objects"])
    seg_cost = float(st.get("cost", 0.011)) + name_cost
    dur = len(frames) / FPS
    print(f"    tracks: {[(r.get('name'), r.get('agreement')) for r in name_report]}")
    print(f"    {len(frames)} frames @ {FPS} fps ({dur:.1f}s) | masks=${seg_cost:.4f} (SAM=${st.get('cost', 0):.4f}, naming=${name_cost:.4f})")

    print(f"[3] Action labeling with {QWEN} (frozen vocabulary, {ACTION_FPS:g} fps timestamped frames) ...")
    runs = [label_actions(client, frames, FPS, dur, vocab, run_idx=i) for i in range(N_LABEL_RUNS)]
    rec = dict(runs[0])
    rec["steps"] = consensus_steps([r["steps"] for r in runs], dur)
    rec["runs"] = [r["steps"] for r in runs]
    rec["cost"] = sum(r["cost"] for r in runs)
    action_cost = rec["cost"]
    oov = rec["oov"]
    print(f"    -> {len(rec['steps'])} steps | cost=${action_cost:.4f} | latency={rec['latency_s']}s")
    print(f"    OOV: action {oov['action']}/{oov['steps']}, object {oov['object']}/{oov['steps']}")

    named = {r["name"] for r in name_report if r.get("name")}
    steps = ground_objects(rec["steps"], A, named, len(frames), FPS)
    agree = sum(1 for s in steps if s["object"] == s["object_nearest"])
    print(f"[3b] Nearest-track check: {agree}/{len(steps)} steps match nearest mask")
    for s in steps:
        print(f"    {s['start_s']:>5.1f}-{s['end_s']:<5.1f} {s['action']:<10} obj={s['object']:<16} nearest={str(s['object_nearest']):<16} {s['description']}")
    rec["grounded_steps"] = steps

    run_dir = al.OUT / f"{datetime.now():%Y%m%d-%H%M%S}-action_labeling"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "actions.json").write_text(json.dumps(rec, indent=2))
    (run_dir / "naming.json").write_text(json.dumps(name_report, indent=2))
    (run_dir / "frozen_vocab.json").write_text(FROZEN_VOCAB.read_text())

    colors = {p: obj_color(p) for p in A}
    fonts = (
        al.font(40), al.font(19, bold=False), al.font(24), al.font(17, bold=False),
        al.font(14, bold=False), al.font(18), al.font(19, bold=False), al.font(15),
        al.font(38), al.font(36, bold=False),
    )
    def render(dets: dict, out_mp4: Path, save_preview: bool):
        masked_tiles = [draw_masks(frames[i], dets, i, 768, 576, colors) for i in range(len(frames))]
        total_out_frames = int(round(dur * OUT_FPS))
        proc = subprocess.Popen(
            [
                "ffmpeg", "-loglevel", "error", "-y",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{SIZE}x{SIZE}",
                "-r", str(OUT_FPS), "-i", "-",
                "-c:v", "libx264", "-crf", "17", "-preset", "medium", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", str(out_mp4),
            ],
            stdin=subprocess.PIPE,
        )
        for ofi in range(total_out_frames):
            t_now = ofi / OUT_FPS
            src_i = min(len(masked_tiles) - 1, int(t_now * FPS))
            im = compose_frame(masked_tiles[src_i], t_now, dur, steps, seg_cost, action_cost, fonts)
            proc.stdin.write(np.asarray(im).tobytes())
            if save_preview and ofi == int(4.0 * OUT_FPS):
                im.save(run_dir / "preview_4s.png")
        proc.stdin.close()
        proc.wait()
        print(f"[4] Rendered -> {out_mp4}")

    # Clean render: only the main task classes. Full-mask debug render alongside it.
    shown = {p: A[p] for p in A if p in DISPLAY_CLASSES}
    render(shown, run_dir / "bridge2732_cam0_action_labeling.mp4", save_preview=True)
    render(A, run_dir / "bridge2732_cam0_action_labeling_debug_all_masks.mp4", save_preview=False)


if __name__ == "__main__":
    main()
