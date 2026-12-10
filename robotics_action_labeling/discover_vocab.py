"""Unsupervised vocabulary discovery for BridgeData V2.

No class names are supplied to the model. Three steps:

1. Clip discovery: Qwen 4 watches each camera's full clip and describes the objects
   on the table and the actions the robot performs, in its own words.
2. Step discovery: Qwen 4 splits each clip into atomic steps, giving a free-form verb
   and object for each step.
3. Consolidation: a text-only Qwen 4 call merges the free-text names from all
   sources into a small canonical vocabulary. It may only reuse names that annotators
   actually produced, and every merge is saved.

The output is a frozen vocabulary at data/cache/vocab/frozen_vocab.json. main.py
reads it. Only the input videos are hand-chosen. Nothing in the prompts names a food
item or an action.

Run from the repo root:
    python robotics_action_labeling/discover_vocab.py
"""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

import main as M
from main import al, QWEN, ACTION_FPS, STEP_SCHEMA, FROZEN_VOCAB, build_timestamped_frames

MIN_ACTION_CLIPS = 2
MIN_OBJECT_CLIPS = 2

DISCOVER_PROMPT = (
    "This is a {dur:.1f}-second robotics clip shown as {n} consecutive frames at {fps:g} fps "
    "(each frame has its timestamp in seconds stamped in the top-left corner). "
    "Describe what you see without assuming any particular task. Return strict JSON only:\n"
    "{{\n"
    '  "task": "<one sentence: what the robot is doing>",\n'
    '  "objects": ["<every distinct physical object on the table or in the scene, short lowercase name of 1-3 words>"],\n'
    '  "actions": ["<every distinct thing the robot arm does, as one lowercase verb>"]\n'
    "}}"
)

STEP_PROMPT = (
    "This is a {dur:.1f}-second robotics clip shown as {n} consecutive frames at {fps:g} fps "
    "(each frame has its timestamp in seconds stamped in the top-left corner). "
    "Split the whole clip into consecutive atomic steps covering 0.0 to {dur:.1f} seconds. "
    "For each step give the arm's action as one lowercase verb and the object it acts on as a short lowercase name. "
    'Use whatever words fit. Return strict JSON only with a top-level "steps" array.'
)

OBJECT_CONSOLIDATE_PROMPT = (
    "Below are free-text object names that AI annotators produced independently across several "
    "robot-manipulation clips. Different clips may name the same kind of object with or without "
    "a color, size, shape, or material modifier.\n\n"
    "Raw object names (name: number of clips where it was named):\n{objs}\n\n"
    "Build a canonical object vocabulary:\n"
    "- Merge raw names when they refer to the same kind of object (for example, adding a color, "
    "material, size, or 'robot' modifier, or synonyms like 'mug' and 'coffee mug').\n"
    "- Keep different kinds of object separate, even when they belong to the same broad category "
    "(for example, 'mug' and 'plate' are different).\n"
    "- Prefer the simplest, most specific common name from the list as the canonical key. Do not invent names.\n"
    "- Every raw name must appear in exactly one canonical entry.\n\n"
    'Return strict JSON only: {{"objects": {{"<canonical_name>": ["<raw>", ...]}}}}'
)

ACTION_CONSOLIDATE_PROMPT = (
    "Below are free-text verbs that AI annotators produced independently across several "
    "robot-manipulation clips. Verbs for the same physical motion may differ.\n\n"
    "Raw verbs (verb: number of clips where it was named):\n{acts}\n\n"
    "Build a canonical action vocabulary:\n"
    "- Use between 4 and 8 canonical actions, as many as the distinct physical motions in the list support. "
    "Each canonical action is a single lowercase English verb that a non-expert would understand. "
    "Use only verbs from the list; do not invent verbs.\n"
    "- Merge raw verbs only when they describe the same physical motion.\n"
    "- Keep distinct motions separate, even when they are related.\n"
    "- Every raw verb must appear in exactly one canonical entry.\n\n"
    'Return strict JSON only: {{"actions": {{"<verb>": ["<raw>", ...]}}}}'
)


def read_frames(path: Path) -> tuple[list[np.ndarray], float]:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 5.0
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    cap.release()
    return frames, fps


def norm_list(xs) -> list[str]:
    out: list[str] = []
    for x in xs or []:
        if isinstance(x, str) and x.strip():
            s = " ".join(x.strip().lower().split())
            if s not in out:
                out.append(s)
    return out


def _frames_call(client, prompt_tmpl: str, frames: list[np.ndarray], fps: float, schema) -> dict:
    parts, n_sent, eff_fps = build_timestamped_frames(frames, fps, ACTION_FPS)
    prompt = prompt_tmpl.format(dur=len(frames) / fps, n=n_sent, fps=eff_fps)
    kwargs = dict(
        model=QWEN,
        temperature=0,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        messages=[{"role": "user", "content": [{"type": "text", "text": prompt}, *parts]}],
    )
    kwargs["response_format"] = schema if schema is not None else {"type": "json_object"}
    r = client.chat.completions.create(**kwargs)
    raw = r.choices[0].message.content or ""
    return {"model": QWEN, "cost": M._usage_cost(r), "raw": raw, "parsed": json.loads(raw)}


def discover(client, cid: str, frames: list[np.ndarray], fps: float) -> dict:
    return M._cached(
        al.CACHE / "discovery" / f"{cid}.clip.frames.{M._h(QWEN, ACTION_FPS, DISCOVER_PROMPT)}.json",
        lambda: {"cid": cid, **_frames_call(client, DISCOVER_PROMPT, frames, fps, None)},
    )


def discover_steps(client, cid: str, frames: list[np.ndarray], fps: float) -> dict:
    return M._cached(
        al.CACHE / "discovery" / f"{cid}.steps.frames.{M._h(QWEN, ACTION_FPS, STEP_PROMPT)}.json",
        lambda: {"cid": cid, **_frames_call(client, STEP_PROMPT, frames, fps, STEP_SCHEMA)},
    )


def _consolidate_call(client, prompt: str) -> dict:
    def fn() -> dict:
        r = client.chat.completions.create(
            model=QWEN,
            temperature=0,
            response_format={"type": "json_object"},
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            messages=[{"role": "user", "content": prompt}],
        )
        raw = r.choices[0].message.content or ""
        return {"model": QWEN, "cost": M._usage_cost(r), "raw": raw, "parsed": json.loads(raw)}

    return M._cached(al.CACHE / "consolidation" / f"{M._h(QWEN, prompt)}.json", fn)


# Reviewed action list. Qwen's consolidation merged 'move' into 'approach' and 'lift', and merged
# 'push', 'close' and 'wait' into 'grasp' and 'retract'. This map corrects those merges. It was
# first applied by hand; it is now applied here so re-running discovery reproduces the same list.
REVIEWED_ACTION_MAP = {
    "approach": ["approach", "reach"],
    "grasp": ["grasp"],
    "lift": ["lift"],
    "move": ["move", "transport"],
    "place": ["place", "release"],
    "retract": ["retract"],
}


def apply_action_review(canon_act: dict) -> tuple[dict, list[str]]:
    """Return the reviewed action map and the raw verbs Qwen proposed that the review drops."""
    qwen_verbs = {r for members in canon_act.values() for r in members}
    reviewed_verbs = {r for members in REVIEWED_ACTION_MAP.values() for r in members}
    return {k: list(v) for k, v in REVIEWED_ACTION_MAP.items()}, sorted(qwen_verbs - reviewed_verbs)


def consolidate(client, obj_seen: dict, act_seen: dict, n_views: int) -> tuple[dict, dict, float]:
    """Merge synonymous raw object names and raw action verbs via Qwen 4."""
    fmt = lambda seen: "\n".join(
        f"- {k}: {len(v)} of {n_views} views" for k, v in sorted(seen.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    )
    o = _consolidate_call(client, OBJECT_CONSOLIDATE_PROMPT.format(objs=fmt(obj_seen)))
    a = _consolidate_call(client, ACTION_CONSOLIDATE_PROMPT.format(acts=fmt(act_seen)))
    return o["parsed"].get("objects", {}), a["parsed"].get("actions", {}), o["cost"] + a["cost"]


def check_mapping(canon: dict, seen: dict) -> list[str]:
    """Return problems: raw names that were dropped, absorbed twice, or invented."""
    problems, used = [], Counter()
    for members in canon.values():
        for m in members or []:
            used[m] += 1
    for raw in seen:
        if used[raw] == 0:
            problems.append(f"unmapped raw name: {raw!r}")
        elif used[raw] > 1:
            problems.append(f"raw name absorbed twice: {raw!r}")
    for raw in used:
        if raw not in seen:
            problems.append(f"consolidation invented a name: {raw!r}")
    return problems


def main():
    from openai import OpenAI

    client = OpenAI(base_url=al.GATEWAY, api_key=al.api_key(), timeout=300, max_retries=2)
    run_dir = al.OUT / f"{datetime.now():%Y%m%d-%H%M%S}-vocabulary"
    run_dir.mkdir(parents=True, exist_ok=True)

    per_cam, obj_seen, act_seen, total_cost = {}, {}, {}, 0.0

    def add(seen: dict, name: str, cid: str, src: str):
        seen.setdefault(name, set()).add(cid)

    clips = sorted(p.stem for p in al.RAW.glob("*.mp4"))
    usable = []
    for cid in clips:
        frames, fps = read_frames(al.RAW / f"{cid}.mp4")
        if not frames or not frames[len(frames) // 2].any():
            print(f"[skip] {cid}: no frames or blank (all-black) video")
            continue
        usable.append((cid, frames, fps))

    for cid, frames, fps in usable:
        d = discover(client, cid, frames, fps)
        objs = norm_list(d["parsed"].get("objects"))
        acts = norm_list(d["parsed"].get("actions"))
        total_cost += d["cost"]
        per_cam[cid] = {"task": d["parsed"].get("task", ""), "objects": objs, "actions": acts}
        print(f"[clip] {cid}: {d['parsed'].get('task', '')}")
        print(f"       objects: {objs}")
        print(f"       actions: {acts}")
        for o in objs:
            add(obj_seen, o, cid, "clip")
        for a in acts:
            add(act_seen, a, cid, "clip")

    for cid, frames, fps in usable:
        s = discover_steps(client, cid, frames, fps)
        steps = [x for x in s["parsed"].get("steps", []) if isinstance(x, dict)]
        verbs = norm_list([x.get("action") for x in steps])
        objs = norm_list([x.get("object") for x in steps if x.get("object") not in (None, "", "none")])
        total_cost += s["cost"]
        per_cam[cid]["step_verbs"] = verbs
        per_cam[cid]["step_objects"] = objs
        per_cam[cid]["n_steps"] = len(steps)
        print(f"[steps] {cid}: {len(steps)} steps | verbs {verbs} | objects {objs}")
        for o in objs:
            add(obj_seen, o, cid, "steps")
        for a in verbs:
            add(act_seen, a, cid, "steps")

    obj_seen = {k: sorted(v) for k, v in obj_seen.items()}
    act_seen = {k: sorted(v) for k, v in act_seen.items()}
    canon_obj, canon_act, cons_cost = consolidate(client, obj_seen, act_seen, len(usable))
    total_cost += cons_cost
    problems = check_mapping(canon_obj, obj_seen) + [f"action: {p}" for p in check_mapping(canon_act, act_seen)]

    # Keep only canonical entries supported by >= MIN_*_CLIPS distinct clips (filters single-clip noise like 'cut').
    kept_obj = {
        k: v for k, v in canon_obj.items()
        if len({c for r in v for c in obj_seen.get(r, [])}) >= MIN_OBJECT_CLIPS
    }
    dropped_obj = [k for k in canon_obj if k not in kept_obj]
    if dropped_obj:
        print(f"[filter] dropped low-support objects (<{MIN_OBJECT_CLIPS} clips): {dropped_obj}")

    kept_act, review_dropped = apply_action_review(canon_act)
    print(f"[review] actions set by REVIEWED_ACTION_MAP; dropped Qwen verbs: {review_dropped}")

    frozen = {
        "actions": list(kept_act.keys()),
        "objects": list(kept_obj.keys()),
        "action_map": kept_act,
        "object_map": kept_obj,
        "action_review": {
            "applied": "REVIEWED_ACTION_MAP in discover_vocab.py (replaces Qwen's action merges)",
            "dropped_qwen_verbs": review_dropped,
        },
        "mapping_problems": problems,
        "source_run": run_dir.name,
    }
    FROZEN_VOCAB.parent.mkdir(parents=True, exist_ok=True)
    FROZEN_VOCAB.write_text(json.dumps(frozen, indent=2))
    (run_dir / "frozen_vocab.json").write_text(json.dumps(frozen, indent=2))

    full = {
        "discovery_model": QWEN,
        "cameras": per_cam,
        "raw_objects_seen": obj_seen,
        "raw_actions_seen": act_seen,
        "cost": round(total_cost, 6),
        **frozen,
    }
    (run_dir / "vocabulary.json").write_text(json.dumps(full, indent=2))

    lines = ["# Discovered vocabulary", "", f"Cost: ${total_cost:.4f}", ""]
    lines += ["## Canonical objects", ""] + [f"- **{k}** <- {', '.join(v)}" for k, v in kept_obj.items()]
    lines += ["", "## Canonical actions", ""] + [f"- **{k}** <- {', '.join(v)}" for k, v in kept_act.items()]
    lines += ["", "## Mapping problems", ""] + ([f"- {p}" for p in problems] or ["- none"])
    (run_dir / "report.md").write_text("\n".join(lines) + "\n")

    print("\n[consolidated objects]")
    for k, v in kept_obj.items():
        print(f"  {k:<16} <- {v}")
    print("[consolidated actions]")
    for k, v in kept_act.items():
        print(f"  {k:<16} <- {v}")
    print("[mapping problems]", problems or "none")
    print(f"[cost] ${total_cost:.4f}")
    print(f"[out] {run_dir}")
    print(f"[frozen] {FROZEN_VOCAB}")


if __name__ == "__main__":
    main()
