"""Bad-case tooling: automatic signals per failure + a contact sheet to label it by eye.

Video-MME has no evidence timestamps, so "did retrieval find the right moment?" cannot be
scored automatically. The workflow is: compute cheap signals for every question, then look
at the frames the agent actually saw for each failure and assign one root cause:

  retrieval_miss   the deciding moment is not among the frames the agent saw
  perception       the moment was seen but misread (object, count, text, action)
  reasoning        observations were right, the conclusion or option mapping was wrong
  temporal         order/position in the video confused (early/late, before/after)
  needs_audio      the answer depends on speech or sound, not on pixels
  ambiguous        question or gold answer is unclear
"""

from __future__ import annotations

import json
from pathlib import Path

from vidagent.longvideo.evaluate import load_results

CAUSES = ["retrieval_miss", "perception", "reasoning", "temporal", "needs_audio", "ambiguous"]


def signals(out: Path, agent: str = "agent", control: str = "uniform-32") -> list[dict]:
    res = load_results(out)
    a, u = res[agent], res.get(control, {})
    rows = []
    for qid, r in sorted(a.items()):
        steps = r.get("steps", [])
        ground = [s for s in steps if s["node"] == "ground"]
        rows.append({
            "qid": qid, "video": r["video"], "task_type": r["task_type"], "pred": r["pred"], "gold": r["answer"],
            "correct": r["correct"], "control_correct": u.get(qid, {}).get("correct"),
            "kind": next((s.get("kind") for s in steps if s["node"] == "plan"), None),
            "confidence": r.get("confidence"),
            "rounds": r.get("rounds"), "frames": r.get("frames"),
            "early_stop": bool(ground) and ground[0].get("sufficient", False),
            "n_evidence": len(r.get("evidence", [])),
        })
    return rows


def summary(rows: list[dict]) -> dict:
    wrong = [r for r in rows if not r["correct"]]
    n = max(1, len(rows))
    return {
        "n": len(rows),
        "wrong": len(wrong),
        "agent_wins": sum(1 for r in rows if r["correct"] and r["control_correct"] is False),
        "agent_losses": sum(1 for r in rows if not r["correct"] and r["control_correct"] is True),
        "overconfident_wrong(conf>=0.9)": sum(1 for r in wrong if (r["confidence"] or 0) >= 0.9),
        "acc_when_conf>=0.9": _acc([r for r in rows if (r["confidence"] or 0) >= 0.9]),
        "acc_when_conf<0.9": _acc([r for r in rows if (r["confidence"] or 0) < 0.9]),
        "overview_said_sufficient": sum(r["early_stop"] for r in rows) / n,
        "acc_by_plan_kind": {k: _acc([r for r in rows if r["kind"] == k])
                             for k in sorted({r["kind"] for r in rows if r["kind"]})},
    }


def _acc(rows: list[dict]) -> str:
    return f"{sum(r['correct'] for r in rows)}/{len(rows)}" if rows else "0/0"


def contact_sheet(out: Path, qid: str, agent: str = "agent", cols: int = 6, cell: int = 300) -> Path:
    """All frames the agent saw for one question (overview + each search round), in time order,
    the ones it showed the Answerer outlined in green."""
    from PIL import Image, ImageDraw

    r = load_results(out)[agent][qid]
    frame_dir = out / "work" / r["video"] / "frames"
    times = sorted({t for s in r["steps"] for t in s.get("times", []) if s["node"] in ("overview", "search")})
    chosen = set(r.get("answer_frames", []))
    paths = []
    for t in times:
        p = next(iter(sorted(frame_dir.glob(f"*_{t:09.2f}.jpg"))), None)
        if p:
            paths.append((t, p))
    rows = (len(paths) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cell, max(1, rows) * int(cell * 0.6)), "white")
    for i, (t, p) in enumerate(paths):
        im = Image.open(p).convert("RGB")
        im.thumbnail((cell - 6, int(cell * 0.6) - 6))
        x, y = i % cols * cell, i // cols * int(cell * 0.6)
        sheet.paste(im, (x + 3, y + 3))
        if t in chosen:
            ImageDraw.Draw(sheet).rectangle((x + 1, y + 1, x + im.width + 4, y + im.height + 4), outline=(0, 200, 0), width=3)
    dest = out / "badcases" / f"{qid}.jpg"
    dest.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(dest, quality=85)
    return dest


def write_labels_template(out: Path, rows: list[dict]) -> Path:
    p = out / "badcases" / "labels.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists():
        p.write_text(json.dumps({r["qid"]: {"cause": "", "note": ""} for r in rows if not r["correct"]},
                                indent=1, ensure_ascii=False))
    return p
