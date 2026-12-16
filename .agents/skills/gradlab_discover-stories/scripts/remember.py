"""Record one verified private video in its render folder for future discovery."""

import argparse
import json
from pathlib import Path
from dashboard import IDENTITY
from discover import check
from evidence import read, sha


def remember(folder, story_id):
    receipt = read(folder / "receipt.json")
    plan = read(folder / "plan.json")
    check(
        receipt["private_draft"] is True
        and receipt["preview_frame"] is None
        and sha(folder / "draft.mp4") == receipt["sha256"]
        and sha(folder / "plan.json") == receipt["plan_sha256"],
        "not an intact full private draft",
    )
    check(plan["report"] == "stories.json", "missing archived report")
    report = read(folder / "stories.json")
    check(
        report["schema"] == "gradlab.stories.v1" and all(report[k] == plan[k] for k in IDENTITY),
        "wrong report",
    )
    (story,) = [s for s in report["stories"] if s["id"] == story_id]
    models = {r["step"]: r["checkpoint_sha256"] for r in report["eval"]}
    shown = {plan["sources"][clip["source"]]["step"] for clip in plan["clips"]}
    check(
        shown.intersection(story["steps"])
        and all(models.get(s["step"]) == s["checkpoint_sha256"] for s in plan["sources"].values()),
        "story does not match footage",
    )
    record = {k: report[k] for k in IDENTITY}
    record.update(
        schema="gradlab.story-history.v1",
        id=story_id,
        kind=story["kind"],
        hook=story["hook"],
        steps=story["steps"],
        checkpoints=[models[s] for s in story["steps"] if s in models],
        video_sha256=receipt["sha256"],
        report_sha256=sha(folder / "stories.json"),
    )
    with (folder / "story.json").open("x") as f:
        json.dump(record, f, indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("draft", type=Path)
    p.add_argument("story_id")
    args = p.parse_args()
    remember(args.draft, args.story_id)
