"""Verify every visible NES controller state against recorded source actions."""

import argparse
import csv
import json
import subprocess
from pathlib import Path

from capture import check, digest


def expected_rows(folder, plan, capture):
    traces = {}
    shots = {shot["episode"]: shot for shot in capture["sources"].values()}
    for clip in plan["clips"]:
        key = clip["source"]
        if key not in traces:
            src = plan["sources"][key]
            shot = shots[src["episode"]]
            for field in ("step", "checkpoint_sha256", "video_sha256", "trace_sha256", "origin"):
                check(src[field] == shot[field], f"{key} changed {field}")
            for field in ("trace", "video"):
                check(
                    digest(folder / src[field]) == shot[field + "_sha256"], f"{key} changed {field}"
                )
            with (folder / src["trace"]).open() as stream:
                rows = list(csv.DictReader(stream))
            check(len(rows) == shot["frames"], "trace length mismatch")
            traces[key] = rows
        first, last, n = clip["first"], clip["last"], clip["frames"]
        span = abs(last - first)
        for i in range(n):
            if n == 1:
                offset = 0
            elif n <= span:
                offset = (2 * i * span + n - 1) // (2 * (n - 1))
            else:
                offset = i * (span + 1) // n
            row = traces[key][first + (offset if last >= first else -offset)]
            yield key, row["source_frame"], row["action_id"], row["buttons"]


def verify(folder, capture_path):
    receipt = json.loads((folder / "receipt.json").read_bytes())
    video = folder / "draft.mp4"
    plan_path = folder / "plan.json"
    check(
        receipt["private_draft"]
        and receipt["preview_frame"] is None
        and digest(video) == receipt["sha256"]
        and digest(plan_path) == receipt["plan_sha256"],
        "incomplete or modified draft",
    )
    plan = json.loads(plan_path.read_bytes())
    capture = json.loads(capture_path.read_bytes())
    check(
        plan["theme"] == "smb-nes-v2" and capture["schema"] == "gradlab.fresh-playback.v1",
        "expected NES capture",
    )
    with (folder / "frame-map.csv").open() as stream:
        timeline = list(csv.DictReader(stream))
    check(len(timeline) == int(receipt["info"]["nb_frames"]), "wrong timeline length")
    # Sample the D-pad fills and A/B indicator bars inside the encoded deck.
    probes = {"left": (100, 1566), "right": (316, 1566), "a": (936, 1702), "b": (780, 1702)}
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-nostdin",
        "-threads",
        "2",
        "-i",
        str(video),
        "-vf",
        "crop=1080:180:0:1540,scale=540:90",
        "-pix_fmt",
        "rgb24",
        "-fps_mode",
        "passthrough",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    with subprocess.Popen(command, stdout=subprocess.PIPE) as decoder:
        for i, (mapped, expected) in enumerate(
            zip(timeline, expected_rows(folder, plan, capture), strict=True)
        ):
            check(
                mapped["frame"] == str(i)
                and tuple(mapped[k] for k in ("source", "source_frame", "action_id", "buttons"))
                == expected,
                f"trace mismatch at frame {i}",
            )
            rgb = decoder.stdout.read(540 * 90 * 3)
            check(len(rgb) == 540 * 90 * 3, "missing decoded controller")
            for button, (x, y) in probes.items():
                pos = (540 * ((y - 1540) // 2) + x // 2) * 3
                r, g, b = rgb[pos : pos + 3]
                active = r > 190 and g > 150 and b < 125
                check(
                    active == (button in expected[-1].split()),
                    f"{button} display mismatch at frame {i}",
                )
        check(
            not decoder.stdout.read(1) and decoder.wait() == 0,
            "unexpected extra frame or decoder error",
        )
    return len(timeline)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("draft", type=Path)
    parser.add_argument("capture", type=Path)
    args = parser.parse_args()
    print(verify(args.draft, args.capture), "controller frames verified")
