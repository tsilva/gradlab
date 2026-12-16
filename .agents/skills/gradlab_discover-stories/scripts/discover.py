"""Find editorial leads in a closed GradLab snapshot and/or comparable saved evaluations."""

import argparse
import hashlib
import itertools
import json
import math
import re
import sqlite3
import statistics
from pathlib import Path

METRIC = "train/success/min"
KEYS = ("action_seed", "reset_seed", "delay")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def integer(n):
    return type(n) is int and n >= 0


def digest(s):
    check(isinstance(s, str) and re.fullmatch("[0-9a-f]{64}", s), "invalid SHA-256")
    return s


def identity(a, level):
    ids = (a["run_id"], a["attempt_id"], a[level])
    check(all(isinstance(x, str) and x.strip() for x in ids), "missing identity")
    return ids


def evaluations(paths):
    files = set()
    for path in paths:
        cohort = list(path.rglob("*-evaluation.json")) if path.is_dir() else [path]
        check(cohort, f"no evaluation reports found in {path}")
        files.update(p.resolve() for p in cohort)
    panel = None
    scores = {}
    for path in sorted(files):
        raw = path.read_bytes()
        a = json.loads(raw)
        step = a["step"]
        check(integer(step) and step not in scores, "invalid or duplicate checkpoint step")
        cases = {}
        for o in a["outcomes"]:
            case = tuple(o[k] for k in KEYS)
            check(
                all(map(integer, case)) and case not in cases and type(o["clear"]) is bool,
                "invalid or duplicate case",
            )
            cases[case] = o["clear"]
        check(
            cases
            and integer(a["episodes"])
            and integer(a["clears"])
            and len(cases) == a["episodes"]
            and sum(cases.values()) == a["clears"],
            "inconsistent outcome totals",
        )
        signature = (identity(a, "level"), digest(a["deck_sha256"]), set(cases))
        check(panel is None or signature == panel, "mixed run, attempt, level, deck or case keys")
        panel = signature
        scores[step] = dict(
            step=step,
            checkpoint_sha256=digest(a["checkpoint_sha256"]),
            report_sha256=hashlib.sha256(raw).hexdigest(),
            clears=a["clears"],
            episodes=len(cases),
            cases=cases,
        )
    return panel, [scores[k] for k in sorted(scores)]


def training(root, expected, scores, width):
    local = json.loads((root / "local-run.json").read_bytes())
    ids = identity(local, "goal_id")
    check(expected in (None, ids), "wrong snapshot identity")
    check(
        local["status"] == "complete_local" and integer(local["final_step"]),
        "require a completed local snapshot",
    )
    models = {}
    for p in [*root.glob("checkpoints/*.model.json"), *root.glob("final_model.model.json")]:
        side = json.loads(p.read_bytes())
        meta = side["provenance"]
        check(
            (meta["wandb_run_id"], meta["attempt_id"], meta["goal_slug"]) == ids,
            "wrong sidecar identity",
        )
        ck = side["checkpoint"]
        check(
            integer(ck["step"])
            and ck["step"] <= local["final_step"]
            and models.get(ck["step"], ck["sha256"]) == ck["sha256"],
            "invalid or conflicting sidecar",
        )
        models[ck["step"]] = digest(ck["sha256"])
    for row in scores:
        check(row["step"] <= local["final_step"], "evaluation beyond snapshot")
        row["sidecar_matched"] = row["step"] in models
        if row["sidecar_matched"]:
            check(models[row["step"]] == row["checkpoint_sha256"], "checkpoint mismatch")
    db = root / "gradlab.sqlite"
    for suffix in ("-wal", "-journal"):
        extra = Path(str(db) + suffix)
        check(not extra.exists() or not extra.stat().st_size, "use a closed, consolidated snapshot")
    conn = sqlite3.connect(db.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    windows = {}
    prev = -1
    try:
        for step, payload in conn.execute(
            "SELECT step,payload_json FROM metric_frames WHERE source='train' ORDER BY id"
        ):
            data = json.loads(payload)
            if METRIC not in data:
                continue
            value = data[METRIC]
            check(
                integer(step) and prev < step <= local["final_step"],
                "invalid, repeated or reversed train step",
            )
            check(
                type(value) in (float, int) and math.isfinite(value) and 0 <= value <= 1,
                "invalid success fraction",
            )
            prev = step
            windows.setdefault(step // width, []).append((step, value))
    finally:
        conn.close()
    bins = [
        dict(
            window=i,
            start=values[0][0],
            step=values[-1][0],
            samples=len(values),
            fraction=statistics.median(v for _, v in values),
        )
        for i, values in windows.items()
    ]
    return ids, dict(
        metric=METRIC,
        window_steps=width,
        medians=bins,
        checkpoints=[dict(step=s, checkpoint_sha256=models[s]) for s in sorted(models)],
    )


def discover(run=None, scores=(), width=1000000):
    check(
        integer(width) and width > 0 and (run or scores),
        "provide --run and/or --scores and positive window",
    )
    panel, rows = evaluations(scores)
    ids = panel[0] if panel else None
    train = None
    if run:
        ids, train = training(run, ids, rows, width)
    leads = []

    def add(kind, track, points, hook, priority, **evidence):
        steps = [p["step"] for p in points]
        leads.append(
            dict(
                id=f"{track}-{kind}-" + "-".join(map(str, steps)),
                kind=kind,
                track=track,
                steps=steps,
                hook=hook,
                priority=priority,
                evidence=evidence,
                footage="unverified",
            )
        )

    def scan(points, track):
        def rate(p):
            return p["fraction"] if track == "train" else p["clears"] / p["episodes"]

        for i, b in enumerate(points[1:], 1):
            a = points[i - 1]
            diff = round(rate(b) - rate(a), 8)
            if abs(diff) >= 0.1:
                add(
                    "gain" if diff > 0 else "drop",
                    track,
                    [a, b],
                    "What changed between these two checkpoints?"
                    if track == "eval"
                    else "Where did training success shift?",
                    2,
                    change_pp=round(100 * diff, 2),
                )
            if diff <= -0.1:
                for c in points[i + 1 :]:
                    if rate(c) >= rate(a) - 0.02:
                        add(
                            "recovery",
                            track,
                            [a, b, c],
                            "How long did it take to get back?",
                            4,
                            drop_pp=round(-100 * diff, 2),
                        )
                        break
            if i >= 2:
                window = points[i - 2 : i + 1]
                levels = list(map(rate, window))
                if max(levels) - min(levels) <= 0.03000001 and max(levels) < 0.95:
                    later = next(
                        (x for x in points[i + 1 :] if rate(x) - max(levels) >= 0.10 - 1e-8), None
                    )
                    if later or i == len(points) - 1:
                        add(
                            "plateau-gain" if later else "plateau",
                            track,
                            [*window, *([later] if later else [])],
                            "Did progress flatten out here?",
                            3 if later else 1,
                            spread_pp=round(100 * (max(levels) - min(levels)), 2),
                        )

    if train:
        segment = []
        for p in train["medians"]:
            if p["samples"] < 5 or (segment and p["window"] != segment[-1]["window"] + 1):
                scan(segment, "train")
                segment = []
            if p["samples"] >= 5:
                segment.append(p)
        scan(segment, "train")
    scan(rows, "eval")
    for a, b, c in zip(rows, rows[1:], rows[2:]):
        wins = [{k for k, v in row["cases"].items() if v} for row in (a, b, c)]
        lost = wins[0] - wins[1]
        gained = wins[1] - wins[0]
        regained = lost & wins[2]
        if regained and len(lost) >= max(2, math.ceil(a["episodes"] * 0.03)):
            add(
                "case-recovery",
                "eval",
                [a, b, c],
                "Which starts were cleared, missed, then cleared again?",
                5,
                lost=len(lost),
                gained=len(gained),
                regained=len(regained),
                example=dict(zip(KEYS, min(regained))),
            )
    if len(rows) >= 3 and rows[-1]["clears"] - rows[0]["clears"] >= 0.1 * rows[0]["episodes"]:
        add(
            "progress",
            "eval",
            rows,
            "How much better did this run get?",
            4,
            first=rows[0]["clears"],
            last=rows[-1]["clears"],
            episodes=rows[0]["episodes"],
        )
    if rows:
        first_win = {}
        for row in rows:
            for case, won in row["cases"].items():
                if won:
                    first_win.setdefault(case, row["step"])
        best = max(rows, key=lambda row: row["clears"])
        final = rows[-1]
        if len(first_win) > best["clears"]:
            misses = sorted(
                (step, case) for case, step in first_win.items() if not final["cases"][case]
            )
            # A bit represents one identical case, independent of report order.
            masks = [
                (r["step"], int("".join("1" if r["cases"][k] else "0" for k in first_win), 2))
                for r in rows
            ]
            full_pairs = []
            n_full = 0
            for (a, left), (b, right) in itertools.combinations(masks, 2):
                if (left | right).bit_count() == final["episodes"]:
                    n_full += 1
                    if len(full_pairs) < 5:
                        full_pairs.append([a, b])
            add(
                "coverage-gap",
                "eval",
                rows,
                "Which starts did earlier checkpoints clear that the last one missed?",
                6 if len(first_win) == final["episodes"] else 3,
                union=len(first_win),
                episodes=final["episodes"],
                best=best["clears"],
                best_step=best["step"],
                final=final["clears"],
                prior_wins_missed_at_final=len(misses),
                pairs_checked=math.comb(len(rows), 2),
                full_pair_count=n_full,
                full_pair_examples=full_pairs,
                examples=[
                    dict(zip(KEYS, case), cleared_at=step, missed_at=final["step"])
                    for step, case in misses[:5]
                ],
            )
    for row in rows:
        del row["cases"]
    leads.sort(key=lambda x: (x["track"] == "eval", x["priority"], x["steps"][-1]), reverse=True)
    shortlist = {}
    for lead in leads:
        shortlist.setdefault(lead["kind"], lead["id"])
        if len(shortlist) == 3:
            break
    return dict(
        schema="gradlab.stories.v1",
        run_id=ids[0],
        attempt_id=ids[1],
        level=ids[2],
        deck_sha256=panel[1] if panel else None,
        eval=rows,
        training=train,
        shortlist=list(shortlist.values()),
        stories=leads,
        limits=[
            "Descriptive leads only. Check protocol and footage before use.",
            "Training windows overlap in underlying episodes. Never use as evaluation.",
            "Matched cases illustrate behavior. They do not establish cause or generalization.",
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, action="append", default=[])
    parser.add_argument("--run", type=Path)
    parser.add_argument("--window", type=int, default=1000000)
    args = parser.parse_args()
    try:
        print(json.dumps(discover(args.run, args.scores, args.window), indent=2, allow_nan=False))
    except (ValueError, TypeError, KeyError, OSError, sqlite3.Error) as exc:
        parser.error(str(exc))
