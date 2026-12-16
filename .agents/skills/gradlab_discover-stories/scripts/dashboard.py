"""Resolve a public Mario dashboard row, then verify private, local evidence."""

import argparse
import csv
import hashlib
import io
import json
import os
import re
from pathlib import Path
from urllib.request import urlopen

from discover import check, digest, discover, evaluations
from evidence import model_files, read, sha, validate_deck, verify

SPACE = "https://huggingface.co/spaces/tsilva/SuperMarioBros-Nes-v0_Dashboard"
CSV = "https://tsilva-supermariobros-nes-v0-dashboard.static.hf.space/results.csv"
IDENTITY = ("run_id", "attempt_id", "level", "deck_sha256")


def fetch(url):
    with urlopen(url, timeout=30) as response:
        raw = response.read(4000001)
    check(len(raw) <= 4000000, "unexpected dashboard response size")
    return raw.decode("utf-8-sig")


def archive_link(card, run):
    """Accept the per-run or shared Mario dataset, pinned to this exact Run."""
    links = set(
        re.findall(
            r"https://huggingface\.co/datasets/tsilva/gradlab-(?:run-|supermario-run-archives)"
            r"[^\s)<>`]+",
            card,
        )
    )
    check(len(links) <= 1, "multiple archive revisions")
    if not links:
        return None
    link = links.pop()
    check(
        re.fullmatch(
            rf"https://huggingface\.co/datasets/tsilva/gradlab-(?:run-{run[8:]}|supermario-run-archives)"
            rf"/blob/[a-f0-9]{{40}}/{run}\.tar\.zst",
            link,
        ),
        "invalid archive revision, dataset or Run",
    )
    return link


def resolve(space, level, get=fetch):
    check(
        space.rstrip("/") == SPACE and re.fullmatch(r"[1-8]-[1-4]", level),
        "unsupported Space or level",
    )
    data = get(CSV)
    rows = [r for r in csv.DictReader(io.StringIO(data)) if r["level"] == level]
    check(len(rows) == 1, "missing or duplicate level")
    row = rows[0]
    rev = row["model_revision"]
    repo = f"https://huggingface.co/tsilva/SuperMarioBros-Nes-v0_Level{level}"
    check(
        re.fullmatch("[a-f0-9]{40}", rev)
        and row["model_url"] == f"{repo}/tree/{rev}"
        and row["model_card_url"] == f"{repo}/blob/{rev}/README.md"
        and row["replay_url"] == f"{repo}/resolve/{rev}/replay.mp4",
        "unbound dashboard revision",
    )
    card = get(f"{repo}/raw/{rev}/README.md")
    matches = set(re.findall(r"Run `(gradlab-[0-9a-f]{32})`, Attempt `(attempt-[0-9a-f]+)`", card))
    check(
        len(matches) == 1 and f"checkpoint SHA-256 is `{digest(row['checkpoint_sha256'])}`" in card,
        "ambiguous or mismatched model card",
    )
    run, attempt = matches.pop()
    return dict(
        space=SPACE,
        row=row,
        run_id=run,
        attempt_id=attempt,
        level="Level" + level,
        archive_url=archive_link(card, run),
        csv_sha256=hashlib.sha256(data.encode()).hexdigest(),
        card_sha256=hashlib.sha256(card.encode()).hexdigest(),
    )


def inventory(root):
    for base, dirs, files in os.walk(root):
        dirs[:] = sorted(
            d for d in dirs if d not in {".git", "node_modules", ".venv", "__pycache__"}
        )
        for name in sorted(files):
            if name in {"local-run.json", "story.json"} or name.endswith(
                ("-deck.json", "-evaluation.json")
            ):
                yield Path(base) / name


def shortlist(report, histories):
    used = set()
    previous = []
    for path in histories:
        item = read(path)
        if item.get("schema") == "gradlab.story-history.v1" and all(
            item[k] == report[k] for k in IDENTITY
        ):
            used.add(item["id"])
            previous.append({k: item.get(k) for k in ("id", "kind", "hook", "video_sha256")})
    report["previously_used"] = sorted(used)
    report["prior_drafts"] = previous
    fresh = {}
    for lead in report["stories"]:
        if lead["id"] not in used:
            fresh.setdefault(lead["kind"], lead["id"])
    report["shortlist"] = list(fresh.values())[:3]


def link(pin, root, snapshot=None, scores=None, deck=None):
    files = list(inventory(root))
    local = []
    reports = {}
    row = pin["row"]
    ids = tuple(pin[k] for k in IDENTITY[:3])
    if snapshot is None:
        for path in files:
            if path.name == "local-run.json":
                obj = read(path)
                if (
                    obj.get("run_id"),
                    obj.get("attempt_id"),
                    obj.get("goal_id"),
                ) == ids and obj.get("status") == "complete_local":
                    local.append(path.parent)
        check(len(local) == 1, "need one closed --snapshot or verified --archive")
        snapshot = local[0]
    archived = list(inventory(snapshot / "evaluation-evidence"))
    sources = list(inventory(scores)) if scores else archived or files
    for path in sources:
        if path.name.endswith("-evaluation.json"):
            obj = read(path)
            if tuple(obj.get(k) for k in IDENTITY[:3]) == ids:
                reports.setdefault(obj["deck_sha256"], []).append((path, obj))

    def anchor(a):
        return all(
            str(a[k]) == row[v]
            for k, v in (
                ("checkpoint_sha256", "checkpoint_sha256"),
                ("step", "training_steps"),
                ("clears", "total_clears"),
                ("episodes", "total_episodes"),
            )
        )

    groups = [g for g in reports.values() if any(anchor(a) for _, a in g)]
    check(len(groups) == 1, "need one --scores cohort matching published hash, step and totals")
    selected = {}
    for path, obj in groups[0]:
        step = obj["step"]
        if step in selected:
            old = read(selected[step])
            check(
                all(
                    old[k] == obj[k]
                    for k in ("checkpoint_sha256", "clears", "episodes", "outcomes")
                ),
                "conflicting duplicate report",
            )
        else:
            selected[step] = path
    closed = (snapshot / "local-run.json").is_file()
    report = discover(snapshot if closed else None, selected.values())
    panel, _ = evaluations(selected.values())
    if not deck:
        deck = next(
            (p for p in sources + files if p.name.endswith("-deck.json") and sha(p) == panel[1]),
            None,
        )
    check(deck, "missing ordered --deck")
    validate_deck(deck, panel)
    cohort = snapshot / "evaluation-evidence" / panel[1]
    if cohort.exists():
        verify(snapshot, cohort)
    models = model_files(snapshot)
    links = {}
    for score in report["eval"]:
        step = score["step"]
        check(step in models, "missing evaluated weights")
        fingerprint, path, meta = models[step]
        check(
            fingerprint == score["checkpoint_sha256"]
            and (meta["wandb_run_id"], meta["attempt_id"], meta["goal_slug"]) == ids,
            "model provenance mismatch",
        )
        links[str(step)] = dict(model=str(path), score=str(selected[step].resolve()))
    report["sources"] = dict(
        pin=pin,
        evidence_manifest=str((cohort / "manifest.json").resolve()) if cohort.exists() else None,
        snapshot=str(snapshot.resolve()),
        deck=str(deck.resolve()),
        steps=links,
        unevaluated_steps=sorted(set(models) - set(selected)),
    )
    shortlist(report, [p for p in files if p.name == "story.json"])
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("space")
    p.add_argument("level")
    p.add_argument("--root", type=Path, default=Path(".internal/evidence"))
    p.add_argument("--scores", type=Path)
    p.add_argument("--deck", type=Path)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--snapshot", type=Path)
    group.add_argument("--archive", type=Path)
    p.add_argument("--archive-sha256")
    p.add_argument("--restore", type=Path)
    p.add_argument("--pin-only", action="store_true")
    args = p.parse_args()
    pin = resolve(args.space, args.level)
    if args.pin_only:
        print(json.dumps(pin, indent=2))
    else:
        if args.archive:
            from gradlab.run_archive import unpack_archive

            check(
                pin["archive_url"]
                and args.restore
                and not args.restore.exists()
                and sha(args.archive) == digest(args.archive_sha256),
                "need a pinned local archive SHA and new --restore path",
            )
            manifest = unpack_archive(args.archive, args.restore)
            check(manifest["run_id"] == pin["run_id"], "wrong archived Run")
            args.snapshot = args.restore / "gradlab"
            pin["archive_sha256"] = args.archive_sha256
        print(
            json.dumps(
                link(pin, args.root, args.snapshot, args.scores, args.deck),
                indent=2,
                allow_nan=False,
            )
        )
