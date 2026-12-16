"""Stage or verify one matched evaluation cohort in a private Run archive staging copy."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from discover import check, digest, evaluations


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def validate_deck(path, panel):
    check(sha(path) == panel[1], "deck digest mismatch")
    keys = [
        (b["action_seed"], c["reset_seed"], c["delay"])
        for b in read(path)["batches"]
        for c in b["cases"]
    ]
    check(len(keys) == len(panel[2]) and set(keys) == panel[2], "deck cases differ from reports")


def model_files(snapshot):
    models = {}
    for path in [
        *snapshot.glob("checkpoints/*.zip"),
        *snapshot.glob("final_model.zip"),
        *snapshot.glob("checkpoints/*/model.zip"),
    ]:
        side = read(
            path.with_suffix(".model.json")
            if path.name != "model.zip"
            else path.with_name("model.json")
        )
        ck = side["checkpoint"]
        check(sha(path) == digest(ck["sha256"]), "model bytes differ from sidecar")
        check(
            ck["step"] not in models or models[ck["step"]][0] == ck["sha256"],
            "conflicting checkpoint",
        )
        models[ck["step"]] = (ck["sha256"], path.resolve(), side["provenance"])
    return models


def validate(snapshot, reports, deck):
    panel, rows = evaluations(reports)
    check(panel, "no evaluations")
    validate_deck(deck, panel)
    models = model_files(snapshot)
    for row in rows:
        step = row["step"]
        check(step in models, "missing evaluated model")
        fingerprint, _, meta = models[step]
        check(
            fingerprint == row["checkpoint_sha256"]
            and (meta["wandb_run_id"], meta["attempt_id"], meta["goal_slug"]) == panel[0],
            "evaluation identity or model mismatch",
        )
    return dict(
        zip(("run_id", "attempt_id", "level"), panel[0]),
        deck_sha256=panel[1],
        scores=[
            {key: row[key] for key in ("step", "checkpoint_sha256", "report_sha256")}
            for row in rows
        ],
    )


def inventory(root):
    result = {}
    for path in sorted(root.rglob("*")):
        check(not path.is_symlink(), "unexpected link in evidence")
        if path.is_file() and path != root / "manifest.json":
            result[str(path.relative_to(root))] = sha(path)
    return result


def verify(snapshot, root):
    manifest = read(root / "manifest.json")
    check(
        manifest["schema"] == "gradlab.eval-evidence.v1" and manifest["members"] == inventory(root),
        "changed evidence inventory",
    )
    check((root / "protocol").is_file() and (root / "protocol").stat().st_size, "missing protocol")
    cohort = validate(snapshot, list(root.glob("*-evaluation.json")), root / "ordered-deck.json")
    check(cohort == manifest["cohort"] and root.name == cohort["deck_sha256"], "wrong cohort")
    return manifest


def stage(snapshot, scores, deck, protocol, artifacts):
    check(
        (snapshot / "public_index.json").is_file() and not (snapshot / "local-run.json").exists(),
        "use a disposable archive staging snapshot only",
    )
    reports = sorted(
        {
            p
            for item in scores
            for p in (item.rglob("*-evaluation.json") if item.is_dir() else [item])
        }
    )
    cohort = validate(snapshot, reports, deck)
    check(read(snapshot / "public_index.json")["run_id"] == cohort["run_id"], "wrong archive Run")
    parent = snapshot / "evaluation-evidence"
    target = parent / cohort["deck_sha256"]
    check(not target.exists(), "cohort already staged")
    parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=parent) as tmp:
        folder = Path(tmp) / target.name
        folder.mkdir()
        sources = {"ordered-deck.json": deck, "protocol": protocol}
        for path in reports:
            sources[f"{read(path)['step']}-evaluation.json"] = path
        for path in artifacts:
            name = "artifacts/" + path.name
            check(name not in sources, "duplicate artifact name")
            sources[name] = path
        for name, path in sources.items():
            check(path.is_file() and not path.is_symlink(), "provide regular files only")
            dest = folder / name
            dest.parent.mkdir(exist_ok=True)
            shutil.copyfile(path, dest)
            check(sha(dest) == sha(path), "copy differs from source")
        manifest = dict(schema="gradlab.eval-evidence.v1", cohort=cohort, members=inventory(folder))
        (folder / "manifest.json").write_text(json.dumps(manifest, indent=2))
        verify(snapshot, folder)
        folder.rename(target)
    return target


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--scores", type=Path, action="append")
    p.add_argument("--deck", type=Path)
    p.add_argument("--protocol", type=Path)
    p.add_argument("--artifact", type=Path, action="append", default=[])
    args = p.parse_args()
    if args.verify:
        folders = sorted((args.snapshot / "evaluation-evidence").glob("?" * 64))
        check(folders, "no staged cohorts")
        for folder in folders:
            print(json.dumps(verify(args.snapshot, folder)))
    elif args.scores and args.deck and args.protocol:
        print(stage(args.snapshot, args.scores, args.deck, args.protocol, args.artifact))
    else:
        p.error("provide --scores, --deck and --protocol or use --verify")
