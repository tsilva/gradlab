"""Record private, stochastic Mario playbacks from verified HF checkpoint bundles."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

LANES = 31


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)


def choose(cases):
    """Favor distinct misses with later clears on exactly the same random stream."""
    wins = [c for c in cases if c["clear"]]
    misses = [c for c in cases if not c["clear"]]
    paired = {c["start"]: c for c in wins}

    def rank(c):
        return (paired.get(c["start"], {}).get("step", 0) > c["step"], c["frames"])

    picks = []
    for c in sorted(misses, key=rank, reverse=True):
        if len(picks) >= 3:
            break
        if not any(p["start"] == c["start"] for p in picks):
            picks.append(c)
    for c in picks.copy():
        other = paired.get(c["start"])
        if other and other["step"] > c["step"]:
            picks.append(other)
    if wins and not any(p["clear"] for p in picks):
        picks.append(wins[-1])
    return picks


class Capture:
    """Observe first episodes only. Stream pixels only on the selected second pass."""

    def __init__(self, runtime, movies):
        self.runtime = runtime
        self.movies = movies
        self.actions = [bytearray() for _ in range(LANES)]
        self.done = set()
        for movie in movies:
            movie.runtime = runtime

    def reset(self, mask, *, after_step=False):
        if after_step:
            return
        self.seeds = list(map(int, self.runtime.episode_seeds))
        self.delays = [int(info["noop_reset_count"]) for info in self.runtime.reset_infos]
        for movie in self.movies:
            movie.reset(mask)

    def before_step(self, requested, submitted):
        for i in range(LANES):
            if i not in self.done:
                check(int(requested[i]) == int(submitted[i]), "unexpected action override")
                self.actions[i].append(int(submitted[i]))
        for movie in self.movies:
            movie.before_step(requested, submitted)

    def transition(self, infos, p, t, u, r, terminated, truncated, task, forced):
        for i in range(LANES):
            if i not in self.done and (terminated[i] or truncated[i]):
                check(not forced[i], "interrupted playback")
                self.done.add(i)
        for movie in self.movies:
            movie.transition(infos, p, t, u, r, terminated, truncated, task, forced)

    def close(self):
        for movie in self.movies:
            movie.close()


def play(teacher, step, seed, movies=()):
    from gradlab import distillation as dist
    from gradlab.env import make_eval_vec_env

    def factory(*args, **kwargs):
        nonlocal capture
        env = make_eval_vec_env(*args, **kwargs)
        capture = Capture(env.runtime, movies)
        env.runtime.recording = capture
        return env

    capture = None
    with patch.object(dist, "make_eval_vec_env", factory):
        results, _, _ = dist.rollouts(teacher, teacher.distribution, lanes=LANES, seed=seed)
    check(len(capture.done) == LANES, "missing episode boundary")
    return [
        dict(
            step=step,
            seed=seed,
            lane=i,
            reset_seed=capture.seeds[i],
            delay=capture.delays[i],
            start=f"{seed}-{i}-{capture.seeds[i]}-{capture.delays[i]}",
            clear=bool(results[i]),
            frames=len(actions) + 1,
            actions_sha256=hashlib.sha256(actions).hexdigest(),
        )
        for i, actions in enumerate(capture.actions)
    ]


def load(path, pin, version):
    from gradlab import distillation as dist
    from gradlab.env import resolve_env_config
    from gradlab.env_metadata import env_config_from_config_dict
    from gradlab.policy_bundle import load_policy_bundle_from_checkpoint, playback_contract
    from gradlab.rom_runtime import bind_rom_path

    bundle = load_policy_bundle_from_checkpoint(path)
    meta = bundle.model["provenance"]
    check(
        (meta["wandb_run_id"], meta["attempt_id"], meta["goal_slug"])
        == (pin["run_id"], pin["attempt_id"], pin["level"]),
        "wrong run, attempt or level",
    )
    check(
        meta["training_metadata"]["versions"]["supermariobrosnes_turbo"] == version,
        "use the checkpoint's recorded Mario emulator version",
    )
    contract = playback_contract(bundle.recipe)
    asset = contract["asset"]
    rom = bind_rom_path(
        asset, Path.home() / ".cache/gradlab/roms/sha256" / asset["sha256"] / "rom.nes"
    )
    cfg = resolve_env_config(env_config_from_config_dict(contract["environment"]))
    check(
        cfg.game == "SuperMarioBros-Nes-v0"
        and cfg.state == pin["level"]
        and cfg.frame_skip == 4
        and cfg.sticky_action_prob == 0,
        "unsupported playback contract",
    )
    archive = pin.get("archive_url") if path.parent.parent.name == "checkpoints" else None
    identity = dict(
        ref=archive or pin["row"]["model_url"],
        revision=archive.split("/blob/")[1].split("/")[0]
        if archive
        else pin["row"]["model_revision"],
        checkpoint_sha256=digest(path),
        recipe_sha256=bundle.recipe_sha256,
    )
    teacher = dist.load_teacher(
        pin["level"], identity, path.parent, device="cpu", game=cfg.game, rom_binding=rom
    )
    teacher.config = cfg
    return teacher, dict(
        step=bundle.model["checkpoint"]["step"],
        checkpoint_sha256=identity["checkpoint_sha256"],
        recipe_sha256=identity["recipe_sha256"],
        rom_sha256=asset["sha256"],
        environment=contract["policy_environment_hash"],
        emulator=version,
    )


def save(movie, case, teacher, info, folder):
    movie.require_complete()
    check(
        movie.frames == len(movie.log) == case["frames"]
        and hashlib.sha256(bytes(movie.log[1:])).hexdigest() == case["actions_sha256"],
        "recording differs from selected actions",
    )
    labels = [a.replace("_", " ") for a in teacher.actions]
    check(
        set(labels) == {"noop", "right", "right a", "right b", "right a b", "a", "left"},
        "unsupported controller",
    )
    trace = movie.output.with_suffix(".csv")
    with trace.open("x") as stream:
        writer = csv.writer(stream)
        writer.writerow(["source_frame", "seconds", "action_id", "buttons"])
        for i, action in enumerate(movie.log):
            writer.writerow(
                [i, round(i / 30, 6), action, "reset" if action is None else labels[action]]
            )
    name = movie.output.stem
    events = folder / (name + "-events.json")
    write(events, [{key: value.item() for key, value in row.items()} for row in movie.meta])
    source = dict(
        **case,
        **{k: v for k, v in info.items() if k != "step"},
        origin="recorded",
        episode=name,
        video=movie.output.name,
        trace=trace.name,
        video_sha256=digest(movie.output),
        trace_sha256=digest(trace),
        events=events.name,
        events_sha256=digest(events),
    )
    write(folder / (name + ".json"), source)
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pin", type=Path)
    parser.add_argument(
        "root", type=Path, help="verified archive's gradlab directory or pinned bundle"
    )
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, nargs="+")
    parser.add_argument("--seed", type=int, default=705101)
    parser.add_argument("--batches", type=int, choices=range(1, 11), default=6)
    args = parser.parse_args()
    check(__debug__, "enable Python assertions")
    from reconstruct import Movie, version, torch
    from gradlab.seeds import validate_eval_seed

    pin = json.loads(args.pin.read_bytes())
    published = int(pin["row"]["training_steps"])
    paths = {}
    files = (
        [args.root / "model.zip"]
        if (args.root / "model.zip").is_file()
        else args.root.glob("checkpoints/*/model.zip")
    )
    for path in files:
        side = json.loads(path.with_name("model.json").read_bytes())
        ck = side["checkpoint"]
        check(
            ck["step"] not in paths and digest(path) == ck["sha256"],
            "duplicate step or wrong bytes",
        )
        paths[ck["step"]] = path
    check(
        published in paths and digest(paths[published]) == pin["row"]["checkpoint_sha256"],
        "dashboard weights missing or mismatched",
    )
    available = sorted(s for s in paths if s <= published)
    steps = args.steps or sorted({available[0], available[len(available) // 2], published})
    check(steps == sorted(set(steps)) and set(steps) <= set(paths), "choose unique ordered steps")
    validate_eval_seed(args.seed)
    validate_eval_seed(args.seed + args.batches * LANES - 1)
    args.output.mkdir(mode=0o700)
    teachers, info = {}, {}
    for step in steps:
        teachers[step], info[step] = load(paths[step], pin, version)
        check(info[step]["step"] == step, "changed checkpoint step")
    check(
        len({(v["environment"], v["rom_sha256"]) for v in info.values()}) == 1,
        "incompatible starts or environments",
    )
    check(len({v["checkpoint_sha256"] for v in info.values()}) == len(steps), "reused weights")
    cases = []
    for batch in range(args.batches):
        seed = args.seed + batch * LANES
        rows = [play(teachers[s], s, seed) for s in steps]
        check(
            all([c["start"] for c in r] == [c["start"] for c in rows[0]] for r in rows),
            "unmatched reset conditions",
        )
        cases.extend(c for row in rows for c in row)
        picks = choose(cases)
        print(
            "batch",
            batch + 1,
            "selected",
            [(c["step"], c["lane"], c["clear"]) for c in picks],
            flush=True,
        )
        if sum(not c["clear"] for c in picks) >= 2 and any(c["clear"] for c in picks):
            break
    sources = {}
    for step, seed in sorted({(c["step"], c["seed"]) for c in picks}):
        selected = [c for c in picks if (c["step"], c["seed"]) == (step, seed)]
        movies = [
            Movie(c["lane"], f"s{step}-b{seed}-l{c['lane']}", args.output, seed) for c in selected
        ]
        replay = play(teachers[step], step, seed, movies)
        check(
            replay == [c for c in cases if (c["step"], c["seed"]) == (step, seed)],
            "second pass changed starts, inputs or outcomes",
        )
        for movie, case in zip(movies, selected, strict=True):
            sources[movie.output.stem] = save(movie, case, teachers[step], info[step], args.output)
    write(
        args.output / "capture.json",
        dict(
            schema="gradlab.fresh-playback.v1",
            pin=pin,
            purpose="editorial playback",
            torch=str(torch.__version__),
            lanes=LANES,
            sampling="stochastic",
            checkpoints=info,
            cases=cases,
            sources=sources,
        ),
    )


if __name__ == "__main__":
    main()
