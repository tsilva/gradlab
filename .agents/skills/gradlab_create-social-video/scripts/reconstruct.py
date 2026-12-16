"""Reconstruct selected cases of a legacy 31-lane stochastic Mario selection panel."""

import argparse
import json
import hashlib
import csv
import importlib.metadata
from pathlib import Path
from dataclasses import replace
from unittest.mock import patch
import torch
import numpy as np
from gradlab import distillation as dist
from gradlab.env import make_eval_vec_env, resolve_env_config
from gradlab.env_metadata import env_config_from_config_dict
from gradlab.policy_bundle import evaluation_contract, load_policy_bundle_from_checkpoint
from gradlab.rom_runtime import bind_rom_path
from gradlab.trusted_inputs import stage_model_input, verify_staged_model
from gradlab.policy_models import load_policy_model
from gradlab.video import SingleEpisodeVideoRecorder

torch.set_num_threads(2)
torch.set_num_interop_threads(1)


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


version = importlib.metadata.version("env-supermariobrosnes-turbo-emu")


# CUDA float exponential kernel uses Philox4x32-10, one thread per tensor element.
def sample_noise(steps, n, seed):
    t = np.arange(steps, dtype=np.uint64).reshape(-1, 1)
    j = np.arange(n, dtype=np.uint64).reshape(1, -1)
    mask = 0xFFFFFFFF
    x, y, z, w = t, 0, j, 0
    k0, k1 = seed, 0
    for _ in range(10):
        a, b = x * 0xD2511F53, z * 0xCD9E8D57
        x, y, z, w = (b >> 32) ^ y ^ k0, b & mask, (a >> 32) ^ w ^ k1, a & mask
        k0, k1 = (k0 + 0x9E3779B9) & mask, (k1 + 0xBB67AE85) & mask
    u = (x.astype(np.float32) + np.float32(0.5)) * np.float32(2**-32)
    return np.maximum(-np.log(u), np.float32(2**-25))


class Movie(SingleEpisodeVideoRecorder):
    def __init__(self, lane, name, work, batch_index):
        self.lane = lane
        super().__init__(work / (name + ".mp4"), episode_id=f"batch-{batch_index}-delay-{lane}")
        self.log = [None]
        self.meta = []

    def _frame(self):
        image = np.ascontiguousarray(self.runtime.provider.render_lane(self.lane))
        assert image.shape == (224, 240, 3) and image.dtype == np.uint8
        return image

    def before_step(self, requested, submitted):
        if not self.complete:
            self.log.append(int(submitted[self.lane]))
            assert int(requested[self.lane]) == self.log[-1]

    def transition(self, infos, p, t, u, r, terminated, truncated, task, forced):
        if self.complete:
            return
        i = self.lane
        if not self.meta:
            print("starting", self.output.name, i)
        self.meta.append(
            {
                k: v[i]
                for k, v in infos.items()
                if not k.startswith("_")
                and isinstance(v, np.ndarray)
                and v.ndim == 1
                and v.size == 31
                and v.dtype.kind in "biuf"
            }
        )
        assert not forced[i]
        self._write_frame()
        self.complete = bool(terminated[i] or truncated[i])


def run(story, step, seed, lane, work):
    links = story["sources"]["steps"][str(step)]
    path = Path(links["model"])
    score = Path(links["score"])
    row = next(r for r in story["eval"] if r["step"] == step)
    assert sha(score) == row["report_sha256"]
    report = read(score)
    assert all(report[k] == story[k] for k in ("run_id", "attempt_id", "level", "deck_sha256"))
    assert row["checkpoint_sha256"] == report["checkpoint_sha256"]
    deck = Path(story["sources"]["deck"])
    ((batch_index, batch),) = [
        (i, b) for i, b in enumerate(read(deck)["batches"]) if b["action_seed"] == seed
    ]
    cases = batch["cases"]
    assert [case["delay"] for case in cases] == list(range(31)) and 0 <= lane < 31
    bundle = load_policy_bundle_from_checkpoint(path)
    assert sha(path) == bundle.checkpoint_sha256 == report["checkpoint_sha256"]
    assert (
        step == report["step"] == bundle.model["checkpoint"]["step"]
        and sha(deck) == report["deck_sha256"]
    )
    meta = bundle.model["provenance"]
    assert meta["attempt_id"] == report["attempt_id"] and meta["wandb_run_id"] == report["run_id"]
    contract = evaluation_contract(bundle.recipe)
    cfg = resolve_env_config(env_config_from_config_dict(contract["environment"]))
    assert (
        cfg.state == story["level"]
        and cfg.frame_skip == 4
        and contract["action_sampling"] == "stochastic"
    )
    # This study used training resets, not the zero-delay acceptance gate.
    playback = bundle.recipe["recipe"]["playback"]["environment"]
    assert playback["max_pool_frames"] is True
    assert playback["env_args"]["noop_reset_max"] == 30
    assert playback["env_args"]["noop_reset_include_zero"] is True
    cfg = replace(
        cfg,
        max_pool_frames=True,
        env_args={**cfg.env_args, "noop_reset_max": 30, "noop_reset_include_zero": True},
    )
    rom = bind_rom_path(
        contract["asset"],
        Path.home() / ".cache/gradlab/roms/sha256" / contract["asset"]["sha256"] / "rom.nes",
    )
    staged = stage_model_input(path, source_identity="local-replay:" + report["run_id"])
    try:
        with verify_staged_model(staged) as approved:
            model = load_policy_model(approved, device="cpu", algorithm_id="ppo")
    finally:
        staged.cleanup()
    model.policy.set_training_mode(False)
    teacher = dist.Teacher(
        cfg.state,
        model,
        cfg,
        rom,
        meta["training_metadata"]["action_contract"],
        contract["watchdog_steps"],
        {},
    )
    name = str(step)
    movie = Movie(lane, name, work, batch_index)
    seeds = [case["reset_seed"] for case in cases]

    def factory(*args, **kwargs):
        env = make_eval_vec_env(*args, **kwargs)
        orig = env.runtime.reset

        def reset(*, seed=None, options_by_lane=None):
            result = orig(seed=seeds, options_by_lane=options_by_lane)
            assert [int(r["noop_reset_count"]) for r in env.runtime.reset_infos] == list(range(31))
            return result

        env.runtime.reset = reset
        movie.runtime = env.runtime
        env.runtime.recording = movie
        return env

    noise = sample_noise(min(4096, teacher.watchdog), 31 * 7, seed).reshape(-1, 31, 7)
    idx = 0

    def sample(probs, count):
        nonlocal idx
        assert probs.shape == (31, 7) and count == 1
        act = np.argmax(probs.numpy() / noise[idx], axis=1)
        idx += 1
        return torch.from_numpy(act[:, None])

    with (
        patch.object(dist, "make_eval_vec_env", factory),
        patch.object(torch, "multinomial", sample),
    ):
        outcomes, _, _ = dist.rollouts(teacher, teacher.distribution, lanes=31, seed=seed)
    assert movie.frames == len(movie.log) and len(outcomes) == len(cases)
    expected = {
        (c["reset_seed"], c["delay"]): c["clear"]
        for c in report["outcomes"]
        if c["action_seed"] == seed
    }
    assert len(expected) == len(cases)
    mismatches = [i for i in range(31) if expected[seeds[i], i] != outcomes[i]]
    print(
        name,
        movie.require_complete(),
        teacher.actions,
        "mismatches",
        mismatches,
        "lane",
        outcomes[lane],
        "end",
        str(movie.meta[-1])[:450],
    )
    assert not mismatches
    labels = [s.replace("_", " ") for s in teacher.actions]
    assert set(labels) == {"noop", "right", "right a", "right b", "right a b", "a", "left"}
    trace = work / (name + ".csv")
    with trace.open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(["source_frame", "seconds", "action_id", "buttons"])
        for i, a in enumerate(movie.log):
            writer.writerow([i, round(i / 30, 6), a, labels[a] if a is not None else "reset"])
    data = dict(
        report_sha256=sha(score),
        origin="reconstructed",
        run_id=report["run_id"],
        attempt_id=report["attempt_id"],
        step=step,
        checkpoint_sha256=sha(path),
        deck_sha256=sha(deck),
        episode=movie.episode_id,
        reset_seed=seeds[lane],
        delay=lane,
        action_seed=seed,
        emulator=version,
        torch=str(torch.__version__),
        clear=bool(outcomes[lane]),
        batch_matched=31,
        video_sha256=sha(movie.output),
        trace_sha256=sha(trace),
        frames=movie.frames,
        clears=report["clears"],
        episodes=report["episodes"],
    )
    (work / (name + ".json")).write_text(json.dumps(data, indent=2))
    (work / (name + "-events.json")).write_text(json.dumps(movie.meta, default=float))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, nargs="+", required=True)
    parser.add_argument("--action-seed", type=int, required=True)
    parser.add_argument("--delay", type=int, required=True)
    args = parser.parse_args()
    if not __debug__ or version != "0.7.4" or not 0 <= args.action_seed < 2**32:
        parser.error("require legacy Mario 0.7.4, Python assertions and a uint32 seed")
    story = read(args.report)
    assert story["schema"] == "gradlab.stories.v1" and len(set(args.steps)) == len(args.steps)
    args.output.mkdir()
    for step in args.steps:
        run(story, step, args.action_seed, args.delay, args.output)
