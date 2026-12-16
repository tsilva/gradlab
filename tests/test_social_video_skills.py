"""Private editing workflows run on small synthetic inputs, without training or publication."""

import csv
import hashlib
import json
import runpy
import shutil
import sqlite3
import subprocess
from pathlib import Path

import pytest

SKILLS = Path(__file__).resolve().parents[1] / ".agents/skills"
discover = runpy.run_path(str(SKILLS / "gradlab_discover-stories/scripts/discover.py"))["discover"]
RENDER = SKILLS / "gradlab_create-social-video/scripts/render.cjs"
ID = dict(run_id="run", attempt_id="attempt")


def test_default_narrator_and_explicit_voice():
    pytest.importorskip("scipy")
    import numpy as np

    narrate = runpy.run_path(str(RENDER.with_name("narrate.py")))["narrate"]
    calls = []

    class Speech:
        def create(self, text, voice, lang, speed):
            calls.append((voice, lang, speed))
            return np.sin(np.arange(4800) * 0.1), 24000

    cue = dict(start=0.1, end=0.9, text="Watch the jump.")
    voice, gain, events, captions = narrate(Speech(), [cue], 1)
    assert calls == [("am_michael", "en-us", 1.0)]
    assert len(voice) == 48000 and gain.min() < 0.6
    assert 0.1 <= events[0]["actual_start"] < events[0]["actual_end"] <= 0.9
    assert cue["text"] in captions
    narrate(Speech(), [cue], 1, voice="bm_george", lang="en-gb")
    assert calls[-1] == ("bm_george", "en-gb", 1.0)
    with pytest.raises(ValueError, match="Shorten"):
        narrate(Speech(), [dict(cue, end=0.15)], 1)
    assert max(speed for _, _, speed in calls) == 1.13


def score(folder, step, clears, **overrides):
    cases = [dict(action_seed=1, reset_seed=i, delay=i, clear=i < clears) for i in range(10)]
    data = dict(
        **ID,
        level="test",
        step=step,
        deck_sha256="a" * 64,
        checkpoint_sha256=f"{step:064x}",
        episodes=10,
        clears=clears,
        outcomes=cases if step % 2 else cases[::-1],
    )
    path = folder / f"{step}-evaluation.json"
    path.write_text(json.dumps(data | overrides))
    return path


def test_matched_cases_and_plateau(tmp_path):
    for i, c in enumerate([2, 2, 2, 9, 5, 8], 1):
        score(tmp_path, i, c)
    report = discover(scores=[tmp_path])
    kinds = {s["kind"]: s for s in report["stories"]}
    assert len(report["shortlist"]) == 3
    assert report["shortlist"][0] == kinds["case-recovery"]["id"]
    assert kinds["plateau-gain"]["steps"] == [1, 2, 3, 4]
    assert kinds["case-recovery"]["evidence"]["regained"] == 3
    assert kinds["case-recovery"]["evidence"]["example"]["delay"] == 5
    assert "recovery" not in kinds
    assert "progress" in kinds
    score(tmp_path, 6, 9)
    assert any(s["kind"] == "recovery" for s in discover(scores=[tmp_path])["stories"])


@pytest.mark.parametrize(
    "override",
    [
        {"run_id": "other"},
        {"attempt_id": "other"},
        {"deck_sha256": "b" * 64},
        {"episodes": 3},
        {"level": "other"},
    ],
)
def test_reject_incomparable_panels(tmp_path, override):
    score(tmp_path, 1, 1)
    score(tmp_path, 2, 5, **override)
    with pytest.raises(ValueError):
        discover(scores=[tmp_path])


def test_case_identity_and_outcome_validation(tmp_path):
    score(tmp_path, 1, 2)
    p = score(tmp_path, 2, 2)
    data = json.loads(p.read_bytes())
    for key, value in [("reset_seed", 15), ("clear", 0)]:
        row = data["outcomes"][0]
        old = row[key]
        row[key] = value
        p.write_text(json.dumps(data))
        with pytest.raises(ValueError):
            discover(scores=[tmp_path])
        row[key] = old


def test_training_only_gaps_and_sidecar(tmp_path):
    local = dict(**ID, goal_id="test", status="complete_local", final_step=60)
    (tmp_path / "local-run.json").write_text(json.dumps(local))
    db = sqlite3.connect(tmp_path / "gradlab.sqlite")
    try:
        db.execute("create table metric_frames(id integer primary key, source, step, payload_json)")
        for window, rate in [(0, 0.8), (1, 0.4), (3, 0.9), (4, 0.6), (5, 0.9)]:
            for i in range(5):
                db.execute(
                    "insert into metric_frames(source,step,payload_json) values('train',?,?)",
                    (10 * window + i, json.dumps({"train/success/min": rate})),
                )
        db.commit()
    finally:
        db.close()
    report = discover(tmp_path, width=10)
    assert report["eval"] == []
    assert [s["steps"] for s in report["stories"] if s["kind"] == "recovery"] == [[34, 44, 54]]
    score(tmp_path, 60, 8)
    side = dict(
        provenance=dict(wandb_run_id="run", attempt_id="attempt", goal_slug="test"),
        checkpoint=dict(step=60, sha256="0" * 64),
    )
    (tmp_path / "final_model.model.json").write_text(json.dumps(side))
    with pytest.raises(ValueError, match="checkpoint mismatch"):
        discover(tmp_path, [tmp_path])


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.skipif(
    not all(shutil.which(exe) for exe in ("node", "ffmpeg", "ffprobe")),
    reason="local video tools unavailable",
)
def test_multiple_replays_and_time_map(tmp_path, discovery_scripts, monkeypatch):
    trace = tmp_path / "inputs.csv"
    trace.write_text(
        "source_frame,seconds,action_id,buttons\n0,0,,reset\n1,0.033333,1,right a b\n2,0.066667,2,noop\n"
    )
    sources = {}
    for step, color in enumerate(("blue", "red"), 1):
        score(tmp_path, step, step)
        video = tmp_path / f"{color}.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                f"color={color}:size=240x224:rate=30",
                "-frames:v",
                "3",
                "-c:v",
                "libx264",
                str(video),
            ],
            check=True,
        )
        sources[color] = dict(
            video=video.name,
            video_sha256=digest(video),
            episode=color,
            step=step,
            checkpoint_sha256=f"{step:064x}",
        )
    sources["blue"].update(trace=trace.name, trace_sha256=digest(trace), origin="recorded")
    report = discover(scores=[tmp_path])
    (tmp_path / "report.json").write_text(json.dumps(report))

    def clip(name, first, last, n):
        return dict(source=name, first=first, last=last, frames=n, title=["WHAT", "CHANGED?"])

    plan = dict(
        **ID,
        level="test",
        theme="smb-nes-v2",
        deck_sha256="a" * 64,
        report="report.json",
        sources=sources,
        clips=[clip("blue", 2, 0, 6), clip("red", 1, 1, 3)],
    )

    def render(folder, *args, ok=True, source_plan="plan.json"):
        (tmp_path / "plan.json").write_text(json.dumps(plan))
        receipt = tmp_path / folder / "receipt.json"
        previous = receipt.read_bytes() if receipt.exists() else None
        result = subprocess.run(
            ["node", str(RENDER), source_plan, folder, *args],
            cwd=tmp_path,
            capture_output=True,
            text=True,
        )
        assert (result.returncode == 0) == ok, result.stderr
        if previous is not None:
            assert receipt.read_bytes() == previous
        else:
            assert receipt.exists() == ok
        return result.stderr

    render("cut")
    with (tmp_path / "cut/frame-map.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [r["source_frame"] for r in rows] == list("221100111")
    assert rows[2]["buttons"] == "right a b" and rows[4]["buttons"] == "reset"
    assert rows[6]["source"] == "red" and rows[6]["buttons"] == ""
    render("cut", ok=False)
    assert (tmp_path / "cut/receipt.json").exists()
    render("still", "--frame", "2", source_plan="cut/plan.json")
    assert not (tmp_path / "still/draft.mp4").exists()
    remember = discovery_scripts("remember")["remember"]
    story_id = report["stories"][0]["id"]
    with pytest.raises(ValueError, match="draft"):
        remember(tmp_path / "still", story_id)
    remember(tmp_path / "cut", story_id)
    assert json.loads((tmp_path / "cut/story.json").read_bytes())["id"] == story_id
    plan["theme"] = "pixel-v1"
    plan["clips"][0]["frames"] = 2
    render("generic", "--frame", "1")
    with (tmp_path / "generic/frame-map.csv").open() as stream:
        assert list(csv.DictReader(stream))[1]["source_frame"] == "0"
    sources["red"]["step"] = 1
    assert "Checkpoint" in render("bad", ok=False)
    sources["red"]["step"] = 2
    trace.write_text("corrupt")
    assert "digest" in render("bad-trace", ok=False)

    # Fresh captures must agree with the buttons visible in the encoded video.
    monkeypatch.syspath_prepend(str(RENDER.parent))
    verify = runpy.run_path(str(RENDER.with_name("verify_controls.py")))["verify"]
    trace.write_text(
        "source_frame,seconds,action_id,buttons\n0,0,,reset\n1,0.033333,4,right a b\n2,0.066667,6,left\n"
    )
    sources["blue"].update(
        trace_sha256=digest(trace),
        frames=3,
        actions_sha256=hashlib.sha256(bytes([4, 6])).hexdigest(),
    )
    plan = dict(
        theme="smb-nes-v2",
        sources={"blue": sources["blue"]},
        clips=[clip("blue", 0, 2, 6), clip("blue", 2, 0, 3)],
    )
    capture = tmp_path / "capture.json"
    capture.write_text(
        json.dumps(dict(schema="gradlab.fresh-playback.v1", sources=plan["sources"]))
    )
    render("fresh")
    assert verify(tmp_path / "fresh", capture) == 9
    mapping = tmp_path / "fresh/frame-map.csv"
    mapping.write_text(mapping.read_text().replace("right a b", "right"))
    with pytest.raises(ValueError, match="trace mismatch"):
        verify(tmp_path / "fresh", capture)


@pytest.fixture
def discovery_scripts(monkeypatch):
    folder = SKILLS / "gradlab_discover-stories/scripts"
    monkeypatch.syspath_prepend(str(folder))
    return lambda name: runpy.run_path(str(folder / f"{name}.py"))


def test_coverage_counts_unique_starts_and_scopes_history(tmp_path, discovery_scripts):
    score(tmp_path, 1, 3)
    cases = [dict(action_seed=1, reset_seed=i, delay=i, clear=i >= 2) for i in range(10)]
    p = score(tmp_path, 2, 8, outcomes=cases)
    report = discover(scores=[tmp_path])
    lead = report["stories"][0]
    assert lead["kind"] == "coverage-gap"
    details = lead["evidence"]
    assert details["union"] == 10 and details["best"] == 8
    assert details["prior_wins_missed_at_final"] == 2
    assert details["pairs_checked"] == details["full_pair_count"] == 1
    assert details["full_pair_examples"] == [[1, 2]]
    assert details["examples"][0] == dict(
        action_seed=1, reset_seed=0, delay=0, cleared_at=1, missed_at=2
    )
    item = dict(
        **ID, level="test", deck_sha256="a" * 64, id=lead["id"], schema="gradlab.story-history.v1"
    )
    path = tmp_path / "story.json"
    shortlist = discovery_scripts("dashboard")["shortlist"]
    path.write_text(json.dumps(item | dict(attempt_id="other")))
    shortlist(report, [path])
    assert lead["id"] in report["shortlist"]
    path.write_text(json.dumps(item))
    shortlist(report, [path])
    assert lead["id"] not in report["shortlist"]
    score(tmp_path, 1, 1)
    partial = discover(scores=[tmp_path, p])
    assert (
        next(s for s in partial["stories"] if s["kind"] == "coverage-gap")["evidence"]["union"] == 9
    )


def test_public_dashboard_pins(discovery_scripts):
    helper = discovery_scripts("dashboard")
    rev = "d" * 40
    run = "a" * 32
    fingerprint = "b" * 64
    repo = "https://huggingface.co/tsilva/SuperMarioBros-Nes-v0_Level1-1"
    table = (
        "level,model_url,model_card_url,replay_url,model_revision,checkpoint_sha256\n"
        f"1-1,{repo}/tree/{rev},{repo}/blob/{rev}/README.md,{repo}/resolve/{rev}/replay.mp4,{rev},{fingerprint}\n"
    )
    card = (
        f"Run `gradlab-{run}`, Attempt `attempt-1234`. The checkpoint SHA-256 is `{fingerprint}`."
        f"https://huggingface.co/datasets/tsilva/gradlab-run-{run}/blob/{rev}/gradlab-{run}.tar.zst"
    )

    def resolve(csv_text, card_text):
        pages = {helper["CSV"]: csv_text, f"{repo}/raw/{rev}/README.md": card_text}
        return helper["resolve"](helper["SPACE"], "1-1", pages.__getitem__)

    assert resolve(table, card)["archive_url"].endswith(f"gradlab-{run}.tar.zst")
    shared = card.replace(f"gradlab-run-{run}", "gradlab-supermario-run-archives")
    prefix, url = shared.split("https://")
    url = "https://" + url
    assert resolve(table, f"{prefix} [Archive]({url})")["archive_url"] == url
    assert resolve(table, card.split("https://")[0])["archive_url"] is None
    for wrong in (
        shared.replace(f"/blob/{rev}/", "/blob/main/"),
        shared.replace(f"/gradlab-{run}.tar", f"/gradlab-{'f' * 32}.tar"),
        card.replace(f"gradlab-run-{run}", "gradlab-run-" + "f" * 32),
        shared + ".backup",
        shared + "\n" + card,
    ):
        with pytest.raises(ValueError, match="archive"):
            resolve(table, wrong)
    with pytest.raises(ValueError, match="revision"):
        resolve(table.replace("/tree/", "/tree/main/"), card)
    with pytest.raises(ValueError, match="card"):
        resolve(table, card.replace(fingerprint, "0" * 64))


def test_archive_cohort_and_dashboard_restore(tmp_path, discovery_scripts):
    archive = discovery_scripts("evidence")
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "public_index.json").write_text(json.dumps(ID))
    deck = tmp_path / "deck.json"
    deck.write_text(
        json.dumps(
            dict(
                batches=[
                    dict(action_seed=1, cases=[dict(delay=i, reset_seed=i) for i in range(10)])
                ]
            )
        )
    )
    protocol = tmp_path / "protocol.json"
    protocol.write_text('{"purpose":"selection"}')
    model = tmp_path / "model.zip"
    model.write_bytes(b"synthetic model")
    fingerprint = digest(model)
    bundle = snapshot / "checkpoints" / f"3-{fingerprint}"
    bundle.mkdir(parents=True)
    model.rename(bundle / model.name)
    (bundle / "model.json").write_text(
        json.dumps(
            dict(
                checkpoint=dict(step=3, sha256=fingerprint),
                provenance=dict(wandb_run_id="run", attempt_id="attempt", goal_slug="test"),
            )
        )
    )
    raw = score(tmp_path, 3, 7, checkpoint_sha256=fingerprint, deck_sha256=digest(deck))
    trace = tmp_path / "trace.csv"
    trace.write_text("test data")
    staged = archive["stage"](snapshot, [raw], deck, protocol, [trace])
    with pytest.raises(ValueError, match="already"):
        archive["stage"](snapshot, [raw], deck, protocol, [])
    restored = tmp_path / "restored"
    shutil.copytree(snapshot, restored)
    cohort = restored / staged.relative_to(snapshot)
    assert archive["verify"](restored, cohort)["members"]["artifacts/trace.csv"] == digest(trace)
    pin = dict(
        **ID,
        level="test",
        row=dict(
            checkpoint_sha256=fingerprint, training_steps="3", total_clears="7", total_episodes="10"
        ),
    )
    link = discovery_scripts("dashboard")["link"]
    result = link(pin, tmp_path / "unused", restored)
    assert result["eval"][0]["clears"] == 7
    pin["row"]["total_clears"] = "6"
    with pytest.raises(ValueError, match="cohort"):
        link(pin, tmp_path / "unused", restored)
    (cohort / "protocol").write_text("changed")
    with pytest.raises(ValueError, match="inventory"):
        archive["verify"](restored, cohort)
    (restored / "checkpoints" / bundle.name / model.name).write_bytes(b"changed")
    with pytest.raises(ValueError, match="model bytes"):
        archive["model_files"](restored)


def test_fresh_capture_prefers_matched_misses_and_handles_one_policy():
    choose = runpy.run_path(str(RENDER.with_name("capture.py")))["choose"]

    def case(step, start, clear, frames):
        return dict(step=step, start=start, clear=clear, frames=frames)

    a, b = case(1, "a", False, 32), case(1, "b", False, 25)
    other = case(1, "x", False, 150)
    win = case(1, "y", True, 60)
    assert choose([a, b, win]) == [a, b, win]
    assert choose([win]) == [win]
    assert choose([other]) == [other]
    later = [case(3, key, True, 74) for key in ("a", "b")]
    picks = choose([a, b, other, win, case(2, "a", False, 20), *later])
    assert picks == [a, b, other, *later]


def test_fresh_capture_tracks_first_episode_and_rejects_overrides():
    from types import SimpleNamespace

    capture = runpy.run_path(str(RENDER.with_name("capture.py")))
    n = capture["LANES"]
    runtime = SimpleNamespace(
        episode_seeds=list(range(n)), reset_infos=[{"noop_reset_count": i} for i in range(n)]
    )
    recorder = capture["Capture"](runtime, [])
    recorder.reset([True] * n)
    actions, zeros = [4] * n, [0] * n
    recorder.before_step(actions, actions)
    done = [True] + [False] * (n - 1)
    recorder.transition({}, None, None, None, None, done, zeros, None, zeros)
    runtime.reset_infos = []
    recorder.reset(done, after_step=True)
    recorder.before_step(zeros, zeros)
    assert recorder.delays == list(range(n))
    assert recorder.actions[0] == bytes([4])
    assert recorder.actions[1] == bytes([4, 0])
    with pytest.raises(ValueError, match="override"):
        recorder.before_step(actions, zeros)
    with pytest.raises(ValueError, match="interrupted"):
        recorder.transition({}, None, None, None, None, actions, zeros, None, actions)


def test_fresh_capture_frame_alignment_and_tamper_detection(tmp_path):
    from types import SimpleNamespace

    save = runpy.run_path(str(RENDER.with_name("capture.py")))["save"]
    teacher = SimpleNamespace(
        actions=("noop", "right", "right_b", "right_a", "right_a_b", "a", "left")
    )
    movie = SimpleNamespace(
        output=tmp_path / "take.mp4",
        frames=3,
        log=[None, 4, 0],
        meta=[{}, {}],
        require_complete=lambda: None,
    )
    movie.output.write_bytes(b"synthetic test")
    case = dict(step=5, frames=3, actions_sha256=hashlib.sha256(bytes([4, 0])).hexdigest())
    row = save(movie, case, teacher, dict(step=5), tmp_path)
    assert row["origin"] == "recorded" and row["video_sha256"] == digest(movie.output)
    with (tmp_path / row["trace"]).open() as stream:
        assert [r["buttons"] for r in csv.DictReader(stream)] == ["reset", "right a b", "noop"]
    movie.log[1] = 0
    with pytest.raises(ValueError, match="selected actions"):
        save(movie, case, teacher, dict(step=5), tmp_path)
