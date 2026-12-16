"""Teaching calculations must stay independent of the optimizer and chart sampling."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from gradlab.play_ppo import EpisodePPO, inspection_settings
from tests.test_play_trajectory import live_runner

OK = {"available": True, "reasons": []}


def point(step, reward, value, terminal=False, truncated=False, **overrides):
    return {
        "step": step,
        "action_source": "policy",
        "decision": {"sampled": True, "value": value},
        "reward": {"shaped": reward},
        "boundary": terminal or truncated,
        "terminated": terminal,
        "truncated": truncated,
        **overrides,
    }


def episode(gamma=1, lam=0.95):
    return EpisodePPO({"gae_lambda": lam, "clip_range": 0.2}, 1, gamma)


def test_settings_are_recipe_specific():
    backend = {"id": "gradlab.ppo", "config": {"gae_lambda": 1.0, "clip_range": 0.1}}
    bundle = SimpleNamespace(recipe={"recipe": {"train_config": {"training_backend": backend}}})
    assert inspection_settings(bundle) == backend["config"]
    backend["config"] = {"gae_lambda": True, "clip_range": "schedule"}
    assert inspection_settings(bundle) == {"gae_lambda": None, "clip_range": None}
    backend["id"] = "sb3.a2c"
    assert inspection_settings(bundle) is None


@pytest.mark.parametrize("final,expected", [(14, 5.7), (2, -5.7)])
def test_two_step_advantage(final, expected):
    trace = episode()
    trace.append(point(1, 2, 10), OK)
    assert trace.inspect(1, paused=True)["status"] == "pending"
    trace.append(point(2, final, 8, terminal=True), OK)
    end = trace.inspect(2, paused=False)
    assert end["advantage"] == final - 8
    first = trace.inspect(1, paused=True)
    assert first["return_to_go"] == final + 2
    assert first["next_value"] == 8
    assert first["next_advantage"] == end["advantage"]
    assert first["advantage"] == pytest.approx(expected)
    assert trace.inspect(2, paused=True) == end


def test_partial_prefix_excludes_last_reward_then_uses_terminal_bootstrap():
    trace = episode(0.9, 0.5)
    trace.append(point(1, 1, 4), OK)
    trace.append(point(2, 100, 2), OK)
    assert trace.inspect(1, paused=False)["status"] == "pending"
    partial = trace.inspect(1, paused=True)
    assert partial["status"] == "estimated"
    assert partial["return_to_go"] == pytest.approx(2.8)
    assert partial["advantage"] == pytest.approx(-1.2)
    assert partial["last_reward_step"] == 1
    trace.append(
        point(
            3,
            10,
            5,
            truncated=True,
            return_bootstrap={
                "source": "terminal_state_value",
                "value": 20,
            },
        ),
        OK,
    )
    first = trace.inspect(1, paused=True)
    assert first["status"] == "truncated"
    assert first["next_return"] == pytest.approx(100 + 0.9 * 28)
    assert first["advantage"] == pytest.approx(-1.2 + 0.45 * (102.5 + 0.45 * 23))
    assert trace.inspect(3, paused=True)["next_advantage"] == 0


@pytest.mark.parametrize(
    "bad,comparison",
    [
        (point(2, 1, 1, truncated=True), OK),
        (point(2, 1, 1, action_source="human"), OK),
        (point(2, 1, 1, decision={"value": 1, "sampled": False}), OK),
        (point(3, 1, 1), OK),
        (point(2, float("nan"), 1), OK),
        (point(2, 1, None), OK),
        (point(2, 1, 1), {"available": False, "reasons": ["temperature changed"]}),
    ],
)
def test_bad_future_invalidates_the_entire_prefix(bad, comparison):
    trace = episode()
    trace.append(point(1, 1, 1), OK)
    trace.append(bad, comparison)
    trace.append(point(3, 1, 1, terminal=True), OK)
    result = trace.inspect(1, paused=True)
    assert result["status"] in ("incomparable", "unavailable") and result["reason"]
    assert "advantage" not in result


def test_real_runner_inspection_survives_history_eviction_and_disabled_panel(tmp_path):
    runner = live_runner(
        tmp_path,
        length=3,
        record=False,
        value_contract={
            "discount": 0.9,
            "action_sampling": "stochastic",
            "truncation_bootstrap": "terminal-value",
        },
    )
    try:
        original = runner.session.step

        def sampled(**args):
            t = original(**args)
            return replace(t, decision=replace(t.decision, sampled=True))

        runner.session.step = sampled
        runner.set_processing(["game"])
        runner._step_once()
        runner._step_once()
        runner.set_processing(["policy", "rewards", "ppo-inspection"])
        runner._step_once()
        assert runner.snapshot()["ppo"]["status"] == "terminal"
        runner.history.clear()
        episode_id = runner.recording_status()["episode_id"]
        for cursor_only in (True, False):
            row = runner.inspect_recorded_step(episode_id, 1, cursor_only)["snapshot"]
            assert row["ppo"]["return_to_go"] == pytest.approx(0.5 * (1 + 0.9 + 0.81))
            assert row["ppo"]["step"] == row["transition"]["step"] == 1
        assert runner.session.sequence == 3
        runner._branch_step = 1
        assert (
            runner.inspect_recorded_step(episode_id, 1)["snapshot"]["ppo"]["status"]
            == "incomparable"
        )
        runner.set_processing(["game"])
        assert "ppo" not in runner.inspect_recorded_step(episode_id, 1)["snapshot"]
    finally:
        runner.stop()
