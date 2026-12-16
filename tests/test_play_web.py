from __future__ import annotations

import argparse
import asyncio
import io
import json
import threading
import time
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import numpy as np
import pytest
from aiohttp import ClientSession, WSServerHandshakeError, WSMsgType, web
from PIL import Image

from gradlab.dataset_cli import build_parser as build_dataset_parser
from gradlab.play_catalog import CatalogPage, CheckpointPage
from gradlab.play_debug import PolicyDecision
from gradlab.play_session import _PlaybackSession, _PlaybackTransition
from gradlab.play_engine import FRAME_ATTRIBUTION, FRAME_CNN_INSPECTION, FRAME_CODEC_PNG, FRAME_GAME, FRAME_HEADER, FRAME_MAGIC, FRAME_OBSERVATION, DatasetPlaybackRunner, FrameEncoder, HumanRecordingRunner, PlaybackCommand, WebPlaybackRunner, _decision_payload, _json_value, _session_environment_id, annotate_realized_returns, history_point_payload, reward_accounting_contract, transition_payload
from gradlab.play_web import PlaybackWebServer, WebClient, run_web_playback, run_web_player_application, source_browser_path


class FakeHumanSession:
    fps = 60.0
    environment_id = "Game-v0"

    def action_from_labels(self, labels):
        return tuple(sorted(labels))


def test_web_client_preserves_intermediate_snapshots_while_a_send_is_blocked() -> None:
    class SlowSocket:
        closed = False

        def __init__(self) -> None:
            self.first_send_started = asyncio.Event()
            self.release_first_send = asyncio.Event()
            self.sequences: list[int] = []

        async def send_str(self, value: str) -> None:
            self.sequences.append(int(json.loads(value)["sequence"]))
            if len(self.sequences) == 1:
                self.first_send_started.set()
                await self.release_first_send.wait()

        async def send_bytes(self, _value: bytes) -> None:
            return

    async def scenario() -> None:
        socket = SlowSocket()
        client = WebClient("client", socket, {"telemetry"}, "workspace", "main")
        client.offer_snapshot({"session_epoch": 0, "revision": 0, "sequence": 0})
        writer = asyncio.create_task(client.write())
        await socket.first_send_started.wait()

        for sequence in range(1, 334):
            client.offer_snapshot({"session_epoch": 0, "revision": sequence, "sequence": sequence})
        socket.release_first_send.set()
        while len(socket.sequences) < 334:
            await asyncio.sleep(0)

        client.closed = True
        client.event.set()
        await writer
        assert socket.sequences == list(range(334))

    asyncio.run(scenario())


def human_args(**overrides):
    values = {
        "fps": 240.0,
        "episodes": 1,
        "port": 0,
        "no_open": True,
        "debug": True,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def test_playback_environment_title_uses_configured_env_id() -> None:
    session = argparse.Namespace(
        config={"game": "BreakoutTurbo-v0"},
        environment_id="recording-fallback",
    )

    assert _session_environment_id(session, human_args()) == "BreakoutTurbo-v0"


def test_json_projection_preserves_bounded_scalars_at_the_depth_limit() -> None:
    payload = {"a": {"b": {"c": {"d": {"label": "turn right", "items": [1]}}}}}

    projected = _json_value(payload)

    assert projected["a"]["b"]["c"]["d"]["label"] == "turn right"
    assert projected["a"]["b"]["c"]["d"]["items"] == "<list>"


def test_cancelled_preparation_restores_lower_revision_playback_snapshot() -> None:
    client = WebClient("client", Mock(), {"telemetry"}, "workspace", "main")
    for epoch, phase, revision, sequence in [
        (4, "loading", 40, 0), (4, "active", 3, 103),
        (4, "active", 2, 102), (3, "loading", 50, 0),
    ]:
        client.offer_snapshot({
            "session_epoch": epoch, "revision": revision, "sequence": sequence,
            "app": {"phase": phase},
        })
    phases = [json.loads(snapshot)["app"]["phase"] for _, snapshot in client.pending_snapshots]
    assert phases == ["loading", "active"]
    assert client.latest_snapshot_key[:3] == (4, 3, 103)


def test_action_program_decision_payload_omits_probability_diagnostics() -> None:
    decision = PolicyDecision(
        raw_action=np.asarray([1], dtype=np.int64),
        executed_action=np.asarray([1], dtype=np.int64),
        action_selection_mode="program",
        program={"run_index": 0, "step_index": 0, "action": 1},
    )

    payload = _decision_payload(decision)

    assert payload is not None
    assert payload["selected_action"] == 1
    assert payload["probabilities"] is None
    assert payload["selected_probability"] is None
    assert payload["selected_rank"] is None
    assert payload["program"] == {"run_index": 0, "step_index": 0, "action": 1}


def test_web_playback_retains_step_zero_snapshot_and_frame() -> None:
    session = argparse.Namespace(
        config={"game": "Game-v0"},
        current_frame=np.zeros((4, 5, 3), dtype=np.uint8),
        frames=(),
        sequence=0,
        step_index=0,
        episode=1,
        active_seed=42,
        active_task=None,
        total_reward=0.0,
        max_x_pos=0,
        action_names=(),
        interactive=False,
        last_transition=None,
    )
    runner = WebPlaybackRunner(session, human_args(episodes=0), config_text="")

    runner._publish(None)

    snapshot, frames = runner.episode_start_payload()
    assert snapshot["sequence"] == 0
    assert snapshot["protocol"] == 9
    assert snapshot["session"]["step"] == 0
    assert snapshot["session"]["default_seed"] == 42
    assert snapshot["session"]["value_discount"] is None
    assert snapshot["session"]["reward_accounting"] == {
        "status": "available",
        "reason": None,
        "reward_scale": 1.0,
        "clip_bounds": None,
    }
    assert snapshot["session"]["attribution"]["status"] == "off"
    assert snapshot["policy"]["attribution"]["supported_modes"] == []
    assert snapshot["session"]["cnn"]["status"] == "off"
    assert snapshot["policy"]["cnn"]["layers"] == []
    assert snapshot["transition"] is None
    sequence, packet = frames[FRAME_GAME]
    assert sequence == 0
    assert FRAME_HEADER.unpack_from(packet) == (
        b"RLP3",
        FRAME_GAME,
        FRAME_CODEC_PNG,
        0,
        0,
        0,
        0,
    )
    session.sequence = 1
    session.step_index = 1
    runner.revision = 1
    runner._publish(None)
    session.sequence = 2
    session.step_index = 2
    runner.revision = 2
    runner._publish(None)
    assert [item["sequence"] for item in runner.drain_snapshot_updates()] == [0, 1, 2]


def test_completed_episode_history_gets_discounted_value_targets_and_signed_error() -> None:
    points = [
        {"episode": 1, "reward_shaped": 1.0, "value": 3.0},
        {"episode": 1, "reward_shaped": 2.0, "value": 1.0},
        {"episode": 2, "reward_shaped": 9.0, "value": 9.0},
    ]

    annotate_realized_returns(points, episode=1, discount=0.5)

    assert points[0]["realized_return"] == 2.0
    assert points[0]["value_error"] == 1.0
    assert points[1]["realized_return"] == 2.0
    assert points[1]["value_error"] == -1.0
    assert "realized_return" not in points[2]


def test_truncated_episode_history_bootstraps_from_the_final_state_value() -> None:
    points = [
        {"episode": 1, "reward_shaped": 1.0, "value": 3.0},
        {
            "episode": 1,
            "reward_shaped": 2.0,
            "value": 1.0,
            "boundary": True,
            "truncated": True,
            "return_bootstrap": {
                "source": "terminal_state_value",
                "value": 4.0,
                "reason": None,
            },
        },
    ]

    annotate_realized_returns(points, episode=1, discount=0.5)

    assert points[0]["realized_return"] == 3.0
    assert points[0]["value_error"] == 0.0
    assert points[1]["realized_return"] == 4.0
    assert points[1]["value_error"] == -3.0
    assert all(point["realized_return_bootstrapped"] is True for point in points)


def test_truncated_episode_history_fails_closed_without_a_final_state_value() -> None:
    points = [
        {
            "episode": 1,
            "reward_shaped": 2.0,
            "value": 1.0,
            "boundary": True,
            "truncated": True,
            "return_bootstrap": {
                "source": None,
                "value": None,
                "reason": "exact final policy observation is unavailable",
            },
        },
    ]

    annotate_realized_returns(points, episode=1, discount=0.5)

    assert "realized_return" not in points[0]
    assert points[0]["value_comparison_reasons"] == [
        "exact final policy observation is unavailable"
    ]


def test_incomparable_episode_suppresses_realized_value_diagnostics() -> None:
    points = [
        {"episode": 1, "reward_shaped": 1.0, "value": 3.0},
        {"episode": 1, "reward_shaped": 2.0, "value": 1.0},
    ]

    annotate_realized_returns(
        points,
        episode=1,
        discount=0.5,
        comparison_reasons=("active policy environment differs from training",),
    )

    assert all("realized_return" not in point for point in points)
    assert all("value_error" not in point for point in points)
    assert points[0]["value_comparison_reasons"] == [
        "active policy environment differs from training"
    ]


def test_realized_value_diagnostics_reject_mixed_driver_history() -> None:
    points = [
        {
            "episode": 1,
            "reward_shaped": 1.0,
            "value": 3.0,
            "action_source": "policy",
            "policy_sampled": True,
        },
        {
            "episode": 1,
            "reward_shaped": 2.0,
            "value": 1.0,
            "action_source": "human",
            "policy_sampled": None,
        },
    ]

    annotate_realized_returns(points, episode=1, discount=0.5)

    assert all("realized_return" not in point for point in points)
    assert points[0]["value_comparison_reasons"] == ["episode contains non-policy actions"]


def test_critic_comparison_requires_stochastic_policy_and_terminal_boundary() -> None:
    config = {"game": "Game-v0", "task": {"termination": {}}}
    session = argparse.Namespace(
        model=argparse.Namespace(gamma=0.9),
        config=config,
        termination_base_config=config,
    )
    runner = WebPlaybackRunner(
        session,
        human_args(),
        config_text="",
        contract_details={"comparison_reasons": []},
        value_contract={"discount": 0.9, "truncation_bootstrap": "terminal-value"},
    )

    assert runner._critic_comparison_reasons() == []
    runner.sampling_mode = "deterministic"
    assert runner._critic_comparison_reasons() == [
        "V(s) was trained with stochastic action selection and may be less accurate "
        "in deterministic mode. Return comparisons are disabled because the "
        "action-selection rules differ"
    ]
    runner.sampling_mode = "stochastic"
    truncated = argparse.Namespace(
        truncated=True,
        return_bootstrap_value=4.0,
        return_bootstrap_reason=None,
    )
    assert runner._critic_comparison_reasons(truncated) == []
    assert (
        "terminal-state critic bootstrap is unavailable"
        in runner._critic_comparison_reasons(
            argparse.Namespace(
                truncated=True,
                return_bootstrap_value=None,
                return_bootstrap_reason=None,
            )
        )[0]
    )


def test_web_playback_exposes_loaded_models_value_discount() -> None:
    session = argparse.Namespace(
        model=argparse.Namespace(gamma=0.9),
        config={"game": "Game-v0"},
        current_frame=None,
        frames=(),
        sequence=0,
        step_index=0,
        episode=1,
        active_seed=42,
        active_task=None,
        total_reward=0.0,
        max_x_pos=0,
        action_names=(),
        interactive=False,
        last_transition=None,
    )
    runner = WebPlaybackRunner(session, human_args(episodes=0), config_text="")

    runner._publish(None)

    assert runner.snapshot()["session"]["value_discount"] == 0.9


def test_invalid_attribution_command_does_not_pause_playback() -> None:
    class Session:
        config = {"game": "Game-v0"}
        model = argparse.Namespace(gamma=0.9)
        last_transition = None
        attribution_capability = {
            "target": "selected_action_log_probability",
            "supported_modes": [],
            "unavailable_reason": "not supported",
        }
        policy_capabilities = {
            "algorithm_id": "action-program",
            "action_selection": {
                "supported_modes": ["program"],
                "default_mode": "program",
            },
            "introspection": ["program"],
        }

        def configure_attribution(self, mode, interval):
            del mode, interval
            raise ValueError("not supported")

    runner = WebPlaybackRunner(Session(), human_args(), config_text="")
    runner.run_state = "playing"
    runner._publish = Mock()

    runner._apply(
        PlaybackCommand(
            "attribution",
            "client",
            "set_attribution",
            {"mode": "gradcam", "interval": 1},
            None,
        )
    )

    assert runner.run_state == "playing"
    assert runner._publish.call_count == 1
    response = runner.responses.get_nowait().payload
    assert response["ok"] is False
    assert response["error"] == "not supported"


def test_invalid_cnn_command_does_not_pause_playback() -> None:
    class Session:
        config = {"game": "Game-v0"}
        model = argparse.Namespace(gamma=0.9)
        last_transition = None
        cnn_capability = {
            "layers": [],
            "default_layer_id": None,
            "unavailable_reason": "no actor CNN",
        }

        def configure_cnn_inspection(self, **_configuration):
            raise ValueError("no actor CNN")

    runner = WebPlaybackRunner(Session(), human_args(), config_text="")
    runner.run_state = "playing"
    runner._publish = Mock()

    runner._apply(
        PlaybackCommand(
            "cnn",
            "client",
            "set_cnn_inspection",
            {"enabled": True, "layer_id": "cnn.0", "interval": 1, "top_k": 12},
            None,
        )
    )

    assert runner.run_state == "playing"
    assert runner._publish.call_count == 1
    response = runner.responses.get_nowait().payload
    assert response["ok"] is False
    assert response["error"] == "no actor CNN"


def test_reset_episode_uses_visible_seed_and_pauses_at_step_zero() -> None:
    session = argparse.Namespace(
        config={"game": "Game-v0"},
        active_seed=42,
        last_transition=argparse.Namespace(),
        reset_episode=Mock(),
    )
    session.reset_episode.side_effect = lambda seed: (
        setattr(session, "active_seed", seed),
        setattr(session, "last_transition", None),
    )
    runner = WebPlaybackRunner(session, human_args(episodes=0), config_text="")
    runner._publish = Mock()
    runner.run_state = "playing"

    runner._apply(
        PlaybackCommand(
            "reset",
            "client",
            "reset_episode",
            {"seed": "77"},
            None,
        )
    )

    session.reset_episode.assert_called_once_with(77)
    assert runner.awaiting_next_episode is False
    assert runner.run_state == "paused"
    assert runner._status_message == "episode reset · seed 77"


def test_reset_episode_resets_stop_condition_counters_without_rewriting_environment() -> None:
    session = argparse.Namespace(
        config={"game": "Game-v0"},
        active_seed=42,
        last_transition=None,
        reset_episode=Mock(),
        set_termination_conditions=Mock(),
    )
    runner = WebPlaybackRunner(session, human_args(episodes=0), config_text="")
    runner._publish = Mock()

    runner._apply(
        PlaybackCommand(
            "reset",
            "client",
            "reset_episode",
            {"seed": "77"},
            None,
        )
    )

    session.reset_episode.assert_called_once_with(77)
    session.set_termination_conditions.assert_not_called()
    assert runner.stop_conditions.payload()["values"]["episode.boundary"] == 0
    assert runner.awaiting_next_episode is False
    assert runner.run_state == "paused"


def test_reset_episode_defaults_to_the_active_seed() -> None:
    session = argparse.Namespace(
        config={"game": "Game-v0"},
        active_seed=42,
        last_transition=None,
        reset_episode=Mock(),
    )
    runner = WebPlaybackRunner(session, human_args(episodes=0), config_text="")
    runner._publish = Mock()

    runner._apply(PlaybackCommand("reset", "client", "reset_episode", {"seed": ""}, None))

    session.reset_episode.assert_called_once_with(None)


def test_reset_episode_cannot_bypass_episode_limit() -> None:
    session = argparse.Namespace(
        config={"game": "Game-v0"},
        active_seed=42,
        last_transition=None,
        reset_episode=Mock(),
    )
    runner = WebPlaybackRunner(session, human_args(episodes=1), config_text="")
    runner._publish = Mock()
    runner.awaiting_next_episode = True
    runner.boundaries = 1

    runner._apply(PlaybackCommand("reset", "client", "reset_episode", {"seed": "42"}, None))

    session.reset_episode.assert_not_called()
    response = runner.responses.get_nowait().payload
    assert response["ok"] is False
    assert response["error"] == "episode limit reached (1)"


def test_session_reset_starts_a_new_attempt_only_after_steps() -> None:
    session = object.__new__(_PlaybackSession)
    session.active_seed = 42
    session.episode = 3
    session.step_index = 12
    session.restart = Mock()

    session.reset_episode()

    assert session.episode == 4
    session.restart.assert_called_once_with(42, reset_episode_index=False)


def test_play_does_not_mutate_active_episode_dispatch_settings() -> None:
    session = argparse.Namespace(
        config={"game": "Game-v0"},
        last_transition=None,
    )
    runner = WebPlaybackRunner(session, human_args(episodes=0), config_text="")
    runner._publish = Mock()
    runner.sampling_mode = "stochastic"
    runner.driver = "policy"

    runner._apply(
        PlaybackCommand(
            "play",
            "client",
            "play",
            {
                "sampling_mode": "deterministic",
                "driver": "human",
                "seed": "42",
            },
            None,
        )
    )

    assert runner.run_state == "playing"
    assert runner.sampling_mode == "stochastic"
    assert runner.driver == "policy"


def test_action_selection_mode_changes_during_active_episode() -> None:
    transition = argparse.Namespace(boundary=False, events=())
    session = argparse.Namespace(
        config={"game": "Game-v0"},
        step_index=12,
        last_transition=None,
        step=Mock(return_value=transition),
        reset_episode=Mock(),
    )
    runner = WebPlaybackRunner(session, human_args(episodes=0), config_text="")
    runner._publish = Mock()
    runner.capture.abort = Mock()
    runner.run_state = "playing"

    runner._apply(
        PlaybackCommand(
            "selection",
            "client",
            "set_action_selection_mode",
            {"mode": "deterministic"},
            None,
        )
    )

    assert runner.sampling_mode == "deterministic"
    assert runner.run_state == "playing"
    session.reset_episode.assert_not_called()
    runner.capture.abort.assert_called_once_with(
        "action selection changed during the active playback session"
    )

    runner._step_once()

    session.step.assert_called_once_with(deterministic=True)


def test_action_selection_mode_changes_before_first_step_without_reset() -> None:
    session = argparse.Namespace(
        config={"game": "Game-v0"},
        step_index=0,
        last_transition=None,
        reset_episode=Mock(),
    )
    runner = WebPlaybackRunner(session, human_args(episodes=0), config_text="")
    runner._publish = Mock()
    runner._begin_capture = Mock()

    runner._apply(
        PlaybackCommand(
            "selection",
            "client",
            "set_action_selection_mode",
            {"mode": "deterministic"},
            None,
        )
    )

    assert runner.sampling_mode == "deterministic"
    assert runner.run_state == "paused"
    session.reset_episode.assert_not_called()
    runner._begin_capture.assert_called_once_with()


def test_action_selection_mode_rejects_unsupported_mode() -> None:
    session = argparse.Namespace(
        config={"game": "Game-v0"},
        step_index=0,
        last_transition=None,
    )
    runner = WebPlaybackRunner(session, human_args(episodes=0), config_text="")
    runner._publish = Mock()

    runner._apply(
        PlaybackCommand(
            "selection",
            "client",
            "set_action_selection_mode",
            {"mode": "unsupported"},
            None,
        )
    )

    assert runner.sampling_mode == "stochastic"
    response = runner.responses.get_nowait().payload
    assert response["ok"] is False
    assert "unsupported action-selection mode" in response["error"]


def test_legacy_termination_condition_command_cannot_rewrite_environment() -> None:
    session = argparse.Namespace(
        config={"game": "Game-v0"},
        step_index=0,
        last_transition=None,
        set_termination_conditions=Mock(),
    )
    runner = WebPlaybackRunner(session, human_args(episodes=0), config_text="")
    runner._publish = Mock()

    runner._apply(
        PlaybackCommand(
            "termination",
            "client",
            "set_termination_conditions",
            {"enabled": ["event:life_loss"]},
            None,
        )
    )

    session.set_termination_conditions.assert_not_called()
    response = runner.responses.get_nowait().payload
    assert response["ok"] is False
    assert response["error"] == "unknown playback command 'set_termination_conditions'"


def test_web_playback_crosses_boundaries_until_stop_condition_matches() -> None:
    from tests.test_play_trajectory import ScriptedSession

    session = ScriptedSession(length=1)
    runner = WebPlaybackRunner(session, human_args(episodes=0), config_text="")
    runner._publish = Mock()
    runner._begin_capture = Mock()
    runner._begin_recording = Mock()

    runner._apply(
        PlaybackCommand(
            "condition",
            "client",
            "set_stop_condition",
            {"source": "episode.terminated == 2"},
            None,
        )
    )
    assert runner.responses.get_nowait().payload["ok"] is True
    runner._apply(PlaybackCommand("play", "client", "play", {}, None))
    assert runner.responses.get_nowait().payload["ok"] is True

    runner._step_once()

    assert runner.run_state == "playing"
    assert runner.awaiting_next_episode is False
    assert runner.stop_conditions.payload()["values"]["episode.terminated"] == 1
    # A completed publication capture remains available instead of being
    # discarded when live playback crosses into the next episode.
    runner._begin_capture.assert_not_called()
    runner._begin_recording.assert_called_once_with()

    runner._step_once()

    assert runner.run_state == "paused"
    assert runner.awaiting_next_episode is True
    assert runner.stop_conditions.payload()["values"]["episode.terminated"] == 2
    assert runner.stop_conditions.payload()["matched"] == {
        "source": "episode.terminated == 2",
        "values": {"episode.terminated": 2},
    }
    snapshot = runner._snapshot_payload(session.last_transition)
    assert snapshot["session"]["stop_condition"] == runner.stop_conditions.payload()
    assert runner._status_message == "stop condition matched · episode.terminated = 2"


def test_invalid_stop_condition_blocks_play_without_using_the_previous_program() -> None:
    session = argparse.Namespace(
        config={"game": "Game-v0"},
        last_transition=None,
    )
    runner = WebPlaybackRunner(session, human_args(episodes=0), config_text="")
    runner._publish = Mock()

    runner._apply(
        PlaybackCommand(
            "condition",
            "client",
            "set_stop_condition",
            {"source": "episode.boundary >="},
            None,
        )
    )

    configured = runner.responses.get_nowait().payload
    assert configured["ok"] is True
    assert runner.stop_conditions.payload()["valid"] is False

    runner._apply(PlaybackCommand("play", "client", "play", {}, None))

    blocked = runner.responses.get_nowait().payload
    assert blocked["ok"] is False
    assert blocked["error"] == "stop condition is invalid: expected a finite number"
    assert runner.run_state == "paused"


def test_stop_condition_cannot_change_while_playback_is_running() -> None:
    session = argparse.Namespace(config={"game": "Game-v0"}, last_transition=None)
    runner = WebPlaybackRunner(session, human_args(episodes=0), config_text="")
    runner._publish = Mock()
    original = runner.stop_conditions.source
    runner.run_state = "playing"

    runner._apply(
        PlaybackCommand(
            "condition",
            "client",
            "set_stop_condition",
            {"source": "episode.boundary >= 2"},
            None,
        )
    )

    assert runner.responses.get_nowait().payload["ok"] is False
    assert runner.stop_conditions.source == original
    assert runner.run_state == "paused"


def test_web_playback_stops_on_the_first_matching_signal_transition() -> None:
    from tests.test_play_trajectory import ScriptedSession

    runner = WebPlaybackRunner(
        ScriptedSession(length=5), human_args(episodes=0), config_text=""
    )
    runner._publish = Mock()
    runner.stop_conditions.set_source("signal >= 2")
    runner.run_state = "playing"

    runner._step_once()
    assert runner.run_state == "playing"
    runner._step_once()

    assert runner.run_state == "paused"
    assert runner.awaiting_next_episode is False
    assert runner.session.step_index == 2
    assert runner._status_message == "stop condition matched · signal = 2"


def test_manual_pause_and_resume_preserve_stop_condition_counts() -> None:
    from tests.test_play_trajectory import ScriptedSession

    runner = WebPlaybackRunner(
        ScriptedSession(length=1), human_args(episodes=0), config_text=""
    )
    runner._publish = Mock()
    runner._begin_capture = Mock()
    runner._begin_recording = Mock()
    runner._apply(
        PlaybackCommand(
            "condition",
            "client",
            "set_stop_condition",
            {"source": "episode.terminated == 2"},
            None,
        )
    )
    assert runner.responses.get_nowait().payload["ok"] is True
    runner._apply(PlaybackCommand("play", "client", "play", {}, None))
    assert runner.responses.get_nowait().payload["ok"] is True

    runner._step_once()
    runner._apply(PlaybackCommand("pause", "client", "pause", {}, None))
    assert runner.responses.get_nowait().payload["ok"] is True
    runner._apply(PlaybackCommand("play", "client", "play", {}, None))
    assert runner.responses.get_nowait().payload["ok"] is True
    runner._step_once()

    assert runner.run_state == "paused"
    assert runner.stop_conditions.payload()["values"]["episode.terminated"] == 2


def test_first_play_starts_a_fresh_generation_after_preflight_steps() -> None:
    from tests.test_play_trajectory import ScriptedSession

    runner = WebPlaybackRunner(
        ScriptedSession(length=1), human_args(episodes=0), config_text=""
    )
    runner._publish = Mock()
    runner._begin_capture = Mock()
    runner._begin_recording = Mock()
    runner._apply(
        PlaybackCommand(
            "condition",
            "client",
            "set_stop_condition",
            {"source": "episode.terminated == 2"},
            None,
        )
    )
    assert runner.responses.get_nowait().payload["ok"] is True
    runner._apply(PlaybackCommand("step", "client", "step", {"count": 1}, None))
    assert runner.responses.get_nowait().payload["ok"] is True
    runner._step_once()
    assert runner.stop_conditions.payload()["values"]["episode.terminated"] == 1

    runner._apply(PlaybackCommand("play", "client", "play", {}, None))

    assert runner.responses.get_nowait().payload["ok"] is True
    assert runner.run_state == "playing"
    assert runner.stop_conditions.payload()["values"]["episode.terminated"] == 0


def test_stop_condition_does_not_shorten_explicit_step() -> None:
    from tests.test_play_trajectory import ScriptedSession

    runner = WebPlaybackRunner(
        ScriptedSession(length=5), human_args(episodes=0), config_text=""
    )
    runner._publish = Mock()
    runner.stop_conditions.set_source("signal >= 1")
    runner._apply(PlaybackCommand("step", "client", "step", {"count": 3}, None))
    assert runner.responses.get_nowait().payload["ok"] is True

    runner._step_once()
    runner._step_once()
    runner._step_once()

    assert runner.session.sequence == 3
    assert runner.run_state == "paused"
    assert runner.stop_conditions.payload()["matched"] is None


def test_stop_condition_does_not_supersede_explicit_continue_target() -> None:
    from tests.test_play_trajectory import ScriptedSession

    runner = WebPlaybackRunner(
        ScriptedSession(length=3), human_args(episodes=0), config_text=""
    )
    runner._publish = Mock()
    runner.stop_conditions.set_source("signal >= 1")
    runner._apply(
        PlaybackCommand("continue", "client", "continue", {"target": "done"}, None)
    )
    assert runner.responses.get_nowait().payload["ok"] is True

    runner._step_once()
    runner._step_once()
    runner._step_once()

    assert runner.session.sequence == 3
    assert runner.run_state == "paused"
    assert runner.stop_conditions.payload()["matched"] is None


def test_dynamic_symbol_ambiguity_does_not_shorten_explicit_step() -> None:
    from tests.test_play_trajectory import ScriptedSession

    runner = WebPlaybackRunner(
        ScriptedSession(length=5), human_args(episodes=0), config_text=""
    )
    runner._publish = Mock()
    runner.stop_conditions.set_source("signal >= 10")
    runner.stop_conditions.observe(events=("signal",), evaluate=False)
    assert runner.stop_conditions.valid is False
    runner._apply(PlaybackCommand("step", "client", "step", {"count": 2}, None))
    assert runner.responses.get_nowait().payload["ok"] is True

    runner._step_once()
    runner._step_once()

    assert runner.session.sequence == 2
    assert runner.run_state == "paused"


def test_episode_limit_remains_a_hard_stop_before_condition_matches() -> None:
    from tests.test_play_trajectory import ScriptedSession

    runner = WebPlaybackRunner(
        ScriptedSession(length=1), human_args(episodes=1), config_text=""
    )
    runner._publish = Mock()
    runner.stop_conditions.set_source("episode.terminated == 2")
    runner.run_state = "playing"

    runner._step_once()

    assert runner.run_state == "paused"
    assert runner.awaiting_next_episode is True
    assert runner._status_message == "episode limit reached (1)"


def test_web_playback_episode_limit_disables_next_episode() -> None:
    from tests.test_play_trajectory import ScriptedSession

    session = ScriptedSession(length=1)
    runner = WebPlaybackRunner(session, human_args(episodes=1), config_text="")
    runner._publish = Mock()
    runner.run_state = "playing"

    runner._step_once()

    assert runner.awaiting_next_episode is True
    assert runner._can_start_next_episode() is False
    assert runner._status_message == "episode limit reached (1)"


def test_human_dataset_recording_defaults_to_web_dashboard() -> None:
    args = build_dataset_parser().parse_args(["record", "local-session", "--env-id", "Game-v0"])

    assert args.agent == "human"
    assert not hasattr(args, "ui")
    assert not hasattr(args, "headless")
    assert args.port == 0
    assert args.no_open is False


def test_dataset_playback_uses_web_runner_and_preserves_recorded_telemetry() -> None:
    rows = [
        {
            "episode_id": "episode-1",
            "step_index": 0,
            "seed": 7,
            "actions": 1,
            "rewards": 2.5,
            "terminations": True,
            "truncations": False,
            "infos": '{"x_pos": 12, "lives": 2}',
            "collector_terminated": False,
            "env_id": "fixture-v0",
            "policy_mode": "random",
        },
        {
            "episode_id": "episode-1",
            "step_index": 1,
            "seed": 7,
            "actions": None,
            "rewards": None,
            "terminations": None,
            "truncations": None,
            "infos": None,
            "collector_terminated": False,
            "env_id": "fixture-v0",
            "policy_mode": "random",
        },
    ]
    frames = [
        np.zeros((4, 5, 3), dtype=np.uint8),
        np.full((4, 5, 3), 17, dtype=np.uint8),
    ]
    runner = DatasetPlaybackRunner(frames, rows, human_args(), fps=30.0)

    runner._publish()
    assert runner.snapshot()["mode"] == "dataset"
    assert runner.snapshot()["session"]["env_id"] == "fixture-v0"
    assert runner.snapshot()["session"]["reward_accounting"]["status"] == "unavailable"
    assert runner.snapshot()["session"]["attribution"]["status"] == "off"
    assert "recorded datasets" in runner.snapshot()["session"]["attribution"]["unavailable_reason"]

    runner._step_once()

    snapshot = runner.snapshot()
    assert snapshot["run_state"] == "paused"
    assert snapshot["session"]["total_reward"] == 2.5
    assert snapshot["transition"]["action_source"] == "recorded"
    assert snapshot["transition"]["signals"] == {"lives": 2.0, "x_pos": 12.0}
    assert snapshot["transition"]["boundary"] is True
    assert snapshot["transition"]["reward"]["raw"] is None


def test_run_web_playback_requests_two_browser_windows_by_default() -> None:
    args = human_args()
    runner = object()
    server = AsyncMock()
    server.run.return_value = 0
    with (
        patch("gradlab.play_web.WebPlaybackRunner", return_value=runner),
        patch("gradlab.play_web.PlaybackWebServer", return_value=server) as server_type,
    ):
        assert run_web_playback(object(), args, config_text="config") == 0

    server_type.assert_called_once_with(runner, args, paired_windows=True)


def test_player_application_requests_two_browser_windows_by_default(tmp_path) -> None:
    args = human_args()
    host, catalog = object(), object()
    server = AsyncMock()
    server.run.return_value = 0
    with patch("gradlab.play_web.PlaybackWebServer", return_value=server) as server_type:
        assert (
            run_web_player_application(
                host,
                args,
                catalog=catalog,
                repo_root=tmp_path,
            )
            == 0
        )
    server_type.assert_called_once_with(
        host,
        args,
        paired_windows=True,
        catalog=catalog,
        repo_root=tmp_path,
    )


def test_source_browser_paths_are_hierarchical_and_url_encoded() -> None:
    run_id = "gradlab-" + "a" * 32
    checkpoint_id = "checkpoint-250000-" + "b" * 16
    variant_id = "goal-variant-" + "c" * 24

    assert source_browser_path(None) == "/"
    assert source_browser_path({"environment_id": "Mario Bros"}) == "/environments/Mario%20Bros"
    assert (
        source_browser_path({"environment_id": "Mario Bros", "goal_id": "Level 1-1"})
        == "/environments/Mario%20Bros/goals/Level%201-1"
    )
    assert (
        source_browser_path(
            {
                "environment_id": "Mario Bros",
                "goal_id": "Level 1-1",
                "goal_variant_id": variant_id,
            }
        )
        == "/environments/Mario%20Bros/goals/Level%201-1"
    )
    assert source_browser_path(
        {
            "environment_id": "Mario Bros",
            "goal_id": "Level 1-1",
            "goal_variant_id": variant_id,
            "run_id": run_id,
        }
    ) == (f"/environments/Mario%20Bros/goals/Level%201-1/variants/{variant_id}/runs/{run_id}")
    assert source_browser_path(
        {
            "environment_id": "Mario Bros",
            "goal_id": "Level 1-1",
            "goal_variant_id": variant_id,
            "run_id": run_id,
            "checkpoint_id": checkpoint_id,
        }
    ) == (
        f"/environments/Mario%20Bros/goals/Level%201-1/variants/{variant_id}"
        f"/runs/{run_id}/checkpoints/{checkpoint_id}"
    )


def test_paired_playback_server_opens_only_player_window() -> None:
    async def scenario() -> None:
        runner = HumanRecordingRunner(FakeHumanSession(), human_args())
        server = PlaybackWebServer(
            runner,
            human_args(no_open=False),
            paired_windows=True,
        )
        with patch("gradlab.play_web.PlaybackBrowser") as browser_type:
            open_browser = browser_type.return_value.open = AsyncMock()
            browser_type.return_value.wait_closed = asyncio.Event().wait
            task = asyncio.create_task(server.run())
            try:
                deadline = asyncio.get_running_loop().time() + 3.0
                while (
                    not server.origin or open_browser.call_count < 1
                ) and asyncio.get_running_loop().time() < deadline:
                    await asyncio.sleep(0.01)
                urls = server.dashboard_urls()
                assert urls == (
                    f"{server.origin}/?workspace=paired#token={server.token}",
                    f"{server.origin}/workspace/stats?workspace=paired#token={server.token}",
                )
                await server._announce_session_change()
                assert [call.args[0] for call in open_browser.call_args_list] == [urls[0]]
            finally:
                runner.stop()
                await asyncio.wait_for(task, timeout=3.0)
            browser_type.return_value.close.assert_called_once()

    asyncio.run(scenario())


def test_browser_button_chords_map_to_declared_discrete_actions() -> None:
    session = argparse.Namespace(action_names=("noop", "right", "right_a", "left"))

    assert _PlaybackSession.manual_action(session, []) == 0
    assert _PlaybackSession.manual_action(session, ["RIGHT", "a"]) == 2


def test_browser_button_chords_map_to_declared_legal_tuple_actions() -> None:
    session = argparse.Namespace(
        action_contract={
            "policy": {
                "space": {"type": "multi_discrete"},
                "semantics": {
                    "status": "available",
                    "legal_entries": [
                        {
                            "value": [0, 0, 0, 0, 0, 0],
                            "semantic_id": "noop",
                            "controls": [{"player": 1, "inputs": []}],
                        },
                        {
                            "value": [0, 2, 0, 1, 0, 0],
                            "semantic_id": "attack_move_left",
                            "controls": [{"player": 1, "inputs": ["a", "left"]}],
                        },
                    ],
                },
            }
        }
    )

    assert _PlaybackSession.manual_action(session, []) == (0, 0, 0, 0, 0, 0)
    assert _PlaybackSession.manual_action(session, ["LEFT", "a"]) == (0, 2, 0, 1, 0, 0)


def test_frame_encoder_emits_versioned_latest_only_png_packet() -> None:
    encoder = FrameEncoder()
    encoder.start()
    try:
        encoder.submit(FRAME_GAME, 7, np.full((3, 4, 3), 91, dtype=np.uint8))
        deadline = time.monotonic() + 2.0
        while FRAME_GAME not in encoder.latest() and time.monotonic() < deadline:
            time.sleep(0.005)
        sequence, packet = encoder.latest()[FRAME_GAME]
    finally:
        encoder.close()

    magic, kind, codec, flags, session_epoch, header_sequence, generation = FRAME_HEADER.unpack(
        packet[: FRAME_HEADER.size]
    )
    image = Image.open(io.BytesIO(packet[FRAME_HEADER.size :]))
    assert (magic, kind, codec, flags, session_epoch, header_sequence, generation, sequence) == (
        FRAME_MAGIC,
        FRAME_GAME,
        FRAME_CODEC_PNG,
        0,
        0,
        7,
        0,
        7,
    )
    assert image.size == (4, 3)


def test_frame_encoder_batches_game_and_observation_at_one_transition() -> None:
    encoder = FrameEncoder()
    encoder.start()
    try:
        encoder.submit_batch(
            11,
            {
                FRAME_GAME: np.full((3, 4, 3), 91, dtype=np.uint8),
                FRAME_OBSERVATION: np.full((5, 6, 3), 37, dtype=np.uint8),
            },
        )
        deadline = time.monotonic() + 2.0
        while (
            set(encoder.latest()) != {FRAME_GAME, FRAME_OBSERVATION} and time.monotonic() < deadline
        ):
            time.sleep(0.005)
        latest = encoder.latest()
    finally:
        encoder.close()

    assert set(latest) == {FRAME_GAME, FRAME_OBSERVATION}
    for kind, (sequence, packet) in latest.items():
        (
            magic,
            header_kind,
            codec,
            flags,
            session_epoch,
            header_sequence,
            generation,
        ) = FRAME_HEADER.unpack(packet[: FRAME_HEADER.size])
        assert (
            magic,
            header_kind,
            codec,
            flags,
            session_epoch,
            header_sequence,
            generation,
            sequence,
        ) == (FRAME_MAGIC, kind, FRAME_CODEC_PNG, 0, 0, 11, 0, 11)


def test_frame_encoder_merges_late_generated_frames_and_replaces_same_generation() -> None:
    encoder = FrameEncoder()
    encoder.start()
    try:
        encoder.submit_batch(
            4,
            {
                FRAME_GAME: np.full((3, 4, 3), 10, dtype=np.uint8),
                FRAME_OBSERVATION: np.full((3, 4, 3), 20, dtype=np.uint8),
            },
        )
        encoder.submit(
            FRAME_ATTRIBUTION,
            4,
            np.full((3, 4, 4), 30, dtype=np.uint8),
            generation=1,
        )
        encoder.submit(
            FRAME_ATTRIBUTION,
            4,
            np.full((3, 4, 4), 40, dtype=np.uint8),
            generation=2,
        )
        encoder.submit(
            FRAME_CNN_INSPECTION,
            4,
            np.full((6, 8, 4), 50, dtype=np.uint8),
            generation=3,
        )
        retained = encoder.retained(
            4,
            timeout=2.0,
            kinds={
                FRAME_GAME,
                FRAME_OBSERVATION,
                FRAME_ATTRIBUTION,
                FRAME_CNN_INSPECTION,
            },
        )
    finally:
        encoder.close()

    assert set(retained) == {
        FRAME_GAME,
        FRAME_OBSERVATION,
        FRAME_ATTRIBUTION,
        FRAME_CNN_INSPECTION,
    }
    attribution_packet = retained[FRAME_ATTRIBUTION][1]
    header = FRAME_HEADER.unpack(attribution_packet[: FRAME_HEADER.size])
    assert header[-2:] == (4, 2)
    image = Image.open(io.BytesIO(attribution_packet[FRAME_HEADER.size :]))
    assert image.mode == "RGBA"
    cnn_packet = retained[FRAME_CNN_INSPECTION][1]
    cnn_header = FRAME_HEADER.unpack(cnn_packet[: FRAME_HEADER.size])
    assert cnn_header[-2:] == (4, 3)
    cnn_image = Image.open(io.BytesIO(cnn_packet[FRAME_HEADER.size :]))
    assert cnn_image.mode == "RGBA"


def test_frame_encoder_retains_every_rapidly_submitted_observation() -> None:
    encoder = FrameEncoder()
    encoder.start()
    try:
        for sequence in range(96):
            encoder.submit_batch(
                sequence,
                {
                    FRAME_GAME: np.full((3, 4, 3), sequence, dtype=np.uint8),
                    FRAME_OBSERVATION: np.full((5, 6, 3), sequence, dtype=np.uint8),
                },
            )
        deadline = time.monotonic() + 5.0
        while not encoder.retained(95) and time.monotonic() < deadline:
            time.sleep(0.005)
        retained = [encoder.retained(sequence) for sequence in range(96)]
    finally:
        encoder.close()

    assert all(set(frames) == {FRAME_GAME, FRAME_OBSERVATION} for frames in retained)
    assert all(frames[FRAME_OBSERVATION][0] == sequence for sequence, frames in enumerate(retained))


@pytest.mark.parametrize("paired", [False, True])
@pytest.mark.parametrize("debug", [False, True])
def test_player_connection_and_checkpoint_load_wait_for_explicit_play(paired, debug) -> None:
    async def scenario() -> None:
        args = human_args(debug=debug)
        runner = HumanRecordingRunner(FakeHumanSession(), args)
        runner.submit = Mock(wraps=runner.submit)
        server = PlaybackWebServer(runner, args, paired_windows=paired)
        task = asyncio.create_task(server.run())

        async def receive_type(socket, kind):
            async with asyncio.timeout(2):
                while True:
                    message = await socket.receive()
                    if message.type == WSMsgType.TEXT and message.json()["type"] == kind:
                        return message.json()

        try:
            async with asyncio.timeout(3):
                while not server.origin:
                    await asyncio.sleep(0.01)
            async with ClientSession() as client:

                async def connect(window):
                    socket = await client.ws_connect(f"{server.origin}/ws", origin=server.origin)
                    await socket.send_json(
                        {
                            "type": "hello",
                            "token": server.token,
                            "workspace_id": "workspace",
                            "window_id": window,
                            "subscriptions": ["telemetry"],
                        }
                    )
                    await receive_type(socket, "welcome")
                    await receive_type(socket, "snapshot")
                    return socket

                main = await connect("main")
                if paired:
                    await connect("stats")
                # Connecting an additional viewer must not start the prepared runner.
                await connect("observer")
                assert runner.run_state == "paused"
                runner.submit.assert_not_called()

                # Exercise the checkpoint-ready notification path in the real server pump.
                runner.session_epoch = 1
                runner.session_change = 1
                await receive_type(main, "session_changed")
                await receive_type(main, "history")
                assert runner.run_state == "paused"
                runner.submit.assert_not_called()

                await main.send_json(
                    {"type": "command", "id": "user-play", "name": "play", "payload": {}}
                )
                result = await receive_type(main, "command_result")
                assert result["id"] == "user-play"
                assert result["ok"] is True
                assert [call.args[0].name for call in runner.submit.call_args_list] == ["play"]
        finally:
            server.stop_event.set()
            await task

    asyncio.run(scenario())


@pytest.mark.parametrize("cancel", [False, True])
def test_shutdown_drains_disconnect_handlers_before_stopping_worker(cancel, caplog) -> None:
    async def scenario() -> None:
        runner = HumanRecordingRunner(FakeHumanSession(), human_args())
        runner.stop = Mock(wraps=runner.stop)
        server = PlaybackWebServer(runner, human_args())
        sync_processing = server._sync_player_processing
        disconnected = asyncio.Event()

        async def delayed_disconnect() -> None:
            if not server.clients:
                # Keep request cleanup alive after the websocket close handshake.
                await asyncio.sleep(0.05)
                assert not runner.stop.called
                disconnected.set()
            await sync_processing()

        server._sync_player_processing = delayed_disconnect
        task = asyncio.create_task(server.run())
        try:
            async with asyncio.timeout(3):
                while not server.origin:
                    await asyncio.sleep(0.01)
                async with ClientSession() as client:
                    socket = await client.ws_connect(f"{server.origin}/ws", origin=server.origin)
                    await socket.send_json({"type": "hello", "token": server.token})
                    while True:
                        message = await socket.receive()
                        if message.type == WSMsgType.TEXT and message.json()["type"] == "welcome":
                            break
                    if cancel:
                        task.cancel()
                    else:
                        server.stop_event.set()
                    while (await socket.receive()).type != WSMsgType.CLOSE:
                        pass
                    if cancel:
                        with pytest.raises(asyncio.CancelledError):
                            await task
                    else:
                        await task
                    assert disconnected.is_set()
                    runner.stop.assert_called_once()
        finally:
            server.stop_event.set()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(scenario())
    assert "Error handling request" not in caplog.text


def test_server_aggregates_processing_only_from_connected_windows() -> None:
    configured = []
    runner = argparse.Namespace(
        session_change=0,
        set_processing=lambda features: configured.append(frozenset(features)),
    )
    server = PlaybackWebServer(runner, human_args())
    server.clients = {
        "main": argparse.Namespace(processing=frozenset({"game"})),
        "stats": argparse.Namespace(processing=frozenset({"policy", "history"})),
    }

    asyncio.run(server._sync_player_processing())

    assert configured == [frozenset({"game", "policy", "history"})]


def test_observation_cnn_subscription_does_not_create_cnn_processing_demand() -> None:
    configured = []
    runner = argparse.Namespace(
        session_change=0,
        set_processing=lambda features: configured.append(frozenset(features)),
    )
    server = PlaybackWebServer(runner, human_args())
    server.clients = {
        "observation": argparse.Namespace(
            processing=frozenset({"observation", "attribution"}),
            subscriptions=frozenset({"observation", "attribution", "cnn-inspection"}),
        ),
        "cnn": argparse.Namespace(
            processing=frozenset({"cnn-inspection"}),
            subscriptions=frozenset({"cnn-inspection"}),
        ),
    }

    asyncio.run(server._sync_player_processing())
    del server.clients["cnn"]
    asyncio.run(server._sync_player_processing())

    assert configured == [
        frozenset({"observation", "attribution", "cnn-inspection"}),
        frozenset({"observation", "attribution"}),
    ]


def test_transition_payload_keeps_before_decision_after_alignment() -> None:
    transition = _PlaybackTransition(
        sequence=3,
        episode=1,
        step=3,
        seed=40_000,
        start_id="Level1-1",
        model_obs=np.zeros((1, 4, 84, 84), dtype=np.uint8),
        decision=None,
        action_source="human",
        executed_action=2,
        diagnostics=None,
        info={"x_pos": 12, "credential_token": "do-not-stream"},
        before_frame=np.zeros((2, 2, 3), dtype=np.uint8),
        after_frame=np.ones((2, 2, 3), dtype=np.uint8),
        before_frames=(np.zeros((2, 2, 1), dtype=np.uint8),),
        after_frames=(np.ones((2, 2, 1), dtype=np.uint8),),
        attribution=None,
        pre_task="Level1-1",
        next_task="Level1-1",
        reward=1.5,
        total_reward=4.0,
        max_x_pos=12,
        terminated=False,
        truncated=False,
        completed=False,
        boundary=False,
    )

    payload = transition_payload(transition)

    assert payload["sequence"] == 3
    assert payload["before"]["task"] == "Level1-1"
    assert payload["decision"] is None
    assert payload["after"]["task"] == "Level1-1"
    assert payload["after"]["frame_role"] == "after_action_observation"
    assert payload["signals"]["x_pos"] == 12.0
    assert payload["info"]["credential_token"] == "<redacted>"


def test_transition_payload_skips_disabled_panel_processors() -> None:
    transition = _PlaybackTransition(
        sequence=3,
        episode=1,
        step=3,
        seed=40_000,
        start_id="Level1-1",
        model_obs=np.zeros((1, 4, 84, 84), dtype=np.uint8),
        decision=PolicyDecision(
            raw_action=np.asarray(1),
            executed_action=np.asarray(1),
            action_selection_mode="stochastic",
        ),
        action_source="policy",
        executed_action=1,
        diagnostics=None,
        info={"x_pos": 12},
        before_frame=np.zeros((2, 2, 3), dtype=np.uint8),
        after_frame=np.ones((2, 2, 3), dtype=np.uint8),
        before_frames=(np.zeros((2, 2, 1), dtype=np.uint8),),
        after_frames=(np.ones((2, 2, 1), dtype=np.uint8),),
        attribution=None,
        pre_task="Level1-1",
        next_task="Level1-1",
        reward=1.5,
        total_reward=4.0,
        max_x_pos=12,
        terminated=False,
        truncated=False,
        completed=False,
        boundary=False,
    )

    with (
        patch("gradlab.play_engine.model_input_lines", side_effect=AssertionError),
        patch("gradlab.play_engine._numeric_signals", side_effect=AssertionError),
        patch("gradlab.play_engine._reward_accounting_payload", side_effect=AssertionError),
        patch("gradlab.play_engine._decision_payload", side_effect=AssertionError),
    ):
        payload = transition_payload(transition, processing=())

    assert payload["decision"] is None
    assert payload["executed_action"] is None
    assert payload["before"]["model_input"] == []
    assert payload["reward"]["shaped"] is None
    assert payload["signals"] == {}
    assert payload["info"] == {}


def test_transition_payload_includes_policy_input_for_observation_processing() -> None:
    transition = _PlaybackTransition(
        sequence=3,
        episode=1,
        step=3,
        seed=40_000,
        start_id="Level1-1",
        model_obs=np.asarray([[1, 2]], dtype=np.uint8),
        decision=None,
        action_source="policy",
        executed_action=1,
        diagnostics=None,
        info={},
        before_frame=None,
        after_frame=None,
        before_frames=(),
        after_frames=(),
        attribution=None,
        pre_task=None,
        next_task=None,
        reward=0.0,
        total_reward=0.0,
        max_x_pos=0,
        terminated=False,
        truncated=False,
        completed=False,
        boundary=False,
    )

    payload = transition_payload(transition, processing={"observation"})

    assert payload["before"]["model_input"] == [
        "observation: shape=(1, 2) dtype=uint8 values=[[1,2]]"
    ]


@pytest.mark.parametrize(
    "processing,seeking",
    [
        (frozenset({"observation"}), False),
        (frozenset(), True),
    ],
)
def test_playback_transition_keeps_seek_frames_and_policy_input_without_raw_context(
    processing, seeking
) -> None:
    class Env:
        def step(self, action):
            self.action = action
            return (
                np.full((1, 4, 2, 2), 7, dtype=np.uint8),
                np.asarray([0.0]),
                np.asarray([False]),
                [{}],
            )

        @staticmethod
        def take_step_diagnostics():
            return None

        @staticmethod
        def drain_records():
            return []

        @staticmethod
        def get_images():
            return [np.zeros((2, 2, 3), dtype=np.uint8)]

    model_obs = np.arange(16, dtype=np.uint8).reshape(1, 4, 2, 2)
    session = argparse.Namespace(
        processing_features=processing,
        trajectory_seeking=seeking,
        model_obs=model_obs,
        active_task=None,
        current_frame=np.zeros((2, 2, 3), dtype=np.uint8),
        frames=tuple(model_obs[0, index, ..., None] for index in range(4)),
        _frame_tuple=_PlaybackSession._frame_tuple,
        env=Env(),
        total_reward=0.0,
        max_x_pos=0,
        config=argparse.Namespace(
            env_provider="env-stableretro-turbo",
            game="SuperMarioBros-Nes-v0",
        ),
        _update_conditioning=lambda _info: None,
        policy_obs=None,
        sequence=0,
        episode=1,
        step_index=0,
        active_seed=40_000,
        attribution_mode="none",
        attribution_status="off",
        attribution_error=None,
        attribution_generation=0,
        attribution_interval=1,
        cnn_enabled=False,
        cnn_status="off",
        cnn_error=None,
        cnn_layer_id=None,
        cnn_generation=0,
        cnn_interval=1,
        last_transition=None,
    )

    transition = _PlaybackSession._advance(
        session,
        decision=None,
        executed_action=0,
        action_source="policy",
    )

    assert len(transition.before_frames) == 4
    assert np.array_equal(transition.model_obs, model_obs)
    assert transition.model_obs is not model_obs
    assert transition.before_frame is None
    assert transition.next_model_obs is None


@pytest.mark.parametrize("recording", [False, True])
def test_playback_transition_bootstraps_truncation_from_exact_final_policy_input(recording) -> None:
    final_observation = np.asarray([9.0, 8.0, 7.0, 6.0], dtype=np.float32)
    reset_observation = np.zeros((1, 4), dtype=np.float32)
    observed: list[np.ndarray] = []

    class Env:
        def step(self, action):
            self.action = action
            return (
                reset_observation,
                np.asarray([2.0]),
                np.asarray([True]),
                [
                    {
                        "TimeLimit.truncated": True,
                        "terminal_observation": final_observation,
                        "reset_info": {},
                    }
                ],
            )

        @staticmethod
        def take_step_diagnostics():
            return None

        @staticmethod
        def drain_records():
            return []

    class Runtime:
        capabilities = argparse.Namespace(introspection=frozenset({"state_value"}))

        @staticmethod
        def state_values(observation):
            observed.append(np.asarray(observation).copy())
            return np.asarray([7.5])

    session = argparse.Namespace(
        trajectory_recording=recording,
        processing_features=frozenset() if recording else frozenset({"critic-calibration", "policy"}),
        model_obs=np.ones((1, 4), dtype=np.float32),
        model=argparse.Namespace(
            observation_space=argparse.Namespace(),
        ),
        policy_runtime=Runtime(),
        active_task=None,
        active_task_state=None,
        active_info_value=None,
        current_frame=None,
        frames=(),
        _frame_tuple=_PlaybackSession._frame_tuple,
        env=Env(),
        total_reward=0.0,
        max_x_pos=0,
        config=argparse.Namespace(env_provider="gymnasium", game="CartPole-v1"),
        _update_conditioning=lambda _info: None,
        policy_obs=None,
        sequence=0,
        episode=1,
        step_index=0,
        active_seed=40_000,
        attribution_mode="none",
        attribution_status="off",
        attribution_error=None,
        attribution_generation=0,
        attribution_interval=1,
        cnn_enabled=False,
        cnn_status="off",
        cnn_error=None,
        cnn_layer_id=None,
        cnn_generation=0,
        cnn_interval=1,
        last_transition=None,
    )

    transition = _PlaybackSession._advance(
        session,
        decision=None,
        executed_action=0,
        action_source="policy",
    )

    assert len(observed) == 1
    np.testing.assert_array_equal(observed[0], final_observation)
    assert transition.return_bootstrap_value == 7.5
    assert transition.return_bootstrap_reason is None


def test_reward_accounting_contract_uses_scale_then_clip_from_materialized_config() -> None:
    contract = reward_accounting_contract(
        argparse.Namespace(task={"reward": {"reward_scale": 0.4, "reward_clip": [-1, 1]}})
    )

    assert contract == {
        "status": "available",
        "reason": None,
        "reward_scale": 0.4,
        "clip_bounds": [-1.0, 1.0],
    }


def test_transition_reward_accounting_uses_only_declared_reward_components() -> None:
    base = _PlaybackTransition(
        sequence=3,
        episode=1,
        step=3,
        seed=40_000,
        start_id="Level1-1",
        model_obs=np.zeros((1, 4, 84, 84), dtype=np.uint8),
        decision=None,
        action_source="policy",
        executed_action=2,
        diagnostics=None,
        info={},
        before_frame=None,
        after_frame=None,
        before_frames=(),
        after_frames=(),
        attribution=None,
        pre_task="Level1-1",
        next_task="Level1-1",
        reward=1.0,
        total_reward=4.0,
        max_x_pos=12,
        terminated=False,
        truncated=False,
        completed=False,
        boundary=False,
    )
    diagnostics = argparse.Namespace(
        provider_reward=0.0,
        reward=1.0,
        outcome=argparse.Namespace(name="continuing"),
        task_metrics={
            "raw_reward": 4.0,
            "progress_component": 99.0,
            "native_reward_component": 1.0,
            "progress_reward_component": 4.0,
            "death_penalty_component": -1.0,
            "kill_reward_component": 2.0,
            "weapon_hold_reward_component": 0.002,
            "unknown_reward_component": 500.0,
        },
        event_transitions={},
        provider_terminated=False,
        provider_truncated=False,
        task_terminated=False,
        task_truncated=False,
        events=(),
    )

    payload = transition_payload(
        replace(base, diagnostics=diagnostics),
        reward_accounting={
            "status": "available",
            "reason": None,
            "reward_scale": 0.5,
            "clip_bounds": [-1.0, 1.0],
        },
    )

    assert payload["reward"]["raw"] == 4.0
    assert payload["reward"]["components"] == {
        "native_reward": 1.0,
        "progress_reward": 4.0,
        "death_penalty": -1.0,
        "kill_reward": 2.0,
        "weapon_hold_reward": 0.002,
    }
    assert payload["reward"]["accounting_error"] is None


def test_active_reward_transform_fails_closed_without_raw_reward() -> None:
    transition = _PlaybackTransition(
        sequence=1,
        episode=1,
        step=1,
        seed=1,
        start_id=None,
        model_obs=np.zeros((1, 1), dtype=np.uint8),
        decision=None,
        action_source="policy",
        executed_action=0,
        diagnostics=None,
        info={},
        before_frame=None,
        after_frame=None,
        before_frames=(),
        after_frames=(),
        attribution=None,
        pre_task=None,
        next_task=None,
        reward=1.0,
        total_reward=1.0,
        max_x_pos=0,
        terminated=False,
        truncated=False,
        completed=False,
        boundary=False,
    )

    payload = transition_payload(
        transition,
        reward_accounting={
            "status": "available",
            "reason": None,
            "reward_scale": 0.5,
            "clip_bounds": None,
        },
    )

    assert payload["reward"]["raw"] is None
    assert "raw_reward is missing" in payload["reward"]["accounting_error"]


def test_history_point_keeps_policy_and_executed_actions_distinct() -> None:
    point = history_point_payload(
        {
            "sequence": 8,
            "episode": 2,
            "step": 4,
            "decision": {
                "selected_action": 3,
                "value": 1.25,
                "entropy": 0.4,
                "log_probability": -0.7,
            },
            "executed_action": 1,
            "action_source": "human_override",
            "reward": {
                "provider": 2.0,
                "shaped": 1.5,
                "return": 7.0,
                "components": {"progress": 1.5},
            },
            "outcome": "continuing",
            "events": ["coin"],
            "boundary": False,
            "signals": {"x_pos": 12.0},
        }
    )

    assert point["policy_action"] == 3
    assert point["executed_action"] == 1
    assert point["action_source"] == "human_override"
    assert point["log_probability"] == -0.7
    assert point["outcome"] == "continuing"
    assert "action" not in point


def test_human_recording_runner_requires_fresh_focus_and_streams_transition_stats() -> None:
    runner = HumanRecordingRunner(FakeHumanSession(), human_args())
    frame = np.zeros((4, 5, 3), dtype=np.uint8)
    runner.start()
    try:
        runner.submit(PlaybackCommand("play", "client", "play", {"driver": "human"}, None))
        runner.update_input(["right", "a"], focused=True)
        action, keep_recording = runner.action(frame)
        runner.observe_transition(
            reward=2.5,
            terminated=False,
            truncated=False,
            info={"x_pos": 11},
            next_frame=np.ones_like(frame),
        )
        snapshot = runner.snapshot()
    finally:
        runner.stop()

    assert keep_recording
    assert action == ("A", "RIGHT")
    assert snapshot["mode"] == "recording"
    assert snapshot["interactive"] is True
    assert snapshot["session"]["env_id"] == "Game-v0"
    assert snapshot["session"]["reward_accounting"]["status"] == "unavailable"
    assert snapshot["session"]["attribution"]["status"] == "off"
    assert "human recording" in snapshot["session"]["attribution"]["unavailable_reason"]
    assert snapshot["transition"]["reward"]["return"] == 2.5
    assert snapshot["transition"]["reward"]["raw"] is None
    assert snapshot["transition"]["signals"] == {"x_pos": 11.0}
    assert snapshot["history_point"]["executed_action"] == ["A", "RIGHT"]
    assert snapshot["history_point"]["policy_action"] is None
    assert runner.history_payload()["points"][0]["action_source"] == "human"


def test_youtube_oauth_callback_returns_to_authenticated_player(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server = PlaybackWebServer(argparse.Namespace(session_change=0), human_args())
    server.token = "session-token"
    server.publication_authority_client_id = "client-1"
    server.control_epoch = 3
    transaction = Mock()
    server._oauth_transactions["oauth-state"] = transaction
    paths = argparse.Namespace(
        root=Path("/private/config"),
        client=Path("/private/config/youtube_client_secret.json"),
        token=Path("/private/config/youtube_token.json"),
        lock=Path("/private/config/youtube_token.lock"),
    )
    saved: dict[str, object] = {}

    monkeypatch.setattr("gradlab.play_web.youtube_credential_paths", lambda: paths)
    monkeypatch.setattr("gradlab.play_web.credential_lock", lambda _path: nullcontext())
    monkeypatch.setattr(
        "gradlab.play_web.load_private_json",
        lambda _path, *, root: {"installed": {"client_id": "id"}},
    )
    monkeypatch.setattr(
        "gradlab.play_web.exchange_oauth_code",
        lambda _config, _transaction, *, code: {"access_token": code},
    )
    monkeypatch.setattr(
        "gradlab.play_web.save_private_json",
        lambda path, value, *, root: saved.update(path=path, value=value, root=root),
    )

    async def scenario() -> None:
        request = argparse.Namespace(query={"state": "oauth-state", "code": "code"})
        with pytest.raises(web.HTTPSeeOther) as redirect:
            await server.publication_oauth_callback(request)
        assert redirect.value.headers["Location"] == (
            "/publication/oauth/complete#token=session-token"
        )

    asyncio.run(scenario())

    transaction.validate_authority.assert_called_once_with("client-1", 3)
    assert saved == {
        "path": paths.token,
        "value": {"access_token": "code"},
        "root": paths.root,
    }


def test_loopback_server_requires_exact_origin_and_fragment_token() -> None:
    async def scenario() -> None:
        runner = HumanRecordingRunner(FakeHumanSession(), human_args())
        runner.submit = Mock(wraps=runner.submit)
        server = PlaybackWebServer(runner, human_args())
        task = asyncio.create_task(server.run())
        try:
            deadline = asyncio.get_running_loop().time() + 3.0
            while not server.origin and asyncio.get_running_loop().time() < deadline:
                await asyncio.sleep(0.01)
            assert server.origin.startswith("http://127.0.0.1:")
            runner.encoder.submit(FRAME_GAME, 0, np.zeros((2, 3, 3), dtype=np.uint8))
            while FRAME_GAME not in runner.encoder.latest():
                await asyncio.sleep(0.005)
            async with ClientSession() as client:
                response = await client.get(server.origin)
                assert response.status == 200
                assert response.headers["Cache-Control"] == "no-store"
                assert response.headers["Cross-Origin-Opener-Policy"] == (
                    "same-origin-allow-popups"
                )
                assert "frame-ancestors 'none'" in response.headers["Content-Security-Policy"]
                oauth_complete = await client.get(f"{server.origin}/publication/oauth/complete")
                assert oauth_complete.status == 200
                assert oauth_complete.headers["Cross-Origin-Opener-Policy"] == (
                    "same-origin-allow-popups"
                )
                assert "Authorization complete" in await oauth_complete.text()
                icon_response = await client.get(f"{server.origin}/assets/tabler-icons.svg")
                assert icon_response.status == 200
                assert "image/svg+xml" in icon_response.headers["Content-Type"]
                assert 'id="ti-player-play"' in await icon_response.text()
                favicon_response = await client.get(f"{server.origin}/assets/favicon.svg")
                assert favicon_response.status == 200
                assert "image/svg+xml" in favicon_response.headers["Content-Type"]
                font_response = await client.get(
                    f"{server.origin}/assets/fonts/InterVariable.woff2"
                )
                assert font_response.status == 200
                assert font_response.headers["Content-Type"] == "font/woff2"
                assert "default-src 'self'" in font_response.headers["Content-Security-Policy"]
                panel_response = await client.get(f"{server.origin}/assets/sources/browser.js")
                assert panel_response.status == 200
                assert "javascript" in panel_response.headers["Content-Type"]
                assert await panel_response.text()
                try:
                    await client.ws_connect(f"{server.origin}/ws", origin="http://example.test")
                except WSServerHandshakeError as exc:
                    assert exc.status == 403
                else:
                    raise AssertionError("cross-origin websocket unexpectedly connected")

                socket = await client.ws_connect(f"{server.origin}/ws", origin=server.origin)
                await socket.send_json(
                    {
                        "type": "hello",
                        "token": server.token,
                        "subscriptions": ["telemetry", "game"],
                    }
                )
                received_types = set()
                received_frame = False
                for _ in range(6):
                    message = await asyncio.wait_for(socket.receive(), timeout=2.0)
                    if message.type == WSMsgType.TEXT:
                        received_types.add(message.json()["type"])
                    elif message.type == WSMsgType.BINARY:
                        received_frame = True
                    if {"welcome", "snapshot"}.issubset(received_types) and received_frame:
                        break
                assert {"welcome", "snapshot"}.issubset(received_types)
                assert received_frame

                observer = await client.ws_connect(f"{server.origin}/ws", origin=server.origin)
                await observer.send_json(
                    {
                        "type": "hello",
                        "token": server.token,
                        "subscriptions": ["telemetry"],
                    }
                )
                observer_snapshot = None
                for _ in range(4):
                    message = await asyncio.wait_for(observer.receive(), timeout=2.0)
                    if message.type == WSMsgType.TEXT and message.json()["type"] == "snapshot":
                        observer_snapshot = message.json()
                        break
                assert observer_snapshot is not None
                assert observer_snapshot["control"]["has_control"] is False

                await observer.send_json(
                    {"type": "subscribe", "subscriptions": ["telemetry", "game"]}
                )
                observer_received_latest_frame = False
                for _ in range(4):
                    message = await asyncio.wait_for(observer.receive(), timeout=2.0)
                    if message.type == WSMsgType.BINARY:
                        observer_received_latest_frame = True
                        break
                assert observer_received_latest_frame

                runner.encoder.submit(
                    FRAME_GAME,
                    1,
                    np.full((2, 3, 3), 1, dtype=np.uint8),
                )
                while runner.encoder.latest()[FRAME_GAME][0] != 1:
                    await asyncio.sleep(0.005)
                await observer.send_json(
                    {
                        "type": "inspection_frames",
                        "session_epoch": 0,
                        "sequence": 0,
                        "kinds": [FRAME_GAME],
                    }
                )
                historical_sequence = None
                for _ in range(6):
                    message = await asyncio.wait_for(observer.receive(), timeout=2.0)
                    if message.type != WSMsgType.BINARY:
                        continue
                    historical_sequence = FRAME_HEADER.unpack_from(message.data)[5]
                    if historical_sequence == 0:
                        break
                assert historical_sequence == 0

                await observer.send_json({"type": "acquire_control"})
                acquired_snapshot = None
                for _ in range(3):
                    message = await asyncio.wait_for(observer.receive(), timeout=2.0)
                    if message.type == WSMsgType.TEXT and message.json()["type"] == "snapshot":
                        acquired_snapshot = message.json()
                        break
                assert acquired_snapshot is not None
                assert acquired_snapshot["control"]["has_control"] is True
                assert acquired_snapshot["control_epoch"] > observer_snapshot["control_epoch"]
                assert any(
                    call.args[0].name == "pause"
                    for call in runner.submit.call_args_list
                )

                sibling = await client.ws_connect(f"{server.origin}/ws", origin=server.origin)
                await sibling.send_json(
                    {
                        "type": "hello",
                        "token": server.token,
                        "subscriptions": ["telemetry"],
                        "workspace_id": acquired_snapshot["control"]["workspace_id"],
                        "window_id": "analysis-window",
                    }
                )
                sibling_snapshot = None
                for _ in range(4):
                    message = await asyncio.wait_for(sibling.receive(), timeout=2.0)
                    if message.type == WSMsgType.TEXT and message.json()["type"] == "snapshot":
                        sibling_snapshot = message.json()
                        break
                assert sibling_snapshot is not None
                assert sibling_snapshot["control"]["has_control"] is True
                assert sibling_snapshot["control"]["window_id"] == "analysis-window"
                await sibling.close()

                await observer.send_json(
                    {"type": "command", "id": "stop", "name": "stop", "payload": {}}
                )
                await observer.close()
                await socket.close()
            await asyncio.wait_for(task, timeout=3.0)
        finally:
            runner.stop()
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    asyncio.run(scenario())


def test_publication_authority_is_exact_tab_private_and_rotates(tmp_path: Path) -> None:
    class FakePublicationService:
        @staticmethod
        def current():
            return {"available": True, "capture": {"capture_id": "capture-test"}, "job": None}

    async def receive_type(socket, expected):
        for _ in range(12):
            message = await asyncio.wait_for(socket.receive(), timeout=2.0)
            if message.type == WSMsgType.TEXT and message.json().get("type") == expected:
                return message.json()
        raise AssertionError(f"did not receive {expected}")

    async def scenario() -> None:
        runner = HumanRecordingRunner(FakeHumanSession(), human_args())
        server = PlaybackWebServer(
            runner,
            human_args(),
            repo_root=tmp_path,
            publication_factory=lambda **_kwargs: FakePublicationService(),
        )
        task = asyncio.create_task(server.run())
        try:
            deadline = asyncio.get_running_loop().time() + 3.0
            while not server.origin and asyncio.get_running_loop().time() < deadline:
                await asyncio.sleep(0.01)
            async with ClientSession() as client:
                first = await client.ws_connect(f"{server.origin}/ws", origin=server.origin)
                await first.send_json(
                    {
                        "type": "hello",
                        "token": server.token,
                        "workspace_id": "shared",
                        "window_id": "main",
                    }
                )
                welcome = await receive_type(first, "welcome")
                first_authority = await receive_type(first, "publication_authority")
                assert first_authority["has_authority"] is True
                assert first_authority["capability"]

                second = await client.ws_connect(f"{server.origin}/ws", origin=server.origin)
                await second.send_json(
                    {
                        "type": "hello",
                        "token": server.token,
                        "workspace_id": "shared",
                        "window_id": "stats",
                    }
                )
                second_welcome = await receive_type(second, "welcome")
                second_snapshot = await receive_type(second, "snapshot")
                assert second_snapshot["control"]["has_control"] is True
                assert second_snapshot["publication"]["has_authority"] is False

                denied = await client.get(
                    f"{server.origin}/api/publication/current",
                    headers={
                        "Origin": server.origin,
                        "Authorization": f"Bearer {server.token}",
                        "X-Gradlab-Client": second_welcome["client_id"],
                        "X-Gradlab-Control-Epoch": str(second_snapshot["control_epoch"]),
                        "X-Gradlab-Publication-Capability": first_authority["capability"],
                    },
                )
                assert denied.status == 403

                await second.send_json({"type": "acquire_control"})
                second_authority = await receive_type(second, "publication_authority")
                assert second_authority["has_authority"] is True
                assert second_authority["capability"] != first_authority["capability"]
                allowed = await client.get(
                    f"{server.origin}/api/publication/current",
                    headers={
                        "Origin": server.origin,
                        "Authorization": f"Bearer {server.token}",
                        "X-Gradlab-Client": second_welcome["client_id"],
                        "X-Gradlab-Control-Epoch": str(second_authority["control_epoch"]),
                        "X-Gradlab-Publication-Capability": second_authority["capability"],
                    },
                )
                assert allowed.status == 200
                allowed_data = await allowed.json()
                assert "capture" in allowed_data, allowed_data
                assert allowed_data["capture"]["capture_id"] == "capture-test", allowed_data

                await second.close()
                await asyncio.sleep(0.05)
                stale = await client.get(
                    f"{server.origin}/api/publication/current",
                    headers={
                        "Origin": server.origin,
                        "Authorization": f"Bearer {server.token}",
                        "X-Gradlab-Client": welcome["client_id"],
                        "X-Gradlab-Control-Epoch": str(first_authority["control_epoch"]),
                        "X-Gradlab-Publication-Capability": first_authority["capability"],
                    },
                )
                assert stale.status == 403
                await first.send_json(
                    {"type": "command", "id": "stop", "name": "stop", "payload": {}}
                )
                await first.close()
            await asyncio.wait_for(task, timeout=3.0)
        finally:
            runner.stop()
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    asyncio.run(scenario())


def test_catalog_http_api_requires_the_fragment_session_token() -> None:
    class FakeCatalog:
        checkpoint_modes: list[bool] = []

        @staticmethod
        def environments(*, query, cursor):
            assert (query, cursor) == ("mario", None)
            return CatalogPage(
                items=(
                    {
                        "name": "Mario",
                        "goal_count": 1,
                    },
                ),
                next_cursor=None,
            )

        @staticmethod
        def goals(*, environment_id, query, cursor, include_evidence, progressive):
            assert include_evidence is True
            assert progressive is False
            assert (environment_id, query, cursor) == (
                "Mario",
                "",
                None,
            )
            return CatalogPage(
                items=(
                    {
                        "environment_id": environment_id,
                        "goal_id": "Level1-1",
                        "goal_slug": "Mario/Level1-1",
                        "title": "Mario Level 1-1 completion",
                        "recipe_count": 1,
                        "goal_path": "experiments/goals/Mario/Level1-1/_goal.yaml",
                    },
                ),
                next_cursor=None,
            )

        @staticmethod
        def goal_variants(*, environment_id, goal_id, query, cursor):
            assert (environment_id, goal_id, query, cursor) == (
                "Mario",
                "Level1-1",
                "",
                None,
            )
            return CatalogPage(
                items=(
                    {
                        "environment_id": environment_id,
                        "goal_id": goal_id,
                        "goal_slug": "Mario/Level1-1",
                        "variant_id": "goal-variant-" + "c" * 24,
                        "label": "Mario Level 1-1 completion",
                        "status": "current",
                        "source_relation": "canonical",
                        "goal_contract_sha256": "d" * 64,
                        "effective_goal_contract_sha256": "e" * 64,
                        "diff": [],
                    },
                ),
                next_cursor=None,
            )

        @staticmethod
        def goal_activity(*, environment_id, goal_id, query, refresh):
            assert (environment_id, goal_id, query, refresh) == (
                "Mario",
                "Level1-1",
                "",
                False,
            )
            return {
                "schema_version": 1,
                "items": [
                    {
                        "variant_id": "goal-variant-" + "c" * 24,
                        "recent_runs": [],
                    }
                ],
                "next_cursor": None,
                "revision": "f" * 64,
                "generation_sha256": "e" * 64,
                "freshness": "fresh",
                "has_active_runs": False,
            }

        @staticmethod
        def recipes(*, environment_id, goal_id, query, cursor):
            assert (environment_id, goal_id, query, cursor) == (
                "Mario",
                "Level1-1",
                "",
                None,
            )
            return CatalogPage(
                items=(
                    {
                        "recipe_id": "ppo",
                        "title": "ppo",
                        "availability": "static-preview",
                    },
                ),
                next_cursor=None,
            )

        @staticmethod
        def inspect_goal(*, environment_id, goal_id):
            assert (environment_id, goal_id) == ("Mario", "Level1-1")
            return {
                "schema_version": 1,
                "source": {"kind": "repository-goal"},
                "documents": {"goal": {"availability": "exact"}},
            }

        @staticmethod
        def inspect_recipe(*, environment_id, goal_id, recipe_id):
            assert (environment_id, goal_id, recipe_id) == (
                "Mario",
                "Level1-1",
                "ppo",
            )
            return {
                "schema_version": 1,
                "source": {"kind": "repository-recipe"},
                "documents": {"recipe": {"availability": "static-preview"}},
            }

        @staticmethod
        def inspect_goal_variant(*, environment_id, goal_id, variant_id):
            assert (environment_id, goal_id, variant_id) == (
                "Mario",
                "Level1-1",
                "goal-variant-" + "c" * 24,
            )
            return {
                "schema_version": 1,
                "source": {"kind": "goal-variant"},
                "documents": {"goal": {"availability": "summary-only"}},
            }

        @staticmethod
        def inspect_run(*, run_id):
            assert run_id == "gradlab-" + "a" * 32
            return {
                "schema_version": 1,
                "source": {"kind": "run"},
                "documents": {
                    "goal": {"availability": "exact"},
                    "recipe": {"availability": "exact"},
                },
            }

        @staticmethod
        def runs(
            *,
            environment_id,
            goal_id,
            goal_variant_id,
            query,
            cursor,
        ):
            assert (
                environment_id,
                goal_id,
                goal_variant_id,
                query,
                cursor,
            ) == (
                "Mario",
                "Level1-1",
                "goal-variant-" + "c" * 24,
                "",
                None,
            )
            return CatalogPage(
                items=(
                    {
                        "run_id": "gradlab-" + "a" * 32,
                        "goal_variant_id": goal_variant_id,
                    },
                ),
                next_cursor=None,
            )

        training_continue = threading.Event()

        @classmethod
        def checkpoints(
            cls, *, run_id, query, goal_variant_id, include_wandb, on_training_progress=None
        ):
            assert (
                run_id,
                query,
                goal_variant_id,
            ) == ("gradlab-" + "a" * 32, "", "")
            cls.checkpoint_modes.append(include_wandb)
            if on_training_progress:
                on_training_progress(
                    {
                        "type": "metrics",
                        "items": [
                            {
                                "checkpoint_id": "checkpoint-1-" + "b" * 16,
                                "metrics": {"train/return/mean": 120.0},
                            }
                        ],
                    }
                )
                assert cls.training_continue.wait(timeout=5)
            return CheckpointPage(
                items=(
                    {
                        "run_id": run_id,
                        "checkpoint_id": "checkpoint-1-" + "b" * 16,
                        "sha256": "b" * 64,
                        "metrics": {
                            "train/progress/kills/mean": 8.5,
                            "train/return/mean": 120.0,
                        },
                        "evaluation": {
                            "status": "accepted",
                            "pass": True,
                            "episodes_planned": 100,
                            "episodes_completed": 100,
                            "failure_count": 0,
                            "criteria": [],
                            "metrics": {
                                "eval/progress/kills/mean": 9.0,
                                "eval/progress/kills/max": 15.0,
                            },
                        },
                    },
                ),
                metric_columns=(
                    {
                        "metric": "eval/progress/kills/mean",
                        "direction": "max",
                        "label": "Eval mean kills",
                        "evidence": "evaluation",
                        "roles": ["objective", "acceptance"],
                        "rank_index": 0,
                        "acceptance": [
                            {
                                "metric": "eval/progress/kills/mean",
                                "operator": ">=",
                                "threshold": 10.0,
                            }
                        ],
                    },
                    {
                        "metric": "train/progress/kills/mean",
                        "direction": "max",
                        "label": "Recent target kills mean",
                        "evidence": "training",
                        "roles": ["training_proxy"],
                        "proxy_for": "eval/progress/kills/mean",
                    },
                    {
                        "metric": "eval/progress/kills/max",
                        "direction": "max",
                        "label": "Eval max kills",
                        "evidence": "evaluation",
                        "roles": ["tie_breaker"],
                        "rank_index": 1,
                    },
                    {
                        "metric": "train/return/mean",
                        "direction": "max",
                        "label": "Recent target return mean",
                        "evidence": "training",
                        "roles": ["optimization"],
                    },
                ),
                selection_fence="f" * 64,
                run={
                    "run_id": run_id,
                    "state": "running",
                    "updated_at": "2026-09-03T10:00:00Z",
                },
            )

    class FakeEvaluationQueue:
        def __init__(self):
            self.requests = []

        def enqueue(self, *, run_id, checkpoint_ids, selection_fence):
            assert len(selection_fence) == 64
            self.requests.append((run_id, list(checkpoint_ids)))
            return {
                "items": (
                    {
                        "checkpoint_id": checkpoint_ids[0],
                        "job_id": "job-" + "c" * 32,
                        "state": "queued",
                        "evaluation": None,
                        "message": None,
                    },
                ),
                "jobs": [{"job_id": "job-" + "c" * 32, "state": "queued"}],
                "worker": {"state": "started", "pid": 123, "message": None},
            }

        @staticmethod
        def statuses(*, run_id, checkpoint_ids):
            assert run_id == "gradlab-" + "a" * 32
            assert checkpoint_ids == ["checkpoint-1-" + "b" * 16]
            return {
                checkpoint_ids[0]: {
                    "state": "accepted",
                    "evaluation": {
                        "status": "accepted",
                        "pass": True,
                        "episodes_planned": 100,
                        "episodes_completed": 100,
                        "failure_count": 0,
                        "criteria": [],
                        "metrics": {
                            "eval/progress/kills/mean": 11.0,
                            "eval/progress/kills/max": 16.0,
                        },
                    },
                }
            }

    async def scenario() -> None:
        runner = HumanRecordingRunner(FakeHumanSession(), human_args())
        evaluation_queue = FakeEvaluationQueue()
        server = PlaybackWebServer(
            runner,
            human_args(),
            catalog=FakeCatalog(),
            manual_evaluation_factory=lambda: evaluation_queue,
        )
        task = asyncio.create_task(server.run())
        try:
            deadline = asyncio.get_running_loop().time() + 3.0
            while not server.origin and asyncio.get_running_loop().time() < deadline:
                await asyncio.sleep(0.01)
            async with ClientSession() as client:
                denied = await client.get(f"{server.origin}/api/catalog/environments?q=mario")
                assert denied.status == 401
                noncurrent_api = await client.get(
                    f"{server.origin}/api/catalog/projects?q=mario",
                    headers={"Authorization": f"Bearer {server.token}"},
                )
                assert noncurrent_api.status == 404
                noncurrent_page = await client.get(
                    f"{server.origin}/projects/Mario",
                    allow_redirects=False,
                )
                assert noncurrent_page.status == 404
                accepted = await client.get(
                    f"{server.origin}/api/catalog/environments?q=mario",
                    headers={"Authorization": f"Bearer {server.token}"},
                )
                assert accepted.status == 200
                assert (await accepted.json())["items"][0]["name"] == "Mario"
                goals = await client.get(
                    f"{server.origin}/api/catalog/environments/Mario/goals",
                    headers={"Authorization": f"Bearer {server.token}"},
                )
                assert goals.status == 200
                assert (await goals.json())["items"][0]["goal_id"] == "Level1-1"
                goal_inspection = await client.get(
                    (f"{server.origin}/api/catalog/environments/Mario/goals/Level1-1/inspection"),
                    headers={"Authorization": f"Bearer {server.token}"},
                )
                assert goal_inspection.status == 200
                assert (await goal_inspection.json())["documents"]["goal"][
                    "availability"
                ] == "exact"
                recipes = await client.get(
                    (f"{server.origin}/api/catalog/environments/Mario/goals/Level1-1/recipes"),
                    headers={"Authorization": f"Bearer {server.token}"},
                )
                assert recipes.status == 200
                assert (await recipes.json())["items"][0]["recipe_id"] == "ppo"
                recipe_inspection = await client.get(
                    (
                        f"{server.origin}/api/catalog/environments/Mario"
                        "/goals/Level1-1/recipes/ppo/inspection"
                    ),
                    headers={"Authorization": f"Bearer {server.token}"},
                )
                assert recipe_inspection.status == 200
                assert (await recipe_inspection.json())["documents"]["recipe"][
                    "availability"
                ] == "static-preview"
                variants = await client.get(
                    (f"{server.origin}/api/catalog/environments/Mario/goals/Level1-1/variants"),
                    headers={"Authorization": f"Bearer {server.token}"},
                )
                assert variants.status == 200
                variant_id = (await variants.json())["items"][0]["variant_id"]
                activity = await client.get(
                    (f"{server.origin}/api/catalog/environments/Mario/goals/Level1-1/activity"),
                    headers={"Authorization": f"Bearer {server.token}"},
                )
                assert activity.status == 200
                assert "ETag" not in activity.headers
                unchanged = await client.get(
                    (f"{server.origin}/api/catalog/environments/Mario/goals/Level1-1/activity"),
                    headers={
                        "Authorization": f"Bearer {server.token}",
                        "If-None-Match": f'"{"f" * 64}"',
                    },
                )
                assert unchanged.status == 200
                variant_inspection = await client.get(
                    (
                        f"{server.origin}/api/catalog/environments/Mario"
                        f"/goals/Level1-1/variants/{variant_id}/inspection"
                    ),
                    headers={"Authorization": f"Bearer {server.token}"},
                )
                assert variant_inspection.status == 200
                assert (await variant_inspection.json())["documents"]["goal"][
                    "availability"
                ] == "summary-only"
                runs = await client.get(
                    (
                        f"{server.origin}/api/catalog/environments/Mario"
                        f"/goals/Level1-1/variants/{variant_id}/runs"
                    ),
                    headers={"Authorization": f"Bearer {server.token}"},
                )
                assert runs.status == 200
                assert (await runs.json())["items"][0]["goal_variant_id"] == variant_id
                checkpoints = await client.get(
                    f"{server.origin}/api/catalog/runs/gradlab-{'a' * 32}/checkpoints",
                    headers={"Authorization": f"Bearer {server.token}"},
                )
                assert checkpoints.status == 200
                checkpoint_payload = await checkpoints.json()
                assert checkpoint_payload["items"][0]["evaluation"]["pass"] is True
                assert checkpoint_payload["run"] == {
                    "run_id": "gradlab-" + "a" * 32,
                    "state": "running",
                    "updated_at": "2026-09-03T10:00:00Z",
                }
                selection_fence = checkpoint_payload["selection_fence"]
                assert checkpoint_payload["metric_columns"] == [
                    {
                        "metric": "eval/progress/kills/mean",
                        "direction": "max",
                        "label": "Eval mean kills",
                        "evidence": "evaluation",
                        "roles": ["objective", "acceptance"],
                        "rank_index": 0,
                        "acceptance": [
                            {
                                "metric": "eval/progress/kills/mean",
                                "operator": ">=",
                                "threshold": 10.0,
                            }
                        ],
                    },
                    {
                        "metric": "train/progress/kills/mean",
                        "direction": "max",
                        "label": "Recent target kills mean",
                        "evidence": "training",
                        "roles": ["training_proxy"],
                        "proxy_for": "eval/progress/kills/mean",
                    },
                    {
                        "metric": "eval/progress/kills/max",
                        "direction": "max",
                        "label": "Eval max kills",
                        "evidence": "evaluation",
                        "roles": ["tie_breaker"],
                        "rank_index": 1,
                    },
                    {
                        "metric": "train/return/mean",
                        "direction": "max",
                        "label": "Recent target return mean",
                        "evidence": "training",
                        "roles": ["optimization"],
                    },
                ]
                assert checkpoint_payload["items"][0]["metrics"] == {
                    "eval/progress/kills/mean": 11.0,
                    "train/progress/kills/mean": 8.5,
                    "eval/progress/kills/max": 16.0,
                    "train/return/mean": 120.0,
                }
                assert checkpoint_payload["items"][0]["best_metrics"] == [
                    "eval/progress/kills/mean",
                    "train/progress/kills/mean",
                    "eval/progress/kills/max",
                    "train/return/mean",
                ]
                training = await client.get(
                    (f"{server.origin}/api/catalog/runs/gradlab-{'a' * 32}/checkpoint-training"),
                    headers={"Authorization": f"Bearer {server.token}"},
                )
                assert training.status == 200
                assert (await training.json())["training_enrichment"] == "complete"
                assert FakeCatalog.checkpoint_modes == [False, True]
                streamed = await client.get(
                    f"{server.origin}/api/catalog/runs/gradlab-{'a' * 32}/checkpoint-training?stream=1",
                    headers={"Authorization": f"Bearer {server.token}"},
                )
                assert streamed.status == 200
                first_record = json.loads(
                    await asyncio.wait_for(streamed.content.readline(), timeout=2)
                )
                FakeCatalog.training_continue.set()
                records = [
                    first_record,
                    *[json.loads(line) for line in (await streamed.text()).splitlines()],
                ]
                assert [record["type"] for record in records] == ["metrics", "complete"]
                assert records[0]["items"][0]["metrics"]["train/return/mean"] == 120.0
                run_inspection = await client.get(
                    f"{server.origin}/api/catalog/runs/gradlab-{'a' * 32}/inspection",
                    headers={"Authorization": f"Bearer {server.token}"},
                )
                assert run_inspection.status == 200
                assert (await run_inspection.json())["documents"]["recipe"][
                    "availability"
                ] == "exact"
                active_inspection = await client.get(
                    f"{server.origin}/api/playback/inspection",
                    headers={"Authorization": f"Bearer {server.token}"},
                )
                assert active_inspection.status == 200
                assert (await active_inspection.json())["documents"]["recipe"][
                    "availability"
                ] == "unavailable"
                evaluation = await client.post(
                    (f"{server.origin}/api/catalog/runs/gradlab-{'a' * 32}/evaluations"),
                    headers={"Authorization": f"Bearer {server.token}"},
                    json={
                        "checkpoint_ids": ["checkpoint-1-" + "b" * 16],
                        "selection_fence": selection_fence,
                    },
                )
                assert evaluation.status == 202
                evaluation_payload = await evaluation.json()
                assert evaluation_payload["items"][0]["state"] == "queued"
                assert evaluation_payload["worker"]["state"] == "started"
                assert evaluation_queue.requests == [
                    (
                        "gradlab-" + "a" * 32,
                        ["checkpoint-1-" + "b" * 16],
                    )
                ]
                for route in (
                    "/",
                    "/environments/Mario",
                    "/environments/Mario/goals/Level1-1",
                ):
                    page = await client.get(f"{server.origin}{route}")
                    assert page.status == 200
                    assert "<title>gradlab</title>" in await page.text()
                removed_run_selection = await client.get(
                    f"{server.origin}/environments/Mario/goals/Level1-1"
                    f"/variants/goal-variant-{'c' * 24}"
                )
                assert removed_run_selection.status == 404
        finally:
            runner.stop()
            await asyncio.wait_for(task, timeout=3.0)

    asyncio.run(scenario())


def test_initial_environment_catalog_is_embedded_in_selection_snapshots() -> None:
    class FakeCatalog:
        calls = 0

        @classmethod
        def initial_environments(cls):
            cls.calls += 1
            return {
                "items": [
                    {
                        "name": "Mario",
                        "goal_count": 1,
                    }
                ],
                "next_cursor": None,
            }

    runner = argparse.Namespace(session_change=0, snapshot=lambda: {})
    server = PlaybackWebServer(runner, human_args(), catalog=FakeCatalog())
    asyncio.run(server._prepare_initial_catalog())
    client = argparse.Namespace(
        client_id="client",
        workspace_id="workspace",
        window_id="main",
    )

    snapshot = server._snapshot_for(
        client,
        {
            "type": "snapshot",
            "app": {
                "phase": "selecting",
                "route": {"level": "environments"},
            },
        },
    )

    assert FakeCatalog.calls == 1
    assert snapshot["app"]["catalog"]["items"][0]["name"] == "Mario"

    nested_snapshot = server._snapshot_for(
        client,
        {
            "type": "snapshot",
            "app": {
                "phase": "selecting",
                "route": {
                    "level": "runs",
                    "environment_id": "Mario",
                    "goal_id": "Level1-1",
                },
            },
        },
    )
    assert nested_snapshot["app"]["catalog"]["items"][0]["name"] == "Mario"


def test_player_binds_before_initial_catalog_work() -> None:
    release = threading.Event()

    class SlowCatalog:
        @staticmethod
        def initial_environments():
            assert release.wait(timeout=3.0)
            return {"items": [], "next_cursor": None}

    async def scenario() -> None:
        runner = HumanRecordingRunner(FakeHumanSession(), human_args())
        server = PlaybackWebServer(runner, human_args(), catalog=SlowCatalog())
        started_at = time.monotonic()
        task = asyncio.create_task(server.run())
        try:
            deadline = started_at + 1.0
            while not server.origin and time.monotonic() < deadline:
                await asyncio.sleep(0.005)
            assert server.origin
            assert time.monotonic() - started_at < 0.5
            assert not task.done()
            release.set()
            await asyncio.sleep(0.05)
        finally:
            release.set()
            runner.stop()
            await asyncio.wait_for(task, timeout=3.0)

    asyncio.run(scenario())


def test_web_dashboard_assets_are_packaged_beside_server() -> None:
    """The server serves the built entry and every static dependency locally."""
    root = Path(__file__).parents[1] / "src/gradlab/web_player/dist"
    required = (
        "index.html", "app.js", "styles.css", "sources/browser.js",
        "oauth_complete.html", "oauth_complete.js", "favicon.svg",
        "tabler-icons.svg", "tabler-chevron-down.svg",
        "vendor/gridstack/gridstack-all.js", "vendor/gridstack/gridstack.min.css",
        "fonts/ChivoVariable.woff2", "fonts/InterVariable.woff2",
        "fonts/InterVariable-Italic.woff2", "fonts/JetBrainsMonoVariable.woff2",
        "fonts/JetBrainsMonoVariable-Italic.woff2",
    )
    assert all((root / name).is_file() for name in required)
    assert list((root / "chunks").glob("*.js"))
    markup = (root / "index.html").read_text()
    assert 'src="/assets/app.js"' in markup
    assert 'href="/assets/styles.css"' in markup
    assert 'src="/assets/vendor/gridstack/gridstack-all.js"' in markup
    assert 'https://' not in markup
    assert not (root / "node_modules").exists()


def test_player_uses_compiled_assets_without_hot_reload() -> None:
    runner = HumanRecordingRunner(FakeHumanSession(), human_args())
    server = PlaybackWebServer(runner, human_args())
    assert server.dev_assets is None
    response = asyncio.run(server.page(None))
    assert isinstance(response, web.FileResponse)


def test_web_server_rejects_missing_player_assets_before_binding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = HumanRecordingRunner(FakeHumanSession(), human_args())
    server = PlaybackWebServer(runner, human_args())
    monkeypatch.setattr(PlaybackWebServer, "asset_root", property(lambda _self: tmp_path))

    with pytest.raises(RuntimeError, match="Player web assets are missing"):
        asyncio.run(asyncio.wait_for(server.run(), timeout=0.3))

    assert server.origin == ""


def test_source_player_uses_vite_assets_and_keeps_api_on_player_origin() -> None:
    async def scenario() -> None:
        runner = HumanRecordingRunner(FakeHumanSession(), human_args())
        server = PlaybackWebServer(runner, human_args(hot_reload=True))
        assert server.dev_assets is not None
        task = asyncio.create_task(server.run())
        try:
            deadline = asyncio.get_running_loop().time() + 20.0
            while not server.origin and asyncio.get_running_loop().time() < deadline:
                if task.done():
                    await task
                await asyncio.sleep(0.02)
            assert server.origin
            vite_url = server.dev_assets.url
            assert vite_url is not None
            async with ClientSession() as client:
                response = await client.get(server.origin)
                assert response.status == 200
                markup = await response.text()
                assert '<body data-hot-reload="true">' in markup
                assert f'{vite_url}/@vite/client' in markup
                assert f'{vite_url}/frontend/main.ts' in markup
                assert '/assets/app.js' not in markup
                assert vite_url in response.headers["Content-Security-Policy"]
                source_asset = await client.get(f"{server.origin}/assets/tabler-icons.svg")
                assert source_asset.status == 200
                vite_module = await client.get(
                    f"{vite_url}/frontend/main.ts", headers={"Origin": server.origin}
                )
                assert vite_module.status == 200
                assert vite_module.headers["Access-Control-Allow-Origin"] == server.origin
                try:
                    await client.ws_connect(f"{server.origin}/ws", origin=vite_url)
                except WSServerHandshakeError as exc:
                    assert exc.status == 403
                else:
                    raise AssertionError("Vite origin unexpectedly accessed player websocket")
        finally:
            runner.stop()
            await asyncio.wait_for(task, timeout=5.0)
        assert server.dev_assets.process is None

    asyncio.run(scenario())


def test_scheduled_critic_disables_stationary_calibration():
    config = {"game": "Game-v0", "task": {"termination": {}}}
    session = argparse.Namespace(
        model=argparse.Namespace(gamma=0.945),
        config=config,
        termination_base_config=config,
    )
    runner = WebPlaybackRunner(
        session,
        human_args(),
        config_text="",
        contract_details={"comparison_reasons": []},
        value_contract={
            "discount": None,
            "discount_schedule": {
                "initial": 0.9,
                "final": 0.99,
                "timesteps": 100,
            },
        },
    )
    assert runner.value_discount == 0.945
    assert runner._critic_comparison_reasons() == [
        "critic was trained with a changing discount; fixed-discount calibration is unavailable"
    ]


def test_sampling_temperature_changes_without_reset():
    session = argparse.Namespace(
        config={"game": "Game-v0"},
        step_index=12,
        last_transition=None,
        reset_episode=Mock(),
    )
    runner = WebPlaybackRunner(session, human_args(episodes=0), config_text="")
    runner._publish = Mock()
    runner.capture.abort = Mock()
    runner.run_state = "playing"
    runner._apply(
        PlaybackCommand(
            "temperature", "client", "set_sampling_temperature", {"temperature": 0.5}, None
        )
    )
    assert runner.sampling_temperature == 0.5
    assert runner.temperature_changed
    assert runner.run_state == "playing"
    session.reset_episode.assert_not_called()
    runner.capture.abort.assert_called_once()

def test_rgb_visibility_bypasses_fps_without_overwriting_configuration() -> None:
    from gradlab.play_engine import _PlaybackRunnerProtocol

    runner = _PlaybackRunnerProtocol.__new__(_PlaybackRunnerProtocol)
    runner.target_fps = 30.0
    assert runner.effective_fps == 30.0
    runner.rgb_enabled = False
    assert runner.effective_fps == 0.0
    runner.target_fps = 12.0
    assert runner.effective_fps == 0.0
    runner.rgb_enabled = True
    assert runner.effective_fps == 12.0


def test_web_client_drops_queued_rgb_after_unsubscribe() -> None:
    from gradlab.play_engine import _frame_packet

    class Socket:
        closed = False

        def __init__(self) -> None:
            self.frames = []

        async def send_bytes(self, value) -> None:
            self.frames.append(value)

    async def scenario() -> None:
        socket = Socket()
        client = WebClient("client", socket, {"telemetry"}, "workspace", "main")
        game = _frame_packet(FRAME_GAME, 1, np.zeros((2, 2, 3), dtype=np.uint8))
        client.offer_reliable(game)
        client.offer_frame(FRAME_GAME, 1, game)
        writer = asyncio.create_task(client.write())
        await asyncio.sleep(0)
        client.closed = True
        client.event.set()
        await writer
        assert socket.frames == []

    asyncio.run(scenario())


@pytest.mark.parametrize("recording,seeking", [(False, False), (False, True), (True, False)])
def test_policy_recording_retains_scalar_diagnostics_without_subscribers(recording, seeking):
    decision = PolicyDecision(np.array([1]), np.array([1]), "stochastic", value=2.5)
    runtime = argparse.Namespace(decide=Mock(return_value=argparse.Namespace(decisions=[decision])))
    session = argparse.Namespace(
        policy_runtime=runtime,
        trajectory_recording=recording,
        trajectory_seeking=seeking,
        processing_features=frozenset(),
        model_obs=np.array([0]),
        env=argparse.Namespace(),
        _advance=Mock(),
    )

    _PlaybackSession.step(session)

    runtime.decide.assert_called_once()
    assert runtime.decide.call_args.kwargs["include_diagnostics"] is (recording or seeking)
    assert session._advance.call_args.kwargs["decision"] is decision


def test_mario_reward_timeline_uses_materialized_coefficients():
    reward = {
        "reward_mode": "additive",
        "reward_scale": 0.5,
        "time_penalty": 0.001,
        "death_penalty": 12,
        "progress_reward_scale": 2,
        "terminal_reward": 50,
    }
    config = {"task": {"id": "mario", "reward": reward}}
    assert reward_accounting_contract(config)["mario"] == {
        "native_reward": False,
        "progress_reward": 2,
        "time_penalty": 0.001,
        "death_penalty": 12,
        "score_reward": False,
        "completion_reward": 0,
    }
    reward.update(reward_mode="score", progress_reward_boost_scale=1)
    contract = reward_accounting_contract(config)["mario"]
    assert contract["score_reward"] is True
    assert contract["progress_reward"] is None
    reward["reward_mode"] = "bounded"
    assert "mario" not in reward_accounting_contract(config)
