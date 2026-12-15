import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from gradlab import shared_training_runner as runner
from gradlab.shared_training_runner import supervise_members


def test_allocation_reuses_only_cores_after_member_cleanup(tmp_path, monkeypatch):
    env = {
        "GRADLAB_ORCHESTRATOR": "dstack",
        runner.ALLOCATION_ENV: json.dumps({
            "version": 1, "cpu_limit": 6,
            "policy": runner.SharedTraining(3, 8192, 3072, 2048).document(),
            "members": [{"run_id": level} for level in ("4-4", "5-1", "5-2", "5-3")],
        }),
        **{f"{runner.MEMBER_SECRET_PREFIX}{i}": f"grant-{i}" for i in range(4)},
    }
    monkeypatch.setattr(runner, "os", SimpleNamespace(
        environ=env, geteuid=lambda: 0, sched_getaffinity=lambda pid: set(range(6)),
    ))
    monkeypatch.setattr(runner, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(runner, "signal", Mock())
    monkeypatch.setattr(runner, "time", Mock())
    monkeypatch.setattr(runner, "_WORKSPACE", tmp_path)
    monkeypatch.setattr(runner, "_prctl", Mock())
    monkeypatch.setattr(runner, "_owned_pids", lambda uid: [])
    check_fit = Mock()
    monkeypatch.setattr(runner, "_check_fit", check_fit)
    events = []
    exits = iter(([None, 0], [0], [None, 0], [0]))

    def spawn(member, uid, cores, root, capability):
        events.append((member["run_id"], uid, cores, capability))
        return Mock(poll=Mock(side_effect=next(exits)))

    monkeypatch.setattr(runner, "_spawn", spawn)
    monkeypatch.setattr(runner, "_reap_member", lambda uid, **kw: events.append(uid))
    assert runner._run_allocation() == 0
    assert check_fit.call_args.args[1:3] == (3, 4)
    assert events[:5] == [
        ("4-4", 51000, [0, 3], "grant-0"),
        ("5-1", 51001, [1, 4], "grant-1"),
        ("5-2", 51002, [2, 5], "grant-2"),
        51001, ("5-3", 51003, [1, 4], "grant-3"),
    ]
    assert sorted(events[5:]) == [51000, 51002, 51003]
    assert not list(tmp_path.iterdir())


def test_three_slots_refill_in_finish_order_then_drain():
    levels = ["4-4", "5-1", "5-2", "5-3"]
    events = []
    exits = [[None, None, 0], [0], [None, 0], [None, None, 0]]

    def spawn(index, level, slot):
        events.append(("start", level, slot))
        return Mock(poll=Mock(side_effect=exits[index]))

    codes = supervise_members(
        levels, slots=3, spawn=spawn,
        reap=lambda index: events.append(("reap", levels[index])),
        pause=lambda: events.append("pause"), should_stop=lambda: False,
        stop=lambda processes: pytest.fail("unexpected shutdown"),
    )
    assert codes == [0, 0, 0, 0]
    assert events == [
        ("start", "4-4", 0), ("start", "5-1", 1), ("start", "5-2", 2),
        ("reap", "5-1"), ("start", "5-3", 1), "pause",
        ("reap", "5-2"), "pause", ("reap", "4-4"), "pause", ("reap", "5-3"),
    ]


def test_multiple_refills_preserve_individual_failures_and_order():
    starts = []

    def spawn(index, member, slot):
        starts.append((index, slot))
        return Mock(poll=Mock(return_value=member))

    codes = supervise_members(
        [1, 0, 0, 2, 0], slots=2, spawn=spawn, reap=Mock(), pause=Mock(),
        should_stop=lambda: False, stop=Mock(),
    )
    assert starts == [(0, 0), (1, 1), (2, 0), (3, 1), (4, 0)]
    assert codes == [1, 0, 0, 2, 0]


def test_shutdown_during_reap_prevents_refill_and_stops_only_active_members():
    processes = [Mock(poll=Mock(return_value=0)), Mock(poll=Mock(return_value=None))]
    spawn = Mock(side_effect=processes)
    stop = Mock()
    reaped = []
    codes = supervise_members(
        range(4), slots=2, spawn=spawn, pause=Mock(),
        reap=lambda index, process=None: reaped.append((index, process)),
        should_stop=lambda: bool(reaped), stop=stop,
    )
    assert codes == [0, 1, 1, 1]
    assert spawn.call_count == 2
    stop.assert_called_once_with([processes[1]])
    assert reaped == [(0, None), (1, processes[1])]
