import threading
import time

import pytest

from agentkey import (
    AmbiguousOutcome,
    CallInProgress,
    DecisionKey,
    KeyReuseError,
    MemoryStore,
    SQLiteStore,
    ToolExecutor,
    ToolFailed,
)
from agentkey.executor import args_fingerprint


@pytest.fixture(params=["memory", "sqlite"])
def store(request, tmp_path):
    if request.param == "memory":
        return MemoryStore()
    return SQLiteStore(str(tmp_path / "calls.db"))


def key(step="s1", tool="t"):
    return DecisionKey("run-1", step, tool)


class Counter:
    def __init__(self):
        self.calls = 0
        self.keys = []

    def __call__(self, x, idempotency_key):
        self.calls += 1
        self.keys.append(idempotency_key)
        return {"x": x, "n": self.calls}


def test_success_is_replayed_not_rerun(store):
    ex, tool = ToolExecutor(store), Counter()
    first = ex.call(key(), tool, x=1)
    second = ex.call(key(), tool, x=1)
    assert tool.calls == 1
    assert first.replayed is False and second.replayed is True
    assert second.value == first.value == {"x": 1, "n": 1}


def test_tool_receives_the_key_to_pass_downstream(store):
    tool = Counter()
    ToolExecutor(store).call(key(), tool, x=1)
    assert tool.keys == ["run-1:s1:t"]


def test_new_decision_with_same_args_runs_again(store):
    ex, tool = ToolExecutor(store), Counter()
    ex.call(key("s1"), tool, x=1)
    ex.call(key("s2"), tool, x=1)
    assert tool.calls == 2


def test_same_key_different_args_is_rejected(store):
    ex, tool = ToolExecutor(store), Counter()
    ex.call(key(), tool, x=1)
    with pytest.raises(KeyReuseError):
        ex.call(key(), tool, x=2)
    assert tool.calls == 1


def test_timeout_is_ambiguous_and_blocks_blind_retry(store):
    ex = ToolExecutor(store)
    applied = []

    def flaky(x, idempotency_key):
        applied.append(idempotency_key)
        raise TimeoutError("no response")

    with pytest.raises(TimeoutError):
        ex.call(key(), flaky, x=1)
    with pytest.raises(AmbiguousOutcome):
        ex.call(key(), flaky, x=1)
    assert len(applied) == 1  # never re-ran


def test_resolve_ambiguous_as_success_then_replays(store):
    ex = ToolExecutor(store)

    def flaky(x, idempotency_key):
        raise TimeoutError()

    with pytest.raises(TimeoutError):
        ex.call(key(), flaky, x=1)
    ex.resolve(key(), succeeded=True, result="done")
    result = ex.call(key(), flaky, x=1)
    assert result.value == "done" and result.replayed


def test_resolve_ambiguous_as_failure_allows_retry(store):
    ex, attempts = ToolExecutor(store), []

    def sometimes(x, idempotency_key):
        attempts.append(1)
        if len(attempts) == 1:
            raise TimeoutError()
        return "ok"

    with pytest.raises(TimeoutError):
        ex.call(key(), sometimes, x=1)
    ex.resolve(key(), succeeded=False)
    result = ex.call(key(), sometimes, x=1)
    assert result.value == "ok" and result.attempts == 2


def test_resolve_requires_ambiguous_state(store):
    ex = ToolExecutor(store)
    ex.call(key(), Counter(), x=1)
    with pytest.raises(ValueError):
        ex.resolve(key(), succeeded=True)


def test_definite_failure_can_be_retried(store):
    ex, attempts = ToolExecutor(store), []

    def bad_then_good(x, idempotency_key):
        attempts.append(1)
        if len(attempts) == 1:
            raise ValueError("bad input from upstream")
        return "ok"

    with pytest.raises(ValueError):
        ex.call(key(), bad_then_good, x=1)
    assert ex.call(key(), bad_then_good, x=1).value == "ok"


def test_definite_failure_retry_can_be_disabled(store):
    ex = ToolExecutor(store, retry_definite_failures=False)

    def bad(x, idempotency_key):
        raise ValueError("nope")

    with pytest.raises(ValueError):
        ex.call(key(), bad, x=1)
    with pytest.raises(ToolFailed):
        ex.call(key(), bad, x=1)


def test_in_progress_blocks_second_caller_then_stale_becomes_ambiguous(store):
    now = [1000.0]
    ex = ToolExecutor(store, stale_after=60, clock=lambda: now[0])
    store.claim(str(key()), args_fingerprint({"x": 1}), now[0])
    with pytest.raises(CallInProgress):
        ex.call(key(), Counter(), x=1)
    now[0] += 120  # the claiming worker went silent
    with pytest.raises(AmbiguousOutcome):
        ex.call(key(), Counter(), x=1)


def test_concurrent_callers_run_tool_once(store):
    ex = ToolExecutor(store)
    started = threading.Event()
    calls = []

    def slow(x, idempotency_key):
        calls.append(1)
        started.set()
        time.sleep(0.2)
        return "ok"

    outcomes = []

    def worker():
        try:
            outcomes.append(ex.call(key(), slow, x=1).value)
        except CallInProgress:
            outcomes.append("in-progress")

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(calls) == 1
    assert outcomes.count("ok") == 1
    assert outcomes.count("in-progress") == 7


def test_sqlite_store_survives_restart(tmp_path):
    path = str(tmp_path / "calls.db")
    tool = Counter()
    ToolExecutor(SQLiteStore(path)).call(key(), tool, x=1)
    # a new process (new store object) replaying the same turn
    replay = ToolExecutor(SQLiteStore(path)).call(key(), tool, x=1)
    assert tool.calls == 1 and replay.replayed


def test_refund_demo_runs(capsys):
    import runpy
    from pathlib import Path

    runpy.run_path(str(Path(__file__).resolve().parent.parent / "examples" / "refund_demo.py"),
                   run_name="__main__")
    out = capsys.readouterr().out
    assert "naive agent refunded $100.00" in out
    assert "keyed agent refunded $50.00" in out
