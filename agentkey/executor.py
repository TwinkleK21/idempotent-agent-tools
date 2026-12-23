"""The executor wraps tool calls with decision keys."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from typing import Any, Callable

from .errors import AmbiguousOutcome, CallInProgress, KeyReuseError, ToolFailed
from .stores import AMBIGUOUS, FAILED, IN_PROGRESS, SUCCEEDED, MemoryStore, Store


@dataclass(frozen=True)
class DecisionKey:
    """Names one decision the agent made, not the arguments it used.

    ``run_id`` identifies the agent run (conversation, job, workflow) and
    ``step_id`` identifies the step within it that decided to call the tool.
    A retry of that step reuses the key; a new decision gets a new step_id,
    even if its arguments happen to be identical.
    """

    run_id: str
    step_id: str
    tool: str

    def __str__(self) -> str:
        return f"{self.run_id}:{self.step_id}:{self.tool}"


@dataclass
class CallResult:
    value: Any
    replayed: bool      # True if returned from a previous attempt without re-running
    attempts: int
    key: str


def default_is_ambiguous(exc: BaseException) -> bool:
    """Timeouts and dropped connections leave the outcome unknown: the
    request may have reached the downstream system before the failure."""
    return isinstance(exc, (TimeoutError, ConnectionError))


def args_fingerprint(args: dict[str, Any]) -> str:
    blob = json.dumps(args, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


class ToolExecutor:
    """Runs tools at most once per decision key.

    Parameters
    ----------
    store:
        Where records live. Use ``SQLiteStore`` (or your own) to survive restarts.
    is_ambiguous:
        Classifies exceptions. Ambiguous failures block blind retries; definite
        failures may be retried.
    retry_definite_failures:
        If False, a key that failed definitively raises ``ToolFailed`` on retry.
    stale_after:
        Seconds after which an IN_PROGRESS record is treated as abandoned (the
        worker crashed). The next attempt marks it AMBIGUOUS rather than
        re-running, because the crashed worker may have completed the side effect.
    """

    def __init__(
        self,
        store: Store | None = None,
        is_ambiguous: Callable[[BaseException], bool] = default_is_ambiguous,
        retry_definite_failures: bool = True,
        stale_after: float = 300.0,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.store = store or MemoryStore()
        self.is_ambiguous = is_ambiguous
        self.retry_definite_failures = retry_definite_failures
        self.stale_after = stale_after
        self.clock = clock

    def call(self, key: DecisionKey, fn: Callable[..., Any], **args: Any) -> CallResult:
        """Run ``fn(**args, idempotency_key=str(key))`` at most once for ``key``.

        The tool receives ``idempotency_key`` so it can pass it downstream
        (payment APIs, ticket systems) and let them dedupe too.
        """
        k = str(key)
        fp = args_fingerprint(args)
        now = self.clock()

        claimed, rec = self.store.claim(k, fp, now)
        if not claimed:
            if rec.args_hash != fp:
                raise KeyReuseError(
                    f"decision {k} was already used with different arguments; "
                    "give a new decision a new step_id"
                )
            if rec.state == SUCCEEDED:
                return CallResult(rec.result, replayed=True, attempts=rec.attempts, key=k)
            if rec.state == IN_PROGRESS:
                if now - rec.updated_at < self.stale_after:
                    raise CallInProgress(f"decision {k} is running in another worker")
                # The worker that claimed it went silent. It may have finished
                # the side effect before dying, so we cannot simply re-run.
                self.store.finish(k, AMBIGUOUS, error="worker abandoned call", now=now)
                raise AmbiguousOutcome(
                    f"decision {k} was abandoned mid-call; reconcile before retrying"
                )
            if rec.state == AMBIGUOUS:
                raise AmbiguousOutcome(
                    f"decision {k} has an unknown outcome ({rec.error}); "
                    "reconcile with the downstream system, then call resolve()"
                )
            if rec.state == FAILED:
                if not self.retry_definite_failures:
                    raise ToolFailed(f"decision {k} failed: {rec.error}", rec.error)
                if not self.store.reclaim(k, FAILED, now):
                    raise CallInProgress(f"decision {k} is being retried by another worker")
                rec = self.store.get(k)

        try:
            value = fn(**args, idempotency_key=k)
        except BaseException as exc:  # noqa: BLE001 - we re-raise after recording
            state = AMBIGUOUS if self.is_ambiguous(exc) else FAILED
            self.store.finish(k, state, error=f"{type(exc).__name__}: {exc}", now=self.clock())
            raise
        self.store.finish(k, SUCCEEDED, result=value, now=self.clock())
        return CallResult(value, replayed=False, attempts=rec.attempts, key=k)

    def resolve(self, key: DecisionKey, *, succeeded: bool, result: Any = None) -> None:
        """Settle an AMBIGUOUS call after checking the downstream system.

        ``succeeded=True`` records the result so future retries replay it.
        ``succeeded=False`` marks it a definite failure so it can be retried.
        """
        k = str(key)
        rec = self.store.get(k)
        if rec is None or rec.state != AMBIGUOUS:
            raise ValueError(f"decision {k} is not ambiguous")
        if succeeded:
            self.store.finish(k, SUCCEEDED, result=result, now=self.clock())
        else:
            self.store.finish(k, FAILED, error="resolved as not applied", now=self.clock())
