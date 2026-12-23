"""Errors raised by the executor. Each one tells the agent runtime what to do next."""


class AgentKeyError(Exception):
    """Base class."""


class KeyReuseError(AgentKeyError):
    """The same decision key was used with different arguments.

    This is almost always a runtime bug: a new decision was given an old
    step's key. Running it would either be skipped (wrong) or duplicated (worse).
    """


class CallInProgress(AgentKeyError):
    """Another worker is executing this decision right now. Wait, don't re-run."""


class AmbiguousOutcome(AgentKeyError):
    """A previous attempt may or may not have taken effect (for example, a
    timeout after the request was sent). Retrying blindly could duplicate it.
    Reconcile with the downstream system first, or mark the key resolved."""


class ToolFailed(AgentKeyError):
    """A previous attempt failed definitively. Raised only when retries of
    definite failures are disabled."""

    def __init__(self, message: str, error: str | None = None) -> None:
        super().__init__(message)
        self.error = error
