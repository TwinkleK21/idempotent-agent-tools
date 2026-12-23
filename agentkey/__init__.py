"""agentkey: make AI agent tool calls safe to retry.

Agents retry. Models retry on tool errors, wrappers retry on timeouts, and
orchestrators replay whole turns after a crash. For reads that is a waste of
tokens. For writes (refunds, emails, tickets, deploys) it is a duplicate side
effect that no prompt can undo.

agentkey gives every tool call a key that names the *decision*, not the
arguments, and records the outcome before the call can run again:

* the same decision retried returns the recorded result instead of re-running,
* two callers racing on the same decision run the tool once,
* a call whose outcome is unknown (timeout after send) is not blindly retried,
* the key is handed to the tool so it can be echoed to downstream APIs.
"""

from .errors import (
    AmbiguousOutcome,
    CallInProgress,
    KeyReuseError,
    ToolFailed,
)
from .executor import CallResult, DecisionKey, ToolExecutor
from .stores import MemoryStore, Record, SQLiteStore, Store

__all__ = [
    "AmbiguousOutcome",
    "CallInProgress",
    "KeyReuseError",
    "ToolFailed",
    "CallResult",
    "DecisionKey",
    "ToolExecutor",
    "MemoryStore",
    "SQLiteStore",
    "Store",
    "Record",
]

__version__ = "0.1.0"
