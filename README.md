# idempotent-agent-tools

**Your agent retried. Your database counted it twice.** This library makes AI agent tool calls safe to retry.

Agents retry all the time. The model retries when a tool errors, your wrapper retries on a timeout, and your orchestrator replays the whole turn after a crash. For a read, that wastes tokens. For a write (a refund, an email, a ticket, a deploy), it's a duplicate side effect that no prompt can undo.

Hashing the arguments doesn't fix it, because two *different* decisions can have identical arguments (refund $50 today, and refund $50 again next week). Only the agent runtime knows whether a call is **the same decision, second attempt** or **a new decision, same arguments**. `agentkey` makes that distinction explicit.

```
$ python examples/refund_demo.py
naive agent refunded $100.00 for a $50.00 refund
  keyed agent final result: 'refund applied (reconciled)' (replayed=True)
keyed agent refunded $50.00 for a $50.00 refund
```

Background: [Your Agent Retried. Your Database Counted It Twice.](https://hackernoon.com/your-agent-retried-your-database-counted-it-twice) (HackerNoon).

## How it works

Every tool call gets a `DecisionKey(run_id, step_id, tool)` naming the decision. The executor records each call's state before and after it runs:

| State | Meaning | What a retry does |
|---|---|---|
| `succeeded` | It ran and we have the result | Returns the recorded result, **does not re-run** |
| `in_progress` | Another worker is running it | Raises `CallInProgress` (wait, don't duplicate) |
| `failed` | Definite failure (bad input, 4xx) | Re-runs it (safe) |
| `ambiguous` | Unknown outcome: timeout, dropped connection, crashed worker | Raises `AmbiguousOutcome`: **reconcile first**, never blindly re-run |

It also does three more things:
- **Rejects key reuse.** The same key with different arguments raises `KeyReuseError`, which catches the runtime bug where a new decision got an old step's key.
- **Passes the key downstream.** The tool receives `idempotency_key`, so payment APIs and ticket systems can dedupe too.
- **Treats crashed workers as unknown.** An `in_progress` record older than `stale_after` becomes `ambiguous`, not "safe to retry", because the dead worker may have finished the side effect.

## Quick start

```python
from agentkey import AmbiguousOutcome, DecisionKey, SQLiteStore, ToolExecutor

executor = ToolExecutor(SQLiteStore("agent_calls.db"))

def refund(order_id: str, cents: int, idempotency_key: str) -> dict:
    return payments_api.refund(order_id, cents, idempotency_key=idempotency_key)

key = DecisionKey(run_id="conv-42", step_id="step-3", tool="payments.refund")
try:
    result = executor.call(key, refund, order_id="A-1001", cents=5000)
except AmbiguousOutcome:
    landed = payments_api.find_refund(idempotency_key=str(key)) is not None
    executor.resolve(key, succeeded=landed)
```

Retrying the same `key` returns `result.value` with `result.replayed == True` instead of refunding again.

## Choosing a store

- `MemoryStore`: thread-safe, in-process. Good for tests and single-process agents.
- `SQLiteStore`: durable across restarts, so a turn replayed after a crash still sees what already ran. The primary key on the decision key is the race backstop: when workers collide, exactly one insert wins.
- Your own: implement `Store` (`claim`, `reclaim`, `finish`, `get`, `delete`) on Postgres, DynamoDB conditional writes or Redis `SET NX`.

## Deciding what's ambiguous

By default `TimeoutError` and `ConnectionError` are ambiguous and everything else is a definite failure. Pass your own classifier for your HTTP client:

```python
def is_ambiguous(exc):
    return isinstance(exc, (httpx.TimeoutException, httpx.RemoteProtocolError)) or \
        getattr(getattr(exc, "response", None), "status_code", 0) >= 500

executor = ToolExecutor(store, is_ambiguous=is_ambiguous)
```

## Where to start

For each tool, ask: *if this runs twice with identical arguments, what breaks, and who notices?* A duplicate search is a rounding error. A duplicate refund is a support ticket. Wrap the writes first.

## Development

```bash
pip install -e ".[dev]"
pytest -q
```

The tests cover replay, key reuse, ambiguous timeouts and reconciliation, definite-failure retries, stale workers, 8 concurrent callers racing on one key, and SQLite surviving a restart. The core behavior tests run against both stores.

## License

MIT
