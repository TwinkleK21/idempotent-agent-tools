"""Why decision keys matter: a refund tool behind a flaky network.

Run:  python examples/refund_demo.py

The fake payment API applies the refund, then the response is lost (timeout).
A naive agent retries and refunds twice. With agentkey, the retry is blocked
as ambiguous, reconciled against the payment API, and never duplicated.
"""

from __future__ import annotations

from agentkey import AmbiguousOutcome, DecisionKey, ToolExecutor


class FakePaymentAPI:
    """Applies refunds; dedupes by idempotency key like real payment APIs do."""

    def __init__(self) -> None:
        self.refunds: dict[str, int] = {}   # idempotency_key -> cents
        self.drop_next_response = False

    def refund(self, order_id: str, cents: int, idempotency_key: str | None = None) -> str:
        key = idempotency_key or f"no-key-{len(self.refunds)}"
        if key not in self.refunds:
            self.refunds[key] = cents
        if self.drop_next_response:
            self.drop_next_response = False
            raise TimeoutError("payment API did not respond")
        return f"refund {key} applied"

    def total_refunded(self) -> int:
        return sum(self.refunds.values())

    def has_refund(self, idempotency_key: str) -> bool:
        return idempotency_key in self.refunds


def naive_agent(api: FakePaymentAPI) -> None:
    api.drop_next_response = True
    for _ in range(2):  # retry once on timeout
        try:
            api.refund("A-1001", 5000)
            break
        except TimeoutError:
            continue


def keyed_agent(api: FakePaymentAPI) -> None:
    executor = ToolExecutor()
    key = DecisionKey(run_id="conv-42", step_id="step-3", tool="payments.refund")

    def refund_tool(order_id: str, cents: int, idempotency_key: str) -> str:
        return api.refund(order_id, cents, idempotency_key=idempotency_key)

    api.drop_next_response = True
    try:
        executor.call(key, refund_tool, order_id="A-1001", cents=5000)
    except TimeoutError:
        pass
    try:
        executor.call(key, refund_tool, order_id="A-1001", cents=5000)  # the retry
    except AmbiguousOutcome:
        # Reconcile: ask the payment API whether the refund landed.
        landed = api.has_refund(str(key))
        executor.resolve(key, succeeded=landed, result="refund applied (reconciled)")
    result = executor.call(key, refund_tool, order_id="A-1001", cents=5000)
    print(f"  keyed agent final result: {result.value!r} (replayed={result.replayed})")


if __name__ == "__main__":
    api = FakePaymentAPI()
    naive_agent(api)
    print(f"naive agent refunded ${api.total_refunded() / 100:.2f} for a $50.00 refund")

    api = FakePaymentAPI()
    keyed_agent(api)
    print(f"keyed agent refunded ${api.total_refunded() / 100:.2f} for a $50.00 refund")
