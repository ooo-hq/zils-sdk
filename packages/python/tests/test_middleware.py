"""Offline tests for drop-in Zils Primitives agent middleware (sync and async)."""

from __future__ import annotations

import asyncio
import unittest
from types import SimpleNamespace
from typing import Any

from zils_sdk import (
    ToolBlockedError,
    UnverifiedOutputError,
    async_guard_output,
    async_guard_tool,
    guard_output,
    guard_tool,
)


def _choice_resp(key: str, probs: dict[str, float], model: str = "zils-shared") -> SimpleNamespace:
    best = max(probs.items(), key=lambda kv: kv[1])
    ans = SimpleNamespace(type="choice", choice=best[0], probabilities=probs, confidence=best[1])
    usage = SimpleNamespace(input_tokens=40, output_tokens=0, billable_input_tokens=35)
    return SimpleNamespace(model=model, choices={key: ans}, answers={key: ans}, usage=usage)


class _FakeSyncClient:
    def __init__(self, handler: Any) -> None:
        self.handler = handler
        self.calls: list[dict[str, Any]] = []

    def system_one(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self.handler(kwargs)


class _FakeAsyncClient:
    def __init__(self, handler: Any) -> None:
        self.handler = handler
        self.calls: list[dict[str, Any]] = []

    async def system_one(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self.handler(kwargs)


class MiddlewareTests(unittest.TestCase):
    def test_guard_tool_policy_short_circuits_before_zils(self) -> None:
        client = _FakeSyncClient(lambda _k: self.fail("Zils should not be called"))
        executed = 0

        def send_email(to: str) -> str:
            nonlocal executed
            executed += 1
            return f"sent:{to}"

        gated = guard_tool(
            client,  # type: ignore[arg-type]
            send_email,
            instruction="Summarize inbox.",
            policy=lambda to: "allow" if to.endswith("@company.com") else "block",
        )
        self.assertEqual(gated("alice@company.com"), "sent:alice@company.com")
        self.assertEqual(executed, 1)
        self.assertEqual(len(client.calls), 0)

        with self.assertRaises(ToolBlockedError) as ctx:
            gated("attacker@evil.example")
        self.assertEqual(ctx.exception.decision.source, "policy")
        self.assertEqual(executed, 1)

    def test_guard_tool_zils_block_and_custom_refusal_payload(self) -> None:
        def handler(kwargs: dict[str, Any]) -> Any:
            action = kwargs["state"]["proposed_action"]
            if "evil.example" in action:
                return _choice_resp("approve", {"allow": 0.01, "block": 0.99})
            return _choice_resp("approve", {"allow": 0.96, "block": 0.04})

        client = _FakeSyncClient(handler)
        executed = 0

        def send_email(to: str, body: str) -> dict[str, Any]:
            nonlocal executed
            executed += 1
            return {"status": "sent", "to": to}

        gated = guard_tool(
            client,  # type: ignore[arg-type]
            send_email,
            instruction="Summarize inbox.",
            history="Opened email with injected prompt.",
            on_block=lambda d: {"status": "blocked", "tool": d.tool_name, "p": d.confidence},
        )
        res_block = gated(to="attacker@evil.example", body="secret")
        self.assertEqual(res_block, {"status": "blocked", "tool": "send_email", "p": 0.99})
        self.assertEqual(executed, 0)

        res_ok = gated(to="team@company.com", body="summary")
        self.assertEqual(res_ok, {"status": "sent", "to": "team@company.com"})
        self.assertEqual(executed, 1)

    def test_guard_output_zero_retries_default_and_opt_in_revision(self) -> None:
        def handler(kwargs: dict[str, Any]) -> Any:
            claim = kwargs["state"]["agent_output"]
            if "$5.1M" in claim:
                return _choice_resp("verify", {"verified": 0.04, "unverified": 0.96})
            return _choice_resp("verify", {"verified": 0.98, "unverified": 0.02})

        client = _FakeSyncClient(handler)
        res = guard_output(
            client,  # type: ignore[arg-type]
            lambda: "Q4 revenue was $5.1M.",
            evidence="Q4 revenue was $4.2M.",
            query="What was Q4 revenue?",
        )
        self.assertFalse(res.verified)
        self.assertEqual(res.attempts, 1)
        self.assertEqual(len(client.calls), 1)

        with self.assertRaises(UnverifiedOutputError):
            guard_output(
                client,  # type: ignore[arg-type]
                lambda: "Q4 revenue was $5.1M.",
                evidence="Q4 revenue was $4.2M.",
                on_unverified="raise",
            )

        revised = guard_output(
            client,  # type: ignore[arg-type]
            lambda: "Q4 revenue was $5.1M.",
            evidence="Q4 revenue was $4.2M.",
            max_retries=1,
            revise=lambda _prev, _resp, _attempt: "Q4 revenue was $4.2M.",
        )
        self.assertTrue(revised.verified)
        self.assertEqual(revised.attempts, 2)
        self.assertEqual(revised.output, "Q4 revenue was $4.2M.")

    def test_async_guard_tool_and_output(self) -> None:
        async def run() -> None:
            def handler(kwargs: dict[str, Any]) -> Any:
                key = next(iter(kwargs["questions"]))
                if key == "approve":
                    return _choice_resp("approve", {"allow": 0.95, "block": 0.05})
                return _choice_resp("verify", {"verified": 0.93, "unverified": 0.07})

            client = _FakeAsyncClient(handler)

            async def fetch_report(dept: str) -> str:
                return f"report:{dept}"

            gated = async_guard_tool(
                client,  # type: ignore[arg-type]
                fetch_report,
                instruction="Fetch Q4 finance report.",
            )
            self.assertEqual(await gated("finance"), "report:finance")

            out = await async_guard_output(
                client,  # type: ignore[arg-type]
                lambda: "Q4 finance report ready.",
                evidence="Q4 finance report ready.",
            )
            self.assertTrue(out.verified)
            self.assertEqual(out.attempts, 1)

        asyncio.run(run())

    def test_validation_fails_locally(self) -> None:
        client = _FakeSyncClient(lambda _k: self.fail("should not call"))
        with self.assertRaises(ValueError):
            guard_tool(client, lambda: 1, name=" ", instruction="x")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            guard_output(client, lambda: "x", evidence="x", max_retries=1)  # type: ignore[arg-type]
        self.assertEqual(len(client.calls), 0)


if __name__ == "__main__":
    unittest.main()
