"""Tests for confidence-gated ``cascade`` and ``async_cascade``."""

from __future__ import annotations

import asyncio
import unittest
from typing import Any

from zils_sdk import Choice, Noul, Score, SystemOneResponse, async_cascade, cascade


def _response(answers: dict[str, Any], *, billable: int = 41) -> SystemOneResponse:
    return SystemOneResponse.model_validate(
        {
            "model": "zils-shared",
            "answers": answers,
            "usage": {"input_tokens": 90, "output_tokens": 2, "billable_input_tokens": billable},
        }
    )


class _FakeSyncClient:
    def __init__(self, response: SystemOneResponse) -> None:
        self.response = response
        self.calls: list[dict[str, Any]] = []

    def system_one(self, state: Any, questions: Any, **options: Any) -> SystemOneResponse:
        self.calls.append({"state": state, "questions": questions, "options": options})
        return self.response


class _FakeAsyncClient:
    def __init__(self, response: SystemOneResponse) -> None:
        self.response = response
        self.calls: list[dict[str, Any]] = []

    async def system_one(self, state: Any, questions: Any, **options: Any) -> SystemOneResponse:
        self.calls.append({"state": state, "questions": questions, "options": options})
        return self.response


class TestCascade(unittest.TestCase):
    def test_zils_answers_directly_when_confident(self) -> None:
        client = _FakeSyncClient(
            _response(
                {
                    "urgent": {"type": "noul", "noul": 0.08},
                    "team": {
                        "type": "choice",
                        "choice": "billing",
                        "probabilities": {"billing": 0.92, "support": 0.08},
                        "confidence": 0.84,
                    },
                }
            )
        )
        fallback_called = False

        def fallback(*_: Any) -> str:
            nonlocal fallback_called
            fallback_called = True
            return "fallback"

        res = cascade(
            client,  # type: ignore[arg-type]
            "Double charge on invoice",
            {
                "urgent": Noul(instructions="Urgent?"),
                "team": Choice(instructions="Team?", criteria={"billing": None, "support": None}),
            },
            abstain_below=0.80,
            fallback=fallback,
            model="zils-shared",
        )
        self.assertEqual(res.source, "zils")
        self.assertEqual(res.abstained, [])
        self.assertAlmostEqual(res.confidences["urgent"], 0.92)
        self.assertAlmostEqual(res.confidences["team"], 0.84)
        self.assertIsNone(res.fallback_result)
        self.assertFalse(fallback_called)
        self.assertEqual(res.usage.billable_input_tokens, 41)

    def test_abstains_and_defers_to_fallback_with_per_question_thresholds(self) -> None:
        client = _FakeSyncClient(
            _response(
                {
                    "urgent": {"type": "noul", "noul": 0.60},
                    "severity": {
                        "type": "score",
                        "score": 1.4,
                        "legend": {0: "low", 1: "med", 2: "high"},
                        "probabilities": {0: 0.1, 1: 0.4, 2: 0.5},
                        "confidence": 0.55,
                    },
                }
            )
        )
        seen: list[list[str]] = []

        def fallback(
            state: Any, questions: Any, zils_resp: SystemOneResponse, abstained: list[str]
        ) -> dict[str, Any]:
            seen.append(abstained)
            return {"deferred": abstained, "model": zils_resp.model}

        res = cascade(
            client,  # type: ignore[arg-type]
            "Borderline message",
            {
                "urgent": Noul(instructions="Urgent?"),
                "severity": Score(instructions="Severity?", criteria=["low", "med", "high"]),
            },
            abstain_below={"urgent": 0.75, "severity": 0.50},
            fallback=fallback,
        )
        self.assertEqual(res.source, "fallback")
        self.assertEqual(res.abstained, ["urgent"])
        self.assertEqual(seen, [["urgent"]])
        self.assertEqual(res.fallback_result, {"deferred": ["urgent"], "model": "zils-shared"})

    def test_abstains_without_fallback_and_supports_max_prob_metric(self) -> None:
        client = _FakeSyncClient(
            _response(
                {
                    "team": {
                        "type": "choice",
                        "choice": "billing",
                        "probabilities": {"billing": 0.82, "support": 0.18},
                        "confidence": 0.64,
                    }
                }
            )
        )
        qs = {"team": Choice(instructions="Team?", criteria={"billing": None, "support": None})}
        abstained = cascade(client, "hi", qs, abstain_below=0.80)  # type: ignore[arg-type]
        self.assertEqual(abstained.source, "abstained")
        self.assertEqual(abstained.abstained, ["team"])
        self.assertIsNone(abstained.fallback_result)

        direct = cascade(
            client,  # type: ignore[arg-type]
            "hi",
            qs,
            abstain_below=0.80,
            metric="max_prob",
        )
        self.assertEqual(direct.source, "zils")
        self.assertAlmostEqual(direct.confidences["team"], 0.82)

    def test_async_cascade_and_validation(self) -> None:
        client = _FakeAsyncClient(_response({"ok": {"type": "noul", "noul": 0.55}}))

        async def async_fallback(*_: Any) -> str:
            return "llm-answer"

        res = asyncio.run(
            async_cascade(
                client,  # type: ignore[arg-type]
                "Ambiguous text",
                {"ok": Noul(instructions="Ok?")},
                abstain_below=0.80,
                fallback=async_fallback,
            )
        )
        self.assertEqual(res.source, "fallback")
        self.assertEqual(res.fallback_result, "llm-answer")

        with self.assertRaises(ValueError):
            cascade(client, "hi", {}, abstain_below=0.8)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            cascade(
                client,  # type: ignore[arg-type]
                "hi",
                {"ok": Noul(instructions="Ok?")},
                abstain_below={"missing": 0.8},
            )
        with self.assertRaises(ValueError):
            cascade(
                client,  # type: ignore[arg-type]
                "hi",
                {"ok": Noul(instructions="Ok?")},
                abstain_below=1.5,
            )


if __name__ == "__main__":
    unittest.main()
