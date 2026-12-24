"""Tests for Wave 3 Primitives v2 (evidence, allow_clean, windowing, independent_noul,
CalibrationProfile, DriftBreaker) and thin agent-memory plugins (Mem0, LangMem, Graphiti).
"""

from __future__ import annotations

import asyncio
import unittest
from dataclasses import dataclass
from typing import Any

from zils_sdk import (
    CalibrationProfile,
    Choice,
    DriftBreaker,
    MemoryRecord,
    Noul,
    SystemOneResponse,
    ZilsGraphitiGuard,
    ZilsLangMemStore,
    ZilsMem0Memory,
    async_cascade,
    async_first_error,
    async_keep,
    async_verify,
    cascade,
    first_error,
    keep,
    verify,
)


def _sys_response(
    answers: dict[str, Any], *, model: str = "zils-shared", billable: int = 30
) -> SystemOneResponse:
    return SystemOneResponse.model_validate(
        {
            "model": model,
            "answers": answers,
            "usage": {"input_tokens": 70, "output_tokens": 2, "billable_input_tokens": billable},
        }
    )


class _ScriptedClient:
    default_model = "zils-shared"

    def __init__(self, handler) -> None:
        self.handler = handler
        self.calls: list[dict[str, Any]] = []

    def system_one(self, state: Any, questions: Any, **options: Any) -> SystemOneResponse:
        idx = len(self.calls)
        self.calls.append({"state": state, "questions": questions, "options": options})
        return self.handler(idx, state, questions, options)


class _AsyncScriptedClient(_ScriptedClient):
    async def system_one(self, state: Any, questions: Any, **options: Any) -> SystemOneResponse:
        return super().system_one(state, questions, **options)


class TestWave3Primitives(unittest.TestCase):
    def test_verify_with_evidence_units_returns_refs_and_coverage(self) -> None:
        client = _ScriptedClient(
            lambda idx, state, qs, opts: _sys_response(
                {
                    "verify": {
                        "type": "choice",
                        "choice": "verified",
                        "probabilities": {"verified": 0.93, "unverified": 0.07},
                        "confidence": 0.86,
                    },
                    "u0": {"type": "noul", "noul": 0.91},
                    "u1": {"type": "noul", "noul": 0.12},
                },
                model="zils-verify",
            )
        )
        resp = verify(
            client,  # type: ignore[arg-type]
            claim="Q4 revenue reached $4.2M.",
            evidence_units=[
                {"id": "doc_1", "text": "Q4 revenue was $4.2M.", "path": "report.md", "turn": 1},
                {"id": "doc_2", "text": "Office relocated to Austin.", "path": "notes.md"},
            ],
        )
        self.assertEqual(resp["result"]["verdict"], "verified")
        self.assertEqual(len(resp["result"]["evidence_refs"]), 1)
        ref = resp["result"]["evidence_refs"][0]
        self.assertEqual(ref["id"], "doc_1")
        self.assertEqual(ref["role"], "supporting")
        self.assertEqual(ref["path"], "report.md")
        self.assertEqual(ref["turn"], 1)
        self.assertEqual(ref["quote"], "Q4 revenue was $4.2M.")
        self.assertEqual((ref["start"], ref["end"]), (0, len("Q4 revenue was $4.2M.")))
        self.assertEqual(
            resp["result"]["coverage"],
            {
                "checked_units": 2,
                "total_units": 2,
                "truncated": False,
                "claim_status": "checked_sufficient",
            },
        )
        # Async parity
        aresp = asyncio.run(
            async_verify(
                _AsyncScriptedClient(client.handler),  # type: ignore[arg-type]
                claim="Q4 revenue reached $4.2M.",
                evidence_units=[
                    {"id": "doc_1", "text": "Q4 revenue was $4.2M."},
                    {"id": "doc_2", "text": "Unrelated"},
                ],
            )
        )
        self.assertEqual(aresp["result"]["evidence_refs"][0]["id"], "doc_1")

    def test_first_error_allow_clean_and_two_pass_windowing(self) -> None:
        # 1. Clean trace returns step=None
        clean_client = _ScriptedClient(
            lambda idx, state, qs, opts: _sys_response(
                {
                    "first_error": {
                        "type": "choice",
                        "choice": "s0",
                        "probabilities": {"s0": 0.6, "s1": 0.4},
                        "confidence": 0.2,
                    },
                    "has_error": {"type": "noul", "noul": 0.15},
                }
            )
        )
        clean_res = first_error(
            clean_client,  # type: ignore[arg-type]
            task="Add 2 + 2",
            steps=["Compute 2 + 2 = 4", "Return 4"],
            allow_clean=True,
            include_evidence=True,
        )
        self.assertIsNone(clean_res["result"]["step"])
        self.assertTrue(clean_res["result"]["is_clean"])
        self.assertAlmostEqual(clean_res["result"]["clean_probability"], 0.85)
        self.assertEqual(clean_res["result"]["evidence_refs"], [])

        # 2. 2-pass windowing over 5 steps (window_size=2 -> windows [0,1], [2,3,4], final [w1, w2])
        def windowed_handler(idx, state, qs, opts):
            keys = list(qs["first_error"].criteria.keys())
            if idx == 0:
                probs = {k: (0.8 if k == "s1" else 0.2) for k in keys}
                return _sys_response(
                    {
                        "first_error": {
                            "type": "choice",
                            "choice": "s1",
                            "probabilities": probs,
                            "confidence": 0.6,
                        }
                    },
                    billable=10,
                )
            if idx == 1:
                probs = {k: (0.7 if k == "s3" else 0.15) for k in keys}
                return _sys_response(
                    {
                        "first_error": {
                            "type": "choice",
                            "choice": "s3",
                            "probabilities": probs,
                            "confidence": 0.5,
                        }
                    },
                    billable=12,
                )
            probs = {k: (0.88 if k == "s3" else 0.12) for k in keys}
            return _sys_response(
                {
                    "first_error": {
                        "type": "choice",
                        "choice": "s3",
                        "probabilities": probs,
                        "confidence": 0.76,
                    },
                    "has_error": {"type": "noul", "noul": 0.92},
                },
                billable=8,
            )

        w_client = _ScriptedClient(windowed_handler)
        w_res = first_error(
            w_client,  # type: ignore[arg-type]
            task="Deploy service",
            steps=[
                {"id": "step_0", "agent": "planner", "content": "Draft plan"},
                {"id": "step_1", "agent": "coder", "content": "Edit config"},
                {"id": "step_2", "agent": "tester", "content": "Run lint"},
                {
                    "id": "step_3",
                    "agent": "deployer",
                    "content": "Wrong env file",
                    "field": "cmd",
                    "turn": 3,
                },
                {"id": "step_4", "agent": "monitor", "content": "Crash loop"},
            ],
            window_size=2,
            allow_clean=True,
        )
        self.assertEqual(len(w_client.calls), 3)
        self.assertEqual(w_res["result"]["step"], 3)
        self.assertEqual(w_res["result"]["agent"], "deployer")
        self.assertFalse(w_res["result"]["is_clean"])
        self.assertEqual(w_res["usage"]["billable_input_tokens"], 30)
        self.assertEqual(w_res["result"]["evidence_refs"][0]["id"], "step_3")
        self.assertEqual(w_res["result"]["evidence_refs"][0]["field"], "cmd")
        self.assertEqual(w_res["result"]["coverage"]["claim_status"], "located_only")
        self.assertEqual(w_res["result"]["coverage"]["checked_units"], 5)

        aw_res = asyncio.run(
            async_first_error(
                _AsyncScriptedClient(windowed_handler),  # type: ignore[arg-type]
                task="Deploy service",
                steps=["a", "b", "c", "d", "e"],
                window_size=2,
                allow_clean=True,
            )
        )
        self.assertEqual(aw_res["result"]["step"], 3)

    def test_keep_independent_noul_supports_multi_select_and_empty_set(self) -> None:
        empty_client = _ScriptedClient(
            lambda idx, state, qs, opts: _sys_response(
                {"b1": {"type": "noul", "noul": 0.12}, "b2": {"type": "noul", "noul": 0.25}}
            )
        )
        empty = keep(
            empty_client,  # type: ignore[arg-type]
            goal="Flight budget",
            items=["Likes dark mode", "Lives in Berlin"],
            mode="independent_noul",
            threshold=0.5,
        )
        self.assertEqual(empty["result"]["selected"], [])
        self.assertEqual(empty["result"]["mode"], "independent_noul")

        multi_client = _AsyncScriptedClient(
            lambda idx, state, qs, opts: _sys_response(
                {
                    "b1": {"type": "noul", "noul": 0.82},
                    "b2": {"type": "noul", "noul": 0.15},
                    "b3": {"type": "noul", "noul": 0.91},
                }
            )
        )
        multi = asyncio.run(
            async_keep(
                multi_client,  # type: ignore[arg-type]
                goal="Flight booking rules",
                items=["Prefers window seat", "Uses vim", "Cap domestic flights at $600"],
                mode="independent_noul",
                threshold=0.7,
            )
        )
        self.assertEqual(multi["result"]["selected"], [2, 0])


class TestWave3CascadeProfileAndDriftBreaker(unittest.TestCase):
    def test_calibration_profile_from_fit_report_and_drift_breaker_trips(self) -> None:
        profile = CalibrationProfile.from_fit_report(
            {
                "model": "zils-adapter-99",
                "target": 0.95,
                "questions": {
                    "urgent": {"status": "ok", "threshold": 0.85},
                    "team": {"status": "no_threshold", "threshold": None},
                },
            }
        )
        self.assertEqual(profile.model, "zils-adapter-99")
        self.assertEqual(profile.thresholds, {"urgent": 0.85, "team": 0.99})

        client = _ScriptedClient(
            lambda idx, state, qs, opts: _sys_response(
                {"urgent": {"type": "noul", "noul": 0.95}},
                model=opts.get("model") or "zils-shared",
            )
        )
        breaker = DriftBreaker(window=4, max_error_rate=0.25, min_samples=2, spot_check_rate=1.0)

        # Two disagreeing spot checks trip the breaker
        r1 = cascade(
            client,  # type: ignore[arg-type]
            "msg 1",
            {"urgent": Noul(instructions="Urgent?")},
            profile=profile,
            fallback=lambda *_: False,
            drift_breaker=breaker,
            agree=lambda z, fb: (z.nouls["urgent"].noul >= 0.5) == fb,
        )
        self.assertEqual(r1.source, "zils")
        self.assertTrue(r1.spot_checked)
        self.assertFalse(r1.spot_check_agreed)
        self.assertEqual(client.calls[0]["options"]["model"], "zils-adapter-99")
        self.assertFalse(breaker.tripped)

        cascade(
            client,  # type: ignore[arg-type]
            "msg 2",
            {"urgent": Noul(instructions="Urgent?")},
            profile=profile,
            fallback=lambda *_: False,
            drift_breaker=breaker,
            agree=lambda z, fb: (z.nouls["urgent"].noul >= 0.5) == fb,
        )
        self.assertTrue(breaker.tripped)

        # Third call short-circuits directly to fallback with zero Zils API call
        calls_before = len(client.calls)
        r3 = asyncio.run(
            async_cascade(
                _AsyncScriptedClient(client.handler),  # type: ignore[arg-type]
                "msg 3",
                {"urgent": Noul(instructions="Urgent?")},
                profile=profile,
                fallback=lambda *_: "fallback-safe",
                drift_breaker=breaker,
            )
        )
        self.assertEqual(r3.source, "circuit_open")
        self.assertEqual(r3.fallback_result, "fallback-safe")
        self.assertIsNone(r3.zils_response)
        self.assertEqual(len(client.calls), calls_before)


class TestWave3MemoryPlugins(unittest.TestCase):
    def test_mem0_langmem_and_graphiti_lifecycle_adapters(self) -> None:
        # Scripted Zils responses:
        # Call 0: Commit -> commit (0.94)
        # Call 1: Supersession intent -> scoped_override
        # Call 2: Supersession match -> r1 (temporary override keeps original!)
        # Call 3: Keep independent_noul -> selects [0]
        def scripted_lifecycle(idx, state, qs, opts):
            if "commit" in qs:
                return _sys_response(
                    {
                        "commit": {
                            "type": "choice",
                            "choice": "commit",
                            "probabilities": {"commit": 0.94, "skip": 0.06},
                            "confidence": 0.88,
                        }
                    },
                    model="zils-commit",
                )
            if "intent" in qs:
                keys = list(qs["intent"].criteria.keys())
                probs = {k: (0.91 if k == "scoped_override" else 0.03) for k in keys}
                return _sys_response(
                    {
                        "intent": {
                            "type": "choice",
                            "choice": "scoped_override",
                            "probabilities": probs,
                            "confidence": 0.88,
                        }
                    }
                )
            if "target" in qs:
                keys = list(qs["target"].criteria.keys())
                probs = {k: (0.9 if k == "r1" else 0.05) for k in keys}
                return _sys_response(
                    {
                        "target": {
                            "type": "choice",
                            "choice": "r1",
                            "probabilities": probs,
                            "confidence": 0.85,
                        }
                    }
                )
            if "scope" in qs:
                return _sys_response(
                    {
                        "scope": {
                            "type": "choice",
                            "choice": "temporary",
                            "probabilities": {"temporary": 0.92, "conditional": 0.08},
                            "confidence": 0.84,
                        }
                    }
                )
            if "b1" in qs:
                return _sys_response(
                    {k: {"type": "noul", "noul": 0.88 if k == "b1" else 0.1} for k in qs}
                )
            # Generic fallback for any supersession check question
            qid = next(iter(qs))
            q = qs[qid]
            if isinstance(q, Choice):
                keys = list(q.criteria.keys())
                chosen = "r1" if "r1" in keys else ("yes" if "yes" in keys else keys[0])
                probs = {k: (0.9 if k == chosen else 0.1 / max(1, len(keys) - 1)) for k in keys}
                return _sys_response(
                    {
                        qid: {
                            "type": "choice",
                            "choice": chosen,
                            "probabilities": probs,
                            "confidence": 0.8,
                        }
                    }
                )
            return _sys_response({qid: {"type": "noul", "noul": 0.9}})

        # 1. Mem0 wrapper
        class _FakeMem0:
            def __init__(self) -> None:
                self.items = [{"id": "m1", "memory": "User prefers window seats on flights."}]
                self.deleted: list[str] = []
                self.added: list[tuple[str, dict[str, Any]]] = []

            def search(self, query: str, **kwargs: Any) -> dict[str, Any]:
                return {"results": list(self.items)}

            def delete(self, rid: str) -> None:
                self.deleted.append(rid)

            def add(self, text: str, **kwargs: Any) -> dict[str, Any]:
                self.added.append((text, kwargs))
                return {"id": "m2"}

        fake_mem0 = _FakeMem0()
        mem0_wrap = ZilsMem0Memory(_ScriptedClient(scripted_lifecycle), fake_mem0, user_id="u1")  # type: ignore[arg-type]
        out = mem0_wrap.add("Just for this Austin trip, book me an aisle seat.")
        self.assertEqual(out["plan"].action, "override")
        self.assertTrue(out["plan"].keep_original)
        self.assertEqual(out["deleted"], [])  # standing rule preserved!
        self.assertEqual(fake_mem0.added[0][1]["metadata"]["zils_overrides"], ["m1"])

        found, _ = mem0_wrap.search("Booking a flight")
        self.assertEqual([r.id for r in found], ["m1"])

        # 2. LangMem / LangGraph BaseStore wrapper
        @dataclass
        class _StoreItem:
            key: str
            value: dict[str, Any]

        class _FakeBaseStore:
            def __init__(self) -> None:
                self.data: dict[str, dict[str, Any]] = {
                    "k1": {"text": "User prefers window seats on flights."}
                }

            def search(self, ns: tuple[str, ...], *, query: str, limit: int) -> list[_StoreItem]:
                return [_StoreItem(k, v) for k, v in self.data.items()]

            def put(self, ns: tuple[str, ...], key: str, value: dict[str, Any]) -> None:
                self.data[key] = value

            def delete(self, ns: tuple[str, ...], key: str) -> None:
                self.data.pop(key, None)

        lm = ZilsLangMemStore(
            _ScriptedClient(scripted_lifecycle),  # type: ignore[arg-type]
            _FakeBaseStore(),
            namespace=("users", "u1"),
        )
        lm_out = lm.remember("Just for this Austin trip, book an aisle seat.")
        self.assertEqual(lm_out["plan"].action, "override")
        self.assertIsNotNone(lm_out["key"])
        recalled, _ = lm.recall("Book a flight")
        self.assertEqual(recalled[0].id, "k1")

        # 3. Graphiti / Zep guard
        guard = ZilsGraphitiGuard(_ScriptedClient(scripted_lifecycle))  # type: ignore[arg-type]
        ep = guard.evaluate_episode(
            "Just for this Austin trip, book an aisle seat.",
            active_facts=[MemoryRecord(id="edge_1", text="User prefers window seats on flights.")],
        )
        self.assertTrue(ep["should_ingest"])
        self.assertEqual(ep["invalidate_edge_ids"], [])
        self.assertEqual(ep["preserve_edge_ids"], ["edge_1"])


if __name__ == "__main__":
    unittest.main()
