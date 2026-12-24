"""Unit and HTTP contract tests for ``zils_sdk.langchain``."""

from __future__ import annotations

import asyncio
import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from zils_sdk import langchain as zils_lc

HAS_LANGCHAIN = zils_lc._HAS_LANGCHAIN_DECISIONS


class _MockZilsHandler(BaseHTTPRequestHandler):
    requests: list[dict[str, Any]] = []
    response_body: dict[str, Any] = {}

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length).decode("utf-8")
        type(self).requests.append(
            {
                "path": self.path,
                "auth": self.headers.get("Authorization"),
                "body": json.loads(raw),
            }
        )
        encoded = json.dumps(type(self).response_body).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)


class TestLangChainOptionalImport(unittest.TestCase):
    def test_module_exports_caps_and_classes(self) -> None:
        self.assertEqual(zils_lc.ZILS_MAX_CHOICE_OPTIONS, 255)
        self.assertEqual(zils_lc.ZILS_MAX_SCORE_LEVELS, 10)
        self.assertTrue(hasattr(zils_lc, "ZilsClassifier"))
        self.assertTrue(hasattr(zils_lc, "ZilsClassifierResponse"))

    @unittest.skipIf(HAS_LANGCHAIN, "langchain-core>=1.8.0 is installed in this env")
    def test_missing_dependency_raises_helpful_import_error(self) -> None:
        with self.assertRaises(ImportError) as ctx:
            zils_lc.ZilsClassifier()
        self.assertIn("langchain-core>=1.8.0", str(ctx.exception))


@unittest.skipUnless(HAS_LANGCHAIN, "requires langchain-core>=1.8.0")
class TestZilsClassifier(unittest.TestCase):
    def setUp(self) -> None:
        _MockZilsHandler.requests = []
        _MockZilsHandler.response_body = {
            "model": "zils-shared-r2",
            "answers": {
                "urgent": {"type": "noul", "noul": 0.9125},
                "team": {
                    "type": "choice",
                    "choice": "billing",
                    "probabilities": {"billing": 0.88, "support": 0.12},
                    "confidence": 0.76,
                },
                "severity": {
                    "type": "score",
                    "score": 1.65,
                    "legend": {"0": "low", "1": "medium", "2": "high"},
                    "probabilities": {"0": 0.1, "1": 0.15, "2": 0.75},
                    "confidence": 0.8,
                },
            },
            "usage": {
                "input_tokens": 140,
                "output_tokens": 3,
                "billable_input_tokens": 62,
            },
        }
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _MockZilsHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base_url = f"http://127.0.0.1:{self.server.server_port}"

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    def test_invoke_and_ainvoke_with_messages_and_usage(self) -> None:
        from langchain_core.decisions import (
            BaseDecisionModel,
            Choice,
            ClassifierResponse,
            Noul,
            NoulCriteria,
            Score,
        )
        from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
        from langchain_core.runnables import RunnableLambda

        clf = zils_lc.ZilsClassifier(
            model="zils-shared",
            api_key="secret-test-key",
            base_url=self.base_url,
        )
        self.assertIsInstance(clf, BaseDecisionModel)
        self.assertEqual(clf._provider, "zils")
        self.assertNotIn("secret-test-key", json.dumps(clf.model_dump()))
        traced = clf._traced_config(None)
        self.assertEqual(traced["metadata"]["ls_provider"], "zils")
        self.assertEqual(traced["metadata"]["ls_model_name"], "zils-shared")

        request = {
            "state": {
                "messages": [
                    HumanMessage(content="Double charged on invoice #99"),
                    AIMessage(content="Checking invoice #99"),
                    ToolMessage(content="duplicate=true", tool_call_id="call_1", name="lookup"),
                ]
            },
            "questions": {
                "urgent": Noul(
                    instructions="Does this need immediate attention?",
                    criteria=NoulCriteria(true="Urgent issue", false="Routine"),
                ),
                "team": Choice(
                    instructions="Which team owns this?",
                    criteria={"billing": "Invoices", "support": "General"},
                ),
                "severity": Score(
                    instructions="How severe is this?",
                    criteria=["low", "medium", "high"],
                ),
            },
        }

        try:
            resp = clf.invoke(request)
            self.assertIsInstance(resp, ClassifierResponse)
            self.assertEqual(resp.model, "zils-shared-r2")
            self.assertAlmostEqual(resp.nouls["urgent"].noul, 0.9125)
            self.assertEqual(resp.choices["team"].choice, "billing")
            self.assertAlmostEqual(resp.choices["team"].confidence, 0.76)
            self.assertAlmostEqual(resp.scores["severity"].score, 1.65)
            self.assertEqual(resp.scores["severity"].legend, {0: "low", 1: "medium", 2: "high"})
            self.assertEqual(
                resp.usage, {"input_tokens": 140, "output_tokens": 3, "total_tokens": 143}
            )
            self.assertEqual(resp.billable_input_tokens, 62)

            # LCEL pipe composition works cleanly
            chain = (
                RunnableLambda(lambda text: {"state": text, "questions": request["questions"]})
                | clf
            )
            piped = chain.invoke("Refund please")
            self.assertEqual(piped.choices["team"].choice, "billing")

            # Native async path
            async def _run_async() -> zils_lc.ZilsClassifierResponse:
                try:
                    return await clf.ainvoke(request)
                finally:
                    await clf.aclose()

            aresp = asyncio.run(_run_async())
            self.assertEqual(aresp.billable_input_tokens, 62)
            self.assertEqual(aresp.choices["team"].choice, "billing")
        finally:
            clf.close()

        self.assertEqual(len(_MockZilsHandler.requests), 3)
        first = _MockZilsHandler.requests[0]
        self.assertEqual(first["path"], "/v1/systemone")
        self.assertEqual(first["auth"], "Bearer secret-test-key")
        self.assertEqual(first["body"]["model"], "zils-shared")
        self.assertEqual(first["body"]["state"]["messages"][0]["role"], "human")
        self.assertEqual(first["body"]["state"]["messages"][2]["tool_call_id"], "call_1")
        self.assertEqual(
            first["body"]["questions"]["urgent"]["criteria"],
            {"true": "Urgent issue", "false": "Routine"},
        )

    def test_rejects_box_media_blocks_and_cap_violations_before_http(self) -> None:
        from langchain_core.decisions import Box, Choice, Noul, Score

        clf = zils_lc.ZilsClassifier(
            model="zils-shared",
            api_key="secret-test-key",
            base_url=self.base_url,
        )
        try:
            with self.assertRaises(ValueError):
                clf.invoke(
                    {
                        "state": "logo",
                        "questions": {"b": Box(instructions="find logo")},
                    }
                )

            with self.assertRaises(ValueError):
                clf.invoke(
                    {
                        "state": [{"type": "image", "base64": "AAAA", "mime_type": "image/png"}],
                        "questions": {"ok": Noul(instructions="Safe?")},
                    }
                )

            with self.assertRaises(ValueError):
                clf.invoke(
                    {
                        "state": "hi",
                        "questions": {
                            "pick": Choice(
                                instructions="Pick",
                                criteria={f"k{i}": None for i in range(256)},
                            )
                        },
                    }
                )

            with self.assertRaises(ValueError):
                clf.invoke(
                    {
                        "state": "hi",
                        "questions": {
                            "rate": Score(
                                instructions="Rate",
                                criteria=[f"l{i}" for i in range(11)],
                            )
                        },
                    }
                )

            with self.assertRaises(ValueError):
                clf.invoke(
                    {
                        "state": "hi",
                        "questions": {
                            "rate": Score(
                                instructions="Rate",
                                criteria=["low", None, "high"],
                            )
                        },
                    }
                )

            with self.assertRaises(ValueError):
                clf.invoke({"state": "hi", "questions": {}})
        finally:
            clf.close()

        self.assertEqual(len(_MockZilsHandler.requests), 0)


if __name__ == "__main__":
    unittest.main()
