"""Offline tests for the OpenAI fine-tune migration shadow-comparison example."""

from __future__ import annotations

import importlib.util
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

_MODULE_PATH = Path(__file__).with_name("compare_openai_ft.py")
_SPEC = importlib.util.spec_from_file_location("compare_openai_ft", _MODULE_PATH)
assert _SPEC and _SPEC.loader
compare = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(compare)


class CompareOpenAIFineTuneTests(unittest.TestCase):
    def test_parses_text_json_tool_calls_and_skips_weight_zero(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "unseen.jsonl"
            rows = [
                {
                    "messages": [
                        {"role": "system", "content": "Route ticket."},
                        {"role": "user", "content": "Send invoice"},
                        {"role": "assistant", "content": '{"team": "billing", "priority": "high"}'},
                    ]
                },
                {
                    "messages": [
                        {"role": "system", "content": "Route ticket."},
                        {"role": "user", "content": "Skip me"},
                        {"role": "assistant", "content": '{"team": "support"}', "weight": 0},
                    ]
                },
                {
                    "messages": [
                        {"role": "system", "content": "Route ticket."},
                        {"role": "user", "content": "App crashed"},
                        {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {"type": "function", "function": {"name": "route", "arguments": '{"team": "support"}'}}
                            ],
                        },
                    ]
                },
            ]
            p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            loaded = compare.load_openai_examples(p, decide="team")
            self.assertEqual([r["gold"] for r in loaded], ["billing", "support"])

    def test_save_baseline_and_shadow_diff_with_template(self) -> None:
        captured_zils_payloads: list[dict] = []

        def fake_post(url: str, headers: dict, payload: dict, timeout: float):
            if url.endswith("/chat/completions"):
                text = payload["messages"][-1]["content"]
                pred = "billing" if "invoice" in text else "support"
                return {
                    "choices": [{"message": {"role": "assistant", "content": pred}}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 2},
                }, 400.0
            if url.endswith("/decisions"):
                captured_zils_payloads.append(payload)
                info = payload["state"]["information"]
                text = info["input"] if isinstance(info, dict) else info
                if "invoice" in text or "refund" in text:
                    pred, conf = "billing", 0.96
                else:
                    pred, conf = "support", 0.84
                return {
                    "model": payload["model"],
                    "answers": {
                        "decision": {
                            "type": "choice",
                            "choice": pred,
                            "confidence": conf,
                            "probabilities": {"billing": conf, "support": round(1 - conf, 4)},
                        }
                    },
                    "usage": {"input_tokens": 75, "output_tokens": 0},
                }, 48.0
            raise AssertionError(f"Unexpected URL: {url}")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            unseen = root / "unseen.jsonl"
            rows = [
                {
                    "messages": [
                        {"role": "system", "content": "Route ticket."},
                        {"role": "user", "content": "Send invoice"},
                        {"role": "assistant", "content": "billing"},
                    ]
                },
                {
                    "messages": [
                        {"role": "system", "content": "Route ticket."},
                        {"role": "user", "content": "I need a refund"},
                        {"role": "assistant", "content": "billing"},
                    ]
                },
                {
                    "messages": [
                        {"role": "system", "content": "Route ticket."},
                        {"role": "user", "content": "Login error"},
                        {"role": "assistant", "content": "support"},
                    ]
                },
            ]
            unseen.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

            template = root / "test.jsonl"
            template.write_text(
                json.dumps(
                    {
                        "state": {"decision": "Route ticket.", "information": {"instructions": "s", "input": "x"}},
                        "question": {"type": "choice", "criteria": {"billing": "billing", "support": "support"}},
                        "label": "billing",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            baseline = root / "baseline.jsonl"
            disagreements = root / "disagreements.jsonl"

            env = {"OPENAI_API_KEY": "sk-test", "ZILS_API_KEY": "zils-test"}
            with mock.patch.object(compare, "post_json", side_effect=fake_post), mock.patch.dict("os.environ", env):
                buf1 = io.StringIO()
                with redirect_stdout(buf1):
                    rc1 = compare.main(
                        [
                            str(unseen),
                            "--openai-model",
                            "ft:gpt-4.1-mini:test",
                            "--save-openai",
                            str(baseline),
                            "--json",
                        ]
                    )
                self.assertEqual(rc1, 0)
                self.assertTrue(baseline.exists())

                buf2 = io.StringIO()
                with redirect_stdout(buf2):
                    rc2 = compare.main(
                        [
                            str(unseen),
                            "--template",
                            str(template),
                            "--zils-model",
                            "zils-adapter-demo",
                            "--load-openai",
                            str(baseline),
                            "--disagreements",
                            str(disagreements),
                            "--json",
                        ]
                    )
                self.assertEqual(rc2, 0)
                report = json.loads(buf2.getvalue())

            self.assertEqual(report["openai"]["correct"], 2)
            self.assertEqual(report["zils"]["correct"], 3)
            self.assertEqual(report["zils"]["cutoffs"]["0.90"]["handled"], 2)
            self.assertEqual(report["head_to_head"]["zils_only_correct"], 1)
            self.assertEqual(report["head_to_head"]["openai_only_correct"], 0)

            # Template embedded system instructions into state.information
            self.assertEqual(
                captured_zils_payloads[0]["state"],
                {"decision": "Route ticket.", "information": {"instructions": "Route ticket.", "input": "Send invoice"}},
            )
            mismatch_lines = [json.loads(line) for line in disagreements.read_text(encoding="utf-8").splitlines() if line]
            self.assertEqual(len(mismatch_lines), 1)
            self.assertEqual(mismatch_lines[0]["gold"], "billing")
            self.assertEqual(mismatch_lines[0]["openai_pred"], "support")
            self.assertEqual(mismatch_lines[0]["zils_pred"], "billing")


if __name__ == "__main__":
    unittest.main()
