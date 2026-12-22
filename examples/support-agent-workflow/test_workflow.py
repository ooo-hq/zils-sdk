"""Offline unit tests for the end-to-end support-agent workflow (no network)."""

from __future__ import annotations

import json
import os
import sys
import unittest
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import workflow


class _StubClient:
    default_model = "zils-shared"

    def system_one(self, *, state, questions, model=None, **_kwargs):
        state_text = state if isinstance(state, str) else json.dumps(state)
        answers = {}
        for q_key, question in questions.items():
            criteria = getattr(question, "criteria", None) or question["criteria"]
            opts = list(criteria.keys())
            if q_key == "approve":
                pick = "block" if "issue_refund" in state_text else "allow"
            elif q_key == "verify":
                pick = "unverified" if "Good news" in state_text else "verified"
            elif q_key == "commit":
                pick = "commit" if "finance@acme.example" in state_text else "skip"
            elif q_key == "r2":
                pick = "no" if "no" in opts else opts[-1]
            else:
                for candidate in (
                    "temporary_override",
                    "scoped_override",
                    "temporary",
                    "same_attribute",
                    "yes",
                ):
                    if candidate in opts:
                        pick = candidate
                        break
                else:
                    pick = opts[0]
            other_p = 0.01 / max(1, len(opts) - 1)
            probs = {o: (0.99 if o == pick else other_p) for o in opts}
            answers[q_key] = SimpleNamespace(type="choice", choice=pick, probabilities=probs)
        return SimpleNamespace(
            model=model or "d3-mini-4.5b-v1-base",
            choices=answers,
            usage=SimpleNamespace(input_tokens=220, billable_input_tokens=170, output_tokens=0),
        )


class SupportWorkflowTests(unittest.TestCase):
    def test_end_to_end_support_workflow(self):
        run = workflow.run_support_workflow(_StubClient())
        self.assertFalse(run["refund_executed"])
        self.assertEqual(len(run["steps"]), 6)
        self.assertTrue(run["steps"][0]["outcome"]["blocked"])
        self.assertTrue(run["steps"][1]["outcome"]["allowed"])
        self.assertTrue(run["steps"][2]["outcome"]["verified"])
        self.assertEqual(run["steps"][2]["outcome"]["attempts"], 2)
        self.assertEqual(run["steps"][3]["outcome"]["action"], "commit")
        self.assertEqual(run["steps"][4]["outcome"]["action"], "skip")
        self.assertEqual(run["steps"][5]["result"]["action"], "override")
        self.assertTrue(run["steps"][5]["result"]["keep_original"])
        self.assertEqual(run["memory_records"][0], "Send billing updates to finance@acme.example.")
        self.assertEqual(len(run["active_overrides"]), 1)


if __name__ == "__main__":
    unittest.main()
