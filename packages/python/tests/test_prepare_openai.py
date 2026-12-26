"""`zils train prepare` on OpenAI fine-tuning files (chat JSONL whose last message is the answer)."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from zils_sdk import cli, training_prepare

SYSTEM = "Route the support ticket to billing, tech or sales."
TEAMS = ("billing", "tech", "sales")


def row(user, answer, system=SYSTEM, **last):
    messages = [{"role": "system", "content": system}] if system else []
    return {
        "messages": [
            *messages,
            {"role": "user", "content": user},
            {"role": "assistant", "content": answer, **last},
        ]
    }


def tickets(n=30, answer=lambda team, i: team, **kwargs):
    return [row(f"ticket {i}", answer(TEAMS[i % 3], i), **kwargs) for i in range(n)]


class PrepareOpenAI(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def write(self, rows, name="Support Tickets.jsonl"):
        path = self.root / name
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        return path

    def prepare(self, rows, **kwargs):
        return training_prepare.prepare_openai(
            self.write(rows), out=kwargs.pop("out", self.root / "out"), **kwargs
        )

    def cases(self, result):
        return [
            json.loads(line)
            for path in result["files"].values()
            for line in Path(path).read_text(encoding="utf-8").splitlines()
        ]

    def test_only_chat_files_are_recognised(self):
        self.assertTrue(training_prepare.is_openai(self.write(tickets())))
        table = self.write([{"message": "hi", "team": "tech"}], "table.jsonl")
        log = self.write([{"question": "q", "state": {}, "answer": "a"}], "log.jsonl")
        self.assertFalse(training_prepare.is_openai(table))
        self.assertFalse(training_prepare.is_openai(log))
        self.assertFalse(training_prepare.is_openai(self.root))

    def test_plain_labels_keep_every_answer_and_the_shared_prompt(self):
        result = self.prepare(tickets())
        self.assertEqual(result["name"], "support-tickets")
        self.assertEqual(result["question"], SYSTEM)
        cases = self.cases(result)
        got = {c["state"]["information"]: c["label"] for c in cases}
        self.assertEqual(got, {f"ticket {i}": TEAMS[i % 3] for i in range(30)})
        self.assertEqual({c["state"]["decision"] for c in cases}, {SYSTEM})
        self.assertEqual(set(cases[0]["question"]["criteria"]), set(TEAMS))
        for counts in result["answers"].values():
            self.assertTrue(all(counts.values()))

    def test_json_answers_with_one_field(self):
        result = self.prepare(tickets(answer=lambda team, i: json.dumps({"team": team})))
        self.assertEqual(result["decide"], "team")
        self.assertEqual(set(result["answers"]), set(TEAMS))

    def test_json_answers_with_several_fields_need_a_choice(self):
        rows = tickets(answer=lambda team, i: json.dumps({"team": team, "urgent": i % 2 == 0}))
        with self.assertRaisesRegex(ValueError, "team, urgent.*--decide"):
            self.prepare(rows)
        result = self.prepare(rows, decide="urgent")
        self.assertEqual(set(result["answers"]), {"true", "false"})

    def test_tool_call_arguments_are_the_answer(self):
        rows = [
            {
                "messages": [
                    {"role": "user", "content": f"ticket {i}"},
                    {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "id": "x",
                                "type": "function",
                                "function": {
                                    "name": "route",
                                    "arguments": json.dumps({"team": TEAMS[i % 3]}),
                                },
                            }
                        ],
                    },
                ],
                "tools": [],
            }
            for i in range(30)
        ]
        self.assertEqual(set(self.prepare(rows)["answers"]), set(TEAMS))

    def test_prompts_that_vary_stay_with_the_example(self):
        rows = [row(f"ticket {i}", TEAMS[i % 3], system=f"Shop {i % 2}") for i in range(30)]
        result = self.prepare(rows)
        states = [c["state"]["information"] for c in self.cases(result)]
        self.assertEqual({s["instructions"] for s in states}, {"Shop 0", "Shop 1"})
        self.assertTrue(all(s["input"].startswith("ticket") for s in states))

    def test_a_long_shared_prompt_is_left_out_and_said_so(self):
        result = self.prepare(tickets(system="x" * 1001))
        self.assertIn("--question", result["note"])
        self.assertNotIn("xxx", json.dumps(self.cases(result)))
        named = self.prepare(
            tickets(system="x" * 1001), question="Which team?", out=self.root / "named"
        )
        self.assertEqual(named["question"], "Which team?")
        self.assertNotIn("note", named)

    def test_conversations_keep_earlier_turns(self):
        rows = tickets()
        for r in rows:
            r["messages"][1:1] = [
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "How can I help?", "weight": 0},
            ]
        state = self.cases(self.prepare(rows))[0]["state"]["information"]
        self.assertEqual([m["role"] for m in state], ["user", "assistant", "user"])

    def test_rows_openai_did_not_train_on_are_counted(self):
        result = self.prepare([*tickets(), row("ignored", "billing", weight=0)])
        self.assertEqual(result["untrained_left_out"], 1)
        self.assertNotIn("ignored", json.dumps(self.cases(result)))

    def test_text_generation_is_refused(self):
        rows = [row(f"q {i}", f"A long written reply number {i}") for i in range(30)]
        with self.assertRaisesRegex(ValueError, "not a short list of answers"):
            self.prepare(rows)
        self.assertFalse((self.root / "out").exists())

    def test_images_and_broken_rows_name_the_line(self):
        image = row([{"type": "image_url", "image_url": {"url": "https://x"}}], "tech")
        with self.assertRaisesRegex(ValueError, ":31.*image"):
            self.prepare([*tickets(), image])
        answer = row("ticket", [{"type": "refusal", "refusal": "no"}])
        with self.assertRaisesRegex(ValueError, ":31.*text only"):
            self.prepare([*tickets(), answer])
        with self.assertRaisesRegex(ValueError, ":31.*assistant"):
            self.prepare([*tickets(), {"messages": [{"role": "user", "content": "hi"}]}])

    def test_text_parts_are_joined(self):
        rows = tickets()
        rows[0]["messages"][1]["content"] = [
            {"type": "text", "text": "part one"},
            {"type": "text", "text": "part two"},
        ]
        states = [c["state"]["information"] for c in self.cases(self.prepare(rows))]
        self.assertIn("part one\npart two", states)

    def test_the_command_line_recognises_the_file(self):
        path = self.write(tickets())
        printed = io.StringIO()
        argv = ["zils", "train", "prepare", str(path), "--out", str(self.root / "cli")]
        with contextlib.redirect_stdout(printed), patch("sys.argv", argv):
            code = cli.main()
        self.assertIn(code, (0, None))
        self.assertIn("zils train submit --name support-tickets", printed.getvalue())
        self.assertIn("Question: " + SYSTEM, printed.getvalue())
        self.assertIn("Wrote 30 examples", printed.getvalue())
        self.assertNotIn("episode", printed.getvalue())


if __name__ == "__main__":
    unittest.main()
