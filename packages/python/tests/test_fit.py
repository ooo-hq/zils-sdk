import asyncio
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from sdk_helpers import api
from zils_sdk import record
from zils_sdk.fit import draft_questions, measure, read_log, scan

APP = {
    "app/triage.py": """from openai import OpenAI
client = OpenAI()

def is_urgent(ticket: str) -> bool:
    resp = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[{"role": "system", "content": "Does this ticket need a response today?"}],
    )
    return resp.choices[0].message.content.strip().lower().startswith("yes")
""",
    "app/mood.py": """import anthropic
claude = anthropic.Anthropic()

def frustration(ticket: str) -> int:
    msg = claude.messages.create(
        model="claude-haiku-4-5",
        system="How frustrated is the customer? Reply 0 calm, 1 impatient, 2 angry.",
        messages=[{"role": "user", "content": ticket}],
    )
    return int(msg.content[0].text.strip())
""",
    "app/reply.py": """def draft_reply(ticket: str) -> str:
    msg = claude.messages.create(model="x", system="Write a kind reply.", messages=[])
    return msg.content[0].text
""",
    "web/route.ts": """export async function routeTicket(ticket: string) {
  const { object } = await generateObject({
    schema: z.object({ department: z.enum(["billing", "technical", "sales"]) }),
    prompt: `Which team should handle this ticket?\\n\\n${ticket}`,
  });
  return object.department;
}
""",
    "app/reader.py": """async def decide(self, model, state, questions):
    return await self._client.post(
        "/inference/alpha/decisions",
        json_data={"model": model, "state": state, "questions": questions},
    )
""",
    # Inbox Zero patterns: arrow functions, schemas above the call, string label fields,
    # providers named in comments, several provider cases in one file, agent .decide().
    "web/status.ts": """export const threadStatus = async ({ thread }: Args) => {
  const statuses = definitions.map((d) => d.systemType);
  // Model: typesafe/jev-1.13 is mentioned here only in a comment.
  const schema = z.object({
    status: z.enum(statuses),
    rationale: z.string(),
  });
  const aiResponse = await generateObject({ ...modelOptions, prompt, schema });
  return aiResponse.object;
};
""",
    "web/category.ts": """export async function categorizeSenderWithLlm<T>({ sender }: Args) {
  const aiResponse = await generateObject({
    prompt,
    schema: z.object({ rationale: z.string(), category: z.string() }),
  });
  return aiResponse.object;
}
""",
    "web/providers.ts": """export function createConfig(provider: string) {
  switch (provider) {
    case "typesafe":
      return systemOne({ url: "https://api.typesafe.ai/v1/systemone", questions });
    case "openrouter":
      return systemOne({ url: "https://openrouter.ai/api/alpha/decisions", questions });
    case "other":
      return systemOne({ url: "https://example.com/v1/systemone", questions });
  }
}
""",
    "worker/agent.ts": """async step(observation) {
  const decision = await this.options.decide(observation, history, signal);
  return decision;
}
""",
    "tests/test_triage.py": """def test_mock():
    client.chat.completions.create(model="x", messages=[])
""",
}


class RecordTests(unittest.TestCase):
    def test_logs_sync_and_async_calls_privately_and_merges_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "fit-log.jsonl"
            os.environ["ZILS_FIT_LOG"] = str(log)
            self.addCleanup(os.environ.pop, "ZILS_FIT_LOG", None)

            @record("urgent")
            def urgent(ticket):
                return "outage" in ticket

            @record("team")
            async def team(ticket):
                return "technical"

            @record("broken")
            def broken(ticket):
                raise RuntimeError("upstream down")

            self.assertIs(urgent("outage now"), True)
            self.assertEqual(asyncio.run(team("outage now")), "technical")
            urgent("can wait")
            with self.assertRaises(RuntimeError):
                broken("x")
            self.assertEqual(log.stat().st_mode & 0o777, 0o600)
            rows = {r["state"]: r["labels"] for r in read_log(log)}
            self.assertEqual(
                rows,
                {
                    "outage now": {"urgent": True, "team": "technical"},
                    "can wait": {"urgent": False},
                },
            )

    def test_unloggable_input_never_breaks_the_call(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.environ["ZILS_FIT_LOG"] = str(Path(tmp) / "fit-log.jsonl")
            self.addCleanup(os.environ.pop, "ZILS_FIT_LOG", None)
            self.assertEqual(record("q")(lambda value: 7)(object()), 7)


class ScanTests(unittest.TestCase):
    def test_finds_decisions_and_calls_to_review_and_skips_text_and_tests(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name, text in APP.items():
                (Path(tmp) / name).parent.mkdir(parents=True, exist_ok=True)
                (Path(tmp) / name).write_text(text)
            found = {f["name"]: f for f in scan(tmp)}
            self.assertEqual(
                {n: f["kind"] for n, f in found.items()},
                {
                    "frustration": "decision",
                    "draft_reply": "text",
                    "decide": "review",
                    "is_urgent": "decision",
                    "department": "decision",
                    "status": "decision",
                    "category": "decision",
                    "createConfig": "review",
                },
            )
            by_name = {f["name"]: f for f in scan(tmp)}
            self.assertEqual(by_name["status"]["function"], "threadStatus")
            self.assertEqual(by_name["category"]["function"], "categorizeSenderWithLlm")
            self.assertNotIn("step", {f["function"] for f in scan(tmp)})  # agent .decide()
            questions = draft_questions(scan(tmp))
            self.assertEqual(
                questions["is_urgent"],
                {"type": "noul", "instructions": "Does this ticket need a response today?"},
            )
            self.assertEqual(
                list(questions["department"]["criteria"]), ["billing", "technical", "sales"]
            )
            self.assertEqual(questions["frustration"]["criteria"], ["calm", "impatient", "angry"])
            self.assertIn("test_mock", {f["name"] for f in scan(tmp, include_tests=True)})


class MeasureTests(unittest.TestCase):
    def rows(self, n=200):
        return [{"id": f"r{i}", "state": f"s{i}", "labels": {"q": i % 2 == 0}} for i in range(n)]

    def test_threshold_keeps_confident_agreement_and_checks_the_other_half(self):
        # Confident rows agree with the label; unsure rows disagree.
        def predict(state, asked):
            i = int(state[1:])
            sure = i % 4 != 3
            p = (0.99 if i % 2 == 0 else 0.01) if sure else (0.4 if i % 2 == 0 else 0.6)
            return {"q": {"noul": p}}

        questions = {"q": {"type": "noul"}, "unlogged": {"type": "noul"}}
        report = measure(self.rows(), questions, predict, target=0.95)
        self.assertEqual(report["questions"]["unlogged"]["status"], "not_logged")
        q = report["questions"]["q"]
        self.assertEqual(q["status"], "ok")
        self.assertEqual(q["accuracy_handled"], 1.0)
        self.assertAlmostEqual(q["handled"], 0.75, delta=0.1)
        self.assertAlmostEqual(q["agreement_all"], 0.75)
        self.assertEqual(q["agreed"], 150)
        first = q["disagreements"][0]
        self.assertEqual(set(first), {"id", "input", "logged", "zils", "zils_confidence"})
        self.assertNotEqual(first["logged"], first["zils"])
        self.assertEqual(report["rows_fully_handled"], q["handled"])

    def test_rows_with_a_split_pick_the_cutoff_on_calibration_and_check_it_on_test(self):
        # Held-out rows from `zils fit train`: the service fit confidence on calibration,
        # so the cutoff is picked there and only unseen test rows can pass it.
        rows = self.rows()
        for i, row in enumerate(rows):
            row["split"] = "test" if i >= 100 else "calibration"

        def predict(state, asked):
            i = int(state[1:])
            wrong = i >= 100 and i % 10 == 0  # confident misses, only on test
            p = 0.99 if (i % 2 == 0) != wrong else 0.01
            return {"q": {"noul": p}}

        q = measure(rows, {"q": {"type": "noul"}}, predict, target=0.95)["questions"]["q"]
        self.assertEqual(q["status"], "check_miss")  # calibration alone would have said ok
        self.assertEqual(q["accuracy_handled"], 0.9)  # 90 of the 100 test rows
        self.assertEqual(q["handled"], 1.0)

    def test_split_rows_are_read_from_the_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "held-out.jsonl"
            log.write_text(
                json.dumps({"question": "q", "state": "a", "answer": True, "split": "test"})
                + "\n"
                + json.dumps({"question": "q", "state": "b", "answer": False})
                + "\n"
            )
            rows = {r["state"]: r for r in read_log(log)}
            self.assertEqual(rows["a"]["split"], "test")
            self.assertNotIn("split", rows["b"])

    def test_failed_requests_are_reported_not_counted_and_no_threshold_escalates(self):
        def predict(state, asked):
            if state == "s0":
                raise ConnectionError("reset")
            return {"q": {"noul": 0.5}}

        report = measure(self.rows(), {"q": {"type": "noul"}}, predict)
        self.assertEqual(report["errors"], [{"id": "r0", "error": "ConnectionError: reset"}])
        self.assertEqual(report["rows"], 199)
        self.assertEqual(report["questions"]["q"]["status"], "no_threshold")
        self.assertEqual(report["rows_fully_handled"], 0.0)


class StopEarlyTests(unittest.TestCase):
    def test_stops_after_the_first_failures_without_sending_the_rest(self):
        calls = []

        def predict(state, asked):
            calls.append(state)
            raise ConnectionError("503 Model connection failed")

        rows = [{"id": f"r{i}", "state": f"s{i}", "labels": {"q": True}} for i in range(50)]
        with self.assertRaisesRegex(ValueError, "first 5 requests failed.*503"):
            measure(rows, {"q": {"type": "noul"}}, predict)
        self.assertEqual(len(calls), 5)


class FitCliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.env = {k: v for k, v in os.environ.items() if not k.startswith(("ZILS_", "TYPESAFE_"))}
        self.env["ZILS_CONFIG_PATH"] = str(self.tmp / "credentials.json")

    def cli(self, *args):
        return subprocess.run(
            [sys.executable, "-m", "zils_sdk.cli", "fit", *args],
            env=self.env,
            text=True,
            capture_output=True,
            timeout=30,
            cwd=self.tmp,
        )

    def test_decision_endpoints_alone_cannot_establish_compatibility(self):
        for name, questions in {
            "ordinary": '{"tag":{"type":"choice","criteria":{"a":null,"b":null}}}',
            "single": '{"tag":{"type":"choice","multiple":false}}',
            "many": '{"tag":{"type":"choice","multiple":true}}',
            "set": '{"tag":{"type":"multi_choice"}}',
            "dynamic": "makeQuestions()",
        }.items():
            (self.tmp / f"{name}.ts").write_text(
                f'post("https://openrouter.ai/api/v1/decisions", {{questions: {questions}}})'
            )
        result = self.cli("scan", ".", "--json")
        self.assertEqual(result.returncode, 0, result.stderr)
        found = json.loads(result.stdout)
        self.assertEqual([f["kind"] for f in found], ["review"] * 5)
        self.assertEqual(draft_questions(found), {})
        result = self.cli("scan", ".")
        self.assertIn("Review before switching", result.stdout)
        self.assertIn("multi-select", result.stdout)
        self.assertNotIn("Already Jev-compatible", result.stdout)

    def test_fit_refuses_multi_select_before_loading_credentials_or_logs(self):
        for q in ({"type": "choice", "multiple": True}, {"type": "multi_choice"}):
            (self.tmp / "questions.json").write_text(json.dumps({"tags": q}))
            result = self.cli("run", "--questions", "questions.json", "--log", "missing.jsonl")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("multi-select", result.stderr)

    def test_scan_writes_questions_and_run_replays_the_log(self):
        (self.tmp / "app").mkdir()
        (self.tmp / "app/triage.py").write_text(APP["app/triage.py"])
        result = self.cli("scan", "app", "--questions", "questions.json")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Decisions Zils can answer  1", result.stdout)
        self.assertRegex(result.stdout, r"yes/no\s+is_urgent\s+triage.py:\d+")
        self.assertNotIn("\033[", result.stdout)  # piped output stays plain
        log = self.tmp / "fit-log.jsonl"
        log.write_text(
            "".join(
                json.dumps({"question": "is_urgent", "state": f"ticket {i}", "answer": True}) + "\n"
                for i in range(4)
            )
        )
        with api() as service:
            self.env.update(ZILS_API_KEY="valid-key", ZILS_BASE_URL=service.url)
            capped = self.cli("run", "--questions", "questions.json", "--max-rows", "3")
            self.assertEqual(capped.returncode, 2)
            self.assertIn("exceed --max-rows", capped.stderr)
            result = self.cli("run", "--questions", "questions.json", "--json")
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual((report["rows"], report["model"]), (4, "zils-shared"))
        self.assertEqual(report["questions"]["is_urgent"]["status"], "too_few_rows")
        self.assertEqual(report["questions"]["is_urgent"]["inputs_needed"], 146)
        self.assertIn("Sending 4 requests to zils-shared.", result.stderr)
        self.assertNotIn("answers", report)
        with api() as service:
            self.env.update(ZILS_API_KEY="valid-key", ZILS_BASE_URL=service.url)
            saved = self.cli(
                "run", "--questions", "questions.json", "--answers", "a.jsonl", "--json"
            )
        self.assertEqual(saved.returncode, 0, saved.stderr)
        lines = [json.loads(line) for line in (self.tmp / "a.jsonl").read_text().splitlines()]
        self.assertEqual(len(lines), 4)
        self.assertEqual(set(lines[0]), {"id", "state", "logged", "zils"})
        self.assertEqual(lines[0]["zils"]["is_urgent"]["noul"], 0.5)

    def test_run_refuses_unfinished_drafts(self):
        (self.tmp / "questions.json").write_text(
            json.dumps({"q": {"type": "noul", "instructions": "TODO"}})
        )
        result = self.cli("run", "--questions", "questions.json")
        self.assertEqual(result.returncode, 2)
        self.assertIn("Replace every TODO", result.stderr)


if __name__ == "__main__":
    unittest.main()


class GuideTests(unittest.TestCase):
    def test_zils_fit_alone_or_with_a_folder_runs_the_guide(self):
        from zils_sdk.fit_guide import main_args

        self.assertEqual(main_args(["fit"]), ["fit", "start"])
        self.assertEqual(main_args(["fit", "inbox-zero"]), ["fit", "start", "inbox-zero"])
        self.assertEqual(main_args(["fit", "scan", "."]), ["fit", "scan", "."])
        self.assertEqual(main_args(["login"]), ["login"])

    def test_descriptions_say_what_the_decision_does(self):
        from zils_sdk.fit_guide import describe

        def item(function, name, kind):
            return {"function": function, "name": name, "question": {"type": kind}}

        self.assertEqual(
            describe(item("categorizeSenderWithLlm", "category", "choice")), "Categorize sender"
        )
        self.assertEqual(
            describe(item("getAiResponseSingleRule", "ruleName", "choice")), "Choose rule (single)"
        )
        self.assertEqual(
            describe(item("determineThreadStatusWithLlm", "status", "choice")),
            "Decide thread status",
        )
        self.assertEqual(
            describe(item("aiIsColdEmail", "aiIsColdEmail", "noul")),
            "Check whether it's cold email",
        )
        self.assertEqual(describe(item("frustration", "frustration", "score")), "Rate frustration")

    def test_titles_are_plain_questions(self):
        from zils_sdk.fit_guide import title

        def item(name, kind, instructions=None):
            return {"name": name, "question": {"type": kind, "instructions": instructions}}

        self.assertEqual(
            title(item("is_urgent", "noul", "Does this ticket need a reply today?")),
            "Does this ticket need a reply today?",
        )
        # A template fragment that happens to contain "?" is not shown as the question.
        self.assertEqual(title(item("category", "choice", ")}\n${x ? a")), "Which category?")
        self.assertEqual(title(item("ruleName", "choice")), "Which rule?")
        self.assertEqual(title(item("aiIsColdEmail", "noul")), "Is this cold email?")

    def test_piped_guide_explains_without_colour_or_prompts(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name, text in APP.items():
                (Path(tmp) / name).parent.mkdir(parents=True, exist_ok=True)
                (Path(tmp) / name).write_text(text)
            env = {k: v for k, v in os.environ.items() if not k.startswith(("ZILS_", "TYPESAFE_"))}
            result = subprocess.run(
                [sys.executable, "-m", "zils_sdk.cli", "fit", tmp],
                env=env,
                text=True,
                capture_output=True,
                timeout=30,
                stdin=subprocess.DEVNULL,
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        out = result.stdout
        self.assertNotIn("\033[", out)
        self.assertIn("████", out)  # the logo
        for heading in (
            "1  Read your code",
            "2  Find the questions",
            "3  Try one",
            "4  Check it on your real traffic",
        ):
            self.assertIn(heading, out)
        for line in (
            "Check whether it's urgent",
            "Rate frustration",
            "Route ticket",
            "Review before switching",
            "Developers: zils fit scan lists the exact code for each.",
        ):
            self.assertIn(line, out)
        self.assertIn("Run zils fit in a terminal to ask Zils", out)
        self.assertNotIn("Pick a question", out + result.stderr)


class AgentSkillTests(unittest.TestCase):
    def test_agent_installs_the_skill_for_claude_and_other_agents(self):
        from zils_sdk.fit_cli import install_skill
        from zils_sdk.fit_guide import main_args

        self.assertEqual(main_args(["fit", "agent"]), ["fit", "agent"])
        with tempfile.TemporaryDirectory() as tmp:
            written = install_skill(tmp)
            self.assertEqual(
                [str(p.relative_to(tmp)) for p in written],
                [".claude/skills/zils-fit/SKILL.md", ".agents/skills/zils-fit/SKILL.md"],
            )
            text = written[0].read_text()
            self.assertTrue(text.startswith("---\nname: zils-fit\ndescription: Use when"))
            self.assertIn("zils fit run --questions", text)

    def test_api_errors_include_what_the_service_said(self):
        import httpx2
        from typesafe_sdk import TypeSafeAPIError
        from zils_sdk._input import error_message

        error = TypeSafeAPIError(
            422,
            {"error": {"code": "runtime_rejected", "message": "Customer adapters require text."}},
            httpx2.Headers(),
        )
        message = error_message(error)
        self.assertIn("HTTP 422", message)
        self.assertIn("The service said: Customer adapters require text.", message)


class DecisionProtocolScanTests(unittest.TestCase):
    def test_scan_identifies_openrouter_v1_openai_v1_and_systemone_protocols(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "or_v1.py").write_text(
                "def ask(x):\n"
                '    return post("https://openrouter.ai/api/v1/decisions", json={"state": x, "questions": {}})\n'
            )
            (root / "oa_v1.py").write_text(
                "def ask(x):\n"
                '    return post("https://api.openai.com/v1/decisions", json={"model": "gpt-6-luna", "input": x, "questions": [{"type": "predicate"}]})\n'
            )
            (root / "ts_s1.py").write_text(
                "def ask(x):\n"
                '    return post("https://api.typesafe.ai/v1/systemone", json={"state": x, "questions": {}})\n'
            )
            found = {Path(item["location"].split(":")[0]).name: item for item in scan(root)}
        self.assertEqual(found["or_v1.py"]["protocol"], "openrouter_v1")
        self.assertEqual(found["oa_v1.py"]["protocol"], "openai_v1")
        self.assertEqual(found["ts_s1.py"]["protocol"], "typesafe_systemone")
