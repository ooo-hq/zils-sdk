"""Tests for ``zils fit import`` (LangSmith, Braintrust, S3, JSONL)."""

from __future__ import annotations

import gzip
import io
import json
import os
import stat
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from unittest.mock import patch

from zils_sdk import cli
from zils_sdk.fit import read_log
from zils_sdk.fit_import import import_records


class _FakeS3:
    def __init__(self, objects: dict[str, bytes]) -> None:
        self.objects = objects

    def list_objects_v2(self, *, Bucket: str, Prefix: str, **_: Any) -> dict[str, Any]:
        keys = [k for k in self.objects if k.startswith(Prefix)]
        return {"Contents": [{"Key": k} for k in keys], "IsTruncated": False}

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        return {"Body": io.BytesIO(self.objects[Key])}


class _TraceAPIHandler(BaseHTTPRequestHandler):
    calls: list[dict[str, Any]] = []

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_json(self, body: Any) -> None:
        raw = json.dumps(body).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        type(self).calls.append({"method": "GET", "path": self.path, "headers": dict(self.headers)})
        if self.path.startswith("/api/v1/sessions"):
            self._send_json([{"id": "11111111-1111-1111-1111-111111111111", "name": "triage"}])
            return
        if self.path.startswith("/v1/project"):
            self._send_json({"objects": [{"id": "22222222-2222-2222-2222-222222222222"}]})
            return
        self.send_error(404)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
        type(self).calls.append(
            {"method": "POST", "path": self.path, "headers": dict(self.headers), "body": body}
        )
        if self.path == "/api/v1/runs/query":
            self._send_json(
                {
                    "runs": [
                        {
                            "inputs": {"ticket": "Charge appeared twice"},
                            "outputs": {"team": "billing"},
                            "end_time": "2026-12-23T12:00:00Z",
                        },
                        {
                            "inputs": {"ticket": "App crashes on export"},
                            "outputs": {"team": "engineering"},
                            "feedback": [{"key": "human_team", "value": "support"}],
                        },
                    ],
                    "cursors": {},
                }
            )
            return
        if self.path == "/v1/project_logs/22222222-2222-2222-2222-222222222222/fetch":
            self._send_json(
                {
                    "events": [
                        {"input": "Need invoice PDF", "output": "support", "expected": "billing"},
                        {"input": "How do I reset 2FA?", "output": "support"},
                        {"input": "Unlabeled row"},
                    ]
                }
            )
            return
        self.send_error(404)


class TestFitImportLocal(unittest.TestCase):
    def test_import_langsmith_braintrust_s3_and_jsonl_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "fit-log.jsonl"

            # 1. LangSmith local export with dotted paths & feedback key
            ls_file = root / "langsmith.jsonl"
            ls_file.write_text(
                json.dumps(
                    {
                        "inputs": {"ticket": "Refund me"},
                        "outputs": {"team": "billing"},
                        "end_time": "2026-12-23T01:02:03Z",
                    }
                )
                + "\n"
                + json.dumps({"inputs": {"ticket": "Missing output"}})
                + "\n",
                encoding="utf-8",
            )
            summary = import_records(
                source="langsmith",
                input_path=ls_file,
                question="team",
                state_field="inputs.ticket",
                answer_field="outputs.team",
                output=out,
            )
            self.assertEqual(summary["imported"], 1)
            self.assertEqual(summary["skipped"], 1)
            self.assertEqual(stat.S_IMODE(out.stat().st_mode), 0o600)

            # 2. Braintrust export prefers `expected` over `output`
            bt_file = root / "braintrust.json"
            bt_file.write_text(
                json.dumps(
                    {
                        "events": [
                            {"input": "Charge dispute", "output": "support", "expected": "billing"},
                            {"input": "Login broken", "output": "engineering"},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            bt_summary = import_records(
                source="braintrust",
                input_path=bt_file,
                question="team",
                output=out,
            )
            self.assertEqual(bt_summary["imported"], 2)

            # 3. S3 mocked bucket with gzipped jsonl
            gz_bytes = gzip.compress(
                (json.dumps({"state": "Need SOC2 report", "answer": "security"}) + "\n").encode()
            )
            s3_summary = import_records(
                source="s3",
                input_path="s3://my-bucket/traces/",
                question="team",
                output=out,
                s3_client=_FakeS3({"traces/part-01.jsonl.gz": gz_bytes}),
            )
            self.assertEqual(s3_summary["imported"], 1)

            # 4. Dry-run does not modify file
            dry = import_records(
                source="jsonl",
                input_path=ls_file,
                question="team",
                state_field="inputs.ticket",
                answer_field="outputs.team",
                output=out,
                dry_run=True,
            )
            self.assertTrue(dry["dry_run"])
            self.assertEqual(dry["imported"], 1)

            # Verify output is valid for `zils fit` reader
            rows = read_log(out)
            self.assertEqual(len(rows), 4)
            by_state = {row["state"]: row["labels"]["team"] for row in rows}
            self.assertEqual(by_state["Refund me"], "billing")
            self.assertEqual(by_state["Charge dispute"], "billing")
            self.assertEqual(by_state["Login broken"], "engineering")
            self.assertEqual(by_state["Need SOC2 report"], "security")

    def test_cli_fit_import_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "in.jsonl"
            out = root / "out.jsonl"
            src.write_text(json.dumps({"input": "Hello", "label": True}) + "\n", encoding="utf-8")
            buf = io.StringIO()
            argv = [
                "zils",
                "fit",
                "import",
                "--from",
                "jsonl",
                "--input",
                str(src),
                "--question",
                "greeting",
                "--output",
                str(out),
                "--json",
            ]
            with patch("sys.stdout", buf), patch("sys.argv", argv):
                code = cli.main()
            self.assertEqual(code, 0)
            parsed = json.loads(buf.getvalue())
            self.assertEqual(parsed["imported"], 1)
            self.assertEqual(parsed["questions"], {"greeting": 1})


class TestFitImportHTTP(unittest.TestCase):
    def setUp(self) -> None:
        _TraceAPIHandler.calls = []
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _TraceAPIHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base_url = f"http://127.0.0.1:{self.server.server_port}"

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    def test_langsmith_and_braintrust_api_fetch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_ls = Path(tmp) / "ls.jsonl"
            with patch.dict(os.environ, {"LANGSMITH_API_KEY": "ls-key"}, clear=False):
                ls_summary = import_records(
                    source="langsmith",
                    project="triage",
                    question="team",
                    feedback_key="human_team",
                    endpoint=self.base_url,
                    output=out_ls,
                )
            self.assertEqual(ls_summary["imported"], 1)
            self.assertEqual(ls_summary["skipped"], 1)
            self.assertEqual(read_log(out_ls)[0]["labels"]["team"], "support")

            out_bt = Path(tmp) / "bt.jsonl"
            with patch.dict(os.environ, {"BRAINTRUST_API_KEY": "bt-key"}, clear=False):
                bt_summary = import_records(
                    source="braintrust",
                    project="triage",
                    question="team",
                    endpoint=self.base_url,
                    output=out_bt,
                )
            self.assertEqual(bt_summary["imported"], 2)
            self.assertEqual(bt_summary["skipped"], 1)
            bt_rows = {r["state"]: r["labels"]["team"] for r in read_log(out_bt)}
            self.assertEqual(bt_rows["Need invoice PDF"], "billing")
            self.assertEqual(bt_rows["How do I reset 2FA?"], "support")


if __name__ == "__main__":
    unittest.main()
