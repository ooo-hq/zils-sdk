#!/usr/bin/env python3
"""Offline unit tests for examples/pr-slop-guard/slop_guard.py."""
from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import slop_guard  # noqa: E402


class _FakeResp:
    def __init__(self, payload: dict):
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class _FakeOpener:
    def __init__(self, score: float = 0.12, fail: Exception | None = None):
        self.score = score
        self.fail = fail
        self.requests = []

    def open(self, req, timeout=None):
        self.requests.append((req, timeout))
        if self.fail is not None:
            raise self.fail
        return _FakeResp(
            {
                "model": "zils-adapter-test",
                "answers": {"slop": {"type": "noul", "noul": self.score}},
                "usage": {"input_tokens": 321},
            }
        )


class SlopGuardTests(unittest.TestCase):
    def test_clean_body_strips_coderabbit_and_html_comments(self):
        raw = (
            "## Summary\nFixes crash.\n"
            "<!-- This is an auto-generated comment: summarize by coderabbit.ai -->"
            "AI summary here<!-- end of auto-generated comment: summarize -->\n"
            "<!-- template hint -->\nDone."
        )
        cleaned = slop_guard.clean_body(raw)
        self.assertIn("Fixes crash.", cleaned)
        self.assertIn("Done.", cleaned)
        self.assertNotIn("coderabbit", cleaned)
        self.assertNotIn("template hint", cleaned)

    def test_trim_diff_drops_lockfiles_and_truncates(self):
        raw = (
            "diff --git a/package-lock.json b/package-lock.json\n+huge lockfile\n"
            "diff --git a/src/app.py b/src/app.py\n+" + ("x" * 200) + "\n"
        )
        trimmed = slop_guard.trim_diff(raw, max_chars=80)
        self.assertNotIn("package-lock.json", trimmed)
        self.assertIn("src/app.py", trimmed)
        self.assertTrue(trimmed.endswith("[diff truncated]"))

    def test_assert_no_leak_keys_rejects_post_open_fields(self):
        with self.assertRaises(ValueError):
            slop_guard.assert_no_leak_keys({"title": "ok", "authorAssociation": "CONTRIBUTOR"})
        with self.assertRaises(ValueError):
            slop_guard.assert_no_leak_keys({"nested": {"is_draft": False}})

    def test_validate_base_url_blocks_non_loopback_http(self):
        self.assertEqual(slop_guard.validate_base_url("https://training.zils.ai/decision/"), "https://training.zils.ai/decision")
        self.assertEqual(slop_guard.validate_base_url("http://127.0.0.1:8080/"), "http://127.0.0.1:8080")
        with self.assertRaises(ValueError):
            slop_guard.validate_base_url("http://example.com/decision")

    def test_resolve_config_env_does_not_inherit_saved_host(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.json"
            cfg_path.write_text(json.dumps({"api_key": "saved_key", "base_url": "https://other.example/d"}))
            cfg = slop_guard.resolve_config(
                env={"ZILS_API_KEY": "env_key", "ZILS_CONFIG_PATH": str(cfg_path)}
            )
            self.assertEqual(cfg["api_key"], "env_key")
            self.assertEqual(cfg["base_url"], slop_guard.DEFAULT_BASE_URL)

    def test_resolve_config_reads_saved_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.json"
            cfg_path.write_text(json.dumps({"api_key": "saved_key", "base_url": "https://training.zils.ai/decision"}))
            cfg = slop_guard.resolve_config(env={"ZILS_CONFIG_PATH": str(cfg_path)})
            self.assertEqual(cfg["api_key"], "saved_key")
            self.assertEqual(cfg["model"], "zils-shared")

    def test_build_state_normalizes_rest_change_types(self):
        st = slop_guard.build_state(
            repo_language="Python",
            title="Remove old file",
            body="Cleanup",
            base_branch="main",
            additions=0,
            deletions=10,
            changed_files_count=2,
            first_commit_headline="Remove old file",
            files=[
                {"filename": "old.py", "status": "removed", "additions": 0, "deletions": 10},
                {"filename": "same.py", "status": "unchanged", "additions": 0, "deletions": 0},
            ],
        )
        self.assertEqual([f["change"] for f in st["files"]], ["DELETED", "CHANGED"])

    def test_score_state_flagged_and_clean(self):
        st = slop_guard.build_state(
            repo_language="Python",
            title="Fix typo",
            body="Small fix",
            base_branch="main",
            additions=2,
            deletions=1,
            changed_files_count=1,
            first_commit_headline="Fix typo",
            files=[{"path": "a.py", "change": "MODIFIED", "additions": 2, "deletions": 1}],
            diff_excerpt="diff --git a/a.py b/a.py\n-a\n+b\n",
        )
        cfg = {"api_key": "k", "base_url": "https://training.zils.ai/decision", "model": "m", "threshold": 0.5}
        clean = slop_guard.score_state(st, cfg, opener=_FakeOpener(0.15))
        self.assertFalse(clean["flagged"])
        flagged = slop_guard.score_state(st, cfg, opener=_FakeOpener(0.85))
        self.assertTrue(flagged["flagged"])

    def test_threshold_for_max_fpr_negatives_only(self):
        scores = [i / 100.0 for i in range(100)]  # 0.00 .. 0.99
        t02 = slop_guard.threshold_for_max_fpr(scores, 0.02)
        self.assertEqual(t02, 0.98)  # 0.98 and 0.99 = 2 of 100 = 2% FPR
        t00 = slop_guard.threshold_for_max_fpr(scores, 0.0)
        self.assertGreater(t00, 0.99)

    def test_calibrate_from_negatives(self):
        cases = [{"state": {"title": f"PR {i}"}} for i in range(50)]
        vals = iter([i / 50.0 for i in range(50)])
        cfg = {"api_key": "k", "base_url": "https://training.zils.ai/decision", "model": "m", "threshold": 0.5}
        res = slop_guard.calibrate_from_negatives(
            cases,
            cfg,
            max_fpr=0.04,
            workers=1,
            scorer=lambda _s, _c: {"score": next(vals)},
        )
        self.assertEqual(res["count"], 50)
        self.assertLessEqual(res["empirical_fpr_on_cal"], 0.04)

    def test_cli_check_event_fail_open_and_exit_codes(self):
        with tempfile.TemporaryDirectory() as tmp:
            ev = Path(tmp) / "pr.json"
            ev.write_text(json.dumps({"state": {"title": "Test PR", "body": "desc"}}))
            with mock.patch.dict(os.environ, {"ZILS_API_KEY": "k"}, clear=True):
                with mock.patch.object(slop_guard, "_API_OPENER", _FakeOpener(0.82)):
                    buf = io.StringIO()
                    with mock.patch("sys.stdout", buf):
                        rc = slop_guard.main(["check", "--event", str(ev), "--threshold", "0.5", "--json"])
                    self.assertEqual(rc, 2)
                    self.assertTrue(json.loads(buf.getvalue())["flagged"])
                with mock.patch.object(slop_guard, "_API_OPENER", _FakeOpener(fail=RuntimeError("boom"))):
                    err = io.StringIO()
                    with mock.patch("sys.stderr", err):
                        rc_open = slop_guard.main(["check", "--event", str(ev), "--fail-open"])
                        rc_strict = slop_guard.main(["check", "--event", str(ev)])
                    self.assertEqual(rc_open, 0)
                    self.assertEqual(rc_strict, 1)


if __name__ == "__main__":
    unittest.main()
