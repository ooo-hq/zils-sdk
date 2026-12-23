"""Offline unit tests for Zils Pydantic AI helpers."""

from __future__ import annotations

import os
import sys
import types
import unittest
from unittest import mock

import httpx
from zils_sdk import pydantic_ai as zpa


def _fake_pydantic_ai_modules():
    """Create minimal stub modules mimicking pydantic-ai's System One surface."""
    recorded: dict[str, object] = {}

    class FakeDecisionModelProfile:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            recorded["profile_kwargs"] = kwargs

    class FakeSystemOneProvider:
        def __init__(self, *, base_url, api_key, http_client):
            self.base_url = base_url
            self.api_key = api_key
            self.http_client = http_client
            recorded["provider"] = self

    class FakeSystemOneModel:
        def __init__(self, model_name, *, provider, profile):
            self.model_name = model_name
            self.provider = provider
            self.profile = profile
            recorded["model"] = self

    root = types.ModuleType("pydantic_ai")
    profiles = types.ModuleType("pydantic_ai.profiles")
    profiles_dec = types.ModuleType("pydantic_ai.profiles.decision")
    profiles_dec.DecisionModelProfile = FakeDecisionModelProfile

    providers = types.ModuleType("pydantic_ai.providers")
    providers_s1 = types.ModuleType("pydantic_ai.providers.system_one")
    providers_s1.SystemOneProvider = FakeSystemOneProvider

    models = types.ModuleType("pydantic_ai.models")
    models_s1 = types.ModuleType("pydantic_ai.models.system_one")
    models_s1.SystemOneModel = FakeSystemOneModel

    stubs = {
        "pydantic_ai": root,
        "pydantic_ai.profiles": profiles,
        "pydantic_ai.profiles.decision": profiles_dec,
        "pydantic_ai.providers": providers,
        "pydantic_ai.providers.system_one": providers_s1,
        "pydantic_ai.models": models,
        "pydantic_ai.models.system_one": models_s1,
    }
    return stubs, recorded


class PydanticAiHelperTests(unittest.TestCase):
    def test_base_url_normalization_and_validation(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(zpa.zils_system_one_base_url(), "https://training.zils.ai/decision/v1")
        self.assertEqual(
            zpa.zils_system_one_base_url("https://training.zils.ai/decision/v1/"),
            "https://training.zils.ai/decision/v1",
        )
        self.assertEqual(
            zpa.zils_system_one_base_url("http://127.0.0.1:8080/decision"),
            "http://127.0.0.1:8080/decision/v1",
        )
        with self.assertRaises(ValueError):
            zpa.zils_system_one_base_url("http://example.com/decision")

    def test_http_client_disables_redirects(self):
        client = zpa.zils_http_client(timeout=12.5)
        self.assertIsInstance(client, httpx.AsyncClient)
        self.assertFalse(client.follow_redirects)
        with self.assertRaises(ValueError):
            zpa.zils_http_client(timeout=0)

    def test_missing_pydantic_ai_raises_helpful_import_error(self):
        blocked = {
            "pydantic_ai": None,
            "pydantic_ai.profiles": None,
            "pydantic_ai.profiles.decision": None,
            "pydantic_ai.providers": None,
            "pydantic_ai.providers.system_one": None,
            "pydantic_ai.models": None,
            "pydantic_ai.models.system_one": None,
        }
        with mock.patch.dict(sys.modules, blocked):
            with self.assertRaises(ImportError) as ctx:
                zpa.zils_decision_profile()
            self.assertIn("pydantic-ai", str(ctx.exception))

    def test_profile_and_model_wiring_with_zils_caps(self):
        stubs, recorded = _fake_pydantic_ai_modules()
        with mock.patch.dict(sys.modules, stubs):
            with mock.patch.dict(os.environ, {"ZILS_API_KEY": "zk_test_123"}, clear=True):
                model = zpa.zils_decision_model(
                    "zils-approve",
                    decision_boolean_threshold=0.8,
                )
        self.assertEqual(model.model_name, "zils-approve")
        self.assertEqual(model.provider.base_url, "https://training.zils.ai/decision/v1")
        self.assertEqual(model.provider.api_key, "zk_test_123")
        self.assertFalse(model.provider.http_client.follow_redirects)
        self.assertEqual(
            recorded["profile_kwargs"],
            {
                "decision_max_choice_options": 255,
                "decision_max_score_levels": 10,
                "decision_boolean_threshold": 0.8,
            },
        )

    def test_profile_rejects_caps_above_zils_limits(self):
        stubs, _ = _fake_pydantic_ai_modules()
        with mock.patch.dict(sys.modules, stubs):
            with self.assertRaises(ValueError):
                zpa.zils_decision_profile(decision_max_score_levels=26)
            with self.assertRaises(ValueError):
                zpa.zils_decision_profile(decision_max_choice_options=300)


if __name__ == "__main__":
    unittest.main()
