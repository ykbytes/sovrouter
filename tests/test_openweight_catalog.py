"""Tests for modern Dec 2026 open-weight catalog sync, license tiers, and standalone UI."""
from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path

from training.sovrouter.sync_openrouter_catalog import (
    classify_openweight_license,
    detect_family,
    is_non_canonical_variant,
    sync_openrouter_into_registry,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class OpenWeightCatalogTests(unittest.TestCase):
    def test_license_classifier_is_conservative(self):
        for mid in (
            "mistralai/mistral-small-2603",
            "mistralai/ministral-8b-2512",
            "qwen/qwen4-35b-a3b",
            "deepseek/deepseek-v4.1-flash-1214",
            "openai/gpt-oss-120b",
            "ibm-granite/granite-4.2-8b",
            "microsoft/phi-4",
            "z-ai/glm-5.3-flash",
        ):
            _spdx, tier, eu_ok = classify_openweight_license(mid)
            self.assertEqual(tier, "permissive_eu", mid)
            self.assertTrue(eu_ok, mid)

        for mid in (
            "mistralai/mistral-5-flash",
            "mistralai/mistral-large-4-0",
            "google/gemma-4-26b-a4b-it",
            "nvidia/nemotron-3.5-lightning",
            "moonshotai/kimi-k3.2-flash",
        ):
            _spdx, tier, eu_ok = classify_openweight_license(mid)
            self.assertEqual(tier, "review_required", mid)
            self.assertFalse(eu_ok, mid)

        for mid in (
            "meta-llama/llama-4-scout",
            "meta-llama/llama-4-maverick",
            "mistralai/codestral-2508",
            "openai/gpt-4o",
        ):
            _spdx, tier, eu_ok = classify_openweight_license(mid)
            self.assertEqual(tier, "eu_blocked", mid)
            self.assertFalse(eu_ok, mid)

    def test_sync_dedupes_variants_and_skips_negative_prices(self):
        sample = {
            "data": [
                {"id": "nvidia/switchyard", "context_length": 131072, "pricing": {"prompt": "-1", "completion": "-1"}, "supported_parameters": ["tools"]},
                {"id": "mistralai/mistral-5-flash", "context_length": 1048576, "pricing": {"prompt": "0.000000084", "completion": "0.00000024"}, "supported_parameters": ["reasoning", "tools"]},
                {"id": "mistralai/mistral-5-flash:batch", "context_length": 1048576, "pricing": {"prompt": "0.000000042", "completion": "0.00000012"}, "supported_parameters": ["reasoning", "tools"]},
                {"id": "qwen/qwen4-35b-a3b", "context_length": 1048576, "pricing": {"prompt": "0.00000002", "completion": "0.00000015"}, "supported_parameters": ["reasoning", "tools"]},
                {"id": "meta-llama/llama-4-scout", "context_length": 1310720, "pricing": {"prompt": "0.0000001", "completion": "0.0000003"}, "supported_parameters": ["tools"]},
            ]
        }
        self.assertTrue(is_non_canonical_variant("mistralai/mistral-5-flash:batch"))
        self.assertEqual(detect_family("mistralai/mistral-5-flash"), "mistralai")
        self.assertEqual(detect_family("google/gemma-4-26b-a4b-it"), "gemma")

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "src.json"
            out = Path(td) / "out.json"
            src.write_text(json.dumps(sample), encoding="utf-8")
            res = sync_openrouter_into_registry(None, out, source_file=src, eu_policy="all", max_new=20)
            self.assertEqual(res["skipped_negative_price"], 1)
            self.assertEqual(res["skipped_non_canonical_variant"], 1)
            self.assertEqual(res["total_models"], 3)
            reg = json.loads(out.read_text(encoding="utf-8"))
            by_id = {m["model_id"]: m for m in reg["models"]}
            self.assertNotIn("nvidia/switchyard", by_id)
            self.assertNotIn("mistralai/mistral-5-flash:batch", by_id)
            self.assertFalse(by_id["meta-llama/llama-4-scout"]["eu_license_ok"])
            self.assertTrue(by_id["qwen/qwen4-35b-a3b"]["eu_license_ok"])

    def test_checked_in_openweight_2026_catalog(self):
        p = REPO_ROOT / "models" / "model_profiles_openweight_2026.json"
        self.assertTrue(p.is_file())
        reg = json.loads(p.read_text(encoding="utf-8"))
        ms = reg["models"]
        self.assertGreaterEqual(len(ms), 50)
        fams = {m["family"] for m in ms}
        self.assertGreaterEqual(len(fams), 14)
        for fam in ("mistralai", "qwen", "deepseek", "gemma", "nvidia", "gpt-oss", "z-ai", "ibm-granite", "phi"):
            self.assertIn(fam, fams)
        for m in ms:
            self.assertGreaterEqual(m["cost_blended_per_m"], 0.0)
            self.assertNotIn(":", m["model_id"])
            if m["license_tier"] == "eu_blocked":
                self.assertFalse(m["eu_license_ok"], m["model_id"])

    def test_ui_is_zero_cdn_and_covers_modern_openweight_families(self):
        ui = (REPO_ROOT / "ui" / "index.html").read_text(encoding="utf-8")
        self.assertIsNone(re.search(r'<script[^>]+src=["\']https?://', ui, re.IGNORECASE))
        self.assertIsNone(re.search(r'<link[^>]+href=["\']https?://', ui, re.IGNORECASE))
        for needle in (
            "mistralai/mistral-5-flash",
            "mistralai/mistral-small-2603",
            "qwen/qwen4-35b-a3b",
            "deepseek/deepseek-v4.1-flash-1214",
            "google/gemma-4-26b-a4b-it",
            "nvidia/nemotron-3.5-lightning",
            "openai/gpt-oss-120b",
            "z-ai/glm-5.3-flash",
            "ibm-granite/granite-4.2-8b",
            "Sync Live OpenRouter",
        ):
            self.assertIn(needle, ui)


if __name__ == "__main__":
    unittest.main()
