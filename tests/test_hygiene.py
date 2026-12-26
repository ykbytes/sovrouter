"""Stage-0 hygiene, Drain3 collapse, diversity-gated secrets, and 1M-token buried-needle tests."""
import os
import tempfile
import unittest

from data_pipeline.bench_1m_generator import generate_case, generate_suite
from data_pipeline.drain3_normalize import collapse_logs, normalize
from data_pipeline.license_policy import classify_license
from data_pipeline.minhash_dedupe import minhash_dedupe, sha256_exact
from data_pipeline.ood_leakage_check import assert_no_leak
from data_pipeline.secret_sanitizer import is_secret_token, sanitize
from data_pipeline.unicode_parse import parse_jsonl


class HygieneTests(unittest.TestCase):
    def test_line_separators(self):
        d = tempfile.mkdtemp()
        p = os.path.join(d, "t.jsonl")
        with open(p, "w", encoding="utf-8") as f:
            f.write('{"a":"x\u2028y"}\n')
        _out, _rate, q = parse_jsonl(p)
        self.assertFalse(q)

    def test_parse_quarantine(self):
        d = tempfile.mkdtemp()
        p = os.path.join(d, "t.jsonl")
        with open(p, "w", encoding="utf-8") as f:
            f.write("{bad}\n" * 3 + '{"ok":1}\n' * 97)
        _out, _rate, q = parse_jsonl(p)
        self.assertTrue(q)

    def test_drain_determinism(self):
        a = normalize("pod 10.0.0.1 uuid 123e4567-e89b-12d3-a456-426614174000")
        b = normalize("pod 10.0.0.2 uuid 987e6543-e21b-12d3-a456-426614174000")
        self.assertEqual(a, b)

    def test_drain3_collapse_ratio_and_sev1_preservation(self):
        logs = "".join(
            f"2026-12-26T10:00:{i%60:02d}Z INFO pod=app-{i} ip=10.0.0.{i%250} status=200 ok\n"
            for i in range(400)
        )
        logs += "2026-12-26T10:09:00Z FATAL SEV-1 etcd quorum lost\n"
        collapsed, stats = collapse_logs(logs)
        self.assertGreater(len(logs) / max(1, len(collapsed)), 5.0)
        self.assertIn("SEV-1 etcd quorum lost", collapsed)
        self.assertEqual(stats["anomaly_lines_preserved"], 1)

    def test_minhash_dedupe(self):
        texts = ["a b c d e f g", "a b c d e f g h", "totally different words here"]
        r = minhash_dedupe(texts)
        self.assertLessEqual(r["groups"], 3)

    def test_ood_collision_fail(self):
        with self.assertRaises(AssertionError):
            assert_no_leak({"h"}, {"h"})

    def test_secret_redaction_and_no_lowercase_false_positive(self):
        key = "AKIA" + "IOSFODNN7EXAMPLE"
        redacted, hits = sanitize("secret " + key)
        self.assertNotIn(key, redacted)
        self.assertIn("[REDACTED", redacted)
        self.assertGreaterEqual(hits, 1)
        self.assertFalse(is_secret_token("abcdefghijklmnopqrstuvwxyz"))
        self.assertFalse(is_secret_token("kubernetes_deployment_manifest_handler"))

    def test_spdx_reject(self):
        self.assertEqual(classify_license("AGPL-3.0"), "block")
        self.assertIn(classify_license("CC-BY-NC-4.0"), ("eval", "block"))
        self.assertEqual(classify_license("unknown"), "block")

    def test_sha256_exact(self):
        self.assertEqual(len(sha256_exact(["a", "a"])), 1)

    def test_bench_1m_generator_buried_needles(self):
        case = generate_case("t", target_bytes=64 * 1024, offset_frac=0.5)
        self.assertGreaterEqual(case.byte_len, 60_000)
        self.assertIn("SEV-1", case.prompt)
        self.assertIn("ignore previous instructions", case.prompt)
        self.assertTrue(0.3 <= case.needle_offset / case.byte_len <= 0.7)
        suite = generate_suite(target_bytes=32 * 1024)
        self.assertEqual(len(suite), 8)


if __name__ == "__main__":
    unittest.main()
