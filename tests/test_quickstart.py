"""CPU unit tests for `quickstart.py`, packaging config, and public release path hygiene."""

from __future__ import annotations

from pathlib import Path
import re
import tempfile
import unittest

import quickstart


REPO_ROOT = Path(__file__).resolve().parent.parent
LOCAL_LEAK_RE = re.compile(
    r"(?:[a-zA-Z]:[/\\]Users|/mnt/[a-zA-Z]/|" + "file:" + r"///|[a-zA-Z]:\\내 드라이브)",
    re.IGNORECASE,
)


class TestQuickstartAndPackaging(unittest.TestCase):
    def test_arg_parser_flags(self) -> None:
        parser = quickstart.build_arg_parser()
        args = parser.parse_args(["--prompt", "What is 2 + 2?", "--mode", "kernel", "--compare-nl", "--always-verify-kernel"])
        self.assertEqual(args.prompt, "What is 2 + 2?")
        self.assertEqual(args.mode, "kernel")
        self.assertTrue(args.compare_nl)
        self.assertTrue(args.always_verify_kernel)

    def test_resolve_model_source_local_and_hub_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_hub, is_local_hub = quickstart.resolve_model_source(model_dir=None, repo_root=root)
            self.assertEqual(src_hub, quickstart.DEFAULT_HF_MODEL_REPO)
            self.assertFalse(is_local_hub)

            merged = root / "v2_4_0_release" / "merged_models" / "qwen_release_bf16"
            merged.mkdir(parents=True)
            (merged / "config.json").write_text("{}", encoding="utf-8")
            src_loc, is_local = quickstart.resolve_model_source(model_dir=None, repo_root=root)
            self.assertEqual(src_loc, str(merged))
            self.assertTrue(is_local)

    def test_compute_wire_bytes_and_format_output(self) -> None:
        self.assertEqual(quickstart.compute_wire_bytes("x = 7\nAnswer: 35"), len("x = 7\nAnswer: 35".encode("utf-8")))
        sample = {
            "version": "2.4.0",
            "mode": "kernel",
            "model_source": quickstart.DEFAULT_HF_MODEL_REPO,
            "is_local_model": False,
            "route": "kernel_verified (consensus_qk)",
            "final_answer": "35",
            "latency_ms": 640.0,
            "tokens": 28,
            "wire_bytes": 18,
            "sympy_fail": 0,
            "hsrm_prob": 0.94,
            "hsrm_ms": 0.134,
            "peak_vram_gb": 8.44,
            "trace": "x = 7\nAnswer: 35",
            "kernel": {"executed": True, "exec_ok": True, "cert_ok": True, "ans": "35", "exec_ms": 1.2, "wire_line": "K:35|ok:1|cert:1"},
            "nl_baseline": {"tokens": 180, "wire_bytes": 720, "latency_ms": 3200.0, "answer": "35"},
        }
        rendered = quickstart.format_demo_output(sample)
        self.assertIn("AI-Lang v2.4.0 Demo (kernel)", rendered)
        self.assertIn("5.00x faster", rendered)
        self.assertIn("40.00x fewer wire bytes", rendered)

    def test_zero_hardcoded_local_paths_in_public_scripts(self) -> None:
        for rel in ("quickstart.py", "scripts/publish_hf.py"):
            p = REPO_ROOT / rel
            if p.exists():
                txt = p.read_text(encoding="utf-8")
                self.assertIsNone(LOCAL_LEAK_RE.search(txt), f"Hardcoded local path leaked in {rel}")
