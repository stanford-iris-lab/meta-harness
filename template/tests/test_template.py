"""Offline unit tests for the Meta-Harness starter template and proposer adapter."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

TEMPLATE_DIR = Path(__file__).resolve().parents[1]
if str(TEMPLATE_DIR) not in sys.path:
    sys.path.insert(0, str(TEMPLATE_DIR))

from meta_harness import run_loop  # noqa: E402
from proposer import (  # noqa: E402
    ClaudeProposer,
    CodexProposer,
    CommandProposer,
    GeminiProposer,
    MockProposer,
    OpenCodeProposer,
    make_proposer,
)


class ProposerTests(unittest.TestCase):
    def test_builtin_proposer_command_builders(self) -> None:
        claude = ClaudeProposer(model="claude-opus-4-6")
        cmd = claude.build_command("hello")
        self.assertEqual(cmd[:3], ["claude", "-p", "hello"])
        self.assertIn("--model", cmd)
        self.assertIn("claude-opus-4-6", cmd)

        codex = CodexProposer(model="gpt-5.4")
        ccmd = codex.build_command("hello", Path("/tmp/work"))
        self.assertEqual(ccmd[:4], ["codex", "exec", "--cd", "/tmp/work"])
        self.assertEqual(ccmd[-1], "hello")

        opencode = OpenCodeProposer(model="ollama/qwen3:32b")
        self.assertEqual(
            opencode.build_command("hello"),
            ["opencode", "run", "-m", "ollama/qwen3:32b", "hello"],
        )

        gemini = GeminiProposer(model="gemini-2.5-pro")
        self.assertEqual(
            gemini.build_command("hello"),
            ["gemini", "-p", "hello", "-m", "gemini-2.5-pro"],
        )

    def test_command_proposer_executes_and_logs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            log_dir = work / "logs"
            proposer = CommandProposer([sys.executable, "-c", "import sys; print('echo:' + sys.stdin.read())"])
            res = proposer.run("test-prompt", work, log_dir, timeout_seconds=10)
            self.assertEqual(res.exit_code, 0)
            self.assertFalse(res.timed_out)
            self.assertEqual(res.stdout.strip(), "echo:test-prompt")
            self.assertTrue((log_dir / "proposer_log.json").exists())
            self.assertEqual((log_dir / "prompt.txt").read_text(encoding="utf-8"), "test-prompt")

    def test_command_proposer_timeout_kills_process_group(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            log_dir = work / "logs"
            proposer = CommandProposer([sys.executable, "-c", "import time; time.sleep(30)"])
            res = proposer.run("sleep", work, log_dir, timeout_seconds=1)
            self.assertTrue(res.timed_out)
            self.assertEqual(res.exit_code, -1)

    def test_make_proposer_validation(self) -> None:
        self.assertIsInstance(make_proposer("mock"), MockProposer)
        with self.assertRaises(ValueError):
            make_proposer("command")
        with self.assertRaises(ValueError):
            make_proposer("unknown")


class TemplateLoopTests(unittest.TestCase):
    def test_mock_end_to_end_loop_improves_frontier(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "run"
            records = run_loop(work_dir=work, proposer=MockProposer(), iterations=2)

            self.assertEqual(len(records), 3)  # baseline + 2 iterations
            self.assertEqual(records[0]["candidate"], "baseline.py")
            self.assertEqual(records[0]["score"], 0.4)
            self.assertEqual(records[1]["score"], 0.8)
            self.assertEqual(records[1]["pre_iteration_best"], 0.4)
            self.assertEqual(records[1]["delta_vs_frontier"], 0.4)
            self.assertEqual(records[2]["score"], 1.0)
            self.assertEqual(records[2]["pre_iteration_best"], 0.8)
            self.assertEqual(records[2]["delta_vs_frontier"], 0.2)

            frontier = json.loads((work / "frontier_val.json").read_text(encoding="utf-8"))
            self.assertEqual(frontier[0]["candidate"], "candidate_002.py")
            self.assertEqual(frontier[0]["score"], 1.0)

            summary_lines = (work / "evolution_summary.jsonl").read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(summary_lines), 3)
            self.assertFalse((work / "pending_eval.json").exists())
            self.assertTrue((work / "iterations" / "iter_002" / "traces.jsonl").exists())

    def test_invalid_candidate_recorded_without_crashing(self) -> None:
        def bad_handler(prompt: str, cwd: Path, call_idx: int) -> str:
            (cwd / "candidates" / f"candidate_{call_idx:03d}.py").write_text(
                "def broken(:\n", encoding="utf-8"
            )
            return "wrote broken candidate"

        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "run"
            records = run_loop(work_dir=work, proposer=MockProposer(handler=bad_handler), iterations=1)
            self.assertEqual(records[1]["status"], "invalid")
            self.assertIsNone(records[1]["score"])
            frontier = json.loads((work / "frontier_val.json").read_text(encoding="utf-8"))
            self.assertEqual(len(frontier), 1)
            self.assertEqual(frontier[0]["candidate"], "baseline.py")


if __name__ == "__main__":
    unittest.main()
