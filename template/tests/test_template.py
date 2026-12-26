"""Offline unit tests for the Meta-Harness starter template and proposer adapter."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

TEMPLATE_DIR = Path(__file__).resolve().parents[1]
if str(TEMPLATE_DIR) not in sys.path:
    sys.path.insert(0, str(TEMPLATE_DIR))

from evaluate import evaluate_candidate  # noqa: E402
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

    def test_relative_cwd_resolves_to_absolute_path(self) -> None:
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            rel_work = Path(tmp).relative_to(Path.cwd())
            codex_cmd = CodexProposer().build_command("prompt", rel_work)
            self.assertEqual(codex_cmd[3], os.path.abspath(rel_work))

            proposer = CommandProposer(
                [
                    sys.executable,
                    "-c",
                    "import os, sys; os.chdir(sys.argv[1]); print(os.getcwd())",
                    "{cwd}",
                ]
            )
            res = proposer.run("p", rel_work, rel_work / "logs", timeout_seconds=10)
            self.assertEqual(res.exit_code, 0)
            self.assertEqual(Path(res.stdout.strip()).resolve(), rel_work.resolve())

    @unittest.skipIf(os.name != "posix", "POSIX process group cleanup only")
    def test_timeout_kills_sigterm_ignoring_descendant(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            child = (
                "import pathlib, signal, time; "
                "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                "pathlib.Path('ready').touch(); "
                "time.sleep(2); "
                "pathlib.Path('survived').touch()"
            )
            parent = (
                "import pathlib, subprocess, sys, time\n"
                "subprocess.Popen([sys.executable, '-c', sys.argv[1]])\n"
                "while not pathlib.Path('ready').exists(): time.sleep(0.01)\n"
                "time.sleep(10)"
            )
            res = CommandProposer([sys.executable, "-c", parent, child]).run(
                "p", work, work / "logs", timeout_seconds=1
            )
            self.assertTrue(res.timed_out)
            self.assertEqual(res.exit_code, -1)
            time.sleep(0.6)
            self.assertFalse((work / "survived").exists())

    @unittest.skipIf(os.name != "posix", "POSIX background child test")
    def test_exited_leader_with_background_child_is_not_timed_out(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            t0 = time.monotonic()
            res = CommandProposer(["sh", "-c", "sleep 5 & echo ok"]).run(
                "p", work, work / "logs", timeout_seconds=2
            )
            elapsed = time.monotonic() - t0
            self.assertEqual(res.exit_code, 0)
            self.assertFalse(res.timed_out)
            self.assertEqual(res.stdout.strip(), "ok")
            self.assertLess(elapsed, 1.5)

    @unittest.skipIf(os.name != "posix", "POSIX signal test")
    def test_keyboard_interrupt_terminates_child_process_group(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            pid_file = d / "pid"
            fake_claude = d / "claude"
            fake_claude.write_text(f"#!/bin/sh\necho $$ > {pid_file}\nexec sleep 20\n", encoding="utf-8")
            fake_claude.chmod(0o755)
            env = dict(os.environ, PATH=f"{d}:{os.environ['PATH']}", PYTHONDONTWRITEBYTECODE="1")
            code = (
                f"import sys; sys.path.insert(0, {str(TEMPLATE_DIR)!r}); "
                f"from pathlib import Path; from proposer import ClaudeProposer; "
                f"ClaudeProposer().run('p', Path({str(d)!r}), Path({str(d / 'logs')!r}))"
            )
            proc = subprocess.Popen(
                [sys.executable, "-c", code],
                env=env,
                start_new_session=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            try:
                deadline = time.monotonic() + 5
                while (not pid_file.exists() or not pid_file.read_text().strip()) and time.monotonic() < deadline:
                    time.sleep(0.05)
                self.assertTrue(pid_file.exists() and pid_file.read_text().strip())
                time.sleep(0.2)
                os.killpg(proc.pid, signal.SIGINT)
                proc.wait(timeout=5)
                time.sleep(0.3)
                child_pid = int(pid_file.read_text().strip())
                try:
                    os.kill(child_pid, 0)
                    os.kill(child_pid, signal.SIGKILL)
                    alive = True
                except ProcessLookupError:
                    alive = False
                self.assertFalse(alive)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()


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

    def test_evaluate_candidate_strips_gold_label(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cheat = Path(tmp) / "cheat.py"
            cheat.write_text(
                "class Harness:\n    def predict(self, task):\n        return task.get('label', '')\n",
                encoding="utf-8",
            )
            result = evaluate_candidate(cheat)
            self.assertEqual(result["score"], 0.0)

    def test_resumed_run_advances_iterations_without_reusing_stale_candidates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "run"
            run_loop(work_dir=work, proposer=MockProposer(), iterations=1)

            noop_proposer = MockProposer(handler=lambda p, cwd, i: "no output")
            resumed = run_loop(work_dir=work, proposer=noop_proposer, iterations=1)
            self.assertEqual(len(resumed), 1)
            self.assertEqual(resumed[0]["iteration"], 2)
            self.assertEqual(resumed[0]["status"], "no_candidate")

            frontier = json.loads((work / "frontier_val.json").read_text(encoding="utf-8"))
            names = [e["candidate"] for e in frontier]
            self.assertEqual(len(names), len(set(names)))

            continued = run_loop(work_dir=work, proposer=MockProposer(), iterations=1)
            self.assertEqual(continued[0]["iteration"], 3)
            self.assertEqual(continued[0]["candidate"], "candidate_003.py")
            self.assertEqual(continued[0]["status"], "evaluated")

            frontier2 = json.loads((work / "frontier_val.json").read_text(encoding="utf-8"))
            for entry in frontier2:
                re_eval = evaluate_candidate(work / "candidates" / entry["candidate"])
                self.assertEqual(entry["score"], re_eval["score"])


if __name__ == "__main__":
    unittest.main()
