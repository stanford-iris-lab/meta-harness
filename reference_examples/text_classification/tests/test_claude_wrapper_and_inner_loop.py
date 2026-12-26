"""Offline unit tests for claude_wrapper process cleanup and inner_loop api_base resolution."""

from __future__ import annotations

import ast
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

TEXT_CLF_DIR = Path(__file__).resolve().parents[1]
if str(TEXT_CLF_DIR) not in sys.path:
    sys.path.insert(0, str(TEXT_CLF_DIR))

import claude_wrapper  # noqa: E402


class ClaudeWrapperProcessTests(unittest.TestCase):
    @unittest.skipIf(os.name != "posix", "POSIX signal test")
    def test_ctrl_c_terminates_child_process_group(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            pid_file = d / "pid"
            fake_claude = d / "claude"
            fake_claude.write_text(
                f"#!/bin/sh\necho $$ > {pid_file}\nexec sleep 20\n",
                encoding="utf-8",
            )
            fake_claude.chmod(0o755)
            env = dict(
                os.environ,
                PATH=f"{d}:{os.environ['PATH']}",
                PYTHONDONTWRITEBYTECODE="1",
            )
            code = (
                f"import sys; sys.path.insert(0, {str(TEXT_CLF_DIR)!r}); "
                f"import claude_wrapper as w; "
                f"w.run(prompt='x', log_dir={str(d / 'logs')!r}, progress=False)"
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
                while (
                    not pid_file.exists() or not pid_file.read_text().strip()
                ) and time.monotonic() < deadline:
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

    @unittest.skipIf(os.name != "posix", "POSIX background child test")
    def test_background_child_holding_pipe_does_not_cause_timeout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            fake_claude = d / "claude"
            fake_claude.write_text(
                '#!/bin/sh\nsleep 4 &\necho \'{"type":"result","result":"done"}\'\nexit 0\n',
                encoding="utf-8",
            )
            fake_claude.chmod(0o755)
            old_path = os.environ.get("PATH", "")
            os.environ["PATH"] = f"{d}:{old_path}"
            try:
                t0 = time.monotonic()
                res = claude_wrapper.run(
                    prompt="x",
                    timeout_seconds=2,
                    log_dir=str(d / "logs"),
                    progress=False,
                )
                elapsed = time.monotonic() - t0
            finally:
                os.environ["PATH"] = old_path

            self.assertEqual(res.exit_code, 0)
            self.assertEqual(res.raw_events, [{"type": "result", "result": "done"}])
            self.assertLess(elapsed, 1.5)


class InnerLoopApiBaseResolutionTests(unittest.TestCase):
    @staticmethod
    def _resolve_llm_kwargs(args: SimpleNamespace, cfg: dict) -> dict:
        tree = ast.parse((TEXT_CLF_DIR / "inner_loop.py").read_text(encoding="utf-8"))
        main = next(
            node
            for node in tree.body
            if isinstance(node, ast.If) and ast.unparse(node.test) == "__name__ == '__main__'"
        )
        start = next(
            i
            for i, node in enumerate(main.body)
            if isinstance(node, ast.If) and ast.unparse(node.test) == "args.model"
        )
        end = next(
            i
            for i, node in enumerate(main.body)
            if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "llm"
        )
        ns = {
            "args": args,
            "cfg": cfg,
            "LLM": lambda **kw: kw,
        }
        exec(
            compile(ast.Module(body=main.body[start : end + 1], type_ignores=[]), "inner_loop.py", "exec"),
            ns,
        )
        return ns["llm"]

    def test_configured_api_base_preserved_for_cloud_prefixed_model(self) -> None:
        cfg = {
            "models": [
                {"model": "openai/local-model", "api_base": "http://localhost:8000/v1"}
            ]
        }
        llm_kw = self._resolve_llm_kwargs(
            SimpleNamespace(model=None, api_base=None, temperature=0), cfg
        )
        self.assertEqual(llm_kw["model"], "openai/local-model")
        self.assertEqual(llm_kw["api_base"], "http://localhost:8000/v1")

    def test_unmatched_cli_cloud_model_does_not_inherit_other_api_base(self) -> None:
        cfg = {
            "models": [
                {"model": "openai/local-model", "api_base": "http://localhost:8000/v1"}
            ]
        }
        llm_kw = self._resolve_llm_kwargs(
            SimpleNamespace(model="gemini/gemini-2.5-flash", api_base=None, temperature=0),
            cfg,
        )
        self.assertEqual(llm_kw["model"], "gemini/gemini-2.5-flash")
        self.assertIsNone(llm_kw["api_base"])


if __name__ == "__main__":
    unittest.main()
