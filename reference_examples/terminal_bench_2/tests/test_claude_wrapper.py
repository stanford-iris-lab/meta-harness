"""Offline unit tests for terminal_bench_2 claude_wrapper process cleanup."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

TB2_DIR = Path(__file__).resolve().parents[1]
if str(TB2_DIR) not in sys.path:
    sys.path.insert(0, str(TB2_DIR))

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
                f"import sys; sys.path.insert(0, {str(TB2_DIR)!r}); "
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


if __name__ == "__main__":
    unittest.main()
