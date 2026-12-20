"""Thin proposer adapter for Meta-Harness.

Supports Claude Code (`claude`), Codex CLI (`codex`), any custom CLI command
(`command`), and a deterministic offline backend (`mock`) for smoke tests.
Every invocation logs the prompt, command, stdout, stderr, and exit metadata
to `log_dir` and cleans up the full child process group on timeout.
"""

from __future__ import annotations

import json
import os
import shlex
import signal
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Protocol


@dataclass
class ProposerResult:
    backend: str
    command: list[str]
    exit_code: int
    timed_out: bool
    duration_seconds: float
    stdout: str
    stderr: str
    log_path: str


class Proposer(Protocol):
    backend: str

    def run(
        self,
        prompt: str,
        cwd: Path,
        log_dir: Path,
        timeout_seconds: int = 600,
    ) -> ProposerResult: ...


def _run_subprocess(
    backend: str,
    command: list[str],
    cwd: Path,
    log_dir: Path,
    prompt: str,
    timeout_seconds: int,
    stdin_text: str | None = None,
) -> ProposerResult:
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "prompt.txt").write_text(prompt, encoding="utf-8")

    start = time.monotonic()
    timed_out = False
    proc = subprocess.Popen(
        command,
        cwd=str(cwd),
        stdin=subprocess.PIPE if stdin_text is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(input=stdin_text, timeout=timeout_seconds)
        exit_code = proc.returncode
    except subprocess.TimeoutExpired:
        timed_out = True
        _terminate_process_group(proc)
        stdout, stderr = proc.communicate()
        exit_code = -1

    duration = round(time.monotonic() - start, 3)
    (log_dir / "stdout.txt").write_text(stdout or "", encoding="utf-8")
    (log_dir / "stderr.txt").write_text(stderr or "", encoding="utf-8")

    log_path = log_dir / "proposer_log.json"
    result = ProposerResult(
        backend=backend,
        command=command,
        exit_code=exit_code,
        timed_out=timed_out,
        duration_seconds=duration,
        stdout=stdout or "",
        stderr=stderr or "",
        log_path=str(log_path),
    )
    log_path.write_text(json.dumps(asdict(result), indent=2), encoding="utf-8")
    return result


def _terminate_process_group(proc: subprocess.Popen[str]) -> None:
    if os.name == "posix":
        try:
            pgid = os.getpgid(proc.pid)
            os.killpg(pgid, signal.SIGTERM)
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    else:
        proc.kill()


class ClaudeProposer:
    """Runs Claude Code CLI in non-interactive print mode."""

    backend = "claude"

    def __init__(
        self,
        model: str | None = None,
        permission_mode: str = "bypassPermissions",
        extra_args: list[str] | None = None,
    ) -> None:
        self.model = model
        self.permission_mode = permission_mode
        self.extra_args = list(extra_args or [])

    def build_command(self, prompt: str) -> list[str]:
        cmd = ["claude", "-p", prompt, "--output-format", "text"]
        if self.model:
            cmd.extend(["--model", self.model])
        if self.permission_mode:
            cmd.extend(["--permission-mode", self.permission_mode])
        cmd.extend(self.extra_args)
        return cmd

    def run(
        self,
        prompt: str,
        cwd: Path,
        log_dir: Path,
        timeout_seconds: int = 600,
    ) -> ProposerResult:
        return _run_subprocess(
            backend=self.backend,
            command=self.build_command(prompt),
            cwd=cwd,
            log_dir=log_dir,
            prompt=prompt,
            timeout_seconds=timeout_seconds,
        )


class CodexProposer:
    """Runs Codex CLI (`codex exec`) in non-interactive mode."""

    backend = "codex"

    def __init__(
        self,
        model: str | None = None,
        extra_args: list[str] | None = None,
    ) -> None:
        self.model = model
        self.extra_args = list(extra_args or [])

    def build_command(self, prompt: str, cwd: Path) -> list[str]:
        cmd = ["codex", "exec", "--cd", str(cwd)]
        if self.model:
            cmd.extend(["-m", self.model])
        cmd.extend(self.extra_args)
        cmd.append(prompt)
        return cmd

    def run(
        self,
        prompt: str,
        cwd: Path,
        log_dir: Path,
        timeout_seconds: int = 600,
    ) -> ProposerResult:
        return _run_subprocess(
            backend=self.backend,
            command=self.build_command(prompt, cwd),
            cwd=cwd,
            log_dir=log_dir,
            prompt=prompt,
            timeout_seconds=timeout_seconds,
        )


class OpenCodeProposer:
    """Runs OpenCode CLI (`opencode run`) supporting 75+ providers including Ollama and DeepSeek."""

    backend = "opencode"

    def __init__(
        self,
        model: str | None = None,
        extra_args: list[str] | None = None,
    ) -> None:
        self.model = model
        self.extra_args = list(extra_args or [])

    def build_command(self, prompt: str) -> list[str]:
        cmd = ["opencode", "run"]
        if self.model:
            cmd.extend(["-m", self.model])
        cmd.extend(self.extra_args)
        cmd.append(prompt)
        return cmd

    def run(
        self,
        prompt: str,
        cwd: Path,
        log_dir: Path,
        timeout_seconds: int = 600,
    ) -> ProposerResult:
        return _run_subprocess(
            backend=self.backend,
            command=self.build_command(prompt),
            cwd=cwd,
            log_dir=log_dir,
            prompt=prompt,
            timeout_seconds=timeout_seconds,
        )


class GeminiProposer:
    """Runs Gemini CLI (`gemini -p`) in non-interactive mode."""

    backend = "gemini"

    def __init__(
        self,
        model: str | None = None,
        extra_args: list[str] | None = None,
    ) -> None:
        self.model = model
        self.extra_args = list(extra_args or [])

    def build_command(self, prompt: str) -> list[str]:
        cmd = ["gemini", "-p", prompt]
        if self.model:
            cmd.extend(["-m", self.model])
        cmd.extend(self.extra_args)
        return cmd

    def run(
        self,
        prompt: str,
        cwd: Path,
        log_dir: Path,
        timeout_seconds: int = 600,
    ) -> ProposerResult:
        return _run_subprocess(
            backend=self.backend,
            command=self.build_command(prompt),
            cwd=cwd,
            log_dir=log_dir,
            prompt=prompt,
            timeout_seconds=timeout_seconds,
        )


class CommandProposer:
    """Runs any custom CLI proposer.

    Supports `{prompt}` and `{cwd}` placeholders in `command_template`. If
    `{prompt}` is not present in the template, the prompt is passed on stdin.
    """

    backend = "command"

    def __init__(self, command_template: str | list[str]) -> None:
        if isinstance(command_template, str):
            self.template = shlex.split(command_template)
        else:
            self.template = list(command_template)
        if not self.template:
            raise ValueError("command_template must not be empty")

    def build_command(self, prompt: str, cwd: Path) -> tuple[list[str], str | None]:
        has_prompt = any("{prompt}" in tok for tok in self.template)
        cmd = [
            tok.replace("{prompt}", prompt).replace("{cwd}", str(cwd))
            for tok in self.template
        ]
        return cmd, None if has_prompt else prompt

    def run(
        self,
        prompt: str,
        cwd: Path,
        log_dir: Path,
        timeout_seconds: int = 600,
    ) -> ProposerResult:
        cmd, stdin_text = self.build_command(prompt, cwd)
        return _run_subprocess(
            backend=self.backend,
            command=cmd,
            cwd=cwd,
            log_dir=log_dir,
            prompt=prompt,
            timeout_seconds=timeout_seconds,
            stdin_text=stdin_text,
        )


class MockProposer:
    """Deterministic offline proposer for smoke testing and CI."""

    backend = "mock"

    def __init__(
        self,
        handler: Callable[[str, Path, int], str] | None = None,
    ) -> None:
        self.handler = handler
        self.calls = 0

    def run(
        self,
        prompt: str,
        cwd: Path,
        log_dir: Path,
        timeout_seconds: int = 600,
    ) -> ProposerResult:
        self.calls += 1
        log_dir.mkdir(parents=True, exist_ok=True)
        (log_dir / "prompt.txt").write_text(prompt, encoding="utf-8")

        if self.handler is not None:
            stdout = self.handler(prompt, cwd, self.calls)
        else:
            stdout = self._default_propose(cwd, self.calls)

        (log_dir / "stdout.txt").write_text(stdout, encoding="utf-8")
        (log_dir / "stderr.txt").write_text("", encoding="utf-8")
        log_path = log_dir / "proposer_log.json"
        result = ProposerResult(
            backend=self.backend,
            command=["mock", f"call_{self.calls}"],
            exit_code=0,
            timed_out=False,
            duration_seconds=0.0,
            stdout=stdout,
            stderr="",
            log_path=str(log_path),
        )
        log_path.write_text(json.dumps(asdict(result), indent=2), encoding="utf-8")
        return result

    @staticmethod
    def _default_propose(cwd: Path, call_index: int) -> str:
        candidates_dir = cwd / "candidates"
        candidates_dir.mkdir(parents=True, exist_ok=True)
        target = candidates_dir / f"candidate_{call_index:03d}.py"
        if call_index == 1:
            code = '''"""Mock candidate 1: adds keyword matching for billing and shipping."""


class Harness:
    def predict(self, task: dict) -> str:
        text = task["text"].lower()
        if any(w in text for w in ("invoice", "refund", "charged", "billing")):
            return "billing"
        if any(w in text for w in ("package", "tracking", "delivered", "shipping")):
            return "shipping"
        return "general"
'''
        else:
            code = '''"""Mock candidate 2: adds technical keywords on top of billing and shipping."""


class Harness:
    def predict(self, task: dict) -> str:
        text = task["text"].lower()
        if any(w in text for w in ("invoice", "refund", "charged", "billing")):
            return "billing"
        if any(w in text for w in ("package", "tracking", "delivered", "shipping")):
            return "shipping"
        if any(w in text for w in ("crash", "error", "login", "bug")):
            return "technical"
        return "general"
'''
        target.write_text(code, encoding="utf-8")
        return f"Wrote {target.name}"


def make_proposer(
    backend: str,
    model: str | None = None,
    command_template: str | None = None,
    extra_args: list[str] | None = None,
) -> Proposer:
    if backend == "claude":
        return ClaudeProposer(model=model, extra_args=extra_args)
    if backend == "codex":
        return CodexProposer(model=model, extra_args=extra_args)
    if backend == "opencode":
        return OpenCodeProposer(model=model, extra_args=extra_args)
    if backend == "gemini":
        return GeminiProposer(model=model, extra_args=extra_args)
    if backend == "command":
        if not command_template:
            raise ValueError("--proposer-cmd is required when --proposer=command")
        return CommandProposer(command_template)
    if backend == "mock":
        return MockProposer()
    raise ValueError(f"Unknown proposer backend: {backend!r}")
