"""Minimal domain-agnostic Meta-Harness loop.

Implements:
  propose -> validate -> evaluate -> log -> update_frontier

Filesystem layout inside `--work-dir`:
  candidates/              Candidate Python modules (starting with baseline.py)
  iterations/iter_NNN/     Prompt, proposer logs, eval_result.json, traces.jsonl
  frontier_val.json        All evaluated candidates sorted by score descending
  evolution_summary.jsonl  One JSON record per iteration with delta vs pre-iteration frontier
  pending_eval.json        Present only while an evaluation is in flight
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from evaluate import evaluate_candidate, validate_candidate
from proposer import Proposer, make_proposer


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_frontier(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def _save_frontier(path: Path, entries: list[dict[str, Any]]) -> None:
    ranked = sorted(entries, key=lambda r: r["score"], reverse=True)
    path.write_text(json.dumps(ranked, indent=2), encoding="utf-8")


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")


def _write_traces(path: Path, traces: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for row in traces:
            fh.write(json.dumps(row) + "\n")


def _next_iteration_index(work_dir: Path) -> int:
    max_idx = 0
    iterations_dir = work_dir / "iterations"
    if iterations_dir.exists():
        for entry in iterations_dir.iterdir():
            match = re.fullmatch(r"iter_(\d+)", entry.name)
            if match:
                max_idx = max(max_idx, int(match.group(1)))

    candidates_dir = work_dir / "candidates"
    if candidates_dir.exists():
        for entry in candidates_dir.iterdir():
            match = re.fullmatch(r"candidate_(\d+)\.py", entry.name)
            if match:
                max_idx = max(max_idx, int(match.group(1)))

    for row in _load_frontier(work_dir / "frontier_val.json"):
        if isinstance(row.get("iteration"), int):
            max_idx = max(max_idx, row["iteration"])

    summary_path = work_dir / "evolution_summary.jsonl"
    if summary_path.exists():
        for line in summary_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row.get("iteration"), int):
                max_idx = max(max_idx, row["iteration"])

    return max_idx + 1


def _build_proposer_prompt(work_dir: Path, iteration: int, next_candidate: str) -> str:
    return (
        f"You are optimizing a task harness in {work_dir}.\n"
        f"Inspect frontier_val.json, evolution_summary.jsonl, candidates/, and prior traces in iterations/.\n"
        f"Write an improved candidate harness to candidates/{next_candidate} "
        f"defining a `Harness` class with a `predict(self, task: dict) -> str` method.\n"
        f"Do not modify evaluate.py or meta_harness.py. This is iteration {iteration}."
    )


def _evaluate_and_record(
    work_dir: Path,
    candidate_path: Path,
    iter_dir: Path,
    iteration: int,
    proposer_backend: str,
) -> dict[str, Any]:
    frontier_path = work_dir / "frontier_val.json"
    summary_path = work_dir / "evolution_summary.jsonl"
    pending_path = work_dir / "pending_eval.json"

    frontier = _load_frontier(frontier_path)
    pre_best = max((entry["score"] for entry in frontier), default=None)

    pending_path.write_text(
        json.dumps({"iteration": iteration, "candidate": candidate_path.name, "started_at": _utc_now()}, indent=2),
        encoding="utf-8",
    )
    try:
        valid, reason = validate_candidate(candidate_path)
        if not valid:
            record = {
                "iteration": iteration,
                "candidate": candidate_path.name,
                "status": "invalid",
                "error": reason,
                "score": None,
                "pre_iteration_best": pre_best,
                "delta_vs_frontier": None,
                "proposer": proposer_backend,
                "timestamp": _utc_now(),
            }
            (iter_dir / "eval_result.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
            _append_jsonl(summary_path, record)
            return record

        result = evaluate_candidate(candidate_path)
        _write_traces(iter_dir / "traces.jsonl", result["traces"])

        score = result["score"]
        delta = round(score - pre_best, 4) if pre_best is not None else None
        entry = {
            "candidate": candidate_path.name,
            "score": score,
            "passed": result["passed"],
            "total": result["total"],
            "iteration": iteration,
            "timestamp": _utc_now(),
        }
        frontier.append(entry)
        _save_frontier(frontier_path, frontier)

        record = {
            "iteration": iteration,
            "candidate": candidate_path.name,
            "status": "evaluated",
            "score": score,
            "passed": result["passed"],
            "total": result["total"],
            "pre_iteration_best": pre_best,
            "delta_vs_frontier": delta,
            "proposer": proposer_backend,
            "timestamp": _utc_now(),
        }
        (iter_dir / "eval_result.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        _append_jsonl(summary_path, record)
        return record
    finally:
        if pending_path.exists():
            pending_path.unlink()


def run_loop(
    work_dir: Path,
    proposer: Proposer,
    iterations: int = 2,
    timeout_seconds: int = 600,
) -> list[dict[str, Any]]:
    work_dir.mkdir(parents=True, exist_ok=True)
    candidates_dir = work_dir / "candidates"
    candidates_dir.mkdir(parents=True, exist_ok=True)

    baseline_dst = candidates_dir / "baseline.py"
    if not baseline_dst.exists():
        template_baseline = Path(__file__).resolve().parent / "candidates" / "baseline.py"
        shutil.copy2(template_baseline, baseline_dst)

    records: list[dict[str, Any]] = []
    frontier_path = work_dir / "frontier_val.json"
    if not frontier_path.exists():
        iter0 = work_dir / "iterations" / "iter_000"
        iter0.mkdir(parents=True, exist_ok=True)
        records.append(_evaluate_and_record(work_dir, baseline_dst, iter0, 0, "baseline"))

    start_idx = _next_iteration_index(work_dir)
    for idx in range(start_idx, start_idx + iterations):
        iter_dir = work_dir / "iterations" / f"iter_{idx:03d}"
        iter_dir.mkdir(parents=True, exist_ok=True)
        next_candidate = f"candidate_{idx:03d}.py"
        before = {p.name for p in candidates_dir.glob("*.py")}

        prompt = _build_proposer_prompt(work_dir, idx, next_candidate)
        proposer_result = proposer.run(
            prompt=prompt,
            cwd=work_dir,
            log_dir=iter_dir / "proposer",
            timeout_seconds=timeout_seconds,
        )

        target = candidates_dir / next_candidate
        if not target.exists():
            created = sorted(p for p in candidates_dir.glob("*.py") if p.name not in before)
            target = created[-1] if created else target

        if not target.exists():
            record = {
                "iteration": idx,
                "candidate": None,
                "status": "no_candidate",
                "proposer_exit_code": proposer_result.exit_code,
                "proposer_timed_out": proposer_result.timed_out,
                "proposer": proposer.backend,
                "timestamp": _utc_now(),
            }
            (iter_dir / "eval_result.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
            _append_jsonl(work_dir / "evolution_summary.jsonl", record)
            records.append(record)
            continue

        records.append(_evaluate_and_record(work_dir, target, iter_dir, idx, proposer.backend))

    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Minimal Meta-Harness optimization loop.")
    parser.add_argument("--work-dir", type=Path, default=Path("runs/demo"))
    parser.add_argument("--iterations", type=int, default=2)
    parser.add_argument(
        "--proposer",
        choices=["mock", "claude", "codex", "opencode", "gemini", "command"],
        default="mock",
    )
    parser.add_argument("--model", default=None)
    parser.add_argument("--proposer-cmd", default=None, help="Command template for --proposer=command")
    parser.add_argument("--timeout-seconds", type=int, default=600)
    args = parser.parse_args()

    proposer = make_proposer(
        backend=args.proposer,
        model=args.model,
        command_template=args.proposer_cmd,
    )
    records = run_loop(
        work_dir=args.work_dir,
        proposer=proposer,
        iterations=args.iterations,
        timeout_seconds=args.timeout_seconds,
    )
    for rec in records:
        print(json.dumps(rec))


if __name__ == "__main__":
    main()
