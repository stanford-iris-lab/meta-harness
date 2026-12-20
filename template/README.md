# Meta-Harness Starter Template

Minimal, zero-dependency starter skeleton for applying Meta-Harness to a new domain, paired with [`../ONBOARDING.md`](../ONBOARDING.md).

## Quick Start (Zero API Keys)

Run a 2-iteration smoke test using the built-in mock proposer:

```bash
cd template
python3 meta_harness.py --work-dir runs/demo --iterations 2 --proposer mock
```

This evaluates `candidates/baseline.py`, proposes two candidates, and writes all filesystem artifacts under `runs/demo/`:

- `candidates/`: baseline and proposed harness modules
- `frontier_val.json`: evaluated candidates ranked by score
- `evolution_summary.jsonl`: per-iteration log with `delta_vs_frontier` against the pre-iteration best
- `iterations/iter_NNN/`: proposer prompt/logs, `eval_result.json`, and `traces.jsonl`

## Switching Proposers

`proposer.py` wraps any coding agent CLI behind one `Proposer.run(prompt, cwd, log_dir, timeout_seconds)` interface with interaction logging and POSIX process-group timeout cleanup:

```bash
# Claude Code
python3 meta_harness.py --proposer claude --model claude-opus-4-6 --iterations 5

# Codex CLI
python3 meta_harness.py --proposer codex --model gpt-5.4 --iterations 5

# Any custom CLI ({prompt} and {cwd} placeholders, or prompt on stdin if omitted)
python3 meta_harness.py --proposer command --proposer-cmd "my-agent --cwd {cwd} --prompt {prompt}"
```

## Adapting To Your Domain

1. Complete `domain_spec.md` using [`../ONBOARDING.md`](../ONBOARDING.md).
2. Replace `load_tasks()` and `evaluate_candidate()` in `evaluate.py` with your domain evaluator (keep final test data outside `--work-dir`).
3. Replace `candidates/baseline.py` with your starting harness.
4. Run 1-2 iterations with `--proposer mock` or your real proposer and inspect `iterations/iter_001/traces.jsonl` before scaling up.
