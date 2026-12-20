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

# OpenCode (75+ providers including Ollama, DeepSeek, OpenRouter)
python3 meta_harness.py --proposer opencode --model openrouter/deepseek/deepseek-r1 --iterations 5

# Gemini CLI
python3 meta_harness.py --proposer gemini --model gemini-2.5-pro --iterations 5

# Any custom CLI ({prompt} and {cwd} placeholders, or prompt on stdin if omitted)
python3 meta_harness.py --proposer command --proposer-cmd "my-agent --cwd {cwd} --prompt {prompt}"
```

## Evaluating Open-Weight / Local Models (`OPENAI_BASE_URL`)

In `reference_examples/text_classification/llm.py` (or your own `evaluate.py`), set `OPENAI_BASE_URL` to evaluate any OpenAI-compatible server (vLLM, Ollama, OpenRouter) without code changes:

```bash
# Local Ollama
export OPENAI_BASE_URL=http://localhost:11434/v1
uv run python meta_harness.py --model qwen3:32b --iterations 2

# Local vLLM
export OPENAI_BASE_URL=http://localhost:8000/v1
uv run python meta_harness.py --model Qwen/Qwen3-32B --iterations 2

# OpenRouter
export OPENAI_BASE_URL=https://openrouter.ai/api/v1
export OPENAI_API_KEY="$OPENROUTER_API_KEY"
```

## Adapting To Harbor Benchmarks & Open-Source Harnesses

To run Meta-Harness on any Harbor-hosted benchmark (Terminal-Bench 3/4, SWE-bench Verified/Pro, LiveCodeBench), replace `evaluate_candidate()` in `evaluate.py` with a call to `harbor run -d <dataset@version> --agent-import-path <candidate_module>:<AgentClass>` and parse the resulting `result.json` + task trajectories into `traces.jsonl`.

Instead of starting from a blank baseline, you can seed `candidates/` with open-source agent harnesses supported by Harbor (`mini-swe-agent`, `opencode`, `pi`, `openhands`) and let the proposer evolve the strongest starting scaffold.

## Adapting To Your Domain

1. Complete `domain_spec.md` using [`../ONBOARDING.md`](../ONBOARDING.md).
2. Replace `load_tasks()` and `evaluate_candidate()` in `evaluate.py` with your domain evaluator (keep final test data outside `--work-dir`).
3. Replace `candidates/baseline.py` with your starting harness.
4. Run 1-2 iterations with `--proposer mock` or your real proposer and inspect `iterations/iter_001/traces.jsonl` before scaling up.
