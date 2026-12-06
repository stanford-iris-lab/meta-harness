# Text Classification

Minimal text classification reference experiment for Meta-Harness. The outer loop writes candidate memory systems to `agents/`; the inner loop evaluates them on the datasets in `config.yaml`.

## Quick Start

Install:

```bash
cd reference_examples/text_classification
uv sync
```

Run one search iteration:

```bash
uv run python meta_harness.py --iterations 1
```

Run one memory system on one dataset:

```bash
RUN=logs/manual
OUT="$RUN/Symptom2Disease/fewshot_all/gemini-3.5-flash-lite"
mkdir -p "$OUT"
PYTHONPATH=.. uv run python -m text_classification.inner_loop \
  --memory fewshot_all \
  --dataset Symptom2Disease \
  --model gemini/gemini-3.5-flash-lite \
  --val-output "$OUT/val.json" \
  --save-memory "$OUT/memory.json"
uv run python benchmark.py --logs-dir "$RUN" --results
```

By default this uses the model in `config.yaml` (`gemini/gemini-3.5-flash-lite`). Model calls go through [llm-provider](https://github.com/yoonholee/llm-provider), so `--model` takes its route names, such as `gpt-6-luna`, `gemini/...`, `anthropic/...` or `together_ai/...`. To target any OpenAI-compatible endpoint, pass its model name with `--api-base`.

Print the benchmark summary:

```bash
uv run python benchmark.py --results
```

Evolution uses validation results only. Finalize a named run explicitly after
selection is complete:

```bash
uv run python meta_harness.py --run-name my-run --test
```

Test results are written under `logs/my-run/results/` and printed at the end.
Finalization permanently blocks more evolution under that run name. The test
data is included in this public repository, so this is operational isolation,
not access control.

Run provider-free tests:

```bash
PYTHONPATH=.. uv run python -m unittest discover -s tests -v
```

## Layout Notes

- `agents/` contains the baselines and generated candidates.
- `.claude/skills/meta-harness/SKILL.md`: main proposer prior used by `meta_harness.py`.

## Runtime And Cost

The release default is a hosted Gemini model, read from `GEMINI_API_KEY`. The paper experiments used a local `vllm` deployment of `gpt-oss-120b`, MXFP4 quantized, with `max-model-len=32768`. To match that setup, serve the model yourself and pass `--model gpt-oss-120b --api-base http://HOST:PORT/v1`. Hosted runs may perform differently from that setup.

llm-provider records every call in a local ledger and enforces spend caps. It refuses a key that has no daily cap in `~/.config/llm-provider/caps.toml` unless the run has a cap, so either add the key there or tag the run and give it a cap:

```bash
export LLM_RUN=text-classification-search LLM_RUN_CAP_USD=25
```

## Release Notes

- `config.yaml` is the source of truth for datasets, models, and active memory systems.
- The public release includes the MCE paper datasets for this experiment under `data/`, so there is no runtime clone step.
- `inner_loop.py` still uses package-mode imports, so the single-candidate command above keeps `PYTHONPATH=..` when run from this directory.
- `benchmark.py` is the sweep/orchestration layer used by `meta_harness.py`; `inner_loop.py` is the single memory-system evaluator that `benchmark.py` dispatches.
