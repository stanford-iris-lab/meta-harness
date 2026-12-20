#!/usr/bin/env bash
# Launch Terminal-Bench 4.1 Meta-Harness evolution on Modal with gpt-6.2-sol.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TB2_DIR="$SCRIPT_DIR/../../reference_examples/terminal_bench_2"

export HARBOR_DATASET="${HARBOR_DATASET:-terminal-bench/terminal-bench@latest}"
export HARBOR_ENVIRONMENT="${HARBOR_ENVIRONMENT:-modal}"
export HARBOR_MODEL="${HARBOR_MODEL:-openai/gpt-6.2-sol}"
export OPENAI_API_KEY="${OPENAI_API_KEY_ALLEN:-${OPENAI_API_KEY:-}}"

cd "$TB2_DIR"
exec uv run --no-project --with 'harbor[modal]' --with python-dotenv --with pyyaml \
  python meta_harness.py --tb41 "$@"
