#!/usr/bin/env bash
# Usage: scripts/run_eval.sh <agent_import_path> [hard|full] [runs] [n_concurrent] [extra_harbor_flags...]

set -euo pipefail

AGENT_IMPORT_PATH="${1:?Usage: $0 <agent_import_path> [task_set] [runs] [n_concurrent] [extra_harbor_flags...]}"
TASK_SET="${2:-full}"
RUNS="${3:-2}"
N_CONCURRENT="${4:-50}"
shift "$(( $# < 4 ? $# : 4 ))"
EXTRA_FLAGS=("$@")

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname "$SCRIPT_DIR")"
export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"

# Load local .env (override shell environment)
if [[ -f "$REPO_DIR/.env" ]]; then
    set -a
    # shellcheck source=/dev/null
    source "$REPO_DIR/.env"
    set +a
fi

MODEL="${HARBOR_MODEL:-anthropic/claude-opus-4-6}"
HARBOR_DATASET="${HARBOR_DATASET:-terminal-bench@2.0}"
HARBOR_TIMEOUT_SECONDS="${HARBOR_TIMEOUT_SECONDS:-28800}"
HARBOR_ENVIRONMENT="${HARBOR_ENVIRONMENT:-runloop}"

case "$HARBOR_ENVIRONMENT" in
    runloop|modal) ;;
    *) echo "Unknown HARBOR_ENVIRONMENT '$HARBOR_ENVIRONMENT'. Use: runloop | modal" >&2; exit 1 ;;
esac

if [[ "$AGENT_IMPORT_PATH" == *:* ]]; then
    uv run --project "$REPO_DIR" python "$REPO_DIR/meta_harness.py" --validate-agent "$AGENT_IMPORT_PATH"
fi

# 30-task hard subset for cheaper development and debugging loops.
HARD_TASKS=(
    bn-fit-modify cancel-async-tasks circuit-fibsqrt configure-git-webserver
    dna-assembly extract-moves-from-video feal-differential-cryptanalysis
    feal-linear-cryptanalysis fix-code-vulnerability fix-ocaml-gc
    gpt2-codegolf install-windows-3.11 llm-inference-batching-scheduler
    make-doom-for-mips make-mips-interpreter mcmc-sampling-stan
    model-extraction-relu-logits password-recovery path-tracing
    path-tracing-reverse polyglot-rust-c protein-assembly regex-chess
    sam-cell-seg sparql-university torch-pipeline-parallelism
    torch-tensor-parallelism train-fasttext video-processing write-compressor
)

TASK_FLAGS=()
case "$TASK_SET" in
    hard)
        for t in "${HARD_TASKS[@]}"; do TASK_FLAGS+=(-i "$t"); done ;;
    full)
        ;;  # no task flags: harbor runs the full dataset
    *)
        echo "Unknown task_set '$TASK_SET'. Use: hard | full" >&2; exit 1 ;;
esac

echo "agent:       $AGENT_IMPORT_PATH"
echo "environment: $HARBOR_ENVIRONMENT"
echo "task_set:    $TASK_SET"
echo "model:       $MODEL"
echo "concurrent:  $N_CONCURRENT"
echo "runs:        $RUNS"
echo "timeout:     ${HARBOR_TIMEOUT_SECONDS}s"
echo ""

TIMEOUT_CMD=()
if [[ "${HARBOR_EXTERNAL_TIMEOUT:-0}" != "1" ]]; then
    if command -v timeout >/dev/null 2>&1; then
        TIMEOUT_CMD=(timeout --signal=TERM --kill-after=60 "$HARBOR_TIMEOUT_SECONDS")
    elif command -v gtimeout >/dev/null 2>&1; then
        TIMEOUT_CMD=(gtimeout --signal=TERM --kill-after=60 "$HARBOR_TIMEOUT_SECONDS")
    fi
fi

CMD=(
    uv run --project "$REPO_DIR" harbor run
    --agent "$AGENT_IMPORT_PATH"
    -d "$HARBOR_DATASET"
    -m "$MODEL"
    -e "$HARBOR_ENVIRONMENT"
    -n "$N_CONCURRENT"
    --n-attempts "$RUNS"
    --ak temperature=0.7
)
if [[ ${#TASK_FLAGS[@]} -gt 0 ]]; then
    CMD+=("${TASK_FLAGS[@]}")
fi
if [[ ${#EXTRA_FLAGS[@]} -gt 0 ]]; then
    CMD+=("${EXTRA_FLAGS[@]}")
fi

if [[ ${#TIMEOUT_CMD[@]} -gt 0 ]]; then
    exec "${TIMEOUT_CMD[@]}" "${CMD[@]}"
else
    exec "${CMD[@]}"
fi
