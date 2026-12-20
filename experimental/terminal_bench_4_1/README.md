# Terminal-Bench 4.1 (Experimental)

Meta-Harness scaffold evolution on Terminal-Bench 4.1 (`terminal-bench/terminal-bench@latest`, 66 tasks, hardened verifiers) using Modal sandboxes and `openai/gpt-6.2-sol`.

## Baselines

Seeded with 8 open-source / Harbor-native harnesses:
- `mini-swe-agent` (primary baseline)
- `terminus-2`
- `pi`
- `kira-baseline` (`agents.baseline_kira:AgentHarness`)
- `openhands`
- `opencode-v2`
- `swe-agent`
- `codex` (upper-bound reference; 61.5% on TB 4.1 with `gpt-6.2-sol`)

## 5-Task Calibration (`openai/gpt-6.2-sol`, Modal)

Measured on 5 tasks (`formal-crypto`, `fp8-rmsnorm-gemm`, `gsea-proteomics`, `vf2-speedup-networkx`, `vllm-deepseek-streaming`):
- `mini-swe-agent`: 2/5 (40%), \$1.46 total (2.99M in / 2.80M cached, 0.07M out)
- `terminus-2`: 1/5 (20%), \$1.05 total (1.56M in / 1.43M cached, 0.06M out)
- `pi`: 1/5 (20%), \$1.31 total (2.99M in / 2.85M cached, 0.07M out)

With >90% prompt caching, a full 66x2 search iteration costs roughly \$28 to \$39 on `gpt-6.2-sol`.

## Quick Start

```bash
./run_tb41.sh --iterations 10 --trials 2 --concurrent 30 --run-name tb41-sol
```
