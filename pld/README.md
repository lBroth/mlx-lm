# Prompt-lookup speculation over exact hybrid-cache rollback

Prompt-lookup decoding for hybrid-GDN models (Qwen3-Next / Qwen3.5 family) in MLX, built on the exact speculative rollback API proposed in [ml-explore/mlx-lm#1486](https://github.com/ml-explore/mlx-lm/pull/1486). One implementation file, one validation suite, measured results on an 80B target.

Hybrid-GDN caches are not trimmable, so on stock mlx-lm every speculative path raises a `ValueError` for these models. The rollback API makes rejection exact: attention layers trim, GDN layers replay the accepted prefix through the same kernel from stashed inputs, bit-exact by construction. This repo is the standalone harness that motivated that API; it monkey-patches the hooks into `mlx_lm` at runtime, so it runs against stock `mlx-lm` plus the #1486 branch or entirely on its own.

## Measured (Qwen3-Coder-Next 80B, 3-bit, M5 Pro 48 GB, 2026-07-25)

| case | vanilla | PLD K=16 | speedup | accept |
|---|---|---|---|---|
| verbatim-small | 81.8 tok/s | 257.2 | 3.15x | 96.1% |
| edit-small | 82.5 | 172.3 | 2.09x | 75.6% |
| verbatim-big | 82.2 | 297.1 | 3.62x | 95.5% |
| edit-big | 81.8 | 254.7 | 3.11x | 88.6% |
| scratch | 83.3 | 86.4 | 1.04x | 44.8% |

Output is token-identical to plain greedy decode on every case except `scratch`, where rare near-tie flips are allowed and bounded (M5 GEMM T>1 vs GEMV T=1 numeric drift, quality-neutral, see the `identity` and `quality` gates). These are the 2026-07-25 re-validation numbers, in `results/revalidation-2026-07-25.json`; the original 2026-07-02 run is in `results/bench-2026-07-02.json` and reads slightly higher on edit-small (2.5x), the rest within a few percent.

The interesting row is the last one: on from-scratch generation prompt lookup finds little to accept and the loop costs about nothing (1.04x). The wins live exactly where agentic and edit workloads live, in re-emitting and lightly modifying text that is already in context.

## Reproduce

```bash
pip install mlx-lm  # >= 0.31, Apple Silicon
python pld_validate.py --gates identity,bench   # ~80s after model load, 33 GB download
python pld_validate.py --gates all              # full 11-gate record, hours
```

The default model is `NexVeridian/Qwen3-Coder-Next-3bit`. `pld_validate.py` gates, in dependency order: `echo` (bit-exact tail independence of the rollback), `identity` (PLD == vanilla token for token), `baseline` (our vanilla loop == `stream_generate`, anti-inflation), `bench` (the table above), plus `sweep`, `adversarial`, `editbench`, `quality` (HumanEval pass@1 unchanged), `dist` (temperature sampling, first-token distributions). The extra `*.py` files here are the edit-task payloads `editbench` renames functions in; they are analysis scripts from the same investigation and any real Python files work in their place.

## Relationship to mlx-lm

- [#1486](https://github.com/ml-explore/mlx-lm/pull/1486) is the cache API this needs in-tree: exact rollback for hybrid and wrapped caches, model-agnostic.
- [#1297](https://github.com/ml-explore/mlx-lm/pull/1297) is the existing in-tree prompt-lookup proposal; on hybrid caches it snapshots by deepcopy and re-forwards accepted tokens, and the rollback API replaces both with an exact in-place rollback.
- With #1486 merged, the natural next step is porting this loop's proposer (indexed n-gram lookup, adaptive K) onto the in-tree speculative path rather than shipping a second loop.

Measured on the upstream path directly (2026-07-25, rebased branch): stock main raises `ValueError` for these models, reproduced; #1486's branch runs classic draft-model speculation on the same 80B with a Qwen3-0.6B draft at 81.0 to 106.7 tok/s decode (1.32x) on a verbatim-copy prompt, greedy outputs agreeing on 537 of 538 tokens (one newline-placement near-tie).
