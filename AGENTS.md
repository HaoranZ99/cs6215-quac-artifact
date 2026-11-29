# Agent instructions

This repository is the artifact for a CS6215 study that extends the QuAC static type inferencer for Python with LLM reranking, branch-derived union candidates, caller evidence, and LLM recovery where QuAC gives no candidate. `README.md` is the authoritative human guide. This file tells a coding agent (Codex, Claude Code, or similar) how to reproduce and inspect the results with minimal guidance.

## Replay the reported results

Requirements: macOS or Linux, Git, CPython 3.13 (3.13.5 and 3.14.6 are tested). No third-party packages, network access, API key or GPU are needed.

```sh
sh reproduce.sh                       # or: PYTHON=python3.13 sh reproduce.sh
```

The script takes about one minute. It works in a temporary local clone of the committed checkout.

1. Verifies the SHA-256 of the wheels and each manifest-listed source file.
2. Replays all three stages from the archived QuAC candidates and model responses.
3. Compares the regenerated tracked files and reranking summary with the archived copies.
4. Checks the headline numbers in Tables 1–3 of the report, including 2,112 native matches, 2,455 after fixed-list reranking, 2,464 after the paired extensions, and 4,813 for the full pipeline.

Success ends with `All stages reproduced.` To run one stage at a time, follow the three numbered sections in `README.md`.

## Ground rules

- Replay is the default. Never pass `--live`, and never run `run_model_rerank.py` without `--replay`, unless the user explicitly asks for fresh inference and has supplied SoCLaaS credentials. Fresh inference costs tokens and may not reproduce the archived decisions. See "Fresh model inference" in `README.md`.
- Keep `results/`, `full_study/responses/`, `abstention_study/responses/`, and `data/` intact in the main checkout. Work in a temporary clone when replaying or experimenting.
- Never write API keys into the repository. Credentials are read from environment variables or from `../secrets/.secrets`, a file outside this checkout.
- During offline replay, read benchmark wheels as ZIP data without installing or importing the packages.

## Where things are

| Question | Look in |
| --- | --- |
| Prompts sent to the model | `rerank_protocol.json` (reranker), `full_study/neural_unions.py` (`SYSTEM`, branch-fact selection), `abstention_study/protocol.json` (recovery) |
| Static checks before reranking | `constructor_rule.py`, `usage_rule.py` |
| Masked model inputs | `model_inputs.py`; per-package inputs under the reranker run directories in `results/` and under `abstention_study/inputs/` |
| Caller analysis and union construction | `full_study/caller_study.py`, `full_study/candidate_study.py`, `full_study/neural_unions.py` |
| Scoring and type normalization | `type_normalization.py`, `model_scoring.py`, `full_study/score_comparison.py`, `abstention_study/score.py` |
| Per-parameter decisions | `full_study/arm_predictions.json`, `abstention_study/predictions/<project>.json`, `results/*/<project>/score-parameters.json` |
| Aggregate results | `results/ten-project-model-2026-11-19.json`, `full_study/comparison_results.json`, `abstention_study/results.json` |
| Fresh QuAC baseline collection | `abstention_study/heldout/README.md` (full commands), `results/offline-2026-11-18/README.md` |
| Early Sphinx-only experiment that overrides the ranker with caller evidence (its masker and helpers are reused by `full_study/caller_study.py`) | `exploratory/caller_context.py` |

A parameter is identified as `module/namespace/function/parameter`, for example `sphinx.util.inventory/InventoryFile/load_v1/stream`. Search for that identifier in the files above to follow a case from QuAC candidates through the model decision to its score.
