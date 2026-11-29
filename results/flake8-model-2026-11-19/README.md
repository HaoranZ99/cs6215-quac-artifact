# Flake8 development run

The November 19, 2026 run reranked candidates from Flake8 4.0.1 using SoCLaaS. All 197 scorable parameters entered the comparison. The scorer resolves supported aliases and compares full developer annotations, including generic arguments. All three methods emitted 91 predictions, for 46.2% coverage.

| Method | Exact matches across all 197 parameters | Exact matches across 62 routed parameters | Repairs / regressions vs. previous row |
|---|---:|---:|---:|
| Native QuAC | 37 | 20 | — |
| QuAC with deterministic rules | 39 | 20 | 2 / 0 |
| Add model reranking | 42 | 23 | 3 / 0 |

The static rules repaired `BaseFormatter._write(output)` and `register_preliminary_options(parser)`. Of the 62 routed positions, four had a correct alternative, 20 already had a correct first choice, and 38 had no matching candidate. The model supplied 58 valid rankings and abstained on four positions, where the static predictions were retained. It changed the first choice 14 times, recovering the original annotation three times and switching between mismatches 11 times. Across all 197 parameters, the net improvement was three matches, or 1.52 percentage points. [Score summary](score-summary.json) · [Parameter-level results](score-parameters.json)

| Routed parameter with a matching candidate | Static first choice | First choice after reranking | Exact match |
|---|---|---|---|
| `FileChecker.report(text)` | `re.Pattern` | `str` | Yes |
| `Key.create_from(error)` | `Key` | `Violation` | Yes |
| `matches_filename(logger)` | `logging.LoggerAdapter` | `logging.Logger` | Yes |
| `log_token(log)` | `logging.LoggerAdapter` | `logging.LoggerAdapter` | No |

`FileChecker.report` unpacks two values from `text.split(' ', 1)`. Choosing `str` fits the call. Both `Logger` and `LoggerAdapter` support the logging methods used in the other examples, so the calls alone do not distinguish them. Choosing `Logger` recovers the annotation in `matches_filename`. None of the 62 inputs had constructor evidence from callers under the extraction rules, so this run measures reranking with local source and candidate types.

## Frozen configuration

The ten-package study reused the [prompt and request settings](../../rerank_protocol.json) and [freeze manifest](freeze.json). The provider returned `deepseek-v4.1-flash-1017`. The temperature was zero and reasoning mode was disabled. Each batch contained at most four positions, with at most 2,048 output tokens. All 16 batches succeeded on their first attempt and consumed 20,151 input tokens and 2,247 output tokens. The serial model calls took 131.502 seconds in total. [Request summary](requests-summary.json) · [Archived batches](batches/)

A position is identified by its module, class or global scope, function and parameter. Positions are sorted by that tuple and batched within each project. The input retains complete QuAC candidate types and their ranking identifiers. A position reaches the model only if it is uniquely identifiable, remains unresolved by the static rules, and has at least two candidates after known conflicts are filtered. An inconclusive signature check is recorded as `unknown`. Input excerpts mask signature annotations, local type annotations and docstrings. Each excerpt is limited to 1,800 characters and each line to 280 characters. Caller evidence includes only constructor types and observed call counts extracted by the existing rules. [Input manifest and budget](inputs/manifest.json)

The model may abstain or return a permutation of every candidate identifier at a position. An unknown position or malformed JSON triggers fallback for the batch. Missing or duplicate positions, invalid candidates and incomplete rankings trigger fallback for the affected position. Confirmed request failures retain the static results and record the failure status. An HTTP 429 can be retried once within the configured wait limit. Network or credential problems pause a live run so it can resume from existing batches.

## Replay the Flake8 run

Run these commands from the repository root in a Python environment with Flake8 4.0.1 installed. The replay uses saved responses and makes no model requests. The [root README](../../README.md) also documents the full ten-package replay.

```sh
run=results/flake8-model-2026-11-19
shasum -a 256 -c "$run/checksums.sha256"
python -B -m unittest test_model_rerank
python -B run_model_rerank.py --inputs "$run/inputs/model-inputs.json" --run-dir "$run" \
  --replay --expected-backend deepseek-v4.1-flash-1017
flake8_source=$(python -c 'from importlib.metadata import distribution; print(distribution("flake8").locate_file("flake8"))')
python -B model_scoring.py --source-dir "$flake8_source" --offline-dir results/flake8-2026-11-18 \
  --slots "$run/inputs/slots.json" --predictions "$run/predictions.json" --output-dir "$run"
```

The input can also be rebuilt with `python -B model_inputs.py --quac-checkout /path/to/quac --output-dir /new/input/directory` using the frozen offline candidates and QuAC at commit `148886944fb193ed0d061a58b2db8c812479319a`. The original collection ran on Python 3.13.5. [Dependency versions and source hashes](../flake8-2026-11-18/summary.json)
