# Recovering Python Parameter Types When Static Analysis Has Few or No Candidates

This repository is the reproducibility artifact for Haoran Zheng's CS6215 individual project at the National University of Singapore. It extends Quick Attribute-Centric Type Inference for Python (QuAC) with static checks, model reranking, branch-derived union candidates, and type recovery using local code and optional caller evidence. The scorer compares each prediction with the developer's complete normalized annotation, including generic arguments and union members.

The ten development packages contribute 12,379 annotated parameters, including 6,037 where native QuAC has no prediction. The recovery study additionally tests 126 empty positions in two held-out packages, packaging 23.2 and pluggy 1.3.0.

## Quick start

```sh
sh reproduce.sh            # or: PYTHON=python3.13 sh reproduce.sh
```

This command verifies the inputs and replays the three result stages from archived QuAC candidates and model responses in a temporary local clone. It compares the regenerated tracked files and reranking summary with the archived copies and checks the headline numbers in Tables 1–3 of the report. Allow about one minute. Replay needs no network access, credentials or third-party packages. Coding agents such as Codex or Claude Code can start from [`AGENTS.md`](AGENTS.md).

## Repository layout

| Path | Contents |
| --- | --- |
| [`results/`](results/) | Original QuAC candidates and scoring references, prepared inputs, archived model batches, predictions, scores, and the ten-package reranking summary |
| [`full_study/`](full_study/) | Caller analysis, construction and selection of union candidates, paired reranking, archived responses, scoring, and post hoc controls |
| [`abstention_study/`](abstention_study/) | Frozen recovery prompt and inputs, held-out baseline data, model response archives, predictions, and development and held-out scores |
| [`data/`](data/README.md) | Original PyPI wheels, source provenance, and required upstream license materials |
| [`rerank_protocol.json`](rerank_protocol.json) | Frozen reranker prompt and request settings |
| [`run_model_rerank.py`](run_model_rerank.py) and [`summarize_ten_projects.py`](summarize_ten_projects.py) | Original reranker and ten-package score audit |
| [`constructor_rule.py`](constructor_rule.py), [`usage_rule.py`](usage_rule.py) | Static constructor and method-signature checks applied before reranking |
| [`exploratory/`](exploratory/) | Early Sphinx-only experiment that overrides the ranker with caller evidence. Its masker and helpers are reused by `full_study/caller_study.py` |
| [`reproduce.sh`](reproduce.sh), [`AGENTS.md`](AGENTS.md) | One-command offline reproduction and instructions for coding agents |

The three model prompts are the `system` field of [`rerank_protocol.json`](rerank_protocol.json) (fixed-list reranking), `SYSTEM` in [`full_study/neural_unions.py`](full_study/neural_unions.py) (branch-fact selection), and the `system` field of [`abstention_study/protocol.json`](abstention_study/protocol.json) (recovery at empty positions).

The baseline is the [upstream QuAC analyzer](https://github.com/jifengwu2k/quac) at commit `148886944fb193ed0d061a58b2db8c812479319a`. The ten development releases follow Table 1 of the [QuAC paper](https://www.carolemieux.com/quac_oopsla_2024.pdf#page=15) and its [companion artifact](https://doi.org/10.5281/zenodo.13367665).

## Environment and input verification

Use a POSIX shell on Linux or macOS, Git, and CPython 3.13. The original QuAC collection used CPython 3.13.5. The offline procedure uses only the Python standard library and was also verified with CPython 3.14.6. It reads benchmark source directly from the wheels and replays archived DeepSeek responses without credentials or an LLM service. Start at the root of a Git checkout.

```sh
python3 --version
python3 -B -m unittest test_model_rerank
python3 -B full_study/sources.py verify --wheels-dir data/wheels
python3 -B - <<'PY'
from pathlib import Path

from abstention_study.heldout_sources import PROJECTS, verified_sources

for project in PROJECTS:
    sources = verified_sources(project, Path("data/wheels"))
    print(f"{project}: verified {len(sources)} source files")
PY
```

The verification commands check the wheel and source-file SHA-256 hashes against the [development and scoring manifest](full_study/wheels.json) and the [held-out manifest](abstention_study/heldout/selection.json). The wheels are original, unmodified distributions and retain their upstream notices. The manifests also record the exact upstream URLs. Source fragments and annotations in the processed JSON derive from those packages. [Data provenance and upstream licenses](data/README.md)

## Reproduce the reported results offline

### 1. Replay the original reranker

Run all ten package archives. A local clone keeps the reference checkout available for comparison and gives the replay commands a place to write their outputs.

```sh
work=$(mktemp -d)
git clone --local . "$work/artifact"
cd "$work/artifact"

for run in results/flake8-model-2026-11-19 \
    results/main-model-2026-11-19/*/ results/extension-2026-11-19/*/
do
    python3 -B run_model_rerank.py \
        --inputs "$run/inputs/model-inputs.json" \
        --run-dir "$run" --replay \
        --expected-backend deepseek-v4.1-flash-1017 >/dev/null || exit
done

python3 -B summarize_ten_projects.py --format json > "$work/reranking.json"
cmp "$work/reranking.json" results/ten-project-model-2026-11-19.json
git diff --exit-code -- results
```

The audit recomputes scores from the frozen references and verified predictions. Across 12,379 parameters, the native baseline, static checks, and model reranker match **2,112**, **2,117**, and **2,455** annotations, respectively. The model received 4,397 parameters in 1,103 batches. Per-package rows and resource usage are in the [archived summary](results/ten-project-model-2026-11-19.json).

### 2. Rebuild caller evidence and union candidates

Continue in the temporary checkout made above. The branch-fact and reranking commands check their regenerated decisions against the saved outputs. Scoring reloads reference annotations from the original wheels.

```sh
python3 -B full_study/caller_study.py --wheel-dir data/wheels
python3 -B full_study/candidate_study.py --wheels-dir data/wheels
python3 -B full_study/neural_unions.py
python3 -B full_study/method_comparison.py
python3 -B full_study/score_comparison.py --wheels-dir data/wheels
python3 -B full_study/caller_fallback.py --wheels-dir data/wheels
```

In [the paired comparison](full_study/comparison_results.json), keys `r`, `c`, `g`, and `cg` represent the refreshed reranker, added caller evidence, added union candidates, and both interventions. They match **2,457**, **2,457**, **2,464**, and **2,464** annotations, respectively. [Caller evidence and branch-fact provenance](full_study/README.md) links the scored cases to source locations and model decisions.

### 3. Rebuild and score recovery at empty positions

The same wheel directory supplies both cohorts. The recovery commands reconstruct requests and check their hashes before using saved responses.

```sh
python3 -B abstention_study/prepare_inputs.py --cohort all \
    --wheels-dir data/wheels --heldout-wheels-dir data/wheels
python3 -B abstention_study/run.py --cohort development
python3 -B abstention_study/run.py --cohort heldout
python3 -B abstention_study/score.py \
    --wheels-dir data/wheels --heldout-wheels-dir data/wheels
python3 -B full_study/posthoc_controls.py --wheels-dir data/wheels > "$work/posthoc.json"
git diff --exit-code -- full_study abstention_study
```

On the 6,037 development abstentions, the local-only and caller-aware models match **2,321** and **2,349** annotations. Across all 12,379 development parameters, the combined pipeline matches **4,813**. On the 126 held-out abstentions, each model matches **86**. [Recovery scores](abstention_study/results.json) contain per-package results, coverage, disagreements, caller-evidence strata, and request counts. The post hoc script recomputes the control that combines all recognized branch types and the policy that consults callers only after the local model leaves a position empty.

## Collect the upstream QuAC baseline

The replay above starts from the archived baseline candidates. A fresh baseline collection uses a separate QuAC checkout, Python 3.13.5, and the historical package dependencies. See the [held-out collection commands and dependency pins](abstention_study/heldout/README.md) for a full example with packaging and pluggy. The ten development runs have separate environments. The [Flake8 manifest](results/flake8-2026-11-18/summary.json), [Click, Flask, and urllib3 offline notes](results/offline-2026-11-18/README.md), and [six-package environment manifests](results/extension-2026-11-19/environment-locks.json) record their versions. The collection entry points are `run_pilot.py`, `run_offline_suite.py`, and `run_extension_preflight.py`. QuAC can select different top candidates when candidates tie across processes. The archived run defines the inputs for the reported comparisons.

To run `verify_extension_run.py` after collecting fresh baselines, copy the six-package environment manifest and fill each project's `python_executable` and `collection_directory` with your local paths. Pass the copy with `--environment-locks`. The version pins and archived scores are available as published.

## Fresh model inference

The original runs used NUS SoCLaaS and received responses from `deepseek-v4.1-flash-1017`. Fresh inference requires `curl`, network access and a SoCLaaS API key. Record fresh results as a new run because repeated requests may yield different outputs. The [SoCLaaS API guide](https://soclaas.comp.nus.edu.sg/guides/api.html) explains how to obtain a key. The key portal requires the NUS network or VPN. The API gateway is reachable from the internet.

**Provider settings.** [`model_transport.py`](model_transport.py) first looks for the three settings in `../secrets/.secrets`, a `KEY=value` file outside the checkout. For any missing settings, it reads the environment. Keep credentials out of Git.

```sh
export OPENAI_BASE_URL=https://soclaas-api.comp.nus.edu.sg/v1   # the only accepted endpoint
export OPENAI_MODEL=x-test-2                                     # request alias frozen in rerank_protocol.json
export OPENAI_API_KEY=...                                        # from the SoCLaaS portal; never commit it
```

The runners check the endpoint and alias before sending requests. Stages 2 and 3 check the returned backend against `deepseek-v4.1-flash-1017`. The stage 1 command below supplies the same check with `--expected-backend`. If the original alias or backend is unavailable, preserve the archived protocol and configure the new alias and backend in a separate experimental copy.

**Requests and caching.** Requests use temperature 0, JSON output mode, `reasoning_effort: none` and at most 2,048 output tokens. Batches contain at most four parameters for reranking and branch selection and twelve for recovery. The original reranker caches numbered batches in its run directory and checks each batch's protocol and message fingerprint. Stages 2 and 3 cache responses by request SHA-256. Their `--plan` option reports the request counts without making model calls.

**Stage 1.** From the repository root, use a new run directory. The example runs Click and scores the resulting predictions against the frozen routing table and the source extracted from the bundled wheel.

```sh
work=$(mktemp -d)
click_inputs=results/main-model-2026-11-19/click/inputs
python3 -B run_model_rerank.py --inputs "$click_inputs/model-inputs.json" \
    --run-dir "$work/click-run" --expected-backend deepseek-v4.1-flash-1017
python3 -m zipfile -e data/wheels/click-8.1.6-py3-none-any.whl "$work/click-source"
python3 -B main_project_scoring.py --project click --source-dir "$work/click-source/click" \
    --slots "$click_inputs/slots.json" --predictions "$work/click-run/predictions.json" \
    --output-dir "$work/click-scores"
```

**Stages 2 and 3.** Use separate local clones. In the paired reranking clone, moving aside the cache forces new requests for branch selection and the paired comparisons. In the recovery clone, the scorer loads the archived stage 2 combined predictions for the whole-package comparison and checks their total. Moving aside only the recovery cache preserves that control.

```sh
work=$(mktemp -d)
git clone --local . "$work/paired"
(
    set -e
    cd "$work/paired"
    mv full_study/responses "$work/paired-archived-responses"
    python3 -B full_study/neural_unions.py --plan
    python3 -B full_study/neural_unions.py --live
    python3 -B full_study/method_comparison.py --live
    python3 -B full_study/score_comparison.py --wheels-dir data/wheels
)

git clone --local . "$work/recovery"
(
    set -e
    cd "$work/recovery"
    mv abstention_study/responses "$work/recovery-archived-responses"
    python3 -B abstention_study/run.py --cohort development --live
    python3 -B abstention_study/run.py --cohort heldout --live
    python3 -B abstention_study/score.py \
        --wheels-dir data/wheels --heldout-wheels-dir data/wheels
)
```

The original study used about 3.25 million provider-reported tokens across all stages. The report gives a breakdown by stage.
