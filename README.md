# Recovering Python Parameter Types When Static Analysis Has Few or No Candidates

This repository is the reproducibility artifact for Haoran Zheng's CS6215 individual project at the National University of Singapore. It extends Quick Attribute-Centric Type Inference for Python (QuAC) with static checks, model reranking, branch-derived union candidates, and type recovery using local code and optional caller evidence. The scorer compares each prediction with the developer's complete normalized annotation, including generic arguments and union members.

The ten development packages contribute 12,379 annotated parameters, including 6,037 where native QuAC has no prediction. The recovery study additionally tests 126 empty positions in two held-out packages, packaging 23.2 and pluggy 1.3.0.

## Repository layout

| Path | Contents |
| --- | --- |
| [`results/`](results/) | Original QuAC candidates and scoring references, prepared inputs, archived model batches, predictions, scores, and the ten-package reranking summary |
| [`full_study/`](full_study/) | Caller analysis, construction and selection of union candidates, paired reranking, archived responses, scoring, and post hoc controls |
| [`abstention_study/`](abstention_study/) | Frozen recovery prompt and inputs, held-out baseline data, model response archives, predictions, and development and held-out scores |
| [`data/`](data/README.md) | Original PyPI wheels, source provenance, and required upstream license materials |
| [`rerank_protocol.json`](rerank_protocol.json) | Frozen reranker prompt and request settings |
| [`run_model_rerank.py`](run_model_rerank.py) and [`summarize_ten_projects.py`](summarize_ten_projects.py) | Original reranker and ten-package score audit |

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

The original model runs used NUS SoCLaaS with the frozen request settings and the returned model version `deepseek-v4.1-flash-1017`. The archived responses support verification of the reported run. New inference through the provider requires a separate SoCLaaS account and may yield different outputs.
