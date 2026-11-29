# Reproducing the held-out QuAC baselines

Packaging 23.2 implements parsers for Python packaging standards. Pluggy 1.3.0 implements plugin and hook dispatch. Both distributions ship typed, pure-Python source. We fixed these projects and versions before observing any results from either. Both are outside the previous ten-project evaluation and the benchmarks in Table 1 of the [QuAC paper](https://www.carolemieux.com/quac_oopsla_2024.pdf#page=15). This establishes project-level separation from the study's earlier experiments. Model pretraining exposure is unknown.

Starting at the repository root, use CPython 3.13.5, Git and a new working directory. The original collection ran on macOS with an Intel Python interpreter. The analyzer source and benchmark modules remain outside the repository. No LLM service is used by these commands.

```sh
work=$(mktemp -d)
python3.13 -m venv "$work/env"
py="$work/env/bin/python"
"$py" -m pip install --only-binary=:all: networkx==3.7 numpy==2.5.5 ordered-set==4.1.0 pandas==3.1.1 scipy==1.18.1 typeshed-client==2.15.0 typing-extensions==4.16.0 python-dateutil==4.0.0 tzdata==2026.6
wheels_dir="$PWD/data/wheels"
git clone https://github.com/jifengwu2k/quac.git "$work/quac"
git -C "$work/quac" checkout --detach 148886944fb193ed0d061a58b2db8c812479319a
for project in packaging pluggy; do
  "$py" -B abstention_study/heldout_baseline.py collect \
    --project "$project" --quac-checkout "$work/quac" --wheels-dir "$wheels_dir" \
    --work-dir "$work/collection/$project" --output-dir "$work/results/$project"
done
```

The collector checks wheel and source hashes against `selection.json`, removes function-signature annotations with the historical masker, runs the pinned upstream CLI and verifies that each imported benchmark module came from the masked tree. The scoring process uses the original normalized exact-match definition. Only explicit, nontrivial, normalizable annotations with a unique parameter identity in the native QuAC universe enter the denominator. Each project's manifest lists exclusions, source hashes, dependency versions and output hashes. QuAC can vary its top class choice on ties across processes. The first recorded run defines the evaluation input.

- `native.json` is the upstream nested prediction file for parameters and returns. An empty native list denotes abstention.
- `inputs.json` contains the scored slot IDs and first-choice native types. A JSON null marks an eligible abstention. Use this file when constructing model inputs.
- `score-reference.json` pairs those slots with original developer annotations for offline scoring.
- `selection.json` identifies both pinned wheels and all analyzed source files. Native diagnostics and masked inputs are regenerated under the working directory.

A second process reproduced the same 76 empty slots in packaging and 50 in pluggy. Both runs matched 47 of 186 packaging annotations and 4 of 76 pluggy annotations. Eight packaging top-choice spellings changed at other scored parameters. All pluggy scored predictions were stable. The native analyzer logged missing Typeshed definitions for some classes while successfully importing all subject modules. The independently checked counts and second-run hashes are in `verification.json`.
