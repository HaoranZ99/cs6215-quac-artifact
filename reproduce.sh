#!/bin/sh
# Replay the three result stages from archived QuAC candidates and model responses.
# Verify the inputs in a temporary local clone, compare regenerated files with
# their archived counterparts, and check the headline numbers in Tables 1–3.
# The replay uses only the Python standard library and needs no network access.
#
# Usage: sh reproduce.sh            (uses python3 on PATH)
#        PYTHON=python3.13 sh reproduce.sh
set -eu

ROOT=$(cd "$(dirname "$0")" && pwd)
PY=${PYTHON:-python3}

"$PY" -B - <<'PY'
import sys
if sys.version_info < (3, 13):
    print(f"warning: tested with CPython 3.13.5 and 3.14.6, found {sys.version.split()[0]}",
          file=sys.stderr)
PY

# Verify and replay the same committed snapshot without modifying the checkout.
work=$(mktemp -d)
git clone --quiet --local "$ROOT" "$work/artifact"
cd "$work/artifact"

echo "== [0/3] Verify inputs"
"$PY" -B -m unittest -q test_model_rerank
"$PY" -B full_study/sources.py verify --wheels-dir data/wheels >/dev/null
"$PY" -B - <<'PY'
from pathlib import Path
from abstention_study.heldout_sources import PROJECTS, verified_sources
for project in PROJECTS:
    print(f"   {project}: verified {len(verified_sources(project, Path('data/wheels')))} source files")
PY

echo "== [1/3] Replay the frozen reranker on ten packages"
for run in results/flake8-model-2026-11-19 \
    results/main-model-2026-11-19/*/ results/extension-2026-11-19/*/
do
    "$PY" -B run_model_rerank.py \
        --inputs "$run/inputs/model-inputs.json" \
        --run-dir "$run" --replay \
        --expected-backend deepseek-v4.1-flash-1017 >/dev/null
done
"$PY" -B summarize_ten_projects.py --format json > "$work/reranking.json"
cmp "$work/reranking.json" results/ten-project-model-2026-11-19.json
git diff --exit-code --stat -- results

echo "== [2/3] Rebuild caller evidence and union candidates"
"$PY" -B full_study/caller_study.py --wheel-dir data/wheels >/dev/null
"$PY" -B full_study/candidate_study.py --wheels-dir data/wheels >/dev/null
"$PY" -B full_study/neural_unions.py >/dev/null
"$PY" -B full_study/method_comparison.py >/dev/null
"$PY" -B full_study/score_comparison.py --wheels-dir data/wheels >/dev/null
"$PY" -B full_study/caller_fallback.py --wheels-dir data/wheels >/dev/null

echo "== [3/3] Rebuild and score recovery at empty positions"
"$PY" -B abstention_study/prepare_inputs.py --cohort all \
    --wheels-dir data/wheels --heldout-wheels-dir data/wheels >/dev/null
"$PY" -B abstention_study/run.py --cohort development >/dev/null
"$PY" -B abstention_study/run.py --cohort heldout >/dev/null
"$PY" -B abstention_study/score.py \
    --wheels-dir data/wheels --heldout-wheels-dir data/wheels >/dev/null
"$PY" -B full_study/posthoc_controls.py --wheels-dir data/wheels > "$work/posthoc.json"
git diff --exit-code --stat -- full_study abstention_study

echo "== Check reported numbers"
"$PY" -B - "$work" <<'PY'
import json
from pathlib import Path
import sys

work = Path(sys.argv[1])

def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


rerank = load(work / "reranking.json")["total"]["scores"]["arms"]
paired = load(work / "artifact/full_study/comparison_results.json")["total"]["arms"]
cohorts = load(work / "artifact/abstention_study/results.json")["cohorts"]
posthoc = load(work / "posthoc.json")

def empty(cohort, method):
    scores = cohorts[cohort]["partitions"]["all_empty"]["methods"][method]
    return scores["exact"], scores["mismatch"]


checks = [
    ("Table 1  native QuAC", rerank["baseline"]["exact"], 2112),
    ("Table 1  + static checks", rerank["static"]["exact"], 2117),
    ("Table 1  + model rerank", rerank["hybrid"]["exact"], 2455),
    ("Table 1  R / R+C / R+U / R+C+U",
     tuple(paired[k]["exact"] for k in ("r", "c", "g", "cg")), (2457, 2457, 2464, 2464)),
    ("Table 2  strict consensus (dev)", empty("development", "strict_static"), (117, 35)),
    ("Table 2  local model (dev)", empty("development", "local"), (2321, 537)),
    ("Table 2  model + callers (dev)", empty("development", "caller"), (2349, 566)),
    ("Table 2  local / callers (held-out)",
     (empty("heldout", "local")[0], empty("heldout", "caller")[0]), (86, 86)),
    ("Sec 4.4  full pipeline exact / predictions",
     tuple(cohorts["development"]["whole_population"]["caller"]["prior_control"][k]
           for k in ("exact", "emitted")), (4813, 9257)),
    ("Table 3  all-facts union final exact", posthoc["all_facts"]["direct_exact"], 2465),
    ("Table 3  local model + rule (dev)",
     tuple(posthoc["recovery"]["development"]["local_then_strict"][k]
           for k in ("exact", "mismatch", "empty")), (2345, 565, 3127)),
]
failed = 0
for name, got, want in checks:
    ok = got == want
    failed += not ok
    print(f"   {'ok  ' if ok else 'FAIL'} {name}: {got}" + ("" if ok else f" (expected {want})"))
sys.exit(1 if failed else 0)
PY

echo "All stages reproduced. Regenerated outputs: $work/artifact"
