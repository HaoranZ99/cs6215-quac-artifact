"""Score two source-only caller fallbacks where the frozen QuAC candidate list was empty."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from full_study.sources import PROJECTS, run_directory, scoring_bindings
from type_normalization import normalize_type


POLICIES = ("strict", "known_only")
FACTS_FILE = "caller_provenance.json"
CONTROL_FILE = "arm_predictions.json"


def read(path):
    return json.loads(path.read_bytes())


def plan(provenance):
    """Choose the cohort and construct candidate expressions before accessing score files."""
    empty_by_project, proposals = {}, {}
    for project in PROJECTS:
        inputs = run_directory(project) / "inputs"
        raw = (inputs / "slots.json").read_bytes()
        if sha256(raw).hexdigest() != read(inputs / "manifest.json")["output_sha256"]["slots.json"]:
            raise ValueError(f"Routing archive hash mismatch for {project}")
        empty = {row["slot_id"] for row in json.loads(raw)
                 if row["static_rule"] == "no_candidates" and row["static_rank"] is None}
        empty_by_project[project] = empty
        proposed = {}
        for slot_id in sorted(empty.intersection(provenance[project])):
            record = provenance[project][slot_id]
            classes = Counter(w["argument_class"] for w in record["witnesses"])
            if not classes:
                raise ValueError(f"Empty set of witnesses at {slot_id}")
            unknown = record["unresolved_arguments_at_resolved_calls"]
            homogeneous = sorted(classes)[0] if len(classes) == 1 else None
            proposed[slot_id] = {
                "observed_classes": dict(sorted(classes.items())), "unknown_at_resolved_calls": unknown,
                "strict": homogeneous if unknown == 0 else None, "known_only": homogeneous,
            }
        proposals[project] = proposed
    return empty_by_project, proposals


def describe(counts):
    base = {"predicted": counts["control_predicted"], "exact": counts["control_exact"]}
    policies = {}
    for policy in POLICIES:
        added = counts[policy, "added"]
        correct = counts[policy, "correct"]
        all_predictions, all_correct = base["predicted"] + added, base["exact"] + correct
        policies[policy] = {
            "added_predictions": added, "added_exact": correct, "added_mismatches": added - correct,
            "exact_fraction_of_added": correct / added if added else None,
            "remaining_empty": counts["native_empty"] - added,
            "combined_predictions": all_predictions, "combined_exact": all_correct,
            "combined_coverage": all_predictions / counts["scored"],
            "combined_exact_fraction_of_all": all_correct / counts["scored"],
            "combined_exact_fraction_of_predictions": all_correct / all_predictions if all_predictions else None,
        }
    base["coverage"] = base["predicted"] / counts["scored"]
    base["exact_fraction_of_all"] = base["exact"] / counts["scored"]
    base["exact_fraction_of_predictions"] = base["exact"] / base["predicted"] if base["predicted"] else None
    return {"scored": counts["scored"], "native_empty": counts["native_empty"],
            "with_caller_observations": counts["observed"], "multiple_observed_classes": counts["mixed"],
            "combined_control": base, "policies": policies}


def evaluate(wheels):
    empty, proposed = plan(read(HERE / FACTS_FILE)["projects"])
    # Only the scorer below reads the target annotations, aliases and previous outcomes.
    control = read(HERE / CONTROL_FILE)["projects"]
    official = read(HERE / "comparison_results.json")
    summary, scored_proposals, total = {}, {}, Counter()
    for project in PROJECTS:
        scope_by_module = scoring_bindings(project, wheels)
        run = run_directory(project)
        rows = read(run / "score-parameters.json")
        original_empty = {"/".join(row["slot"]) for row in rows if row["baseline_type"] is None}
        if original_empty != empty[project]:
            raise ValueError(f"Native-empty cohort differs from input-only plan: {project}")
        counts, audit = Counter(), {}
        for row in rows:
            slot_id = "/".join(row["slot"])
            touched = control[project].get(slot_id)
            current = touched["cg"] if touched is not None else row["hybrid_type"]
            scope = scope_by_module[row["slot"][0]]
            reference = normalize_type(row["gold_annotation"], scope)
            if reference is None:
                raise ValueError(f"Unrecognized reference at {slot_id}")
            if current is not None and normalize_type(current, scope) is None:
                raise ValueError(f"Cannot normalize control spelling at {slot_id}")
            counts["scored"] += 1
            counts["control_predicted"] += current is not None
            counts["control_exact"] += current is not None and normalize_type(current, scope) == reference
            if slot_id not in empty[project]:
                continue
            if current is not None:
                raise ValueError(f"The frozen combined arm already predicts at {slot_id}")
            counts["native_empty"] += 1
            item = proposed[project].get(slot_id)
            if item is None:
                continue
            counts["observed"] += 1
            counts["mixed"] += len(item["observed_classes"]) > 1
            checked = {}
            for policy in POLICIES:
                choice = item[policy]
                exact = None
                if choice is not None:
                    canonical = normalize_type(choice, scope)
                    if canonical is None:
                        raise ValueError(f"Cannot normalize caller class for {slot_id}")
                    exact = canonical == reference
                    counts[policy, "added"] += 1
                    counts[policy, "correct"] += exact
                checked[policy] = {"choice": choice, "exact": exact}
            audit[slot_id] = {"observed_classes": item["observed_classes"],
                              "unknown_at_resolved_calls": item["unknown_at_resolved_calls"],
                              "developer_annotation": row["gold_annotation"], "decisions": checked}
        saved = official["projects"][project]["arms"]["cg"]
        if (counts["control_predicted"], counts["control_exact"]) != (saved["predicted"], saved["exact"]):
            raise ValueError(f"Combined control differs from archived evaluation: {project}")
        summary[project], scored_proposals[project] = describe(counts), audit
        total.update(counts)
    if (total["scored"], total["native_empty"], total["control_predicted"], total["control_exact"]) != (
        12379, 6037, 6342, 2464
    ):
        raise ValueError("Mismatched benchmark denominator or baseline")
    return {
        "schema": 1, "model_requests": 0, "cohort": "Empty native candidate state in the frozen label-free routing table.",
        "strict": "Emit a class when one nominal class was observed and every resolved call yielded a known argument.",
        "known_only": "Emit a class when all classified arguments share one nominal class; other resolved calls may be unknown.",
        "unseen_calls": "Both policies only describe syntactically resolved calls inside the pinned project. External "
                        "and dynamically dispatched calls can be absent. A named concrete runtime class does not establish "
                        "the complete declared interface, union or generic parameters.",
        "provenance": {"file": FACTS_FILE, "sha256": sha256((HERE / FACTS_FILE).read_bytes()).hexdigest(),
                       "lookup": "projects[project][slot_id].witnesses contains source file, caller and line numbers."},
        "comparison": {"file": CONTROL_FILE, "sha256": sha256((HERE / CONTROL_FILE).read_bytes()).hexdigest(),
                       "arm": "cg", "scope": "All existing predictions are retained. The two fallbacks are separate alternatives."},
        "total": describe(total), "projects": summary, "observed_empty_slots": scored_proposals,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheels-dir", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=HERE / "caller_fallback_results.json")
    args = parser.parse_args()
    result = evaluate(args.wheels_dir)
    with NamedTemporaryFile("w", dir=args.output.parent, encoding="utf-8", delete=False) as output:
        json.dump(result, output, indent=2, ensure_ascii=False, allow_nan=False)
        output.write("\n")
    Path(output.name).replace(args.output)
    print(json.dumps(result["total"], indent=2))
