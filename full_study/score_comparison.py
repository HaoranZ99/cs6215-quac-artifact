"""Score frozen, completed type choices for four arms using the original reference.

python -B full_study/score_comparison.py --wheels-dir DIRECTORY \
    --predictions full_study/arm_predictions.json --output full_study/comparison_results.json
"""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from type_normalization import normalize_type
from sources import PROJECTS, run_directory, scoring_bindings

EXPERIMENT = ("r", "c", "g", "cg")
ARMS = ("quac", "static", "archive", *EXPERIMENT)
COMPARISONS = (("archive", "r"), ("r", "c"), ("r", "g"), ("r", "cg"),
               ("c", "cg"), ("g", "cg"), ("quac", "cg"), ("static", "cg"), ("archive", "cg"))
SOURCES = {"rule", "neural"}


def read(path):
    return json.loads(path.read_bytes())


def expression(spelling, scope, location):
    if spelling is None:
        return None
    if not isinstance(spelling, str) or not spelling.strip():
        raise ValueError(f"Invalid type expression for {location}")
    value = normalize_type(spelling, scope)
    if value is None:
        raise ValueError(f"Unrecognized expression {spelling!r} at {location}")
    return value


def checked_option_types(options, scope, location):
    if not isinstance(options, list):
        raise ValueError(f"Invalid option list at {location}")
    types = defaultdict(set)
    for option in options:
        kinds = option["sources"]
        if (not isinstance(kinds, list) or not kinds or not set(kinds) <= SOURCES
                or len(set(kinds)) != len(kinds)):
            raise ValueError(f"Invalid option provenance at {location}: {kinds}")
        value = expression(option["type"], scope, location)
        if value is None:
            raise ValueError(f"Absent added option at {location}")
        types[value].update(kinds)
    return types


def summarize(counts):
    n = counts["n"]
    arms = {}
    for arm in ARMS:
        exact = counts["exact", arm]
        predicted = counts["predicted", arm]
        arms[arm] = {"exact": exact, "predicted": predicted,
                     "predicted_at_native_no_prediction": counts["originally_uncovered_predicted", arm],
                     "exact_at_native_no_prediction": counts["originally_uncovered_exact", arm],
                     "accuracy": exact / n, "coverage": predicted / n}
    pairs = {}
    for a, b in COMPARISONS:
        key = a + "_to_" + b
        pair = {field: counts[key, field] for field in (
            "repairs", "regressions", "canonical_choice_changed", "wrong_to_different_wrong",
            "added_prediction", "removed_prediction",
        )}
        pair["net"] = pair["repairs"] - pair["regressions"]
        if pair["net"] != arms[b]["exact"] - arms[a]["exact"]:
            raise ValueError(f"Unpaired counts for {key}")
        pair["net_percentage_points"] = 100 * pair["net"] / n
        pairs[key] = pair
    ceilings = {k: counts["ceiling", k] for k in (
        "old_all", "old_admitted", "old_admitted_or_static_fallback", "old_dispatch_policy",
        "old_all_plus_rule", "old_all_plus_neural", "old_all_plus_combined",
        "old_admitted_or_fallback_plus_combined", "touched_joint_options_else_archive",
        "new_correct_rule_only", "new_correct_neural_only", "new_correct_both_sources",
        "new_correct_without_old_prediction",
    )}
    options = {kind: {field: counts["added", kind, field] for field in
                       ("sites", "canonical_options", "exact_options", "sites_with_new_exact")}
               for kind in ("rule", "neural", "combined")}
    return {"n": n, "touched": counts["touched"], "controls_refreshed": counts["control_refreshed"],
            "touched_with_added_options": counts["with_added"], "arms": arms, "pairs": pairs,
            "ceilings": ceilings, "added_candidates": options}


def compare_choices(counts, choices, reference):
    exact = {arm: value == reference for arm, value in choices.items()}
    changes = {}
    for arm in ARMS:
        counts["exact", arm] += exact[arm]
        counts["predicted", arm] += choices[arm] is not None
    for a, b in COMPARISONS:
        key = a + "_to_" + b
        changed = choices[a] != choices[b]
        counts[key, "canonical_choice_changed"] += changed
        counts[key, "wrong_to_different_wrong"] += changed and not exact[a] and not exact[b]
        counts[key, "added_prediction"] += choices[a] is None and choices[b] is not None
        counts[key, "removed_prediction"] += choices[a] is not None and choices[b] is None
        if exact[a] != exact[b]:
            direction = "repair" if exact[b] else "regression"
            counts[key, "repairs" if exact[b] else "regressions"] += 1
            changes[key] = direction
    return changes


def score_project(project, selected, wheels):
    run = run_directory(project)
    scopes = scoring_bindings(project, wheels)
    rows = read(run / "score-parameters.json")
    policies = {row["slot_id"]: row for row in read(run / "inputs/slots.json")}
    row_keys = {"/".join(row["slot"]) for row in rows}
    if (len(rows) != len(row_keys) or row_keys != policies.keys() or not selected.keys() <= row_keys):
        raise ValueError(f"Unknown, duplicate or unaligned scored slot in {project}")
    counts = Counter()
    changed_cases = []
    for row in rows:
        slot = row["slot"]
        key = "/".join(slot)
        policy = policies[key]
        scope = scopes[slot[0]]
        reference = expression(row["gold_annotation"], scope, key)
        if reference is None:
            raise ValueError(f"Missing reference at {key}")
        old = [normalize_type(spelling, scope) for spelling in row["candidate_types"]]
        exact_ranks = [i for i, value in enumerate(old, 1) if value == reference]
        if exact_ranks != row["exact_ranks"]:
            raise ValueError(f"Reference scoring changed at {key}")
        counts["validated_old_ranks"] += len(old)
        admitted = {old[i - 1] for i in range(1, len(old) + 1) if f"c{i}" in policy["eligible_ids"]}
        spellings = {"quac": row["baseline_type"], "static": row["static_type"], "archive": row["hybrid_type"]}
        touched = key in selected
        added = {}
        if touched:
            arm = selected[key]
            if type(arm["control_refreshed"]) is not bool:
                raise ValueError(f"Invalid control refresh flag for {key}")
            spellings.update({name: arm[name] for name in EXPERIMENT})
            added = checked_option_types(arm["options_added"], scope, key)
            counts["touched"] += 1
            counts["with_added"] += bool(added)
            counts["control_refreshed"] += arm["control_refreshed"]
        else:
            spellings.update({name: spellings["archive"] for name in EXPERIMENT})
        choices = {arm: expression(value, scope, key) for arm, value in spellings.items()}
        for arm, field in (("quac", "baseline_exact"), ("static", "static_exact"), ("archive", "hybrid_exact")):
            if (choices[arm] == reference) != row[field]:
                raise ValueError(f"Historical {arm} score disagrees at {key}")
        old_exact = reference in old
        available = admitted | {choices["static"], choices["archive"], None}
        expanded = available | set(added)
        for arm in EXPERIMENT:
            if choices[arm] not in (available if arm in {"r", "c"} else expanded):
                raise ValueError(f"{arm} chose an unavailable option at {key}: {spellings[arm]}")
        counts["n"] += 1
        if not old:
            for arm, value in choices.items():
                counts["originally_uncovered_predicted", arm] += value is not None
                counts["originally_uncovered_exact", arm] += value == reference
        for kind in ("rule", "neural", "combined"):
            offered = {value for value, kinds in added.items() if kind == "combined" or kind in kinds}
            counts["added", kind, "sites"] += bool(offered)
            counts["added", kind, "canonical_options"] += len(offered)
            counts["added", kind, "exact_options"] += reference in offered
            counts["added", kind, "sites_with_new_exact"] += reference in offered and not old_exact
        for name, flag in {
            "old_all": old_exact,
            "old_admitted": reference in admitted,
            "old_admitted_or_static_fallback": reference in admitted or choices["static"] == reference,
            "old_dispatch_policy": choices["static"] == reference or (policy["eligible"] and reference in admitted),
            "old_all_plus_rule": old_exact or "rule" in added.get(reference, ()),
            "old_all_plus_neural": old_exact or "neural" in added.get(reference, ()),
            "old_all_plus_combined": old_exact or reference in added,
            "old_admitted_or_fallback_plus_combined": reference in expanded,
            "touched_joint_options_else_archive": reference in expanded if touched else choices["archive"] == reference,
            "new_correct_rule_only": not old_exact and added.get(reference) == {"rule"},
            "new_correct_neural_only": not old_exact and added.get(reference) == {"neural"},
            "new_correct_both_sources": not old_exact and added.get(reference) == SOURCES,
            "new_correct_without_old_prediction": not old and reference in added,
        }.items():
            counts["ceiling", name] += flag
        changes = compare_choices(counts, choices, reference)
        # Retain every actual correctness transition among the four experimental arms,
        # including differences between a repeated control and its archived answer.
        comparisons = {pair: direction for pair, direction in changes.items()
                       if pair not in {"quac_to_cg", "static_to_cg", "archive_to_cg"}}
        if comparisons:
            changed_cases.append({"project": project, "slot": slot, "source": row["original_source"],
                                  "gold": row["gold_annotation"], "choices": spellings, "changes": comparisons,
                                  "added_options": selected[key]["options_added"] if touched else []})
    return counts, changed_cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheels-dir", required=True, type=Path)
    parser.add_argument("--predictions", type=Path, default=HERE / "arm_predictions.json")
    parser.add_argument("--output", type=Path, default=HERE / "comparison_results.json")
    args = parser.parse_args()
    raw = args.predictions.read_bytes()
    data = json.loads(raw)
    if set(data["projects"]) != set(PROJECTS):
        raise ValueError("Prediction map must identify all ten projects, including empty cohorts")
    total, by_project, changed = Counter(), {}, []
    for project in PROJECTS:
        counts, cases = score_project(project, data["projects"][project], args.wheels_dir)
        by_project[project] = summarize(counts)
        total.update(counts)
        changed.extend(cases)
    if (total["n"], total["validated_old_ranks"], total["exact", "archive"],
            total["ceiling", "old_all"]) != (12379, 22846, 2455, 2482):
        raise ValueError("The ten-project archive differs from the original study")
    result = {"schema": 1, "predictions_sha256": sha256(raw).hexdigest(),
              "scoring": "Full developer annotations and original per-module normalizer, including pinned Flask exports. "
                         "Untouched slots retain the archived hybrid. A repair or regression is a paired exact-match flip.",
              "interpretation": "Exploratory within-project comparisons on public code. Control reruns can differ "
                                "from archived answers. Repeated parameters and projects are not independent replications.",
              "total": summarize(total), "projects": by_project,
              "cases_with_paired_correctness_change": changed, "resources": data.get("resources", {}),
              "decision_statuses": data.get("statuses", {})}
    with NamedTemporaryFile("w", dir=args.output.parent, encoding="utf-8", delete=False) as output:
        json.dump(result, output, ensure_ascii=False, indent=2)
        output.write("\n")
        staged = Path(output.name)
    staged.replace(args.output)
    print(json.dumps(result["total"], indent=2))


if __name__ == "__main__":
    main()
