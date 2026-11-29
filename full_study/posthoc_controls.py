"""Score two post hoc policies from archived inputs and responses and print JSON."""

import argparse
from collections import Counter
import json
from pathlib import Path

from neural_unions import observed_facts
from score_comparison import expression, read
from sources import HERE, PROJECTS, run_directory, scoring_bindings


def all_facts_control(wheels_dir):
    sites = read(HERE / "candidate_sites.json")["projects"]
    selected_facts = read(HERE / "neural_proposals.json")["projects"]
    paired = read(HERE / "arm_predictions.json")["projects"]
    counts = Counter()
    for project in PROJECTS:
        # Construct proposals using only the source-derived facts supplied to the original selector.
        proposals = {}
        for slot, site in sites[project].items():
            facts = observed_facts(site)
            if len(facts) >= 2:
                proposals[slot] = " | ".join(fact["type"] for fact in facts)
        neural = selected_facts[project]
        if not neural.keys() <= proposals.keys():
            raise ValueError(f"Model proposal outside the eligible sites in {project}")
        counts["scanned_sites"] += len(sites[project])
        counts["eligible_sites"] += len(proposals)
        counts["all_facts_proposals"] += len(proposals)
        counts["model_selected_proposals"] += len(neural)

        scopes = scoring_bindings(project, wheels_dir)
        rows = read(run_directory(project) / "score-parameters.json")
        for row in rows:
            slot = "/".join(row["slot"])
            scope = scopes[row["slot"][0]]
            target = expression(row["gold_annotation"], scope, slot)
            control = paired[project].get(slot, {}).get("r", row["hybrid_type"])
            control_exact = expression(control, scope, slot) == target
            old_available = bool(row["exact_ranks"])
            counts["population"] += 1
            counts["r_exact"] += control_exact
            counts["old_exact_available"] += old_available
            if slot not in proposals:
                continue
            direct_exact = expression(proposals[slot], scope, slot) == target
            model_exact = slot in neural and expression(neural[slot]["type"], scope, slot) == target
            counts["all_facts_exact_proposals"] += direct_exact
            counts["model_selected_exact_proposals"] += model_exact
            counts["all_facts_newly_available"] += direct_exact and not old_available
            counts["model_selected_newly_available"] += model_exact and not old_available
            counts["newly_available_from_both"] += direct_exact and model_exact and not old_available
            counts["direct_repairs_vs_r"] += direct_exact and not control_exact
            counts["direct_regressions_vs_r"] += control_exact and not direct_exact
    counts["all_facts_ceiling"] = counts["old_exact_available"] + counts["all_facts_newly_available"]
    counts["direct_net_vs_r"] = counts["direct_repairs_vs_r"] - counts["direct_regressions_vs_r"]
    counts["direct_exact"] = counts["r_exact"] + counts["direct_net_vs_r"]
    return counts


def recovery_controls():
    cohorts = read(HERE.parent / "abstention_study/results.json")["cohorts"]
    controls = {}
    for name, cohort in cohorts.items():
        empty = cohort["partitions"]["all_empty"]
        local = empty["methods"]["local"]
        caller = empty["methods"]["caller"]
        # The matrix rows describe strict consensus. Its columns describe the local model.
        matrix = empty["pairs"]["strict_static_to_local"]["matrix"]
        extra_exact = matrix["exact"]["empty"]
        extra_wrong = matrix["wrong"]["empty"]
        exact = local["exact"] + extra_exact
        mismatch = local["mismatch"] + extra_wrong
        composition = empty["reference_composition"]
        controls[name] = {
            "originally_empty": empty["n"],
            "added_by_strict": {"exact": extra_exact, "mismatch": extra_wrong},
            "local_then_strict": {"exact": exact, "mismatch": mismatch, "empty": matrix["empty"]["empty"]},
            "caller_aware": {"exact": caller["exact"], "mismatch": caller["mismatch"],
                             "empty": caller["remaining_empty"]},
            "str_reference": {
                "n": composition["exactly_str"],
                "caller_exact": composition["str_exact_matches"]["caller"],
            },
        }
        if exact + mismatch + matrix["empty"]["empty"] != empty["n"]:
            raise ValueError(f"Inconsistent paired recovery counts in {name}")
    return controls


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheels-dir", type=Path, required=True,
                        help="Directory containing the pinned development and scoring-dependency wheels")
    args = parser.parse_args()
    results = {"all_facts": all_facts_control(args.wheels_dir), "recovery": recovery_controls()}
    print(json.dumps(results, indent=2))
