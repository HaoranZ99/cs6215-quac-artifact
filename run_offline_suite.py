"""Run the offline QuAC follow-up on Click, Flask, and urllib3."""

import argparse
import ast
from collections import Counter
import hashlib
from importlib import metadata
import json
from pathlib import Path
import re
import sys
import tempfile

from run_pilot import (
    HERE, prepare_input, run_quac, score_candidates, slots_from_baseline, summarize,
    top_level_functions, write_json,
)
from type_normalization import module_bindings, normalize_type


PROJECTS = {"click": "8.1.6", "flask": "2.3.2", "urllib3": "2.0.4"}
FLASK_EXPORT_PACKAGES = ("blinker", "itsdangerous", "jinja2", "markupsafe", "werkzeug")
EXCLUSIONS = {
    "click": ("click/_winconsole.py",),
    "urllib3": (
        "urllib3/contrib/securetransport.py",
        "urllib3/contrib/_securetransport/__init__.py",
        "urllib3/contrib/_securetransport/bindings.py",
        "urllib3/contrib/_securetransport/low_level.py",
    ),
}


def source_for(project):
    package = metadata.distribution(project)
    if package.version != PROJECTS[project]:
        raise ValueError(f"Expected {project} {PROJECTS[project]}, found {package.version}")
    return Path(package.locate_file(project)).resolve()


def digest_files(root, paths):
    return {file: hashlib.sha256((root / file).read_bytes()).hexdigest() for file in paths}


def collect(project, quac, work):
    work.mkdir(parents=True, exist_ok=False)
    masked = work / "masked"
    _, _, checksums, duplicates = prepare_input(
        source_for(project), masked, EXCLUSIONS.get(project, ())
    )
    direct = work / "native.json"
    instrumented = work / "instrumented.json"
    candidates = work / "candidates.json"
    run_quac([quac / "quac/main.py", "--module-search-path", masked, "--module-prefix", project,
              "--output-file", direct], work / "native.stderr")
    run_quac([HERE / "observe_quac.py", quac, masked, instrumented, candidates,
              "--project", project], work / "instrumented.stderr")
    diagnostics = (work / "instrumented.stderr").read_text()
    write_json(work / "manifest.json", {
        "project": project,
        "version": PROJECTS[project],
        "python": sys.version.split()[0],
        "source_checksums": checksums,
        "masked_checksums": digest_files(masked, checksums),
        "quac_checksums": digest_files(quac, ("quac/main.py", "quac/type_inference.py")),
        "platform_exclusions": EXCLUSIONS.get(project, ()),
        "duplicate_scopes": duplicates,
        "failed_module_imports": sorted(set(re.findall(r"Failed to import module ([\w.]+)", diagnostics))),
    })
    print(f"Collected {project} offline in {work}", flush=True)


def load_trees(root, files):
    trees = {}
    packages = set()
    for relative in files:
        path = Path(relative)
        parts = path.with_suffix("").parts
        module = ".".join(parts[:-1] if path.name == "__init__.py" else parts)
        trees[module] = ast.parse((root / path).read_bytes(), filename=relative)
        if path.name == "__init__.py":
            packages.add(module)
    return trees, packages


def exported_aliases(packages):
    exports = {}
    for name in packages:
        root = Path(metadata.distribution(name).locate_file(name))
        sources = [
            str(path.relative_to(root.parent)) for path in sorted(root.rglob("*.py"))
            if path.name != "__main__.py"
        ]
        trees, package_modules = load_trees(root.parent, sources)
        for module, tree in trees.items():
            exports.update({
                key: value
                for key, value in module_bindings(tree, module, module in package_modules).items()
                if "." in key
            })
    return exports


def choose_static_rank(location, candidates, evidence, functions, quac, usage_verdicts):
    function = functions[location[:3]]
    checks = usage_verdicts(function, location[-1], candidates, quac)
    constructor = evidence.get(location)
    verdicts = {name: details["verdict"] for name, details in checks.items()}

    # Definite conflicts veto an otherwise applicable nominal constructor match.
    winner = next((
        candidate for candidate in candidates
        if constructor and candidate["class"] == constructor["class"]
        and verdicts.get(candidate["class"]) != "reject"
    ), None)
    if winner:
        rule = "unique_constructor"
    elif verdicts.get(candidates[0]["class"]) == "reject":
        winner = next((
            candidate for candidate in candidates if verdicts.get(candidate["class"]) == "pass"
        ), None)
        rule = "local_usage" if winner else "unresolved"
    else:
        rule = "unresolved"
    return {
        "rank": winner["rank"] if winner else 1,
        "rule": rule,
        "constructor_evidence": constructor,
        "usage_checks": checks,
    }


def measure_rules(rows, decisions, bindings):
    counts = Counter()
    for row in rows:
        location = tuple(row["slot"])
        candidates = row["candidates"]
        decision = decisions.get(location)
        row["static_decision"] = decision
        correct_before = row["first_exact_rank"] == 1
        counts["baseline_exact"] += correct_before
        if not decision:
            counts["static_exact"] += correct_before
            continue
        rank = decision["rank"]
        chosen = candidates[rank - 1]
        scope = bindings[location[0]]
        gold = normalize_type(row["gold_annotation"], scope)
        acceptable_ranks = {
            candidate["rank"] for candidate in candidates
            if normalize_type(candidate["annotation"], scope) == gold
        }
        correct_after = rank in acceptable_ranks
        top5_opportunity = not correct_before and bool(acceptable_ranks)
        unresolved = decision["rule"] == "unresolved"
        checks = decision["usage_checks"]
        recoverable_after_checks = {
            candidate["rank"] for candidate in candidates
            if candidate["rank"] in acceptable_ranks
            and checks.get(candidate["class"], {}).get("verdict") != "reject"
        }
        remaining = top5_opportunity and not correct_after
        can_route = unresolved and sum(checks.get(candidate["class"], {}).get("verdict") != "reject"
                                       for candidate in candidates) >= 2
        row["static_exact"] = correct_after
        row["residual_top5_opportunity"] = remaining
        row["fits_residual_model_policy"] = can_route
        row["residual_model_opportunity"] = remaining and can_route and bool(recoverable_after_checks)
        counts["gate_positions"] += 1
        counts["static_exact"] += correct_after
        counts["rules_changed_rank"] += rank != 1
        counts["repairs"] += correct_after and not correct_before
        counts["regressions"] += correct_before and not correct_after
        counts["top5_opportunities"] += top5_opportunity
        counts["remaining_top5_opportunities"] += remaining
        counts["model_eligible_after_rules"] += can_route
        counts["model_opportunities_after_rules"] += row["residual_model_opportunity"]
        counts["constructor_evidence"] += decision["constructor_evidence"] is not None
        counts["usage_rejected_a_candidate"] += any(item["verdict"] == "reject" for item in checks.values())
        counts["usage_known_for_a_candidate"] += any(item["verdict"] != "unknown" for item in checks.values())
        counts["decisions_" + decision["rule"]] += 1
    return counts


def evaluate(project, quac, work, output):
    from constructor_rule import constructor_evidence
    from usage_rule import usage_verdicts

    manifest = json.loads((work / "manifest.json").read_text())
    if (manifest["project"], manifest["version"]) != (project, PROJECTS[project]):
        raise ValueError("Collected input does not match the requested project and version")
    masked = work / "masked"
    if digest_files(masked, manifest["masked_checksums"]) != manifest["masked_checksums"]:
        raise ValueError("The saved masked input has changed")
    if digest_files(quac, manifest["quac_checksums"]) != manifest["quac_checksums"]:
        raise ValueError("The QuAC checkout differs from the collection phase")
    direct = slots_from_baseline(json.loads((work / "native.json").read_text()))
    baseline = slots_from_baseline(json.loads((work / "instrumented.json").read_text()))
    observations = json.loads((work / "candidates.json").read_text())
    if direct.keys() != baseline.keys():
        raise ValueError("The native and instrumented runs reported different slots")

    # Decide ranks using masked program and observed candidates, before opening the scoring input.
    trees, packages = load_trees(masked, manifest["masked_checksums"])
    evidence = constructor_evidence(trees, packages)
    excluded_scopes = {tuple(item["scope"]) for item in manifest["duplicate_scopes"]}
    functions = {
        (module, namespace, function.name): function
        for module, tree in trees.items() for namespace, function in top_level_functions(tree)
        if (module, namespace, function.name) not in excluded_scopes
    }
    failed_modules = set(manifest["failed_module_imports"])
    decisions = {}
    for row in observations:
        location = tuple(row["slot"])
        if len(row["candidates"]) >= 2 and location[:3] in functions and location[0] not in failed_modules:
            decisions[location] = choose_static_rank(
                location, row["candidates"], evidence, functions, quac, usage_verdicts
            )

    with tempfile.TemporaryDirectory(prefix="cs6215-quac-evaluation-") as scratch:
        annotations, bindings, checksums, _ = prepare_input(
            source_for(project), Path(scratch), EXCLUSIONS.get(project, ())
        )
    if checksums != manifest["source_checksums"]:
        raise ValueError("The unmasked package does not match the collected source")
    dependencies = FLASK_EXPORT_PACKAGES if project == "flask" else ()
    exports = exported_aliases(dependencies)
    bindings = {module: exports | scope for module, scope in bindings.items()}
    scored, excluded = score_candidates(observations, baseline, {
        location: annotation for location, annotation in annotations.items()
        if location[0] not in failed_modules
    }, bindings)
    excluded["failed_module_import"] = sum(location[0] in failed_modules for location in annotations)
    excluded["nonunique_parameter_identities"] = len({
        (*item["scope"], param)
        for item in manifest["duplicate_scopes"] for param in item["annotated_parameters"]
    })
    rule_metrics = measure_rules(scored, decisions, bindings)
    multi = summarize([row for row in scored if row["static_decision"] is not None])
    opportunities = multi["full_types"]["wrong_top1_correct_at_ranks_2_to_5"]
    assert opportunities == rule_metrics["top5_opportunities"]
    assert rule_metrics["static_exact"] == rule_metrics["baseline_exact"] + rule_metrics["repairs"] - rule_metrics["regressions"]
    summary = {
        **manifest,
        "source_dependency_exports": {name: metadata.version(name) for name in dependencies},
        "quac_total_slots": len(baseline),
        "native_and_instrumented_differences": sum(direct[key] != baseline[key] for key in baseline),
        "native_exact_top1": sum(
            bool(direct[tuple(row["slot"])]) and
            normalize_type(direct[tuple(row["slot"])][0], bindings[row["slot"][0]]) ==
            normalize_type(row["gold_annotation"], bindings[row["slot"][0]])
            for row in scored
        ),
        "reconstructed_rank1_disagreements": [
            row["slot"] for row in observations
            if row["candidates"] and not row["candidates"][0]["reconstructed_top1_agrees"]
        ],
        "reference_exclusions": excluded,
        "all_parameters": summarize(scored),
        "multiple_candidate_parameters": multi,
        "static_rules": rule_metrics,
        "api_requests": 0,
    }
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "summary.json", summary)
    write_json(output / "scored-parameters.json", scored)
    write_json(output / "static-decisions.json", [
        {"slot": location, **decision} for location, decision in sorted(decisions.items())
    ])
    print(json.dumps({
        "project": project, "parameters": len(scored),
        "multiple_candidates": multi["full_types"], "static_rules": rule_metrics,
    }, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", choices=PROJECTS, required=True)
    parser.add_argument("--quac-checkout", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--stage", choices=("collect", "evaluate", "all"), default="all")
    args = parser.parse_args()
    quac = args.quac_checkout.resolve()
    work = args.work_dir.resolve()
    if args.stage in {"evaluate", "all"} and args.output_dir is None:
        parser.error("--output-dir is required when evaluating")
    if args.stage in {"collect", "all"}:
        collect(args.project, quac, work)
    if args.stage in {"evaluate", "all"}:
        evaluate(args.project, quac, work, args.output_dir.resolve())


if __name__ == "__main__":
    main()
