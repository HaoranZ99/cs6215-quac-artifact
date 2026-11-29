"""Verify and score the frozen QuAC main experiments on Click, Flask, and urllib3."""

import argparse
from importlib import metadata
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from main_project_inputs import ARCHIVE_FILES, ARCHIVE_ROOT
from model_scoring import by_slot, save_atomic, score_run
from run_offline_suite import (
    EXCLUSIONS, FLASK_EXPORT_PACKAGES, PROJECTS, digest_files, exported_aliases, source_for,
)
from run_pilot import prepare_input, score_candidates
from type_normalization import normalize_type


INPUT_FILES = ("slots.json", "model-inputs.json")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_reference(project, source, archive, manifest):
    if digest_files(archive, ARCHIVE_FILES) != manifest["archive_sha256"]:
        raise ValueError("The offline archive differs from the inference manifest")
    summary = read_json(archive / "summary.json")
    version = PROJECTS[project]
    if (summary["project"], summary["version"]) != (project, version):
        raise ValueError("The offline archive does not match the requested project and version")

    exclusions = EXCLUSIONS.get(project, ())
    if tuple(manifest["platform_exclusions"]) != exclusions or tuple(summary["platform_exclusions"]) != exclusions:
        raise ValueError("The platform exclusions differ from the archived configuration")
    with TemporaryDirectory(prefix="quac-main-reference-") as scratch:
        masked = Path(scratch)
        annotations, bindings, source_hashes, duplicates = prepare_input(source, masked, exclusions)
        if source_hashes != summary["source_checksums"] or source_hashes != manifest["source_sha256"]:
            raise ValueError("The scoring source differs from the archived release")
        masked_hashes = digest_files(masked, source_hashes)
        if masked_hashes != summary["masked_checksums"] or masked_hashes != manifest["masked_sha256"]:
            raise ValueError("The masked scoring source does not reproduce the archived source")
    if json.loads(json.dumps(duplicates)) != summary["duplicate_scopes"]:
        raise ValueError("The ambiguous source scopes differ from the archive")

    dependencies = FLASK_EXPORT_PACKAGES if project == "flask" else ()
    versions = {name: metadata.version(name) for name in dependencies}
    if versions != summary["source_dependency_exports"] or versions != manifest["source_dependency_exports"]:
        raise ValueError("The scoring dependency versions differ from the archive")
    exports = exported_aliases(dependencies)
    bindings = {module: exports | scope for module, scope in bindings.items()}

    frozen = by_slot(read_json(archive / "scored-parameters.json"))
    # The archived native annotation is QuAC's rank 1 from the same run that
    # supplied the frozen candidates. A null preserves native abstention.
    baseline = {
        key: [row["native_annotation"]] if row["native_annotation"] is not None else []
        for key, row in frozen.items()
    }
    failed_modules = set(summary["failed_module_imports"])
    if failed_modules != set(manifest["failed_module_imports"]):
        raise ValueError("The failed source modules differ from the archive")
    reference, excluded = score_candidates(
        frozen.values(), baseline,
        {key: row for key, row in annotations.items() if key[0] not in failed_modules}, bindings,
    )
    excluded["failed_module_import"] = sum(key[0] in failed_modules for key in annotations)
    excluded["nonunique_parameter_identities"] = len({
        (*row["scope"], parameter) for row in duplicates for parameter in row["annotated_parameters"]
    })
    if dict(excluded) != summary["reference_exclusions"] or by_slot(reference).keys() != frozen.keys():
        raise ValueError("The reconstructed scoring universe differs from the archive")

    for row in reference:
        slot = row["slot"]
        archived = frozen[slot]
        if any(row[field] != archived[field] for field in (
            "original_source", "gold_annotation", "first_exact_rank", "first_outer_rank", "native_annotation",
        )):
            raise ValueError(f"The reconstructed scoring reference differs at {slot}")
        scope = bindings[slot[0]]
        label = normalize_type(row["gold_annotation"], scope)
        row["exact_ranks"] = [
            candidate["rank"] for candidate in row["candidates"]
            if normalize_type(candidate["annotation"], scope) == label
        ]
    return reference, frozen, summary


def verify_routing(frozen, slots, model_inputs):
    policies = by_slot(slots)
    inputs = by_slot(model_inputs)
    if policies.keys() != frozen.keys():
        raise ValueError("The input and archive slot sets differ")
    if inputs.keys() != {key for key, policy in policies.items() if policy["eligible"]}:
        raise ValueError("The model input and routing tables differ")

    for slot, row in frozen.items():
        policy = policies[slot]
        decision = row["static_decision"]
        candidates = row["candidates"] if row["native_annotation"] is not None else []
        checks = decision["usage_checks"] if decision else {}
        verdicts = {
            f"c{candidate['rank']}": checks.get(candidate["class"], {}).get("verdict", "unknown")
            for candidate in candidates
        }
        allowed = [candidate_id for candidate_id, verdict in verdicts.items() if verdict != "reject"]
        expected = {
            "slot_id": "/".join(slot),
            "static_rank": decision["rank"] if decision else (1 if candidates else None),
            "static_rule": decision["rule"] if decision else ("single_candidate" if candidates else "no_candidates"),
            "eligible": row.get("fits_residual_model_policy", False),
            "eligible_ids": allowed,
            "signature_verdicts": verdicts,
        }
        if any(policy[key] != value for key, value in expected.items()):
            raise ValueError(f"The frozen static or routing decision differs at {slot}")
        if not expected["eligible"]:
            continue
        model_input = inputs[slot]
        expected_candidates = [
            {"id": f"c{candidate['rank']}", "type": candidate["annotation"]}
            for candidate in candidates if f"c{candidate['rank']}" in allowed
        ]
        if (set(model_input) != {"slot_id", "slot", "local_code", "caller_facts", "candidates"}
                or model_input["slot_id"] != expected["slot_id"]
                or model_input["candidates"] != expected_candidates):
            raise ValueError(f"The frozen model candidates or input fields differ at {slot}")


def verify_scores(result, frozen, offline_summary):
    for row in result["parameters"]:
        slot = tuple(row["slot"])
        archived = frozen[slot]
        baseline_exact = archived["first_exact_rank"] == 1
        if (row["baseline_exact"] != baseline_exact
                or row["static_exact"] != archived.get("static_exact", baseline_exact)
                or row["recoverable"] != archived.get("residual_model_opportunity", False)):
            raise ValueError(f"The reconstructed paired scores differ at {slot}")

    expected = offline_summary["static_rules"]
    summary = result["summary"]
    if (
        summary["scored"], summary["eligible"], summary["recoverable"], summary["arms"]["baseline"]["exact"],
        summary["arms"]["static"]["exact"], summary["static_vs_baseline"]["repairs"],
        summary["static_vs_baseline"]["regressions"],
    ) != (
        offline_summary["all_parameters"]["scored_parameters"], expected["model_eligible_after_rules"],
        expected["model_opportunities_after_rules"], expected["baseline_exact"], expected["static_exact"],
        expected["repairs"], expected["regressions"],
    ):
        raise ValueError("The reconstructed score totals differ from the offline experiment")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True, choices=PROJECTS)
    parser.add_argument("--source-dir", type=Path, help="Original installed package directory")
    parser.add_argument("--offline-dir", type=Path, help="Archived offline results for this project")
    parser.add_argument("--slots", required=True, type=Path, help="Routing table next to the input manifest")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--predictions", type=Path, help="Completed list of slot, rank, and status outcomes")
    mode.add_argument("--preflight", action="store_true", help="Verify with local abstentions in every routed slot")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    manifest = read_json(args.slots.with_name("manifest.json"))
    if (manifest["dataset"], manifest["version"]) != (args.project, PROJECTS[args.project]):
        raise ValueError("The input manifest belongs to a different dataset or release")
    if args.slots.name != "slots.json" or digest_files(args.slots.parent, INPUT_FILES) != manifest["output_sha256"]:
        raise ValueError("The routing table or model inputs differ from the input manifest")
    slots = read_json(args.slots)
    model_inputs = read_json(args.slots.with_name("model-inputs.json"))
    reference, frozen, summary = load_reference(
        args.project, args.source_dir or source_for(args.project),
        args.offline_dir or ARCHIVE_ROOT / args.project, manifest,
    )
    verify_routing(frozen, slots, model_inputs)
    predictions = (
        [{"slot": item["slot"], "rank": None, "status": "abstained"} for item in model_inputs]
        if args.preflight else read_json(args.predictions)
    )
    result = score_run(reference, slots, predictions)
    verify_scores(result, frozen, summary)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.preflight:
        output = {"dataset": args.project, "version": PROJECTS[args.project], "verification": "local_abstention_replay",
                  "scores": result["summary"]}
        save_atomic(args.output_dir / "preflight-score-summary.json", output)
    else:
        output = result["summary"]
        save_atomic(args.output_dir / "score-parameters.json", result["parameters"])
        save_atomic(args.output_dir / "score-summary.json", output)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
