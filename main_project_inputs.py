"""Build frozen, label-free reranking inputs for Click, Flask, and urllib3."""

import argparse
from collections import Counter
from importlib import metadata
import json
from pathlib import Path
import sys
import tempfile

from model_inputs import CODE_CHARS, LINE_CHARS, build_inputs, frozen_candidates
from run_offline_suite import EXCLUSIONS, PROJECTS, digest_files, load_trees, source_for
from run_pilot import HERE, prepare_input, write_json
from usage_rule import STDLIB


ARCHIVE_ROOT = HERE / "results" / "offline-2026-11-18"
ARCHIVE_FILES = ("summary.json", "scored-parameters.json", "static-decisions.json")
DEVELOPMENT_MANIFEST = HERE / "results" / "flake8-model-2026-11-19" / "inputs" / "manifest.json"
EXPECTED = {
    # Scored parameters, routed parameters, native exact matches, static exact matches.
    "click": (709, 160, 184, 185),
    "flask": (337, 58, 64, 64),
    "urllib3": (534, 140, 115, 115),
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_archive(project, archive):
    summary, rows, decisions = (read(archive / name) for name in ARCHIVE_FILES)
    if (summary["project"], summary["version"]) != (project, PROJECTS[project]):
        raise ValueError(f"Archive does not match {project} {PROJECTS[project]}")
    stats = summary["static_rules"]
    counts = (len(rows), stats["model_eligible_after_rules"], stats["baseline_exact"], stats["static_exact"])
    if counts != EXPECTED[project] or summary["all_parameters"]["scored_parameters"] != len(rows):
        raise ValueError(f"Unexpected frozen denominators or exact-match totals for {project}: {counts}")

    archived_decisions = {
        tuple(row["slot"]): {key: value for key, value in row.items() if key != "slot"}
        for row in decisions
    }
    if len(archived_decisions) != len(decisions):
        raise ValueError(f"Duplicate archived static decisions for {project}")
    failed_modules = set(summary["failed_module_imports"])
    duplicate_scopes = {tuple(row["scope"]) for row in summary["duplicate_scopes"]}
    baseline = {}
    candidate_rows = []
    expected_slots = []
    for row in sorted(rows, key=lambda row: row["slot"]):
        slot = tuple(row["slot"])
        if slot in baseline or slot[0] in failed_modules or slot[:3] in duplicate_scopes:
            raise ValueError(f"Duplicate or excluded scored slot in the archive: {slot}")
        native = row["native_annotation"]
        baseline[slot] = [] if native is None else [native]
        _, candidates = frozen_candidates(row, baseline)
        candidate_rows.append({"slot": slot, "candidates": candidates})

        decision = archived_decisions.get(slot)
        if row["static_decision"] != decision or (decision is None) != (len(candidates) < 2):
            raise ValueError(f"Inconsistent archived static decision at {slot}")
        verdicts = {
            f"c{candidate['rank']}": (decision or {}).get("usage_checks", {})
            .get(candidate["class"], {}).get("verdict", "unknown")
            for candidate in candidates
        }
        allowed = [candidate_id for candidate_id, verdict in verdicts.items() if verdict != "reject"]
        rule = decision["rule"] if decision else ("single_candidate" if candidates else "no_candidates")
        rank = decision["rank"] if decision else (1 if candidates else None)
        eligible = rule == "unresolved" and len(allowed) >= 2
        if row.get("fits_residual_model_policy", eligible) != eligible:
            raise ValueError(f"Inconsistent archived routing at {slot}")
        expected_slots.append({
            "slot": slot, "slot_id": "/".join(slot), "static_rank": rank, "static_rule": rule,
            "eligible": eligible, "eligible_ids": allowed, "signature_verdicts": verdicts,
        })
    return summary, baseline, candidate_rows, expected_slots


def prepare(project, archive_root, quac, output):
    archive = archive_root / project
    summary, baseline, candidate_rows, expected_slots = load_archive(project, archive)
    if sys.version.split()[0] != summary["python"]:
        raise ValueError(f"Expected Python {summary['python']} to reproduce the archived masked sources")
    exclusions = EXCLUSIONS.get(project, ())
    if tuple(summary["platform_exclusions"]) != exclusions:
        raise ValueError(f"Platform exclusions differ from the archived run for {project}")
    dependency_versions = {name: metadata.version(name) for name in summary["source_dependency_exports"]}
    if dependency_versions != summary["source_dependency_exports"]:
        raise ValueError(f"Type re-export dependencies differ from the archived run for {project}")

    development = read(DEVELOPMENT_MANIFEST)
    quac_hashes = digest_files(quac, summary["quac_checksums"])
    stubs = digest_files(quac / STDLIB, development["stdlib_sha256"])
    if (quac_hashes != summary["quac_checksums"]
            or digest_files(quac / "quac", development["quac_sha256"]) != development["quac_sha256"]
            or stubs != development["stdlib_sha256"]):
        raise ValueError("QuAC implementation or stubs differ from the frozen runs")

    with tempfile.TemporaryDirectory(prefix=f"quac-masked-{project}-") as directory:
        masked = Path(directory)
        _, _, source_hashes, _ = prepare_input(source_for(project), masked, exclusions)
        if source_hashes != summary["source_checksums"]:
            raise ValueError(f"Installed sources differ from the archived run for {project}")
        masked_hashes = digest_files(masked, source_hashes)
        if masked_hashes != summary["masked_checksums"]:
            raise ValueError(f"Masked sources differ from the archived run for {project}")
        trees, packages = load_trees(masked, source_hashes)
        slots, inputs = build_inputs(candidate_rows, baseline, trees, packages, quac)

    for slot, expected in zip(slots, expected_slots, strict=True):
        if slot != expected:
            raise ValueError(f"Reconstructed static decision or eligible candidates changed at {slot['slot']}")
    if (len(slots), len(inputs)) != EXPECTED[project][:2]:
        raise ValueError(f"Unexpected reconstructed denominators for {project}: {len(slots)}, {len(inputs)}")

    manifest = {
        "dataset": project,
        "version": PROJECTS[project],
        "archive_sha256": digest_files(archive, ARCHIVE_FILES),
        "source_sha256": source_hashes,
        "masked_sha256": masked_hashes,
        "quac_sha256": quac_hashes,
        "stdlib_sha256": stubs,
        "implementation_sha256": digest_files(HERE, (
            "main_project_inputs.py", "model_inputs.py", "run_pilot.py", "run_offline_suite.py",
            "constructor_rule.py", "usage_rule.py", "type_normalization.py",
        )),
        "source_dependency_exports": dependency_versions,
        "platform_exclusions": exclusions,
        "failed_module_imports": summary["failed_module_imports"],
        "context_limits": {"local_code_chars": CODE_CHARS, "line_chars": LINE_CHARS},
        "scored_slots": len(slots),
        "routed_slots": len(inputs),
        "static_rules": dict(Counter(row["static_rule"] for row in slots)),
        "routed_with_caller_facts": sum(bool(row["caller_facts"]) for row in inputs),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=f".prepare-{project}-") as staging:
        stage = Path(staging) / "inputs"
        stage.mkdir()
        write_json(stage / "slots.json", slots)
        write_json(stage / "model-inputs.json", inputs)
        manifest["output_sha256"] = digest_files(stage, ("slots.json", "model-inputs.json"))
        write_json(stage / "manifest.json", manifest)
        stage.rename(output)
    print(f"Prepared {len(slots)} frozen {project} parameters and {len(inputs)} model inputs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", choices=PROJECTS, required=True)
    parser.add_argument("--archive-root", type=Path, default=ARCHIVE_ROOT)
    parser.add_argument("--quac-checkout", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.project, args.archive_root.resolve(), args.quac_checkout.resolve(), args.output_dir.resolve())


if __name__ == "__main__":
    main()
