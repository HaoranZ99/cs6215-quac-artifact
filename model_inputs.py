"""Build label-free reranking inputs from the frozen Flake8 development archive."""

import argparse
import ast
from collections import Counter
from copy import deepcopy
from importlib import metadata
import json
from pathlib import Path
import re
import tempfile

from constructor_rule import constructor_evidence
from run_offline_suite import choose_static_rank, digest_files, load_trees
from run_pilot import (FLAKE8_VERSION, HERE, parameters, prepare_input, slots_from_baseline,
                       top_level_functions, write_json)
from usage_rule import METHODS, STDLIB, usage_verdicts


CODE_CHARS = 1800
LINE_CHARS = 280
OFFLINE = HERE / "results" / "flake8-2026-11-18"
ARCHIVE_FILES = ("scored-parameters.json", "summary.json", "baseline.json")


class SourceMask(ast.NodeTransformer):
    """Remove annotations and standalone documentation, including in nested scopes."""

    def visit_Expr(self, node):
        if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            return ast.copy_location(ast.Pass(), node)
        return self.generic_visit(node)

    def visit_AnnAssign(self, node):
        if node.value is None:
            return ast.copy_location(ast.Pass(), node)
        return ast.copy_location(ast.Assign(targets=[node.target], value=self.visit(node.value)), node)

    def visit_arg(self, node):
        node.annotation = None
        node.type_comment = None
        return node

    def visit_FunctionDef(self, node):
        node.returns = None
        node.type_comment = None
        node.decorator_list = []
        node.type_params = []
        return self.generic_visit(node)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_TypeAlias(self, node):
        return ast.copy_location(ast.Pass(), node)


def local_view(function, parameter):
    """Keep the signature and prioritize lines using the target when the body is long."""
    fn = SourceMask().visit(deepcopy(function))
    source = ast.unparse(ast.fix_missing_locations(fn))
    lines = [line if len(line) <= LINE_CHARS else line[:LINE_CHARS - 3] + "..."
             for line in source.splitlines()]
    if len("\n".join(lines)) <= CODE_CHARS:
        return "\n".join(lines)
    word = re.compile(r"\b" + re.escape(parameter) + r"\b")
    mentions = [i for i, line in enumerate(lines) if word.search(line)]
    context = [j for i in mentions for j in (i - 1, i + 1) if 0 <= j < len(lines)]
    kept = set()
    budget = CODE_CHARS
    for i in dict.fromkeys([0, *mentions, *context, *range(len(lines))]):
        # Reserve a newline and omission marker per retained line, including the last.
        cost = len(lines[i]) + 6
        if cost <= budget:
            kept.add(i)
            budget -= cost
    excerpt = []
    last = -1
    for i in sorted(kept):
        if i != last + 1:
            excerpt.append("...")
        excerpt.append(lines[i])
        last = i
    if last + 1 < len(lines):
        excerpt.append("...")
    return "\n".join(excerpt)


def frozen_candidates(archive_row, baseline):
    """Project labels and scoring metadata out of the input at the archive boundary."""
    slot = tuple(archive_row["slot"])
    if len(slot) != 4 or slot not in baseline:
        raise ValueError(f"Invalid frozen slot {slot}")
    candidates = [
        {key: item[key] for key in ("rank", "class", "annotation")}
        for item in archive_row["candidates"]
    ]
    if len(candidates) > 5:
        raise ValueError(f"Too many candidates for {slot}")
    for rank, item in enumerate(candidates, start=1):
        if item["rank"] != rank or not all(
            isinstance(item[key], str) and item[key] for key in ("class", "annotation")
        ):
            raise ValueError(f"Invalid rank or candidate type for {slot}")
    native = baseline[slot]
    # Instrumentation materializes one Any for six Flake8 slots where the native
    # tool suppresses that trivial result. Preserve the native no-prediction state.
    if not native and [item["annotation"] for item in candidates] == ["typing.Any"]:
        return slot, []
    if bool(native) != bool(candidates) or (native and candidates[0]["annotation"] != native[0]):
        raise ValueError(f"Frozen native top choice and candidates disagree at {slot}")
    return slot, candidates


def build_inputs(rows, baseline, trees, packages, quac):
    entries = [(module, namespace, fn) for module, tree in trees.items()
               for namespace, fn in top_level_functions(tree)]
    counts = Counter((module, namespace, fn.name) for module, namespace, fn in entries)
    functions = {(module, namespace, fn.name): fn for module, namespace, fn in entries
                 if counts[module, namespace, fn.name] == 1}
    caller_facts = constructor_evidence(trees, packages)
    slots = []
    inputs = []
    seen = set()
    for row in rows:
        slot, candidates = frozen_candidates(row, baseline)
        if slot in seen:
            raise ValueError(f"Duplicate frozen slot {slot}")
        seen.add(slot)
        fn = functions.get(slot[:3])
        if fn is None or not any(arg.arg == slot[-1] for arg in parameters(fn)):
            raise ValueError(f"Cannot map frozen slot to one masked parameter: {slot}")
        verdicts = {}
        static_rank = 1 if candidates else None
        rule = "single_candidate" if candidates else "no_candidates"
        if len(candidates) >= 2:
            decision = choose_static_rank(
                slot, candidates, caller_facts, functions, quac, usage_verdicts
            )
            rule = decision["rule"]
            static_rank = decision["rank"]
            verdicts = {name: detail["verdict"] for name, detail in decision["usage_checks"].items()}
        signature_verdicts = {
            f"c{item['rank']}": verdicts.get(item["class"], "unknown") for item in candidates
        }
        allowed = [key for key, value in signature_verdicts.items() if value != "reject"]
        eligible = rule == "unresolved" and len(allowed) >= 2
        slot_id = "/".join(slot)
        slots.append({
            "slot": slot, "slot_id": slot_id, "static_rank": static_rank, "static_rule": rule,
            "eligible": eligible, "eligible_ids": allowed, "signature_verdicts": signature_verdicts,
        })
        if eligible:
            fact = caller_facts.get(slot)
            inputs.append({
                "slot_id": slot_id, "slot": slot, "local_code": local_view(fn, slot[-1]),
                "caller_facts": (
                    [{"constructor_class": fact["class"], "observed_calls": fact["observed_calls"]}]
                    if fact else []
                ),
                "candidates": [{"id": f"c{item['rank']}", "type": item["annotation"]}
                               for item in candidates if f"c{item['rank']}" in allowed],
            })
    return slots, inputs


def prepare(offline, quac, output):
    package = metadata.distribution("flake8")
    summary = json.loads((offline / "summary.json").read_text())
    if package.version != FLAKE8_VERSION or summary["flake8_version"] != FLAKE8_VERSION:
        raise ValueError("Expected the archived Flake8 4.0.1 dataset and installation")
    if digest_files(quac / "quac", summary["quac_file_sha256"]) != summary["quac_file_sha256"]:
        raise ValueError("QuAC checkout differs from archived development run")
    baseline = slots_from_baseline(json.loads((offline / "baseline.json").read_text()))
    rows = json.loads((offline / "scored-parameters.json").read_text())
    if len(rows) != summary["all_parameters"]["scored_parameters"]:
        raise ValueError("Scored-parameter archive and summary disagree")
    with tempfile.TemporaryDirectory(prefix="quac-masked-flake8-") as directory:
        masked = Path(directory)
        _, _, checksums, _ = prepare_input(Path(package.locate_file("flake8")), masked)
        if checksums != summary["source_checksums"]:
            raise ValueError("Flake8 sources differ from the archived development run")
        masked_checksums = digest_files(masked, checksums)
        trees, packages = load_trees(masked, checksums)
        slots, inputs = build_inputs(rows, baseline, trees, packages, quac)

    driver_files = ("model_inputs.py", "run_pilot.py", "run_offline_suite.py",
                    "constructor_rule.py", "usage_rule.py", "type_normalization.py")
    stubs = sorted({spec[0] for spec in METHODS.values()})
    manifest = {
        "dataset": "flake8", "version": FLAKE8_VERSION,
        "archive_sha256": digest_files(offline, ARCHIVE_FILES),
        "source_sha256": checksums, "masked_sha256": masked_checksums,
        "quac_sha256": summary["quac_file_sha256"], "stdlib_sha256": digest_files(quac / STDLIB, stubs),
        "implementation_sha256": digest_files(HERE, driver_files),
        "context_limits": {"local_code_chars": CODE_CHARS, "line_chars": LINE_CHARS},
        "caller_facts": "Resolved consensus constructor class and observed direct-call count, when available",
        "scored_slots": len(slots), "routed_slots": len(inputs),
        "static_rules": dict(Counter(row["static_rule"] for row in slots)),
        "routed_with_caller_facts": sum(bool(row["caller_facts"]) for row in inputs),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".prepare-flake8-") as staging:
        stage = Path(staging) / "inputs"
        stage.mkdir()
        write_json(stage / "slots.json", slots)
        write_json(stage / "model-inputs.json", inputs)
        manifest["output_sha256"] = digest_files(stage, ("slots.json", "model-inputs.json"))
        write_json(stage / "manifest.json", manifest)
        stage.rename(output)
    print(f"Prepared {len(slots)} frozen Flake8 parameters and {len(inputs)} model inputs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-dir", type=Path, default=OFFLINE)
    parser.add_argument("--quac-checkout", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.baseline_dir, args.quac_checkout, args.output_dir)
