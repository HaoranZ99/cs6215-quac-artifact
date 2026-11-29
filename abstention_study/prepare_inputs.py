"""Prepare a common label-free corpus for inference at native QuAC abstentions."""

import argparse
import ast
from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from full_study.caller_study import extract, index_source, summarize_evidence
from full_study.sources import PROJECTS, run_directory, verified_sources
from model_inputs import CODE_CHARS, LINE_CHARS, SourceMask, local_view
from run_pilot import parameters, top_level_functions


HELDOUT = ("packaging", "pluggy")
TYPE_MODULES = {"typing", "typing_extensions"}
TYPING_NAMES = {"cast", "assert_type", "reveal_type", "TypeAlias", "TYPE_CHECKING"}


def typing_bindings(tree):
    names = {f"{module}.{name}": name for module in TYPE_MODULES for name in TYPING_NAMES}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in TYPE_MODULES:
                    names.update({f"{alias.asname or alias.name}.{name}": name for name in TYPING_NAMES})
        elif isinstance(node, ast.ImportFrom) and node.module in TYPE_MODULES:
            for alias in node.names:
                if alias.name == "*":
                    names.update({name: name for name in TYPING_NAMES})
                elif alias.name in TYPING_NAMES:
                    names[alias.asname or alias.name] = alias.name
    return names


class PromptMask(SourceMask):
    """Keep executable evidence; remove explicit developer type assertions and declarations."""

    def __init__(self, names):
        self.names = names

    def typing_name(self, node):
        if isinstance(node, (ast.Name, ast.Attribute)):
            return self.names.get(ast.unparse(node))
        return None

    def visit_Call(self, node):
        operation = self.typing_name(node.func)
        if operation in {"cast", "assert_type", "reveal_type"}:
            position = 1 if operation == "cast" else 0
            value = node.args[position] if len(node.args) > position else next(
                (kw.value for kw in node.keywords if kw.arg in {"val", "value", "obj"}), None
            )
            return self.visit(value) if value is not None else ast.copy_location(ast.Constant(Ellipsis), node)
        return self.generic_visit(node)

    def visit_AnnAssign(self, node):
        if self.typing_name(node.annotation) == "TypeAlias":
            return ast.copy_location(ast.Pass(), node)
        return super().visit_AnnAssign(node)

    def visit_If(self, node):
        test = node.test
        negated = isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not)
        if self.typing_name(test.operand if negated else test) == "TYPE_CHECKING":
            keep = node.body if negated else node.orelse
            result = []
            for statement in keep:
                masked = self.visit(statement)
                if isinstance(masked, list):
                    result.extend(masked)
                elif masked is not None:
                    result.append(masked)
            return result or [ast.copy_location(ast.Pass(), node)]
        return self.generic_visit(node)


def original_slots(project):
    inputs = run_directory(project) / "inputs"
    raw = (inputs / "slots.json").read_bytes()
    manifest = json.loads((inputs / "manifest.json").read_bytes())
    digest = sha256(raw).hexdigest()
    if digest != manifest["output_sha256"]["slots.json"]:
        raise ValueError(f"Frozen routing hash mismatch for {project}")
    policies = json.loads(raw)
    rows = [row for row in policies if row["static_rule"] == "no_candidates" and row["static_rank"] is None]
    if any(row["eligible"] or row["eligible_ids"] for row in rows):
        raise ValueError(f"A native-empty slot was routed for {project}")
    return [row["slot"] for row in rows], digest, len(policies)


def heldout_slots(project):
    raw = (HERE / "heldout" / project / "inputs.json").read_bytes()
    rows = json.loads(raw)
    if any(row["slot_id"] != "/".join(row["slot"]) for row in rows):
        raise ValueError(f"Invalid held-out slot key for {project}")
    return [row["slot"] for row in rows if row["baseline_type"] is None], sha256(raw).hexdigest(), len(rows)


def function_views(sources, slots):
    by_target = defaultdict(set)
    for slot in slots:
        by_target[tuple(slot[:3])].add(slot[-1])
    views = {}
    for filename, source in sources.items():
        path = Path(filename)
        module = ".".join(path.parts[:-1] if path.name == "__init__.py" else path.with_suffix("").parts)
        tree = ast.parse(source, filename=filename)
        names = typing_bindings(tree)
        for namespace, function in top_level_functions(tree):
            target = (module, namespace, function.name)
            if target not in by_target:
                continue
            masked = PromptMask(names).visit(deepcopy(function))
            if not by_target[target] <= {p.arg for p in parameters(masked)}:
                raise ValueError(f"Cannot align a target parameter in {target}")
            for name in sorted(by_target[target]):
                key = "/".join((*target, name))
                if key in views:
                    raise ValueError(f"Duplicate source definition for {key}")
                # Same truncation, parameter-priority and omission policy as the original local reranker.
                view = local_view(masked, name)
                if not view or len(view) > CODE_CHARS:
                    raise ValueError(f"Local excerpt exceeds its character budget at {key}")
                views[key] = view
    return views


def make_items(sources, requested):
    slots = sorted(tuple(slot) for slot in requested)
    if len(slots) != len(set(slots)) or any(len(slot) != 4 for slot in slots):
        raise ValueError("Study positions must be distinct four-part parameter slots")
    policies = {"/".join(slot): {"slot": slot} for slot in slots}
    views = function_views(sources, slots)
    if views.keys() != policies.keys():
        raise ValueError(f"Input/source slot mismatch: {sorted(policies.keys() - views.keys())[:5]}")
    observations, unknown = extract(index_source(sources), policies)
    items = []
    for key, policy in policies.items():
        observed = observations.get(key, [])
        facts, strict, _ = summarize_evidence(observed, unknown[key], [])
        classes = {row["argument_class"] for row in observed}
        known = next(iter(classes)) if len(classes) == 1 else None
        items.append({"slot": list(policy["slot"]), "slot_id": key,
                      "local_code": views[key], "caller_facts": facts,
                      "strict_static": strict, "known_only_static": known})
    return items


def save(path, data):
    raw = (json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file() or path.read_bytes() != raw:
        with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            handle.write(raw)
        Path(handle.name).replace(path)
    return sha256(raw).hexdigest()


def prepare_project(project, wheel_dir, destination):
    if project in PROJECTS:
        cohort, source_loader = "original", verified_sources
        requested, slots_digest, scored = original_slots(project)
    else:
        from abstention_study.heldout_sources import verified_sources as heldout_sources
        cohort, source_loader = "heldout", heldout_sources
        requested, slots_digest, scored = heldout_slots(project)
    sources = source_loader(project, wheel_dir)
    items = make_items(sources, requested)
    input_digest = save(destination / "inputs" / (project + ".json"), items)
    source_manifest = [(filename, sha256(code.encode()).hexdigest()) for filename, code in sorted(sources.items())]
    manifest = {
        "schema": 1, "project": project, "cohort": cohort, "scored_parameters": scored,
        "native_abstentions": len(items), "routed_slot_archive_sha256": slots_digest,
        "input_file_sha256": input_digest,
        "ordered_slot_ids_sha256": sha256("\n".join(row["slot_id"] for row in items).encode()).hexdigest(),
        "verified_source_file_count": len(source_manifest),
        "canonical_utf8_source_inventory_sha256": sha256(json.dumps(source_manifest, separators=(",", ":")).encode()).hexdigest(),
        "sort_order": "Tuple order on module, namespace, function and parameter, within each project.",
        "local_view": {"max_characters": CODE_CHARS, "max_line_characters": LINE_CHARS,
                       "mask": "Remove signature and variable annotations, type comments, decorators, docstrings, "
                               "type alias declarations, TYPE_CHECKING-only branches and explicit typing cast/assertions. "
                               "Keep runtime type tests, names, literals and ordinary code. No module bindings are appended."},
        "with_caller_facts": sum(bool(item["caller_facts"]) for item in items),
        "with_strict_static": sum(item["strict_static"] is not None for item in items),
        "with_known_only_static": sum(item["known_only_static"] is not None for item in items),
        "model_requests": 0,
    }
    save(destination / "manifests" / (project + ".json"), manifest)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=("original", "heldout", "all"), default="original")
    parser.add_argument("--wheels-dir", type=Path)
    parser.add_argument("--heldout-wheels-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=HERE)
    args = parser.parse_args()
    totals = Counter()
    for cohort, projects, directory in (("original", PROJECTS, args.wheels_dir),
                                        ("heldout", HELDOUT, args.heldout_wheels_dir)):
        if args.cohort not in ("all", cohort):
            continue
        if directory is None:
            parser.error(f"Missing wheel directory for {cohort} cohort")
        for project in projects:
            manifest = prepare_project(project, directory, args.output_dir)
            print(f"{project}: {manifest['native_abstentions']} native abstentions; {manifest['input_file_sha256']}", flush=True)
            totals[cohort] += manifest["native_abstentions"]
        if cohort == "original" and totals[cohort] != 6037:
            raise ValueError("Original abstention cohort differs from the frozen ten-project census")
    print(dict(totals))
