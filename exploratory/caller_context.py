"""Evaluate an offline caller-evidence override on every routed Sphinx 7.1.0 slot."""

import argparse
import ast
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from constructor_rule import _actual_arguments, _defined_names, _module_bindings, _scope_nodes, _signature
from model_inputs import SourceMask

RUN = ROOT / "results" / "extension-2026-11-19" / "sphinx"
KNOWN = "sphinx.util.inventory/InventoryFile/load_v1/stream"
FUNCTION = (ast.FunctionDef, ast.AsyncFunctionDef)
WHEEL_SHA256 = "9bdfb5a2b28351d4fdf40a63cd006dbad727f793b243e669fc950d7116c634af"


class Mask(SourceMask):
    """Keep only the builtin method decorators needed for descriptor binding."""

    def visit_FunctionDef(self, node):
        decorators = node.decorator_list[:]
        node = super().visit_FunctionDef(node)
        node.decorator_list = decorators
        return node

    visit_AsyncFunctionDef = visit_FunctionDef


def read_verified_sources(wheel, manifest):
    if hashlib.sha256(wheel.read_bytes()).hexdigest() != WHEEL_SHA256:
        raise ValueError("Sphinx 7.1.0 wheel digest mismatch")
    trees = {}
    with ZipFile(wheel) as package:
        for name, digest in sorted(manifest["source_sha256"].items()):
            source = package.read(name)
            if hashlib.sha256(source).hexdigest() != digest:
                raise ValueError(f"Source mismatch: {name}")
            path = Path(name)
            parts = path.with_suffix("").parts
            module = ".".join(parts[:-1] if path.name == "__init__.py" else parts)
            tree = Mask().visit(ast.parse(source, filename=name))
            trees[module] = (name, tree)
    return trees


def receiver(method):
    first = [*method.args.posonlyargs, *method.args.args][:1]
    if not first:
        return None
    if not method.decorator_list and first[0].arg == "self":
        return "self"
    if ([ast.unparse(item) for item in method.decorator_list] == ["classmethod"]
            and first[0].arg == "cls"):
        return "cls"
    return None


def dominates(assignment, use, parents):
    """The assignment must precede a containing statement in the same statement list."""
    owner = parents[assignment]
    while use in parents and parents[use] is not owner:
        use = parents[use]
    for _, block in ast.iter_fields(owner):
        if isinstance(block, list) and assignment in block and use in block:
            return block.index(assignment) < block.index(use)
    return False


def witness(argument, call, assignments, parents, locals_, classes):
    expression = argument
    assignment = None
    if isinstance(expression, ast.Name):
        assignment = assignments.get(expression.id)
        if assignment is None or not dominates(assignment, call, parents):
            return None
        expression = assignment.value
    if not (isinstance(expression, ast.Call) and isinstance(expression.func, ast.Name)):
        return None
    name = expression.func.id
    if name in locals_ or name not in classes:
        return None
    return {
        "constructor_class": classes[name], "constructor_line": expression.lineno,
        "call_line": call.lineno,
        "argument": ast.unparse(argument), "constructor": ast.unparse(expression),
    }


def proposals_from_source(trees, items):
    routed = {tuple(i["slot"]): i for i in items}
    observations = defaultdict(list)
    method_names = Counter(
        fn.name for _, tree in trees.values() for cls in ast.walk(tree)
        if isinstance(cls, ast.ClassDef) for fn in cls.body if isinstance(fn, FUNCTION)
    )
    for module, (filename, tree) in trees.items():
        classes = [node for node in tree.body if isinstance(node, ast.ClassDef)]
        bindings = _module_bindings(tree, module, filename.endswith("/__init__.py"))
        # The expression must name a concrete, ordinary, same-module constructor.
        nominal = {cls.name: f"{module}.{cls.name}" for cls in classes
                   if bindings.get(cls.name) == f"{module}.{cls.name}"
                   and not cls.decorator_list and not cls.keywords and not cls.bases
                   and not any(isinstance(n, FUNCTION) and n.name == "__new__" for n in cls.body)}
        for cls in classes:
            if bindings.get(cls.name) != f"{module}.{cls.name}" or cls.keywords or cls.decorator_list:
                continue
            methods = [n for n in cls.body if isinstance(n, FUNCTION)]
            definitions = Counter(_defined_names(_scope_nodes(cls.body)))
            targets = {m.name: m for m in methods if receiver(m) in {"self", "cls"}
                       and method_names[m.name] == 1 and definitions[m.name] == 1}
            for caller in methods:
                recv = receiver(caller)
                nodes = list(_scope_nodes(caller.body))
                bindings_written = Counter(_defined_names(nodes))
                if recv is None or bindings_written[recv]:
                    continue
                params = set(_signature(caller).parameters)
                # Reject outer cells that a nested scope might update.
                external = {name for n in ast.walk(caller) if isinstance(n, (ast.Global, ast.Nonlocal))
                            for name in n.names}
                locals_ = set(bindings_written) | params | external
                assignments = {n.targets[0].id: n for n in nodes if isinstance(n, ast.Assign)
                               and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)
                               and bindings_written[n.targets[0].id] == 1
                               and n.targets[0].id not in params | external}
                parents = {child: parent for parent in ast.walk(caller) for child in ast.iter_child_nodes(parent)}
                for call in nodes:
                    if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                            and isinstance(call.func.value, ast.Name) and call.func.value.id == recv):
                        continue
                    target = targets.get(call.func.attr)
                    if target is None or (recv == "cls" and receiver(target) == "self"):
                        continue
                    signature = _signature(target)
                    signature = signature.replace(parameters=list(signature.parameters.values())[1:])
                    bound = _actual_arguments(call, signature)
                    for param in signature.parameters:
                        slot = (module, cls.name, target.name, param)
                        if slot not in routed:
                            continue
                        evidence = witness(bound.get(param), call, assignments, parents, locals_, nominal)
                        if evidence:
                            evidence.update(file=filename, caller=f"{module}.{cls.name}.{caller.name}")
                        observations[slot].append(evidence)
    proposed = {}
    for slot, cases in sorted(observations.items()):
        if None in cases or len({w["constructor_class"] for w in cases}) != 1:
            continue
        name = cases[0]["constructor_class"]
        matches = [c for c in routed[slot]["candidates"] if c["type"] == name]
        if len(matches) != 1:
            continue
        proposed[routed[slot]["slot_id"]] = {
            "slot_id": routed[slot]["slot_id"], "proposed_candidate": matches[0]["id"],
            "caller_facts": [{"constructor_class": name, "observed_calls": len(cases)}],
            "witnesses": cases,
        }
    return proposed


def evaluate(wheel):
    manifest = json.loads((RUN / "inputs/manifest.json").read_bytes())
    inputs_raw = (RUN / "inputs/model-inputs.json").read_bytes()
    if hashlib.sha256(inputs_raw).hexdigest() != manifest["output_sha256"]["model-inputs.json"]:
        raise ValueError("Frozen input digest mismatch")
    items = json.loads(inputs_raw)
    trees = read_verified_sources(wheel, manifest)
    if len(items) != 1694 or any(item["caller_facts"] for item in items):
        raise ValueError("Unexpected Sphinx cohort")
    proposals = proposals_from_source(trees, items)
    # All proposals and cohort decisions are fixed before reading labels or previous predictions.
    scored = {"/".join(row["slot"]): row for row in json.loads((RUN / "score-parameters.json").read_bytes())
              if row["eligible"]}
    if set(scored) != {item["slot_id"] for item in items}:
        raise ValueError("Frozen scoring and inference cohorts disagree")
    summaries = {key: Counter(dict.fromkeys(("routed", "proposed", "changed", "before_exact",
                                              "after_exact", "repairs", "regressions"), 0))
                 for key in ("all", "known_development_case", "other_routed")}
    for key, row in scored.items():
        proposal = proposals.get(key)
        before = row["hybrid_rank"]
        after = int(proposal["proposed_candidate"][1:]) if proposal else before
        before_exact = before in row["exact_ranks"]
        after_exact = after in row["exact_ranks"]
        if before_exact != row["hybrid_exact"]:
            raise ValueError(f"Archived score mismatch: {key}")
        group = "known_development_case" if key == KNOWN else "other_routed"
        counts = dict(routed=1, proposed=bool(proposal), changed=before != after,
                      before_exact=before_exact, after_exact=after_exact,
                      repairs=after_exact and not before_exact, regressions=before_exact and not after_exact)
        summaries["all"].update(counts)
        summaries[group].update(counts)
        if proposal:
            proposal.update(group=group, before_rank=before, after_rank=after, before_exact=before_exact,
                            after_exact=after_exact, before_type=row["hybrid_type"],
                            after_type=proposal["caller_facts"][0]["constructor_class"])
    return {
        "subject": "Sphinx 7.1.0", "wheel_sha256": WHEEL_SHA256, "verified_source_files": len(trees),
        "model_calls": 0, "known_development_slot": KNOWN,
        "intervention": "Override the archived reranker only when all syntactically resolved same-class "
                        "callers agree on one plain same-module constructor that exactly names one candidate.",
        "scope": "Explicit self/cls only; target method name unique across archived classes, recognized "
                 "descriptor, immediate constructor or single dominating assignment. No imported constructors, "
                 "subclass or external dispatch guarantees, generic-type reconstruction or new candidates.",
        "control": "Frozen hybrid top-1 including fallback, all original routed Sphinx parameters",
        "score": "Exact-rank membership with original frozen scoring. No score used during extraction.",
        "groups": summaries, "proposals": list(proposals.values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = json.dumps(evaluate(args.wheel), indent=2) + "\n"
    if args.output:
        args.output.write_text(output, encoding="utf-8")
    else:
        print(output, end="")
