"""Extract label-free caller evidence and evaluate a deterministic use of that evidence."""

import argparse
import ast
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from constructor_rule import (
    _BUILTIN_CONSTRUCTORS, _STDLIB_CONSTRUCTORS, _actual_arguments, _defined_names,
    _module_bindings, _qualified_name, _scope_nodes, _signature,
)
from exploratory.caller_context import Mask, dominates
from summarize_ten_projects import PROJECTS, run_directory
from full_study.sources import verified_sources


FN = (ast.FunctionDef, ast.AsyncFunctionDef)
PILOT = "sphinx.util.inventory/InventoryFile/load_v1/stream"
LITERAL = {ast.Tuple: "tuple", ast.List: "list", ast.Dict: "dict", ast.Set: "set", ast.JoinedStr: "str"}


def signed_inputs(run):
    manifest = json.loads((run / "inputs/manifest.json").read_bytes())
    data = {}
    for name in ("slots", "model-inputs"):
        filename = name + ".json"
        raw = (run / "inputs" / filename).read_bytes()
        if sha256(raw).hexdigest() != manifest["output_sha256"][filename]:
            raise ValueError(f"Input hash mismatch at {run}/{filename}")
        data[name] = {row["slot_id"]: row for row in json.loads(raw)}
    slots, routed = data["slots"], data["model-inputs"]
    if set(routed) != {key for key, row in slots.items() if row["eligible"]}:
        raise ValueError(f"Routing mismatch under {run}")
    return slots, routed


def descriptor(fn):
    decorations = [d.id if isinstance(d, ast.Name) else None for d in fn.decorator_list]
    if not decorations:
        return "instance"
    if decorations == ["classmethod"]:
        return "class"
    if decorations == ["staticmethod"]:
        return "static"
    return None


def index_source(sources):
    modules, names, aliases, classes, methods, functions = {}, {}, {}, {}, {}, {}
    for filename, code in sources.items():
        path = Path(filename)
        package = path.name == "__init__.py"
        module = ".".join(path.parts[:-1] if package else path.with_suffix("").parts)
        tree = Mask().visit(ast.parse(code, filename=filename))
        modules[module] = (filename, tree)
        bindings = _module_bindings(tree, module, package)
        names[module] = bindings
        aliases.update({f"{module}.{k}": v for k, v in bindings.items() if v and v != f"{module}.{k}"})
        for node in tree.body:
            if not isinstance(node, (*FN, ast.ClassDef)):
                continue
            key = f"{module}.{node.name}"
            if bindings.get(node.name) != key or node.decorator_list:
                continue
            if isinstance(node, FN):
                functions[key] = (module, "global", node.name, _signature(node))
                continue
            if node.keywords:
                continue
            classes[key] = (module, node)
            defined = Counter(_defined_names(_scope_nodes(node.body)))
            for fn in node.body:
                if isinstance(fn, FN) and defined[fn.name] == 1 and descriptor(fn):
                    sig = _signature(fn)
                    if descriptor(fn) != "static" and not sig.parameters:
                        continue
                    methods[(key, fn.name)] = (module, node.name, fn.name, sig, descriptor(fn))

    # Constructor facts are restricted to classes known to produce instances of an ordinary type.
    # An unknown/custom metaclass, __new__, decorator or external ancestor can change the result.
    constructors = {f"builtins.{n}" for n in _BUILTIN_CONSTRUCTORS} | _STDLIB_CONSTRUCTORS
    parents = {}
    for key, (module, node) in classes.items():
        base_names = [("builtins.object" if isinstance(b, ast.Name) and b.id == "object"
                       and "object" not in names[module] else _qualified_name(b, names[module], aliases))
                      for b in node.bases]
        parents[key] = base_names
    while True:
        added = {key for key, (_, n) in classes.items()
                 if key not in constructors and not any(isinstance(member, FN) and member.name == "__new__"
                                                        for member in n.body)
                 and all(base == "builtins.object" or base in constructors and base in classes
                         for base in parents[key])}
        if not added:
            break
        constructors.update(added)

    # Exclude virtual targets overridden by an in-project subclass, including decorated subclasses.
    overrides = defaultdict(set)
    edges = defaultdict(set)
    for module, (_, tree) in modules.items():
        for child in tree.body:
            if not isinstance(child, ast.ClassDef):
                continue
            child_name = f"{module}.{child.name}"
            for base in child.bases:
                parent = _qualified_name(base.value if isinstance(base, ast.Subscript) else base, names[module], aliases)
                if parent:
                    edges[child_name].add(parent)
            overrides[child_name].update(_defined_names(_scope_nodes(child.body)))
    shadowed = set()
    for child, children_names in overrides.items():
        ancestors = set()
        frontier = list(edges[child])
        while frontier:
            base = frontier.pop()
            if base not in ancestors:
                ancestors.add(base)
                frontier.extend(edges[base])
        shadowed.update((base, name) for base in ancestors for name in children_names)
    return SimpleNamespace(modules=modules, names=names, aliases=aliases, classes=classes,
                           methods=methods, functions=functions, constructors=constructors, shadowed=shadowed)


def function_scope(fn, module_bindings):
    nodes = list(_scope_nodes(fn.body))
    writes = Counter(_defined_names(nodes))
    params = set(_signature(fn).parameters)
    external = {name for n in ast.walk(fn) if isinstance(n, (ast.Global, ast.Nonlocal)) for name in n.names}
    locals_ = set(writes) | params | external
    bindings = module_bindings | dict.fromkeys(locals_)
    # A unique unconditional function-level import can also resolve later qualified calls.
    # Calls before this binding are harmless for a valid completed execution (UnboundLocalError).
    local_imports = _module_bindings(ast.Module(body=fn.body, type_ignores=[]), "", False)
    for n in fn.body:
        if ((isinstance(n, ast.Import) or isinstance(n, ast.ImportFrom) and n.level == 0)):
            for alias in n.names:
                name = alias.asname or alias.name.split(".")[0]
                if name not in params | external and writes[name] == 1 and local_imports.get(name):
                    bindings[name] = local_imports[name]
    assignments = {n.targets[0].id: n for n in nodes if isinstance(n, ast.Assign) and len(n.targets) == 1
                   and isinstance(n.targets[0], ast.Name) and writes[n.targets[0].id] == 1
                   and n.targets[0].id not in params | external}
    first = list(_signature(fn).parameters)[:1]
    recv = first[0] if first and ((descriptor(fn), first[0]) in {("instance", "self"), ("class", "cls")}) else None
    if recv and writes[recv]:
        recv = None
    return SimpleNamespace(nodes=nodes, writes=writes, bindings=bindings, assignments=assignments,
                           parents={c: p for p in ast.walk(fn) for c in ast.iter_child_nodes(p)}, recv=recv)


def actual_target(call, index, scope, owner):
    func = call.func
    qualified = _qualified_name(func, scope.bindings, index.aliases)
    if qualified in index.functions:
        return index.functions[qualified]
    ordinary_constructor = qualified in index.constructors and qualified in index.classes
    bound_receiver = ordinary_constructor
    if ordinary_constructor:
        details = index.methods.get((qualified, "__init__"))
    elif isinstance(func, ast.Attribute):
        is_virtual = scope.recv and owner and isinstance(func.value, ast.Name) and func.value.id == scope.recv
        owner_key = owner if is_virtual else _qualified_name(func.value, scope.bindings, index.aliases)
        method_key = (owner_key, func.attr)
        if is_virtual and method_key in index.shadowed:
            return None
        details = index.methods.get(method_key)
        if details:
            kind = details[-1]
            if is_virtual and scope.recv == "cls" and kind == "instance":
                return None
            bound_receiver = kind == "class" or is_virtual and kind == "instance"
    else:
        return None
    if details:
        module, cls, fn, sig, _ = details
        if bound_receiver:
            sig = sig.replace(parameters=list(sig.parameters.values())[1:])
        return module, cls, fn, sig
    return None


def argument_fact(arg, call, index, scope):
    expr, use = arg, call
    definition_lines = []
    for _ in range(3):
        if not isinstance(expr, ast.Name):
            break
        assignment = scope.assignments.get(expr.id)
        if assignment is None or not dominates(assignment, use, scope.parents):
            return None
        definition_lines.append(assignment.lineno)
        expr, use = assignment.value, assignment
    if isinstance(expr, ast.Call):
        name = _qualified_name(expr.func, scope.bindings, index.aliases)
        if name not in index.constructors:
            return None
        kind = "constructor"
    elif isinstance(expr, ast.Constant) and expr.value is not Ellipsis:
        name = "builtins." + type(expr.value).__name__
        kind = "literal"
    elif type(expr) in LITERAL:
        name, kind = "builtins." + LITERAL[type(expr)], "literal"
    else:
        return None
    return dict(argument_class=name, kind=kind, origin_line=expr.lineno, assignment_lines=definition_lines)


def extract(index, slots):
    targets = defaultdict(list)
    for key, row in slots.items():
        module, cls, fn, param = row["slot"]
        targets[module, cls, fn].append((param, key))
    observations = defaultdict(list)
    unknown = Counter()
    for module, (filename, tree) in index.modules.items():
        module_bindings = index.names[module]
        scopes = [("<module>", None, SimpleNamespace(nodes=_scope_nodes(tree.body), recv=None,
                  bindings=module_bindings, assignments={}, parents={}))]
        for n in tree.body:
            if isinstance(n, FN):
                scopes.append((n.name, None, function_scope(n, module_bindings)))
            elif isinstance(n, ast.ClassDef):
                for fn in n.body:
                    if isinstance(fn, FN):
                        scopes.append((n.name + "." + fn.name, f"{module}.{n.name}", function_scope(fn, module_bindings)))
        for caller, owner, scope in scopes:
            for call in scope.nodes:
                if not isinstance(call, ast.Call):
                    continue
                target = actual_target(call, index, scope, owner)
                if target is None or target[:3] not in targets:
                    continue
                bound = _actual_arguments(call, target[3])
                for parameter, key in targets[target[:3]]:
                    arg = bound.get(parameter)
                    fact = argument_fact(arg, call, index, scope)
                    if fact is None:
                        unknown[key] += 1
                        continue
                    observations[key].append(dict(**fact, file=filename, caller=f"{module}.{caller}",
                                                  call_line=call.lineno, call_column=call.col_offset))
    return observations, unknown


def summarize_evidence(observed, n_unknown, old):
    by_type = defaultdict(Counter)
    for fact in observed:
        by_type[fact["argument_class"]][fact["kind"]] += 1
    old_counts = {r["constructor_class"]: r["observed_calls"] for r in old}
    adds_evidence = any(sum(kinds.values()) > old_counts.get(name, 0) for name, kinds in by_type.items())
    # No baseline payload is rewritten just for a new representation of the same old class and count.
    prompt = list(old)
    if adds_evidence:
        prompt = [{"argument_class": name, "observed_calls": sum(kinds.values()),
                   "sources": dict(sorted(kinds.items()))} for name, kinds in sorted(by_type.items())]
        # Preserve previous observations if they contained more support than this extractor recovered.
        prompt += [fact for fact in old if fact["observed_calls"] > sum(by_type[fact["constructor_class"]].values())]
        if n_unknown:
            prompt.append({"other_resolved_calls_with_unknown_argument": n_unknown})
    all_types = set(by_type) | set(old_counts)
    consensus = next(iter(all_types)) if len(all_types) == 1 and n_unknown == 0 and observed else None
    return prompt, consensus, adds_evidence


def project_maps(project, wheel_dir):
    run = run_directory(project)
    slots, items = signed_inputs(run)
    sources = verified_sources(project, wheel_dir)
    observations, unknown = extract(index_source(sources), slots)
    all_slots, interventions, provenance = {}, {}, {}
    for key in sorted(slots):
        observed = observations.get(key, [])
        item = items.get(key)
        old = item["caller_facts"] if item else []
        facts, consensus, new = summarize_evidence(observed, unknown[key], old)
        matches = [c["id"] for c in item["candidates"] if c["type"] == consensus] if item else []
        choice = matches[0] if len(matches) == 1 else None
        all_slots[key] = {"original_routed": bool(item), "caller_facts": facts, "consensus_type": consensus}
        if new and item:
            interventions[key] = {"caller_facts": facts, "deterministic_candidate": choice}
        if observed:
            provenance[key] = {"witnesses": observed, "unresolved_arguments_at_resolved_calls": unknown[key]}
    return all_slots, interventions, provenance


def score(project, all_slots, interventions):
    run = run_directory(project)
    rows = json.loads((run / "score-parameters.json").read_bytes())
    counts = Counter(dict.fromkeys(("scored", "routed", "with_facts", "routed_with_facts", "new_routed_facts",
                                    "unpinned_consensus_or_no_candidate", "unique_overrides", "changed",
                                    "before_exact", "after_exact", "repairs", "regressions"), 0))
    changes = []
    if set(all_slots) != {"/".join(row["slot"]) for row in rows}:
        raise ValueError(f"Scored slots changed for {project}")
    for row in rows:
        key = "/".join(row["slot"])
        plan = interventions.get(key)
        before = row["hybrid_rank"]
        choice = plan and plan["deterministic_candidate"]
        after = int(choice[1:]) if choice else before
        a, b = before in row["exact_ranks"], after in row["exact_ranks"]
        if row["hybrid_exact"] != a or row["eligible"] != all_slots[key]["original_routed"]:
            raise ValueError(f"Inconsistent archived result at {key}")
        counts.update(dict(scored=1, routed=int(row["eligible"]), with_facts=bool(all_slots[key]["caller_facts"]),
                           routed_with_facts=bool(row["eligible"] and all_slots[key]["caller_facts"]),
                           new_routed_facts=bool(plan), unpinned_consensus_or_no_candidate=bool(plan and not choice),
                           unique_overrides=bool(choice), changed=before != after, before_exact=a, after_exact=b,
                           repairs=b and not a, regressions=a and not b))
        if before != after:
            changes.append(dict(slot_id=key, known_sphinx_pilot=key == PILOT, before_rank=before, after_rank=after,
                                before_type=row["hybrid_type"], after_type=row["candidate_types"][after - 1],
                                before_exact=a, after_exact=b))
    return dict(counts), changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=HERE)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_slots, interventions, provenance = {}, {}, {}
    for project in PROJECTS:
        all_slots[project], interventions[project], provenance[project] = project_maps(project, args.wheel_dir)
    # Freeze all ten label-free maps before opening any project score file.
    for name, projects in (("caller_all_slots", all_slots), ("caller_interventions", interventions),
                           ("caller_provenance", provenance)):
        result = {"version": 1, "projects": projects}
        (args.output_dir / (name + ".json")).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    summaries, changes, total = {}, {}, Counter()
    for project in PROJECTS:
        summary, changes[project] = score(project, all_slots[project], interventions[project])
        summaries[project] = summary
        total.update(summary)
    if (total["scored"], total["routed"], total["before_exact"]) != (12379, 4397, 2455):
        raise ValueError("Frozen study denominator or score changed")
    result = {"version": 1, "model_calls": 0, "method": "Concrete types at observed direct calls, inferred from "
              "constructors or literals and up to three dominating single-definition local assignments. "
              "The deterministic arm substitutes a unique admissible nominal candidate when all observed "
              "classified arguments agree and no statically resolved call has an unknown argument. "
              "A subclass, a generic type argument or an annotation is not inferred from an observed class.",
              "scope": "Observations within the pinned package at direct AST-resolved call sites. External callers, "
              "unknown dispatch, nested code and call argument unpacking can limit coverage. Concrete values need "
              "not have the same type as a developer-declared interface.", "projects": summaries,
              "total": dict(total), "changed_parameters": changes}
    (args.output_dir / "caller_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(total, sort_keys=True))


if __name__ == "__main__":
    main()
