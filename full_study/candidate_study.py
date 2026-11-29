"""Full-corpus, offline static candidate expansion from verified masked Python source.

python -B full_study/candidate_study.py --wheels-dir DIRECTORY [--output-dir DIRECTORY]
"""

import argparse
import ast
import builtins
from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from model_inputs import SourceMask
from run_pilot import parameters, top_level_functions
from type_normalization import normalize_type
from sources import PROJECTS, module_sources, run_directory, scoring_bindings

FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
SCOPES = (*FUNCTIONS, ast.ClassDef, ast.Lambda)
COHORT_RULE = "At least two syntactically distinct checked alternatives, or a direct target-type check with explicit fallback."
CONTAINER_NAMES = {"list", "set", "frozenset", "tuple"}
CONTRACT_ERRORS = {"TypeError", "ValueError"}


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def local_nodes(node):
    yield node
    if not isinstance(node, SCOPES):
        for child in ast.iter_child_nodes(node):
            yield from local_nodes(child)


def is_name(node, name):
    return isinstance(node, ast.Name) and node.id == name


def combined(parts):
    return set().union(*parts) if parts and all(parts) else set()


def type_names(node):
    if isinstance(node, ast.Tuple):
        return combined([type_names(x) for x in node.elts])
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return combined([type_names(node.left), type_names(node.right)])
    if (isinstance(node, ast.Call) and is_name(node.func, "type")
            and len(node.args) == 1 and isinstance(node.args[0], ast.Constant)
            and node.args[0].value is None and not node.keywords):
        return {"None"}
    if not isinstance(node, (ast.Name, ast.Attribute)):
        return set()
    root = node
    while isinstance(root, ast.Attribute):
        root = root.value
    if not isinstance(root, ast.Name):
        return set()
    name = ast.unparse(node)
    tail = name.rsplit(".", 1)[-1]
    # Skip variable-held classinfo/tuples and uppercase constant names.
    if isinstance(getattr(builtins, tail, None), type) or (tail[0].isupper() and not tail.isupper()):
        return {name}
    return set()


def instance_types(test, parameter):
    if (isinstance(test, ast.Call) and is_name(test.func, "isinstance")
            and len(test.args) == 2 and not test.keywords and is_name(test.args[0], parameter)):
        return type_names(test.args[1])
    return set()


def checked_elements(test, parameter):
    if not (isinstance(test, ast.Call) and is_name(test.func, "all") and not test.keywords
            and len(test.args) == 1 and isinstance(test.args[0], ast.GeneratorExp)):
        return set()
    gen = test.args[0]
    if len(gen.generators) == 1:
        loop = gen.generators[0]
        if isinstance(loop.target, ast.Name) and is_name(loop.iter, parameter) and not loop.ifs and not loop.is_async:
            return instance_types(gen.elt, loop.target.id)
    return set()


def positive(test, parameter):
    if isinstance(test, ast.BoolOp):
        if isinstance(test.op, ast.Or):
            return combined([positive(part, parameter) for part in test.values])
        if len(test.values) == 2:
            for nominal, element in (test.values, test.values[::-1]):
                classes = instance_types(nominal, parameter)
                elements = checked_elements(element, parameter)
                if len(classes) == 1 and classes <= CONTAINER_NAMES and elements:
                    cls = next(iter(classes))
                    args = " | ".join(sorted(elements))
                    return {f"{cls}[{args}, ...]" if cls == "tuple" else f"{cls}[{args}]"}
        return set()
    if (isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], ast.Is)
            and any(is_name(left, parameter) and isinstance(right, ast.Constant) and right.value is None
                    for left, right in ((test.left, test.comparators[0]), (test.comparators[0], test.left)))):
        return {"None"}
    return instance_types(test, parameter)


def render_evidence(test):
    return {"line": test.lineno, "code": ast.unparse(test)}


def rebinds(statement, parameter):
    return any(is_name(node, parameter) and isinstance(node.ctx, (ast.Store, ast.Del))
               for node in local_nodes(statement))


def dispatch_parts(statement, parameter):
    accepted, evidence = set(), []
    branch = statement
    while isinstance(branch, ast.If):
        types = positive(branch.test, parameter)
        if not types:
            break
        if not any(isinstance(node, ast.Raise) for node in branch.body):
            accepted.update(types)
            evidence.append(render_evidence(branch.test))
        branch = branch.orelse[0] if len(branch.orelse) == 1 else None
    return accepted, evidence


def type_rejection(branch):
    if len(branch) != 1 or not isinstance(branch[0], ast.Raise):
        return False
    exc = branch[0].exc
    if isinstance(exc, ast.Call):
        exc = exc.func
    return isinstance(exc, ast.Name) and exc.id in CONTRACT_ERRORS


def choose_union(function, parameter):
    choices = []
    pending, pending_evidence = set(), []
    for statement in function.body:
        if isinstance(statement, ast.Assert):
            types = positive(statement.test, parameter)
            if len(types) >= 2:
                choices.append((types, "explicit_assertion", [render_evidence(statement.test)]))
        if isinstance(statement, ast.If):
            test = statement.test
            if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not) and type_rejection(statement.body):
                types = positive(test.operand, parameter)
                if len(types) >= 2:
                    choices.append((types, "explicit_rejection_contract", [render_evidence(test)]))
            members, evidence = dispatch_parts(statement, parameter)
            if len(members) >= 2:
                choices.append((members, "positive_dispatch", evidence))
            if members and not statement.orelse and isinstance(statement.body[-1], ast.Return):
                pending.update(members)
                pending_evidence.extend(evidence)
            else:
                if pending and members:
                    pending.update(members)
                    pending_evidence.extend(evidence)
                if len(pending) >= 2:
                    choices.append((pending, "successive_return_dispatch", pending_evidence))
                pending, pending_evidence = set(), []
        else:
            if len(pending) >= 2:
                choices.append((pending, "successive_return_dispatch", pending_evidence))
            pending, pending_evidence = set(), []
        if rebinds(statement, parameter):
            break
    if len(pending) >= 2:
        choices.append((pending, "successive_return_dispatch", pending_evidence))
    if not choices:
        return None
    # Reject non-nested competing unions; keep one maximal observed union.
    largest = max(choices, key=lambda choice: len(choice[0]))
    if not all(members <= largest[0] for members, _, _ in choices):
        return None
    members, rule, evidence = largest
    return {"type": " | ".join(sorted(members)), "rule": rule, "evidence": evidence}


def broad_evidence(function, parameter):
    checks, alternatives = [], set()
    fallback = False
    for statement in function.body:
        for node in local_nodes(statement):
            if not isinstance(node, (ast.If, ast.IfExp, ast.Assert)):
                continue
            found = set()
            for guard in local_nodes(node.test):
                found.update(positive(guard, parameter))
                if (isinstance(guard, ast.Call) and is_name(guard.func, "callable")
                        and len(guard.args) == 1 and is_name(guard.args[0], parameter)):
                    found.add("callable")
                if (isinstance(guard, ast.Compare) and len(guard.ops) == 1
                        and isinstance(guard.ops[0], ast.IsNot) and is_name(guard.left, parameter)
                        and isinstance(guard.comparators[0], ast.Constant) and guard.comparators[0].value is None):
                    found.add("None")
            if found:
                alternatives.update(found)
                checks.append(render_evidence(node.test))
                fallback |= isinstance(node, ast.IfExp) or isinstance(node, ast.If) and bool(node.orelse)
        if rebinds(statement, parameter):
            break
    return checks if len(alternatives) >= 2 or fallback else []


def masked_view(function, evidence):
    code = ast.unparse(function)
    if len(code) <= 5500:
        return code, "complete_masked_function"
    relevant = {item["line"] for item in evidence}
    fragment = deepcopy(function)

    def abridge(body):
        output = []
        for statement in body:
            if not any(statement.lineno <= line <= statement.end_lineno for line in relevant):
                last = output[-1] if output else None
                if not (isinstance(last, ast.Expr) and isinstance(last.value, ast.Constant)
                        and last.value.value is Ellipsis):
                    output.append(ast.Expr(value=ast.Constant(value=Ellipsis)))
                continue
            for field in ("body", "orelse", "finalbody"):
                sub = getattr(statement, field, None)
                if isinstance(sub, list) and sub and all(isinstance(x, ast.stmt) for x in sub):
                    setattr(statement, field, abridge(sub))
            output.append(statement)
        return output

    fragment.body = abridge(fragment.body)
    code = ast.unparse(ast.fix_missing_locations(fragment))
    if len(code) <= 5500:
        return code, "masked_guard_slice_with_ellipses"
    # A complete parseable stub plus a separately returned list of exact masked tests.
    fragment.body = [ast.Expr(value=ast.Constant(value=Ellipsis))]
    return ast.unparse(ast.fix_missing_locations(fragment)), "masked_signature_with_separate_guards"


def generate(project, wheels):
    run = run_directory(project)
    manifest = read(run / "inputs/manifest.json")
    path = run / "inputs/slots.json"
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["output_sha256"]["slots.json"]:
        raise ValueError(f"Slot archive changed for {project}")
    slots = read(path)
    wanted = defaultdict(list)
    for row in slots:
        module, namespace, function, parameter = row["slot"]
        wanted[module, namespace, function].append(parameter)
    proposals, sites = {}, {}
    processed = set()
    for module, (tree, _) in module_sources(project, wheels).items():
        for namespace, original in top_level_functions(tree):
            key = module, namespace, original.name
            if key not in wanted:
                continue
            masked = SourceMask().visit(deepcopy(original))
            ast.fix_missing_locations(masked)
            available = {arg.arg for arg in parameters(masked)}
            for parameter in wanted[key]:
                slot = (*key, parameter)
                slot_id = "/".join(slot)
                if slot in processed or parameter not in available:
                    raise ValueError(f"Ambiguous or missing masked parameter: {slot_id}")
                processed.add(slot)
                proposal = choose_union(masked, parameter)
                evidence = broad_evidence(masked, parameter)
                if proposal:
                    proposals[slot_id] = proposal
                    if not evidence:
                        evidence = proposal["evidence"]
                if evidence:
                    code, kind = masked_view(masked, evidence)
                    ast.parse(code)
                    sites[slot_id] = {"slot": list(slot), "local_code": code,
                                      "evidence": evidence, "code_view": kind}
    if len(processed) != len(slots) or len(processed) != manifest["scored_slots"]:
        raise ValueError(f"Missing scored locations in {project}")
    return proposals, sites


def frozen_candidates(project):
    # Only the native prediction (including no-prediction state) and the old raw
    # candidate expression are projected; original annotation/score fields never
    # enter deduplication or the neural site/proposal artifacts.
    run = run_directory(project)
    results = HERE.parent / "results"
    if project == "flake8":
        path = results / "flake8-2026-11-18/scored-parameters.json"
    elif project in ("click", "flask", "urllib3"):
        path = results / "offline-2026-11-18" / project / "scored-parameters.json"
    else:
        path, = (run / "offline").glob("*/scored-parameters.json")
    return {tuple(row["slot"]): [c["annotation"] for c in row["candidates"]]
            if row["native_annotation"] is not None else [] for row in read(path)}


def count_fields():
    return dict(scored=0, native_no_prediction=0, old_exact_available=0, old_exact_absent=0,
                proposals=0, proposed_on_old_exact_absent=0, proposed_on_no_prediction=0,
                confirmed_full_matches=0, semantically_new_proposals=0, newly_reachable=0,
                newly_reachable_without_native_prediction=0, forced_repairs=0, forced_regressions=0,
                hybrid_exact=0, hybrid_prediction_coverage=0, original_candidate_ranks_validated=0)


def display_counts(counts):
    return dict(counts, net_forced_top1=counts["forced_repairs"] - counts["forced_regressions"],
                forced_top1_exact=counts["hybrid_exact"] + counts["forced_repairs"] - counts["forced_regressions"],
                expanded_candidate_ceiling=counts["old_exact_available"] + counts["newly_reachable"],
                expanded_prediction_coverage=counts["hybrid_prediction_coverage"] + counts["proposed_on_no_prediction"],
                proposal_exact_fraction=round(counts["confirmed_full_matches"] / counts["proposals"], 6)
                if counts["proposals"] else None)


def evaluate(project, proposals, scopes, old):
    rows = read(run_directory(project) / "score-parameters.json")
    labels, counts = {}, count_fields()
    for row in rows:
        slot = tuple(row["slot"])
        key = "/".join(slot)
        scope = scopes[slot[0]]
        gold = normalize_type(row["gold_annotation"], scope)
        original = [normalize_type(value, scope) for value in old[slot]]
        exact = [rank for rank, value in enumerate(original, 1) if value == gold]
        if (gold is None or old[slot] != row["candidate_types"] or exact != row["exact_ranks"]
                or (row["hybrid_rank"] in exact) != row["hybrid_exact"]):
            raise ValueError(f"Canonical scoring disagreement at {key}")
        counts["original_candidate_ranks_validated"] += len(original)
        counts["scored"] += 1
        counts["native_no_prediction"] += not original
        counts["old_exact_available"] += bool(exact)
        counts["old_exact_absent"] += not exact
        counts["hybrid_exact"] += row["hybrid_exact"]
        counts["hybrid_prediction_coverage"] += row["hybrid_rank"] is not None
        if key not in proposals:
            continue
        item = proposals[key]
        hit = normalize_type(item["type"], scope) == gold
        counts["proposals"] += 1
        counts["proposed_on_old_exact_absent"] += not exact
        counts["proposed_on_no_prediction"] += not original
        counts["confirmed_full_matches"] += hit
        counts["semantically_new_proposals"] += not item["equivalent_old_ranks"]
        counts["newly_reachable"] += hit and not exact
        counts["newly_reachable_without_native_prediction"] += hit and not original
        counts["forced_repairs"] += hit and not row["hybrid_exact"]
        counts["forced_regressions"] += not hit and row["hybrid_exact"]
        labels[key] = {"exact": hit, "hybrid_exact": row["hybrid_exact"], "previous_exact_ranks": exact}
    return counts, labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheels-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=HERE)
    parser.add_argument("--generate-only", action="store_true",
                        help="Write the two label-free neural inputs and skip evaluation.")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    proposals, sites = {}, {}
    for project in PROJECTS:
        proposals[project], sites[project] = generate(project, args.wheels_dir)
    write(args.output_dir / "candidate_sites.json", {"schema": 1, "gate": COHORT_RULE, "projects": sites})
    # Finish every label-free type and rank mapping before any reference scoring.
    scopes_by_project, originals = {}, {}
    for project in PROJECTS:
        scopes = scoring_bindings(project, args.wheels_dir)
        old = frozen_candidates(project)
        originals[project], scopes_by_project[project] = old, scopes
        for key, item in proposals[project].items():
            slot = tuple(key.split("/"))
            scope = scopes[slot[0]]
            candidate = normalize_type(item["type"], scope)
            if candidate is None:
                raise ValueError(f"Cannot normalize generated union: {project} {key}")
            item["equivalent_old_ranks"] = [rank for rank, spelling in enumerate(old[slot], 1)
                                            if normalize_type(spelling, scope) == candidate]
    write(args.output_dir / "candidate_proposals.json", {"schema": 1, "projects": proposals})
    if args.generate_only:
        return
    totals = Counter(count_fields())
    labels, project_counts = {}, {}
    for project in PROJECTS:
        counts, labels[project] = evaluate(project, proposals[project], scopes_by_project[project], originals[project])
        counts["broad_sites"] = len(sites[project])
        project_counts[project] = display_counts(counts)
        totals.update(counts)
    if (totals["scored"], totals["native_no_prediction"], totals["old_exact_available"],
            totals["hybrid_exact"]) != (12379, 6037, 2482, 2455):
        raise ValueError("Mismatch with original ten-project study")
    result = {"schema": 1, "reference": "Frozen full-annotation normalizer with pinned module bindings; every old candidate rank verified.",
              "scope": "All scored slots. A single generated type is promoted to first, or the frozen hybrid is kept.",
              "total": display_counts(totals), "projects": project_counts, "proposal_labels": labels}
    write(args.output_dir / "candidate_results.json", result)
    print(json.dumps(result["total"], indent=2))


if __name__ == "__main__":
    main()
