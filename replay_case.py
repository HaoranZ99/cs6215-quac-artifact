"""Replay a hand-authored ranking and caller-compatibility check for one slot."""

import ast
from itertools import pairwise
from pathlib import Path


SLOT = ("flake8.main.options", "global", "register_preliminary_options", "parser")
CALLEE_PATH = Path("flake8/main/options.py")
CALLER_PATH = Path("flake8/main/application.py")
STUB_PATH = Path("quac/typeshed_client_ex/stdlib/argparse.pyi")


def _read_tree(root: Path, relative_path: Path) -> ast.Module:
    return ast.parse((root / relative_path).read_text(encoding="utf-8"))


def _source_evidence(masked_root: Path) -> dict:
    callee_tree = _read_tree(masked_root, CALLEE_PATH)
    callee = next(
        node for node in callee_tree.body if isinstance(node, ast.FunctionDef) and node.name == SLOT[2]
    )
    parameter = next(argument for argument in callee.args.args if argument.arg == SLOT[3])
    if parameter.annotation is not None:
        raise ValueError("The replay requires the masked parameter.")

    caller_tree = _read_tree(masked_root, CALLER_PATH)
    imports_argparse = any(
        alias.name == "argparse" and alias.asname is None
        for statement in caller_tree.body
        if isinstance(statement, ast.Import)
        for alias in statement.names
    )
    imports_options = any(
        alias.name == "options" and alias.asname is None
        for statement in caller_tree.body
        if isinstance(statement, ast.ImportFrom) and statement.module == "flake8.main" and statement.level == 0
        for alias in statement.names
    )
    if not imports_argparse or not imports_options:
        raise ValueError("The caller import bindings could not be resolved.")
    application = next(
        node for node in caller_tree.body if isinstance(node, ast.ClassDef) and node.name == "Application"
    )
    initializer = next(
        node for node in application.body if isinstance(node, ast.FunctionDef) and node.name == "__init__"
    )
    sites = []
    for assignment, statement in pairwise(initializer.body):
        if not isinstance(statement, ast.Expr) or not isinstance(statement.value, ast.Call):
            continue
        call = statement.value
        if ast.unparse(call.func) != f"options.{SLOT[2]}" or len(call.args) != 1 or call.keywords:
            continue
        if not isinstance(assignment, ast.Assign) or len(assignment.targets) != 1:
            continue
        target = assignment.targets[0]
        if not isinstance(target, ast.Attribute) or ast.unparse(target) != ast.unparse(call.args[0]):
            continue
        constructor = assignment.value
        if not isinstance(constructor, ast.Call) or not isinstance(constructor.func, ast.Attribute):
            continue
        if not isinstance(constructor.func.value, ast.Name) or constructor.func.value.id != "argparse":
            continue
        sites.append((assignment, call, constructor.func.attr))

    if len(sites) != 1:
        raise ValueError("The replay requires one directly preceding constructor assignment at the caller.")
    assignment, call, concrete_class = sites[0]
    return {
        "path": CALLER_PATH.as_posix(),
        "callee_path": CALLEE_PATH.as_posix(),
        "callee_line": callee.lineno,
        "assignment_line": assignment.lineno,
        "assignment": ast.unparse(assignment),
        "call_line": call.lineno,
        "call": ast.unparse(call),
        "inferred_argument_type": f"argparse.{concrete_class}",
        "requirement": "The candidate must accept the concrete argument at this call site.",
    }


def _check_candidates(candidates: list[dict], quac_dir: Path, concrete_type: str) -> list[dict]:
    tree = _read_tree(quac_dir, STUB_PATH)
    classes = {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}
    constructor_class = concrete_type.removeprefix("argparse.")
    if constructor_class not in classes:
        raise ValueError("The caller's concrete class is absent from the pinned stub.")

    ancestors = set()
    unresolved_bases = set()
    pending = [constructor_class]
    while pending:
        name = pending.pop()
        if name in ancestors:
            continue
        ancestors.add(name)
        for base in classes[name].bases:
            if isinstance(base, ast.Name) and base.id in classes:
                pending.append(base.id)
            elif not isinstance(base, ast.Name) or base.id != "object":
                unresolved_bases.add(ast.unparse(base))

    results = []
    for candidate in candidates:
        qualified_name = candidate["class"]
        name = qualified_name.removeprefix("argparse.")
        annotation = candidate["annotation"]
        details = {
            **candidate,
            "stub_path": STUB_PATH.as_posix(),
            "constructor_stub_line": classes[constructor_class].lineno,
        }
        if not qualified_name.startswith("argparse.") or name not in classes or annotation != qualified_name:
            verdict, explanation = "unknown", "The complete candidate is outside the resolved nominal stub classes."
        elif name in ancestors:
            verdict = "pass"
            if name == constructor_class:
                explanation = "The candidate matches the class constructed at the call site."
            else:
                explanation = f"The constructed class inherits from {qualified_name}."
        elif unresolved_bases:
            verdict, explanation = "unknown", "An unresolved superclass prevents ruling out compatibility."
        else:
            verdict, explanation = "reject", f"The constructed class does not inherit from {qualified_name}."
        if qualified_name.startswith("argparse.") and name in classes:
            details["stub_line"] = classes[name].lineno
        results.append({**details, "verdict": verdict, "evidence": explanation})
    return results


def replay_case(masked_root: Path, quac_dir: Path, candidates: list[dict]) -> dict:
    """Replay original and hand-written orders without reading reference annotations."""
    original_order = sorted(candidates, key=lambda candidate: candidate["rank"])
    result = {
        "slot": SLOT,
        "original_order": original_order,
        "hand_order": [],
        "checks": [],
        "ranking_source": "Hand-authored replay that promotes argparse.ArgumentParser on visible caller evidence.",
    }
    if not original_order:
        return {**result, "status": "abstain", "selected": None, "reason": "QuAC produced no candidates."}

    original = original_order[0]
    try:
        evidence = _source_evidence(masked_root)
        preferred = "argparse.ArgumentParser"
        if evidence["inferred_argument_type"] != preferred:
            raise ValueError("The caller no longer supplies the class expected by the hand-authored replay.")
        hand_order = sorted(original_order, key=lambda candidate: candidate["class"] != preferred)
        result.update({"source_evidence": evidence, "hand_order": hand_order})
        checks = _check_candidates(hand_order, quac_dir, evidence["inferred_argument_type"])
    except (OSError, StopIteration, SyntaxError, UnicodeError, ValueError):
        return {
            **result,
            "status": "fallback",
            "selected": original,
            "reason": "The source or stub evidence could not be established.",
        }

    passed = [check for check in checks if check["verdict"] == "pass"]
    result["checks"] = checks
    if passed:
        concrete_type = evidence["inferred_argument_type"]
        return {
            **result,
            "status": "selected",
            "selected": passed[0],
            "rule_only_selected": min(passed, key=lambda check: check["rank"]),
            "constructor_first_selected": next(
                (check for check in passed if check["class"] == concrete_type), None
            ),
        }

    if next(check["verdict"] for check in checks if check["rank"] == original["rank"]) == "reject":
        return {**result, "status": "abstain", "selected": None, "reason": "No compatible candidate was established."}
    return {**result, "status": "fallback", "selected": original, "reason": "No candidate passed the narrow check."}
