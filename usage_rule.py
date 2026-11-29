"""Replay local call-shape and literal compatibility against QuAC's pinned stubs."""

import ast
from functools import lru_cache
from inspect import Parameter, Signature
from pathlib import Path


STDLIB = Path("quac/typeshed_client_ex/stdlib")
METHODS = {
    "builtins.str": ("builtins.pyi", "str", {"encode", "split"}),
    "builtins.bytes": ("builtins.pyi", "bytes", {"split"}),
    "builtins.bytearray": ("builtins.pyi", "bytearray", {"split"}),
    "re.Pattern": ("re.pyi", "Pattern", {"split"}),
    "json.encoder.JSONEncoder": ("json/encoder.pyi", "JSONEncoder", {"encode"}),
}
LITERAL_TYPES = {
    "str": (str,),
    "LiteralString": (str,),
    "int": (int,),
    "SupportsIndex": (int,),
    "ReadableBuffer": (bytes,),
    "None": (type(None),),
}
DEFERRED_EXPRESSIONS = (
    ast.Lambda, ast.GeneratorExp, ast.ListComp, ast.SetComp, ast.DictComp,
    ast.BoolOp, ast.IfExp, ast.NamedExpr,
)


def _direct_calls(node: ast.AST, name: str):
    if isinstance(node, DEFERRED_EXPRESSIONS) or (isinstance(node, ast.Compare) and len(node.ops) > 1):
        return
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        if isinstance(node.func.value, ast.Name) and node.func.value.id == name:
            yield node
    for child in ast.iter_child_nodes(node):
        yield from _direct_calls(child, name)


def _writes_parameter(nodes, name: str) -> bool:
    return any(
        (
            isinstance(node, ast.Name) and node.id == name
            or isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == name
        ) and isinstance(node.ctx, (ast.Store, ast.Del))
        for node in nodes
    )


def _observations(statements, name: str, guards=()):
    for statement in statements:
        nodes = list(ast.walk(statement))
        if any(isinstance(node, ast.NamedExpr) for node in nodes):
            return
        if isinstance(statement, (ast.Assign, ast.AnnAssign, ast.Expr, ast.Return)):
            if statement.value is not None:
                yield from ((call, guards) for call in _direct_calls(statement.value, name))
        elif isinstance(statement, ast.If):
            yield from ((call, guards) for call in _direct_calls(statement.test, name))
            test_nodes = list(ast.walk(statement.test))
            independent_guard = not any(
                isinstance(node, (ast.Call, ast.Await))
                or (isinstance(node, ast.Name) and node.id == name)
                for node in test_nodes
            )
            if independent_guard:
                test = ast.unparse(statement.test)
                if not isinstance(statement.test, ast.Constant) or statement.test.value:
                    yield from _observations(statement.body, name, (*guards, test))
                if not isinstance(statement.test, ast.Constant) or not statement.test.value:
                    yield from _observations(statement.orelse, name, (*guards, f"not ({test})"))
            # Continue through simple guards that have no binding or control-flow effects.
            if not independent_guard or any(
                isinstance(node, ast.stmt) and not isinstance(node, (ast.Assign, ast.AnnAssign, ast.Expr, ast.If))
                for node in nodes
            ):
                return
        else:
            # A statement outside the supported subset may change the binding or control flow.
            return
        if isinstance(statement, ast.Return) or _writes_parameter(nodes, name):
            return


@lru_cache(maxsize=16)
def _methods(stub_path: Path, class_name: str, name: str) -> tuple[ast.FunctionDef, ...]:
    try:
        tree = ast.parse(stub_path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError, UnicodeError):
        return ()
    return tuple(
        method
        for declaration in tree.body
        if isinstance(declaration, ast.ClassDef) and declaration.name == class_name
        for method in declaration.body
        if isinstance(method, ast.FunctionDef) and method.name == name
    )


def _literal_compatibility(node: ast.AST, annotation: ast.AST | None) -> str:
    if isinstance(annotation, ast.Name) and annotation.id == "Any":
        return "pass"
    if isinstance(annotation, ast.BinOp) and isinstance(annotation.op, ast.BitOr):
        alternatives = {_literal_compatibility(node, part) for part in (annotation.left, annotation.right)}
        return "pass" if "pass" in alternatives else "unknown" if "unknown" in alternatives else "reject"
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        node = node.operand
        if not isinstance(node, ast.Constant) or type(node.value) not in (int, float, complex):
            return "unknown"
    if not isinstance(node, ast.Constant) or annotation is None:
        return "unknown"
    expected = LITERAL_TYPES.get(ast.unparse(annotation))
    if expected is None:
        return "unknown"
    return "pass" if isinstance(node.value, expected) else "reject"


def _signature_verdict(call: ast.Call, method: ast.FunctionDef) -> tuple[str, str]:
    if any(isinstance(argument, ast.Starred) for argument in call.args) or any(
        keyword.arg is None for keyword in call.keywords
    ):
        return "unknown", "The call contains unpacked arguments."
    arguments = method.args
    if arguments.vararg or arguments.kwarg or arguments.kwonlyargs:
        return "unknown", "The stub signature is outside the supported subset."
    positional = [*arguments.posonlyargs, *arguments.args]
    required_count = len(positional) - len(arguments.defaults)
    signature = Signature([
        Parameter(
            argument.arg,
            Parameter.POSITIONAL_ONLY if index < len(arguments.posonlyargs) else Parameter.POSITIONAL_OR_KEYWORD,
            default=Parameter.empty if index < required_count else None,
            annotation=argument.annotation,
        )
        for index, argument in enumerate(positional) if index > 0
    ])
    try:
        bound = signature.bind(*call.args, **{keyword.arg: keyword.value for keyword in call.keywords})
    except TypeError as error:
        return "reject", f"The call failed stub signature binding with {error!s}."

    checks = {
        name: _literal_compatibility(argument, signature.parameters[name].annotation)
        for name, argument in bound.arguments.items()
    }
    rejected = [name for name, verdict in checks.items() if verdict == "reject"]
    if rejected:
        return "reject", f"The literal types for {', '.join(rejected)} conflict with the stub."
    if "unknown" in checks.values():
        return "unknown", "The call binds, but some argument types cannot be established."
    return "pass", "The call binds and the supplied literal arguments fit the stub."


def _call_verdict(call, guards, candidate, quac_dir, method_spec):
    stub_name, class_name, _ = method_spec
    stub_path = STDLIB / stub_name
    signatures = _methods(quac_dir / stub_path, class_name, call.func.attr)
    annotation = candidate["annotation"]
    receiver = None
    if candidate["class"] == "re.Pattern" and annotation.startswith("re.Pattern["):
        receiver = annotation.removeprefix("re.Pattern[").removesuffix("]").removeprefix("builtins.")
        if receiver in {"str", "bytes"}:
            signatures = tuple(
                method for method in signatures
                if method.args.args and method.args.args[0].annotation is not None
                and ast.unparse(method.args.args[0].annotation) == f"Pattern[{receiver}]"
            )
    findings = [_signature_verdict(call, method) for method in signatures]
    states = {state for state, _ in findings}
    if states == {"reject"}:
        verdict = "reject"
    elif "pass" in states and (
        candidate["class"] != "re.Pattern" or receiver in {"str", "bytes"} or states == {"pass"}
    ):
        verdict = "pass"
    else:
        verdict = "unknown"
    return {
        "line": call.lineno,
        "call": ast.unparse(call),
        "guards": list(guards),
        "stub_path": stub_path.as_posix(),
        "verdict": verdict,
        "signatures": [
            {"stub_line": method.lineno, "verdict": state, "reason": reason}
            for method, (state, reason) in zip(signatures, findings)
        ],
    }


def usage_verdicts(
    function: ast.FunctionDef | ast.AsyncFunctionDef,
    parameter: str,
    candidates: list[dict],
    quac_dir: Path,
) -> dict[str, dict]:
    """Check supported direct uses of a parameter without using reference labels.

    Pass applies only to the observed signatures. Unknown leaves the candidate
    unverified, and reject records a contradiction at a supported use site.
    """
    observations = list(_observations(function.body, parameter))
    result = {}
    for candidate in candidates:
        class_name = candidate["class"]
        method_spec = METHODS.get(class_name)
        evidence = [
            _call_verdict(call, guards, candidate, quac_dir, method_spec)
            if method_spec and call.func.attr in method_spec[2]
            else {
                "line": call.lineno,
                "call": ast.unparse(call),
                "guards": list(guards),
                "verdict": "unknown",
                "reason": "This candidate and method are outside the pinned signature subset.",
            }
            for call, guards in observations
        ]
        verdicts = {row["verdict"] for row in evidence}
        verdict = "reject" if "reject" in verdicts else "pass" if verdicts == {"pass"} else "unknown"
        result[class_name] = {"verdict": verdict, "evidence": evidence}
    return result
