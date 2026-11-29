"""Collect concrete constructor evidence at supported direct Python call sites."""

import ast
from collections import Counter, defaultdict
from importlib.util import resolve_name
from inspect import Parameter, Signature
from itertools import pairwise


_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
_LEXICAL_SCOPES = (*_FUNCTIONS, ast.ClassDef, ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
_BUILTIN_CONSTRUCTORS = {
    "bool", "bytearray", "bytes", "complex", "dict", "float", "frozenset", "int",
    "list", "memoryview", "object", "range", "set", "slice", "str", "tuple",
}
_STDLIB_CONSTRUCTORS = {
    "argparse.ArgumentParser", "argparse.Namespace", "collections.ChainMap",
    "collections.Counter", "collections.OrderedDict", "collections.defaultdict",
    "collections.deque", "datetime.date", "datetime.datetime", "datetime.time",
    "datetime.timedelta", "enum.Enum", "io.BytesIO", "io.StringIO", "pathlib.Path",
    "urllib.parse.ParseResult", "urllib.parse.SplitResult",
}


def _scope_nodes(statements):
    for statement in statements:
        yield statement
        if not isinstance(statement, _LEXICAL_SCOPES):
            yield from _scope_nodes(ast.iter_child_nodes(statement))


def _defined_names(nodes):
    for node in nodes:
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            yield node.id
        elif isinstance(node, (*_FUNCTIONS, ast.ClassDef)):
            yield node.name
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            yield from (alias.asname or alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and node.name:
            yield node.name
        elif isinstance(node, ast.MatchMapping) and node.rest:
            yield node.rest


def _module_bindings(tree, module, is_package):
    defined = Counter(_defined_names(_scope_nodes(tree.body)))
    package = module if is_package else module.rpartition(".")[0]
    bindings = dict.fromkeys(defined)
    for statement in tree.body:
        if isinstance(statement, ast.Import):
            for alias in statement.names:
                name = alias.asname or alias.name.split(".")[0]
                if defined[name] == 1:
                    bindings[name] = alias.name if alias.asname else name
        elif isinstance(statement, ast.ImportFrom):
            try:
                imported = resolve_name("." * statement.level + (statement.module or ""), package)
            except ImportError:
                continue
            for alias in statement.names:
                name = alias.asname or alias.name
                if name != "*" and defined[name] == 1:
                    bindings[name] = f"{imported}.{alias.name}"
        elif isinstance(statement, (*_FUNCTIONS, ast.ClassDef)) and defined[statement.name] == 1:
            bindings[statement.name] = f"{module}.{statement.name}"
    return bindings


def _qualified_name(expression, bindings, aliases):
    parts = []
    while isinstance(expression, ast.Attribute):
        parts.append(expression.attr)
        expression = expression.value
    if not isinstance(expression, ast.Name):
        return None
    name = expression.id
    default = f"builtins.{name}" if name in _BUILTIN_CONSTRUCTORS else None
    root = bindings.get(name, default)
    if root is None:
        return None
    qualified = ".".join([root, *reversed(parts)])
    visited = set()
    while qualified in aliases:
        if qualified in visited:
            return None
        visited.add(qualified)
        qualified = aliases[qualified]
    return qualified


def _signature(function):
    args = function.args
    positional = [*args.posonlyargs, *args.args]
    first_default = len(positional) - len(args.defaults)
    expected = [
        Parameter(
            argument.arg,
            Parameter.POSITIONAL_ONLY if index < len(args.posonlyargs) else Parameter.POSITIONAL_OR_KEYWORD,
            default=None if index >= first_default else Parameter.empty,
        )
        for index, argument in enumerate(positional)
    ]
    if args.vararg:
        expected.append(Parameter(args.vararg.arg, Parameter.VAR_POSITIONAL))
    expected.extend(
        Parameter(argument.arg, Parameter.KEYWORD_ONLY, default=None if default is not None else Parameter.empty)
        for argument, default in zip(args.kwonlyargs, args.kw_defaults)
    )
    if args.kwarg:
        expected.append(Parameter(args.kwarg.arg, Parameter.VAR_KEYWORD))
    return Signature(expected)


def _actual_arguments(call, signature):
    if any(isinstance(argument, ast.Starred) for argument in call.args) or any(
        keyword.arg is None for keyword in call.keywords
    ):
        return {}
    try:
        return signature.bind(*call.args, **{keyword.arg: keyword.value for keyword in call.keywords}).arguments
    except TypeError:
        return {}


def _adjacent_assignments(nodes):
    previous = {}
    for node in nodes:
        for _, children in ast.iter_fields(node):
            if not isinstance(children, list):
                continue
            for assignment, statement in pairwise(children):
                if not isinstance(assignment, (ast.Assign, ast.AnnAssign)):
                    continue
                if isinstance(statement, (ast.Expr, ast.Return, ast.Assign, ast.AnnAssign)) and isinstance(statement.value, ast.Call):
                    previous[statement.value] = assignment
    return previous


def _constructor_origin(argument, assignment, bindings, aliases, classes):
    expression = argument
    assignment_line = None
    if isinstance(argument, (ast.Name, ast.Attribute)) and assignment is not None:
        targets = assignment.targets if isinstance(assignment, ast.Assign) else [assignment.target]
        if len(targets) == 1 and ast.unparse(argument) == ast.unparse(targets[0]):
            expression = assignment.value
            assignment_line = assignment.lineno
    if not isinstance(expression, ast.Call):
        return None
    class_name = _qualified_name(expression.func, bindings, aliases)
    if class_name not in classes:
        return None
    witness = {"constructor": ast.unparse(expression)}
    if assignment_line is not None:
        witness["assignment_line"] = assignment_line
    return class_name, witness


def _collect_calls(module, nodes, bindings, aliases, classes, functions, calls, escaped):
    previous_assignments = _adjacent_assignments(nodes)
    call_targets = {node.func for node in nodes if isinstance(node, ast.Call)}
    for node in nodes:
        if isinstance(node, (ast.Name, ast.Attribute)) and isinstance(node.ctx, ast.Load) and node not in call_targets:
            qualified = _qualified_name(node, bindings, aliases)
            if qualified in functions:
                escaped.add(qualified)
    for call in nodes:
        if not isinstance(call, ast.Call):
            continue
        qualified = _qualified_name(call.func, bindings, aliases)
        if qualified not in functions:
            continue
        signature = functions[qualified]
        arguments = _actual_arguments(call, signature)
        callee_module, _, name = qualified.rpartition(".")
        for parameter in signature.parameters.values():
            if parameter.kind in {Parameter.VAR_POSITIONAL, Parameter.VAR_KEYWORD}:
                continue
            argument = arguments.get(parameter.name)
            # Another evaluated argument may mutate an attribute before it is passed.
            assignment = previous_assignments.get(call) if len(arguments) == 1 else None
            origin = _constructor_origin(argument, assignment, bindings, aliases, classes)
            slot = (callee_module, "global", name, parameter.name)
            if origin is None:
                calls[slot].append(None)
                continue
            class_name, witness = origin
            witness.update({"caller_module": module, "call_line": call.lineno, "argument": ast.unparse(argument)})
            calls[slot].append((class_name, witness))


def _function_nodes(function, bindings):
    nodes = list(_scope_nodes(function.body))
    local_names = dict.fromkeys(_defined_names(nodes))
    local_names.update(dict.fromkeys(_signature(function).parameters))
    return [ast.Module(body=function.body, type_ignores=[]), *nodes], bindings | local_names


def constructor_evidence(trees: dict[str, ast.Module], is_package: set[str]) -> dict[tuple[str, str, str, str], dict]:
    """Infer a class when all observed direct calls agree on a constructor.

    The scan supports top-level function targets, including imports and re-exports.
    It examines module bodies, top-level functions, and class methods. A recognized
    call without a known constructor vetoes inference for its parameter. A function
    passed around as a value is excluded. Nested functions, class method targets,
    and external callers are outside this rule's model.
    """
    names_by_module = {
        module: _module_bindings(tree, module, module in is_package) for module, tree in trees.items()
    }
    aliases = {
        f"{module}.{name}": target
        for module, bindings in names_by_module.items()
        for name, target in bindings.items()
        if target is not None and target != f"{module}.{name}"
    }
    classes = {f"builtins.{name}" for name in _BUILTIN_CONSTRUCTORS} | _STDLIB_CONSTRUCTORS
    functions = {}
    for module, tree in trees.items():
        for statement in tree.body:
            if not isinstance(statement, (*_FUNCTIONS, ast.ClassDef)) or statement.decorator_list:
                continue
            qualified = f"{module}.{statement.name}"
            if names_by_module[module].get(statement.name) != qualified:
                continue
            if isinstance(statement, ast.ClassDef):
                if not statement.keywords and not any(
                    isinstance(member, _FUNCTIONS) and member.name == "__new__"
                    for member in statement.body
                ):
                    classes.add(qualified)
            else:
                functions[qualified] = _signature(statement)

    calls = defaultdict(list)
    escaped = set()
    for module, tree in sorted(trees.items()):
        bindings = names_by_module[module]
        nodes = [tree, *_scope_nodes(tree.body)]
        _collect_calls(module, nodes, bindings, aliases, classes, functions, calls, escaped)
        for statement in tree.body:
            if isinstance(statement, _FUNCTIONS):
                callers = [statement]
            elif isinstance(statement, ast.ClassDef):
                callers = [method for method in statement.body if isinstance(method, _FUNCTIONS)]
            else:
                continue
            for function in callers:
                nodes, scope = _function_nodes(function, bindings)
                _collect_calls(module, nodes, scope, aliases, classes, functions, calls, escaped)

    evidence = {}
    for slot, observations in calls.items():
        if f"{slot[0]}.{slot[2]}" in escaped or any(observation is None for observation in observations):
            continue
        classes_at_calls = {class_name for class_name, _ in observations}
        if len(classes_at_calls) == 1:
            evidence[slot] = {
                "class": next(iter(classes_at_calls)),
                "observed_calls": len(observations),
                "witnesses": [witness for _, witness in observations[:3]],
            }
    return evidence
