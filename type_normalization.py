"""Compare Python annotations structurally without importing benchmark modules."""

import ast
import builtins
from dataclasses import dataclass


_BUILTIN_TYPES = {name for name, value in vars(builtins).items() if isinstance(value, type)}
_TYPING_ALIASES = {
    **{
        f"typing.{name}": f"builtins.{name.lower()}"
        for name in ("Dict", "FrozenSet", "List", "Set", "Tuple", "Type")
    },
    **{
        f"typing.{name}": f"collections.abc.{name}"
        for name in (
            "AsyncGenerator", "AsyncIterable", "AsyncIterator", "Awaitable", "Callable",
            "Collection", "Container", "Coroutine", "Generator", "Hashable", "Iterable",
            "Iterator", "ItemsView", "KeysView", "Mapping", "MappingView", "MutableMapping",
            "MutableSequence", "MutableSet", "Reversible", "Sequence", "Sized", "ValuesView",
        )
    },
    "typing.AbstractSet": "collections.abc.Set",
    "typing.ChainMap": "collections.ChainMap",
    "typing.Counter": "collections.Counter",
    "typing.DefaultDict": "collections.defaultdict",
    "typing.Deque": "collections.deque",
    "typing.Match": "re.Match",
    "typing.OrderedDict": "collections.OrderedDict",
    "typing.Pattern": "re.Pattern",
    "typing.Text": "builtins.str",
}
_TYPE_FACTORIES = {
    "collections.namedtuple", "enum.Enum", "enum.Flag", "enum.IntEnum", "enum.IntFlag",
    "enum.StrEnum", "typing.NamedTuple", "typing.NewType", "typing.ParamSpec",
    "typing.TypedDict", "typing.TypeVar", "typing.TypeVarTuple", "typing_extensions.ParamSpec",
}
_SPECIAL_FORMS = {
    "typing.Annotated", "typing.Any", "typing.ClassVar", "typing.Final", "typing.Literal",
    "typing.LiteralString", "typing.Never", "typing.NoReturn", "typing.NotRequired",
    "typing.Optional", "typing.ReadOnly", "typing.Required", "typing.Self",
    "typing.TypeAlias", "typing.TypeGuard", "typing.TypeIs", "typing.Union", "typing.Unpack",
}
_NONE = ("none",)


@dataclass
class _Alias:
    expression: ast.expr
    scope: dict


def _dotted_name(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        head = _dotted_name(node.value)
        if head is not None:
            return f"{head}.{node.attr}"
    return None


def _relative_import(module_name: str, is_package: bool, statement: ast.ImportFrom) -> str:
    if statement.level == 0:
        return statement.module or ""
    package = module_name if is_package else module_name.rpartition(".")[0]
    parts = package.split(".")[: len(package.split(".")) - statement.level + 1]
    if statement.module:
        parts.append(statement.module)
    return ".".join(parts)


def module_bindings(tree: ast.Module, module_name: str, is_package: bool = False) -> dict:
    """Collect module-local names and fully qualified exports from source AST."""
    scope = {}

    def collect(statements: list[ast.stmt]) -> None:
        for statement in statements:
            if isinstance(statement, ast.Import):
                for item in statement.names:
                    name = item.asname or item.name.split(".")[0]
                    scope[name] = item.name if item.asname else name
            elif isinstance(statement, ast.ImportFrom):
                prefix = _relative_import(module_name, is_package, statement)
                for item in statement.names:
                    if item.name != "*":
                        scope[item.asname or item.name] = f"{prefix}.{item.name}" if prefix else item.name
            elif isinstance(statement, ast.ClassDef):
                scope[statement.name] = f"{module_name}.{statement.name}"
            elif isinstance(statement, ast.If):
                guard = _resolve_name(_dotted_name(statement.test), scope, scope, frozenset())
                if guard in {("name", "typing.TYPE_CHECKING"), ("name", "typing_extensions.TYPE_CHECKING")}:
                    collect(statement.body)
            elif isinstance(statement, (ast.Assign, ast.AnnAssign)):
                value = statement.value
                targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
                for target in targets:
                    if not isinstance(target, ast.Name):
                        continue
                    if isinstance(value, ast.Call):
                        factory = outer_class(_resolve_name(_dotted_name(value.func), scope, scope, frozenset()))
                        if factory in _TYPE_FACTORIES:
                            scope[target.id] = f"{module_name}.{target.id}"
                    elif isinstance(value, (ast.Name, ast.Attribute, ast.Subscript, ast.BinOp)):
                        scope[target.id] = _Alias(value, scope)
                    elif isinstance(statement, ast.AnnAssign) and isinstance(value, ast.Constant):
                        kind = _resolve_name(_dotted_name(statement.annotation), scope, scope, frozenset())
                        if kind in {("name", "typing.TypeAlias"), ("name", "typing_extensions.TypeAlias")}:
                            scope[target.id] = _Alias(value, scope)

    collect(tree.body)
    return scope | {f"{module_name}.{name}": value for name, value in scope.items()}


def _resolve_name(name: str | None, scope: dict, exports: dict, active: frozenset) -> tuple | None:
    if name is None:
        return None
    root, separator, suffix = name.partition(".")
    binding = scope.get(root)
    if isinstance(binding, _Alias):
        if id(binding) in active:
            return None
        resolved = _normalize(binding.expression, binding.scope, exports, active | {id(binding)})
        if not separator:
            return resolved
        if resolved is None or resolved[0] != "name":
            return None
        name = f"{resolved[1]}.{suffix}"
    elif isinstance(binding, str):
        name = f"{binding}.{suffix}" if separator else binding
    elif root in _BUILTIN_TYPES:
        name = f"builtins.{name}"

    binding = exports.get(name)
    if isinstance(binding, _Alias):
        if id(binding) in active:
            return None
        return _normalize(binding.expression, binding.scope, exports, active | {id(binding)})
    if isinstance(binding, str) and binding != name and "." in name:
        if name in active:
            return None
        return _resolve_name(binding, {}, exports, active | {name})
    if name in {"types.NoneType", "builtins.NoneType"}:
        return _NONE
    return "name", _TYPING_ALIASES.get(name, name)


def _union(items: tuple) -> tuple:
    members = {
        member
        for item in items
        for member in (item[1] if item[0] == "union" else (item,))
    }
    if len(members) == 1:
        return next(iter(members))
    return "union", tuple(sorted(members, key=repr))


def _literal(node: ast.expr) -> tuple:
    if isinstance(node, ast.Constant):
        return "literal", type(node.value).__name__, node.value
    return "literal_expr", ast.dump(node, include_attributes=False)


def _normalize(node: ast.expr, scope: dict, exports: dict, active: frozenset) -> tuple | None:
    if isinstance(node, (ast.Name, ast.Attribute)):
        return _resolve_name(_dotted_name(node), scope, exports, active)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, str):
            return _parse(node.value, scope, exports, active)
        if node.value is None:
            return _NONE
        if node.value is Ellipsis:
            return ("ellipsis",)
        return None
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        operands = tuple(_normalize(part, scope, exports, active) for part in (node.left, node.right))
        if None not in operands:
            return _union(operands)
        return None
    if isinstance(node, (ast.List, ast.Tuple)):
        elements = tuple(_normalize(item, scope, exports, active) for item in node.elts)
        if None not in elements:
            return ("list" if isinstance(node, ast.List) else "tuple", elements)
        return None
    if isinstance(node, ast.Subscript):
        base = _normalize(node.value, scope, exports, active)
        if base is None:
            return None
        nodes = node.slice.elts if isinstance(node.slice, ast.Tuple) else (node.slice,)
        if base in {("name", "typing.Literal"), ("name", "typing_extensions.Literal")}:
            return "subscript", base, tuple(_literal(item) for item in nodes)
        if base in {("name", "typing.Annotated"), ("name", "typing_extensions.Annotated")} and nodes:
            target = _normalize(nodes[0], scope, exports, active)
            if target is None:
                return None
            return "subscript", base, (target, *(_literal(item) for item in nodes[1:]))
        args = tuple(_normalize(item, scope, exports, active) for item in nodes)
        if None in args:
            return None
        if base == ("name", "typing.Optional") and len(args) == 1:
            return _union((*args, _NONE))
        if base == ("name", "typing.Union") and args:
            return _union(args)
        return "subscript", base, args
    return None


def _parse(annotation: str, scope: dict, exports: dict, active: frozenset) -> tuple | None:
    try:
        expression = ast.parse(annotation.strip(), mode="eval").body
    except (SyntaxError, ValueError):
        return None
    return _normalize(expression, scope, exports, active)


def normalize_type(annotation: str, bindings: dict) -> tuple | None:
    """Normalize imports, aliases and unions while preserving generic arguments."""
    if not isinstance(annotation, str):
        return None
    return _parse(annotation, bindings, bindings, frozenset())


def outer_class(normalized: tuple | None) -> str | None:
    """Return the nominal outer class of a type with a single class constructor."""
    if normalized and normalized[0] == "subscript":
        normalized = normalized[1]
    if normalized and normalized[0] == "name":
        name = normalized[1]
        if name not in _SPECIAL_FORMS and name.replace("typing_extensions.", "typing.", 1) not in _SPECIAL_FORMS:
            return name
    return None
