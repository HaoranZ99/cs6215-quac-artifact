"""Pinned sources and canonical scoring namespaces for the two held-out subjects."""
import ast
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import sys
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from type_normalization import module_bindings

LOCK = json.loads((HERE / "heldout" / "selection.json").read_bytes())
PROJECTS = tuple(LOCK["projects"])


def verified_sources(project, wheels_dir):
    row = LOCK["projects"][project]
    wheel = Path(wheels_dir) / row["filename"]
    if sha256(wheel.read_bytes()).hexdigest() != row["sha256"]:
        raise ValueError(f"Wheel differs for {project}")
    sources = {}
    with ZipFile(wheel) as archive:
        for name, expected in row["python_sources"].items():
            data = archive.read(name)
            if sha256(data).hexdigest() != expected:
                raise ValueError(f"Source differs: {name}")
            sources[name] = data.decode("utf-8")
    return sources


def scoring_bindings(project, wheels_dir):
    scopes = {}
    for name, source in verified_sources(project, wheels_dir).items():
        path = PurePosixPath(name)
        parts = path.with_suffix("").parts
        pkg = path.name == "__init__.py"
        mod = ".".join(parts[:-1] if pkg else parts)
        scopes[mod] = module_bindings(ast.parse(source, filename=name), mod, pkg)
    exports = {k: v for scope in scopes.values() for k, v in scope.items() if "." in k}
    return {mod: exports | scope for mod, scope in scopes.items()}
