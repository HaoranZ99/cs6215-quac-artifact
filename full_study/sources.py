"""Load the 10 archived releases as source data without installing or importing them.

Run from quac-pilot: python -m full_study.sources prepare --wheels-dir ./wheels
After that, 'verify' and the analysis helpers work entirely offline.
"""

import argparse
import ast
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import sys
from tempfile import NamedTemporaryFile
from tokenize import detect_encoding
from zipfile import ZipFile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from type_normalization import module_bindings


LOCK = json.loads((HERE / "wheels.json").read_text(encoding="utf-8"))
PROJECTS = tuple(LOCK["projects"])


def run_directory(project):
    return ROOT / LOCK["projects"][project]["archive"]


def _manifest(project):
    info = LOCK["projects"][project]
    data = (run_directory(project) / "inputs" / "manifest.json").read_bytes()
    if sha256(data).hexdigest() != info["manifest_sha256"]:
        raise ValueError(f"{project}: archived input manifest checksum differs")
    manifest = json.loads(data)
    if (manifest["dataset"].lower() != project
            or info["wheel"] != f"{project}=={manifest['version']}"
            or len(manifest["source_sha256"]) != info["source_files"]):
        raise ValueError(f"{project}: lock and archived manifest disagree")
    return manifest


def _wheel_bytes(key, wheels_dir):
    wheel = LOCK["wheels"][key]
    source = Path(wheels_dir) / wheel["filename"]
    if not source.is_file():
        raise FileNotFoundError(f"Missing {source}; run the 'prepare' command with this wheel directory")
    data = source.read_bytes()
    if sha256(data).hexdigest() != wheel["sha256"]:
        raise ValueError(f"{source}: wheel checksum differs")
    return data


def _decode_python(data):
    encoding, _ = detect_encoding(BytesIO(data).readline)
    return data.decode(encoding)


def verified_sources(project, wheels_dir):
    """Return the original source text, indexed by archived POSIX path, in path order."""
    manifest = _manifest(project)
    wheel_bytes = _wheel_bytes(LOCK["projects"][project]["wheel"], wheels_dir)
    sources = {}
    with ZipFile(BytesIO(wheel_bytes)) as wheel:
        for path, expected in sorted(manifest["source_sha256"].items()):
            original = wheel.read(path)
            if sha256(original).hexdigest() != expected:
                raise ValueError(f"{project}: source checksum differs for {path}")
            sources[path] = _decode_python(original)
    return sources


def _module_trees(sources):
    modules = {}
    for filename, source in sources.items():
        path = PurePosixPath(filename)
        parts = path.with_suffix("").parts
        is_package = path.name == "__init__.py"
        module = ".".join(parts[:-1] if is_package else parts)
        modules[module] = ast.parse(source, filename=filename), is_package
    return modules


def module_sources(project, wheels_dir):
    """Return {module_name: (original AST, is_package)}. Each call constructs fresh trees."""
    return _module_trees(verified_sources(project, wheels_dir))


def _dependency_modules(package, version, wheels_dir):
    # Match run_offline_suite.exported_aliases: use all package .py except __main__.
    data = _wheel_bytes(f"{package}=={version}", wheels_dir)
    with ZipFile(BytesIO(data)) as wheel:
        sources = {
            name: _decode_python(wheel.read(name))
            for name in sorted(wheel.namelist())
            if name.startswith(package + "/") and name.endswith(".py")
            and PurePosixPath(name).name != "__main__.py"
        }
    if not sources:
        raise ValueError(f"No Python sources for reexport dependency {package} {version}")
    return _module_trees(sources)


def scoring_bindings(project, wheels_dir):
    """Resolve each module's aliases with the original scoring code and release sources.

    Use only in scoring. These namespaces are constructed from unmasked source.
    The frozen Flask scorer includes exports from five dependency releases.
    """
    own = {
        module: module_bindings(tree, module, is_package)
        for module, (tree, is_package) in module_sources(project, wheels_dir).items()
    }
    dependencies = _manifest(project).get("source_dependency_exports", {})
    dependency_exports = {}
    for package, version in dependencies.items():
        for module, (tree, is_package) in _dependency_modules(package, version, wheels_dir).items():
            scope = module_bindings(tree, module, is_package)
            dependency_exports.update((name, value) for name, value in scope.items() if "." in name)
    project_exports = {name: value for scope in own.values() for name, value in scope.items() if "." in name}
    return {module: dependency_exports | project_exports | scope for module, scope in own.items()}


def prepare(wheels_dir):
    """Fetch missing pinned releases. No analysis path calls this function implicitly."""
    import ssl
    from urllib.request import urlopen

    wheels_dir = Path(wheels_dir)
    wheels_dir.mkdir(parents=True, exist_ok=True)
    context = ssl.create_default_context()
    # Some python.org macOS installs omit the optional bundled CA symlink.
    if sys.platform == "darwin" and not context.get_ca_certs() and Path("/etc/ssl/cert.pem").is_file():
        context.load_verify_locations(cafile="/etc/ssl/cert.pem")
    for key, wheel in LOCK["wheels"].items():
        destination = wheels_dir / wheel["filename"]
        if destination.is_file():
            _wheel_bytes(key, wheels_dir)
            continue
        with urlopen(wheel["url"], timeout=45, context=context) as response:
            data = response.read()
        if sha256(data).hexdigest() != wheel["sha256"]:
            raise ValueError(f"Downloaded wheel for {key} differs from its pinned checksum")
        with NamedTemporaryFile(dir=wheels_dir, delete=False) as staged:
            temp_path = Path(staged.name)
        try:
            temp_path.write_bytes(data)
            temp_path.replace(destination)
        finally:
            temp_path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "verify"))
    parser.add_argument("--wheels-dir", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.wheels_dir)
    for key in LOCK["wheels"]:
        _wheel_bytes(key, args.wheels_dir)
    counts = {project: len(verified_sources(project, args.wheels_dir)) for project in PROJECTS}
    print(json.dumps({"wheels": len(LOCK["wheels"]), "sources_by_project": counts,
                      "total_source_files": sum(counts.values())}, indent=2))


if __name__ == "__main__":
    main()
