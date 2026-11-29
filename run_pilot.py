"""Run an offline Flake8 4.0.1 pilot on QuAC's function-parameter predictions."""

import argparse
import ast
from collections import Counter
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from type_normalization import module_bindings, normalize_type, outer_class


HERE = Path(__file__).resolve().parent
FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
FLAKE8_VERSION = "4.0.1"
SCORE_RATIO = 0.9
TRIVIAL = {("none",), ("name", "typing.Any"), ("name", "builtins.object")}
DEPENDENCIES = (
    "flake8", "mccabe", "pycodestyle", "pyflakes", "networkx", "numpy", "ordered-set",
    "pandas", "python-dateutil", "scipy", "typeshed-client", "typing-extensions", "tzdata",
)


def parameters(function):
    args = function.args
    return [*args.posonlyargs, *args.args, *args.kwonlyargs,
            *(node for node in (args.vararg, args.kwarg) if node is not None)]


def top_level_functions(tree):
    for node in tree.body:
        if isinstance(node, FUNCTIONS):
            yield "global", node
        elif isinstance(node, ast.ClassDef):
            for method in node.body:
                if isinstance(method, FUNCTIONS):
                    yield node.name, method


def prepare_input(source, masked_root, project_exclusions=()):
    annotations = {}
    bindings = {}
    checksums = {}
    duplicate_scopes = []
    for file in sorted(source.rglob("*.py")):
        relative = Path(source.name) / file.relative_to(source)
        # Entry-point modules can start the project's CLI when QuAC imports them.
        if relative.name == "__main__.py" or relative.as_posix() in project_exclusions:
            continue
        code = file.read_bytes()
        tree = ast.parse(code, filename=str(relative))
        parts = relative.with_suffix("").parts
        module = ".".join(parts[:-1] if file.name == "__init__.py" else parts)
        checksums[str(relative)] = hashlib.sha256(code).hexdigest()
        bindings[module] = module_bindings(tree, module, is_package=file.name == "__init__.py")
        functions = list(top_level_functions(tree))
        counts = Counter((namespace, fn.name) for namespace, fn in functions)
        for namespace, function in functions:
            if counts[namespace, function.name] > 1:
                duplicate_scopes.append({
                    "scope": (module, namespace, function.name),
                    "file": str(relative),
                    "line": function.lineno,
                    "annotated_parameters": [
                        arg.arg for arg in parameters(function)
                        if arg.annotation is not None and (namespace == "global" or arg.arg not in {"self", "cls"})
                    ],
                })
                continue
            for argument in parameters(function):
                if argument.annotation is None or (namespace != "global" and argument.arg in {"self", "cls"}):
                    continue
                location = (module, namespace, function.name, argument.arg)
                annotations[location] = {
                    "annotation": ast.unparse(argument.annotation),
                    "file": str(relative),
                    "line": argument.lineno,
                }
        for node in ast.walk(tree):
            if isinstance(node, ast.arg):
                node.annotation = None
                node.type_comment = None
            elif isinstance(node, FUNCTIONS):
                node.returns = None
                node.type_comment = None
        masked_file = masked_root / relative
        masked_file.parent.mkdir(parents=True, exist_ok=True)
        masked_file.write_text(ast.unparse(tree) + "\n", encoding="utf-8")

    exports = {name: value for scope in bindings.values() for name, value in scope.items() if "." in name}
    return annotations, {module: exports | scope for module, scope in bindings.items()}, checksums, duplicate_scopes


def run_quac(python_args, diagnostics):
    env = os.environ | {
        "PYTHONHASHSEED": "0",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }
    with diagnostics.open("w") as log:
        result = subprocess.run([sys.executable, *map(str, python_args)], env=env, stderr=log)
    if result.returncode:
        excerpt = "\n".join(diagnostics.read_text().splitlines()[-30:])
        raise RuntimeError(f"QuAC exited {result.returncode}\n{excerpt}")


def slots_from_baseline(baseline):
    return {
        (module, namespace, function, parameter): values
        for module, namespaces in baseline.items()
        for namespace, functions in namespaces.items()
        for function, parameters in functions.items()
        for parameter, values in parameters.items()
    }


def first_match(items, gold):
    if gold is not None:
        return next((rank for rank, value in enumerate(items, start=1) if value == gold), None)
    return None


def score_candidates(observations, baseline, annotations, bindings):
    scored = []
    excluded = Counter()
    observed = {tuple(row["slot"]): row for row in observations}
    for location, record in sorted(annotations.items()):
        scope = bindings[location[0]]
        gold = normalize_type(record["annotation"], scope)
        if gold is None:
            excluded["unresolved_annotation"] += 1
            continue
        if gold in TRIVIAL:
            excluded["trivial_annotation"] += 1
            continue
        if location not in baseline:
            excluded["not_in_quac_slot_universe"] += 1
            continue
        row = observed.get(location)
        candidates = row["candidates"] if row else []
        native = baseline[location]
        if native and (not candidates or candidates[0]["annotation"] != native[0]):
            raise ValueError(f"Candidate rank one disagrees with QuAC at {location}")
        gold_class = outer_class(gold)
        class_rank = first_match(
            [outer_class(normalize_type(candidate["class"], scope)) for candidate in candidates],
            gold_class,
        )
        exact_rank = first_match(
            [normalize_type(candidate["annotation"], scope) for candidate in candidates],
            gold,
        )
        ambiguous = len(candidates) > 1 and candidates[1]["score"] >= SCORE_RATIO * candidates[0]["score"]
        scored.append({
            "slot": location,
            "original_source": {"file": record["file"], "line": record["line"]},
            "gold_annotation": record["annotation"],
            "gold_outer_class": gold_class,
            "native_annotation": native[0] if native else None,
            "ambiguous": ambiguous,
            "first_exact_rank": exact_rank,
            "first_outer_rank": class_rank,
            "candidates": candidates,
        })
    return scored, excluded


def summarize(scored):
    outer_scored = [row for row in scored if row["gold_outer_class"] is not None]
    return {
        "scored_parameters": len(scored),
        "parameters_with_candidates": sum(bool(row["candidates"]) for row in scored),
        "parameters_with_multiple_candidates": sum(len(row["candidates"]) > 1 for row in scored),
        "full_types": count_ranks(scored, "first_exact_rank"),
        "outer_classes": count_ranks(outer_scored, "first_outer_rank"),
    }


def count_ranks(rows, key):
    ranks = Counter(row[key] for row in rows)
    rescued = sum(ranks[rank] for rank in range(2, 6))
    return {
        "denominator": len(rows),
        "top1": ranks[1],
        "top5": ranks[1] + rescued,
        "wrong_top1_correct_at_ranks_2_to_5": rescued,
        "rescued_by_rank": {rank: ranks[rank] for rank in range(2, 6)},
    }


def write_json(file, payload):
    file.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def run(quac_dir, output):
    from replay_case import SLOT, replay_case

    package = metadata.distribution("flake8")
    if package.version != FLAKE8_VERSION:
        raise ValueError(f"Expected Flake8 {FLAKE8_VERSION}, found {package.version}")
    source = Path(package.locate_file("flake8")).resolve()
    cli = quac_dir / "quac" / "main.py"
    output.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(prefix="cs6215-quac-flake8-") as workspace:
        work = Path(workspace)
        masked_root = work / "masked"
        annotations, bindings, checksums, duplicate_scopes = prepare_input(source, masked_root)
        if duplicate_scopes:
            raise ValueError("Flake8 smoke input contains unexpected duplicate function scopes")
        reference = work / "native.json"
        baseline = work / "instrumented.json"
        raw_candidates = work / "candidates.json"
        run_quac([cli, "--module-search-path", masked_root, "--module-prefix", "flake8",
                  "--output-file", reference], work / "native.stderr")
        run_quac([HERE / "observe_quac.py", quac_dir, masked_root, baseline, raw_candidates],
                 work / "instrumented.stderr")

        direct = slots_from_baseline(json.loads(reference.read_text()))
        instrumented = slots_from_baseline(json.loads(baseline.read_text()))
        observations = json.loads(raw_candidates.read_text())
        if direct.keys() != instrumented.keys():
            raise ValueError("Native and instrumented runs reported different slots")
        drift = [location for location in direct if direct[location] != instrumented[location]]
        scored, excluded = score_candidates(observations, instrumented, annotations, bindings)
        example = next(row for row in scored if tuple(row["slot"]) == SLOT)
        replay = replay_case(masked_root, quac_dir, example["candidates"])
        replay["evaluation"] = {
            "original_source": example["original_source"],
            "original_annotation": example["gold_annotation"],
            "original_rank": example["first_exact_rank"],
            "score_ratio_triggered": example["ambiguous"],
        }
        summary = {
            "flake8_version": FLAKE8_VERSION,
            "python": sys.version.split()[0],
            "dependency_versions": {name: metadata.version(name) for name in DEPENDENCIES},
            "quac_file_sha256": {
                file: hashlib.sha256((quac_dir / "quac" / file).read_bytes()).hexdigest()
                for file in ("main.py", "type_inference.py", "typeshed_client_ex/stdlib/argparse.pyi")
            },
            "source_checksums": checksums,
            "quac_total_slots": len(instrumented),
            "native_and_instrumented_differences": [
                {"slot": location, "native": direct[location], "instrumented": instrumented[location]}
                for location in drift
            ],
            "native_exact_top1": sum(
                bool(direct[tuple(row["slot"])]) and
                normalize_type(direct[tuple(row["slot"])][0], bindings[row["slot"][0]]) ==
                normalize_type(row["gold_annotation"], bindings[row["slot"][0]])
                for row in scored
            ),
            "reconstructed_rank1_disagreements": [
                row["slot"] for row in observations
                if row["candidates"] and not row["candidates"][0]["reconstructed_top1_agrees"]
            ],
            "excluded_annotations": excluded,
            "api_requests": 0,
            "score_ratio_threshold": SCORE_RATIO,
            "all_parameters": summarize(scored),
            "parameters_with_multiple_candidates": summarize([
                row for row in scored if len(row["candidates"]) >= 2
            ]),
            "ambiguous_parameters": summarize([row for row in scored if row["ambiguous"]]),
        }
        shutil.copyfile(baseline, output / "baseline.json")
        write_json(output / "summary.json", summary)
        write_json(output / "scored-parameters.json", scored)
        write_json(output / "replay.json", replay)
    print(json.dumps({
        "all_parameters": summary["all_parameters"],
        "ambiguous_parameters": summary["ambiguous_parameters"],
        "independent_baseline_differences": len(drift),
        "replay_status": replay["status"],
        "api_requests": summary["api_requests"],
    }, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quac-checkout", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    run(args.quac_checkout.resolve(), args.output_dir.resolve())
