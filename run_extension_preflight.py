"""Collect and score the six remaining QuAC subjects locally."""

import argparse
import json
from pathlib import Path
import shutil

import main_project_inputs as inference
import main_project_scoring as scoring
import run_offline_suite as offline
from model_scoring import save_atomic
from run_pilot import HERE
from usage_rule import STDLIB


SUBJECTS = {
    "ipython": ("IPython", "8.14.0"),
    "jinja2": ("jinja2", "3.1.2"),
    "pre_commit": ("pre_commit", "3.3.3"),
    "pylint": ("pylint", "2.17.4"),
    "sphinx": ("sphinx", "7.1.0"),
    "werkzeug": ("werkzeug", "2.3.6"),
}
FREEZE = inference.DEVELOPMENT_MANIFEST.parent.parent / "freeze.json"
COLLECTION_FILES = ("manifest.json", "native.json", "instrumented.json", "candidates.json")
IPYTHON_SHIM = "quac_ipython_compat.py"
IPYTHON_TYPESHED_FILES = ("quac/typeshed_client_ex/client.py", "quac/typeshed_client_ex/stdlib/sys.pyi")
SPHINX_SHIM = "quac_sphinx_compat.py"
SPHINX_TYPESHED_FILES = (
    "quac/typeshed_client_ex/client.py",
    "quac/typeshed_client_ex/stdlib/dataclasses.pyi",
    "quac/get_number_of_type_variables.py",
)
NATIVE_FILES = ("native.json", "native.stderr")


def verify_freeze(quac):
    frozen = inference.read(FREEZE)
    development = inference.read(inference.DEVELOPMENT_MANIFEST)
    implementation = frozen["inference_and_scoring_implementation_sha256"]
    for base, expected in (
        (HERE, implementation),
        (quac / "quac", development["quac_sha256"]),
        (quac / STDLIB, development["stdlib_sha256"]),
    ):
        if offline.digest_files(base, expected) != expected:
            raise ValueError(f"Files under {base} differ from the frozen configuration")


def register_subject(subject, exclusions, stage, work):
    module, version = SUBJECTS[subject]
    offline.PROJECTS[module] = version
    source = offline.source_for(module)
    archived = work / "manifest.json"
    if stage in {"evaluate", "prepare", "score"} and archived.is_file():
        recorded = tuple(inference.read(archived)["platform_exclusions"])
        if exclusions and tuple(sorted(set(exclusions))) != recorded:
            raise ValueError("Source exclusions differ from the collected run")
        exclusions = recorded
    paths = tuple(sorted(set(exclusions)))
    for name in paths:
        path = Path(name)
        if (path.is_absolute() or path.parts[:1] != (module,) or ".." in path.parts
                or path.suffix != ".py" or not (source.parent / path).is_file()):
            raise ValueError(f"Invalid source exclusion for {module}: {name}")
    offline.EXCLUSIONS[module] = paths
    return module, version, source


def ipython_compatibility(quac):
    return {
        "target": "sys.excepthook Callable Subscription assertion in Client.look_up_name",
        "handling": "Use QuAC's existing missing-stub fallback for this unsupported declaration",
        "launcher_sha256": offline.digest_files(HERE, (IPYTHON_SHIM,)),
        "quac_files_sha256": offline.digest_files(quac, IPYTHON_TYPESHED_FILES),
    }


def collect_ipython(module, quac, work):
    frozen_run = offline.run_quac

    def run_with_compatibility(args, diagnostics):
        frozen_run([HERE / IPYTHON_SHIM, quac, *args], diagnostics)

    offline.run_quac = run_with_compatibility
    try:
        offline.collect(module, quac, work)
    finally:
        offline.run_quac = frozen_run
    path = work / "manifest.json"
    manifest = inference.read(path)
    manifest["compatibility"] = ipython_compatibility(quac)
    save_atomic(path, manifest)


def sphinx_compatibility(quac):
    return {
        "target": "dataclasses enum.auto() assertion in Typeshed class definition parsing",
        "handling": "Use QuAC's existing missing-stub fallback for unknown generic arity",
        "launcher_sha256": offline.digest_files(HERE, (SPHINX_SHIM,)),
        "quac_files_sha256": offline.digest_files(quac, SPHINX_TYPESHED_FILES),
    }


def reuse_sphinx_native(previous, work):
    old_masked = previous / "masked"
    new_masked = work / "masked"
    old_paths = {file.relative_to(old_masked) for file in old_masked.rglob("*.py")}
    new_paths = {file.relative_to(new_masked) for file in new_masked.rglob("*.py")}
    paths = sorted(path.as_posix() for path in new_paths)
    if not paths or old_paths != new_paths or (
        offline.digest_files(old_masked, paths) != offline.digest_files(new_masked, paths)
    ):
        raise ValueError("The prior native Sphinx run used a different masked source tree")
    checksums = offline.digest_files(previous, NATIVE_FILES)
    native = inference.read(previous / "native.json")
    if not native or not all(name == "sphinx" or name.startswith("sphinx.") for name in native):
        raise ValueError("The prior native results do not contain Sphinx typing slots")
    for name in NATIVE_FILES:
        shutil.copyfile(previous / name, work / name)
    if offline.digest_files(work, NATIVE_FILES) != checksums:
        raise ValueError("Reused Sphinx native outputs did not reproduce the archived hashes")
    return checksums


def collect_sphinx(module, quac, work, previous):
    frozen_run = offline.run_quac
    reused = None

    def run_with_compatibility(args, diagnostics):
        nonlocal reused
        if args[0] == quac / "quac/main.py":
            if previous is None:
                frozen_run(args, diagnostics)
            else:
                reused = reuse_sphinx_native(previous, work)
        elif args[0] == HERE / "observe_quac.py":
            frozen_run([HERE / SPHINX_SHIM, *args[1:]], diagnostics)
        else:
            raise ValueError(f"Unexpected Sphinx collection entry point: {args[0]}")

    offline.run_quac = run_with_compatibility
    try:
        offline.collect(module, quac, work)
    finally:
        offline.run_quac = frozen_run
    path = work / "manifest.json"
    manifest = inference.read(path)
    manifest["compatibility"] = sphinx_compatibility(quac)
    if reused is not None:
        manifest["reused_native_sha256"] = reused
    save_atomic(path, manifest)


def prepare_inputs(module, archive, quac, input_dir):
    summary = inference.read(archive / "summary.json")
    rules = summary["static_rules"]
    # The collection has its own frozen denominators. The established preparation
    # code verifies every reference slot and recomputes its static routing.
    inference.EXPECTED[module] = (
        summary["all_parameters"]["scored_parameters"],
        rules["model_eligible_after_rules"],
        rules["baseline_exact"],
        rules["static_exact"],
    )
    inference.prepare(module, archive.parent, quac, input_dir)


def score_bundle(module, source, archive, input_dir, predictions_path):
    manifest = inference.read(input_dir / "manifest.json")
    if (manifest["dataset"], manifest["version"]) != (module, offline.PROJECTS[module]):
        raise ValueError("The reranking bundle belongs to a different benchmark")
    if offline.digest_files(input_dir, scoring.INPUT_FILES) != manifest["output_sha256"]:
        raise ValueError("The label-free slots or model inputs differ from the manifest")
    slots = inference.read(input_dir / "slots.json")
    model_inputs = inference.read(input_dir / "model-inputs.json")
    reference, frozen, summary = scoring.load_reference(module, source, archive, manifest)
    scoring.verify_routing(frozen, slots, model_inputs)
    predictions = (
        inference.read(predictions_path) if predictions_path is not None else
        [{"slot": item["slot"], "rank": None, "status": "abstained"} for item in model_inputs]
    )
    result = scoring.score_run(reference, slots, predictions)
    scoring.verify_scores(result, frozen, summary)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", choices=SUBJECTS, required=True)
    parser.add_argument("--quac-checkout", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--stage", choices=("collect", "evaluate", "prepare", "all", "score"), default="all")
    parser.add_argument("--exclude", action="append", default=[], metavar="PACKAGE/FILE.py")
    parser.add_argument("--predictions", type=Path, help="Local predictions archive for the score stage")
    parser.add_argument("--reuse-native", type=Path, help="Previous Sphinx collection with a completed native pass")
    args = parser.parse_args()
    if (args.stage == "score") != (args.predictions is not None):
        parser.error("--predictions is required for score and is only used in that stage")
    if args.reuse_native is not None and (args.project != "sphinx" or args.stage not in {"collect", "all"}):
        parser.error("--reuse-native is only available when collecting Sphinx")

    work = args.work_dir.resolve()
    quac = args.quac_checkout.resolve()
    output = args.output_dir.resolve()
    input_dir = output / "inputs"
    verify_freeze(quac)
    module, version, source = register_subject(args.project, args.exclude, args.stage, work)
    archive = output / "offline" / module

    if args.stage in {"collect", "all"}:
        work.parent.mkdir(parents=True, exist_ok=True)
        if args.project == "ipython":
            collect_ipython(module, quac, work)
        elif args.project == "sphinx":
            previous = args.reuse_native.resolve() if args.reuse_native is not None else None
            collect_sphinx(module, quac, work, previous)
        else:
            offline.collect(module, quac, work)
    if args.project == "ipython":
        collection = inference.read(work / "manifest.json")
        if collection.get("compatibility") != ipython_compatibility(quac):
            raise ValueError("IPython collection does not match the recorded compatibility launcher")
    if args.project == "sphinx":
        collection = inference.read(work / "manifest.json")
        if collection.get("compatibility") != sphinx_compatibility(quac):
            raise ValueError("Sphinx collection does not match the recorded compatibility launcher")
        reused = collection.get("reused_native_sha256")
        if reused is not None and offline.digest_files(work, NATIVE_FILES) != reused:
            raise ValueError("Sphinx native output differs from the archived reused hashes")
    if args.stage in {"evaluate", "all"}:
        archive.parent.mkdir(parents=True, exist_ok=True)
        offline.evaluate(module, quac, work, archive)
    if args.stage in {"prepare", "all"}:
        if not input_dir.exists():
            prepare_inputs(module, archive, quac, input_dir)
        result = score_bundle(module, source, archive, input_dir, None)
        report = {
            "dataset": args.project,
            "module": module,
            "version": version,
            "verification": "local_abstention_replay",
            "api_requests": 0,
            "collection_sha256": offline.digest_files(work, COLLECTION_FILES),
            "scores": result["summary"],
        }
        save_atomic(output / "preflight-score-summary.json", report)
        print(json.dumps(report, indent=2))
    if args.stage == "score":
        result = score_bundle(module, source, archive, input_dir, args.predictions)
        save_atomic(output / "score-parameters.json", result["parameters"])
        save_atomic(output / "score-summary.json", result["summary"])
        print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
