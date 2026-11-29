"""Collect native QuAC predictions from masked releases, then score locally."""
import argparse
from hashlib import sha256
from importlib import metadata
import json
from pathlib import Path
import re
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory

from heldout_sources import HERE, LOCK, PROJECTS, verified_sources
from run_pilot import TRIVIAL, prepare_input, run_quac, slots_from_baseline
from type_normalization import normalize_type

DEPS = ("networkx", "numpy", "ordered-set", "pandas", "python-dateutil", "scipy",
        "typeshed-client", "typing-extensions", "tzdata")


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def run_native(checkout, masked, project, out):
    # The baseline imports packages to inspect runtime objects. Insert the masked
    # copy before importing even the analyzer's scientific Python dependencies.
    main = checkout / "quac/main.py"
    sys.path[:0] = [str(masked), str(main.parent)]
    sys.argv = [str(main), "--module-search-path", str(masked),
                "--module-prefix", project, "--output-file", str(out)]
    runpy.run_path(str(main), run_name="__main__")
    modules = {name: Path(m.__file__).resolve() for name, m in sys.modules.items()
               if (name == project or name.startswith(project + ".")) and getattr(m, "__file__", None)}
    if not modules or any(not path.is_relative_to(masked) for path in modules.values()):
        raise RuntimeError(f"{project}: benchmark modules were not loaded from masked source")


def collect(project, checkout, wheels_dir, work, output):
    version = sys.version.split()[0]
    commit = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    if version != LOCK["python"] or commit != LOCK["commit"]:
        raise RuntimeError(f"Unexpected Python or QuAC commit: {version} {commit}")
    subprocess.run(["git", "-C", str(checkout), "diff", "--quiet", "HEAD", "--", "quac"], check=True)
    work.mkdir(parents=True, exist_ok=False)
    source = work / "original"
    files = verified_sources(project, wheels_dir)
    for name, text in files.items():
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    masked = work / "masked"
    _, _, checksums, _ = prepare_input(source / project, masked)
    if checksums != LOCK["projects"][project]["python_sources"]:
        raise ValueError("Extracted sources differ from the pinned wheel")
    native_path = work / "native.json"
    log = work / "native.stderr"
    run_quac([Path(__file__).resolve(), "native", "--project", project, "--quac-checkout", checkout,
              "--masked", masked, "--out", native_path], log)

    native = json.loads(native_path.read_bytes())
    slots = slots_from_baseline(native)
    failed = set(re.findall(r"Failed to import module ([\w.]+)", log.read_text()))
    # Reopen developer annotations for the scorer only after inference completes.
    with TemporaryDirectory() as temp:
        annotations, scopes, _, duplicates = prepare_input(source / project, Path(temp))
    rows, excluded = [], {}
    for slot, annotation in sorted(annotations.items()):
        scope = scopes[slot[0]]
        gold = normalize_type(annotation["annotation"], scope)
        if slot[0] in failed:
            reason = "failed_module_import"
        elif gold is None:
            reason = "unresolved_annotation"
        elif gold in TRIVIAL:
            reason = "trivial_annotation"
        elif slot not in slots:
            reason = "not_in_quac_slot_universe"
        else:
            choice = slots[slot][0] if slots[slot] else None
            rows.append({"slot": list(slot), "slot_id": "/".join(slot), "baseline_type": choice,
                         "gold_annotation": annotation["annotation"],
                         "baseline_exact": normalize_type(choice, scope) == gold})
            continue
        excluded[reason] = excluded.get(reason, 0) + 1
    inputs = [{k: row[k] for k in ("slot", "slot_id", "baseline_type")} for row in rows]
    output.mkdir(parents=True, exist_ok=False)
    (output / "native.json").write_bytes(native_path.read_bytes())
    write_json(output / "inputs.json", inputs)
    write_json(output / "score-reference.json", rows)
    summary = {
        "project": project, "version": LOCK["projects"][project]["version"], "quac_commit": commit,
        "python": version, "dependencies": {d: metadata.version(d) for d in DEPS},
        "source_sha256": checksums, "masked_sha256": {
            name: sha256((masked / name).read_bytes()).hexdigest() for name in checksums},
        "total_native_slots_including_returns": len(slots), "scored_parameters": len(rows),
        "native_no_prediction": sum(row["baseline_type"] is None for row in rows),
        "native_exact": sum(row["baseline_exact"] for row in rows),
        "failed_modules": sorted(failed), "exclusions": excluded, "duplicate_scopes": duplicates,
        "files": {name: sha256((output / name).read_bytes()).hexdigest()
                  for name in ("native.json", "inputs.json", "score-reference.json")},
    }
    write_json(output / "manifest.json", summary)
    print(json.dumps({k: summary[k] for k in ("project", "scored_parameters", "native_no_prediction",
                                             "native_exact", "failed_modules", "exclusions")}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    subs = ap.add_subparsers(dest="action", required=True)
    native = subs.add_parser("native")
    native.add_argument("--masked", type=Path, required=True)
    native.add_argument("--out", type=Path, required=True)
    run = subs.add_parser("collect")
    for flag in ("--wheels-dir", "--work-dir", "--output-dir"):
        run.add_argument(flag, type=Path, required=True)
    for sub in (native, run):
        sub.add_argument("--quac-checkout", type=Path, required=True)
        sub.add_argument("--project", choices=PROJECTS, required=True)
    args = ap.parse_args()
    if args.action == "native":
        run_native(args.quac_checkout.resolve(), args.masked.resolve(), args.project, args.out.resolve())
    else:
        collect(args.project, args.quac_checkout.resolve(), args.wheels_dir.resolve(),
                args.work_dir.resolve(), args.output_dir.resolve())
