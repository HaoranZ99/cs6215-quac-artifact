"""Evaluate sealed recovery decisions, restricted to original QuAC abstentions.

python -B abstention_study/score.py --wheels-dir DEV_WHEELS --heldout-wheels-dir NEW_WHEELS
"""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from full_study.sources import PROJECTS, run_directory, scoring_bindings
from type_normalization import normalize_type

HELDOUT = ("packaging", "pluggy")
METHODS = ("strict_static", "known_only_static", "local", "caller")
PARTITIONS = ("all_empty", "with_caller", "without_caller")
STATES = ("empty", "wrong", "exact")
PAIRS = (("local", "caller"), ("strict_static", "local"), ("strict_static", "caller"),
         ("known_only_static", "local"), ("known_only_static", "caller"))


def read(path):
    return json.loads(path.read_bytes())


def indexed(rows):
    data = {row.get("slot_id") or "/".join(row["slot"]): row for row in rows}
    if len(data) != len(rows):
        raise ValueError("Duplicate evaluation slot")
    return data


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def reference_data(project, wheels):
    if project in HELDOUT:
        from heldout_sources import scoring_bindings as heldout_bindings

        directory = HERE / "heldout" / project
        manifest = read(directory / "manifest.json")
        for filename, expected in manifest["files"].items():
            if sha256((directory / filename).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Held-out artifact no longer matches its recorded run: {project}/{filename}")
        references = indexed(read(directory / "score-reference.json"))
        native = indexed(read(directory / "inputs.json"))
        if references.keys() != native.keys():
            raise ValueError(f"Held-out native slot list differs from references: {project}")
        for slot, ref in references.items():
            if ref["baseline_type"] != native[slot]["baseline_type"]:
                raise ValueError(f"Held-out native prediction changed: {slot}")
        return references, heldout_bindings(project, wheels), {}
    refs = indexed(read(run_directory(project) / "score-parameters.json"))
    routing = indexed(read(run_directory(project) / "inputs" / "slots.json"))
    if refs.keys() != routing.keys():
        raise ValueError(f"Development native slot list differs: {project}")
    for slot, row in refs.items():
        if (row["baseline_type"] is None) != (routing[slot]["static_rule"] == "no_candidates"):
            raise ValueError(f"Historical empty flag changed: {slot}")
    combined = read(ROOT / "full_study/arm_predictions.json")["projects"][project]
    return refs, scoring_bindings(project, wheels), combined


def record_partition(counts, outcomes, canonicals, statuses, reference):
    counts["n"] += 1
    if reference == ("name", "builtins.str"):
        counts["str_references"] += 1
        for method in METHODS:
            counts["exact_str", method] += outcomes[method] == "exact"
    for method in METHODS:
        counts["state", method, outcomes[method]] += 1
        counts["status", method, statuses[method]] += 1
        value = canonicals[method]
        counts["unresolved_emission", method] += value is not None and value[0] == "unresolved_emission"
        if value == ("none",):
            counts["bare_none", method] += 1
            counts["bare_none_exact", method] += outcomes[method] == "exact"
    for before, after in PAIRS:
        counts["transition", before, after, outcomes[before], outcomes[after]] += 1
        counts["changed_type", before, after] += canonicals[before] != canonicals[after]
        counts["wrong_to_different_wrong", before, after] += (
            outcomes[before] == outcomes[after] == "wrong" and canonicals[before] != canonicals[after]
        )


def describe_partition(counts):
    n = counts["n"]
    methods, pairs = {}, {}
    for method in METHODS:
        exact = counts["state", method, "exact"]
        wrong = counts["state", method, "wrong"]
        emitted = exact + wrong
        kept = emitted - counts["bare_none", method]
        kept_exact = exact - counts["bare_none_exact", method]
        statuses = {key[2]: count for key, count in counts.items()
                    if isinstance(key, tuple) and key[:2] == ("status", method)}
        methods[method] = {"emitted": emitted, "exact": exact, "mismatch": wrong,
                           "remaining_empty": n - emitted, "status_counts": statuses,
                           "abstained": statuses.get("abstained", 0), "invalid": statuses.get("invalid", 0),
                           "unresolved_emissions_scored_as_mismatch": counts["unresolved_emission", method],
                           "without_bare_none_sensitivity": {
                               "removed": emitted - kept, "emitted": kept, "exact": kept_exact,
                               "exact_among_emitted": ratio(kept_exact, kept),
                           },
                           "coverage": ratio(emitted, n), "exact_among_emitted": ratio(exact, emitted),
                           "exact_among_all_empty": ratio(exact, n)}
    for before, after in PAIRS:
        transition = {start: {end: counts["transition", before, after, start, end] for end in STATES}
                      for start in STATES}
        repairs = transition["empty"]["exact"] + transition["wrong"]["exact"]
        regressions = transition["exact"]["empty"] + transition["exact"]["wrong"]
        if repairs - regressions != methods[after]["exact"] - methods[before]["exact"]:
            raise ValueError("Inconsistent paired evaluation")
        pairs[f"{before}_to_{after}"] = {
            "matrix": transition, "repairs": repairs, "regressions": regressions, "net_exact": repairs - regressions,
            "canonical_changes": counts["changed_type", before, after],
            "wrong_to_different_wrong": counts["wrong_to_different_wrong", before, after],
        }
    return {"n": n, "methods": methods, "pairs": pairs,
            "reference_composition": {"exactly_str": counts["str_references"],
                                      "str_exact_matches": {m: counts["exact_str", m] for m in METHODS}}}


def summarize(base, slices):
    partitions = {key: describe_partition(slices[key]) for key in PARTITIONS}
    if partitions["all_empty"]["n"] != partitions["with_caller"]["n"] + partitions["without_caller"]["n"]:
        raise ValueError("Evidence slices do not partition the measured empty slots")
    all_n = base["all_scored"]
    frozen = {key: {"emitted": base[key, "emitted"], "exact": base[key, "exact"],
                    "coverage": ratio(base[key, "emitted"], all_n), "exact_among_all": ratio(base[key, "exact"], all_n)}
              for key in ("native", "prior_control")}
    combined = {}
    for method, values in partitions["all_empty"]["methods"].items():
        merged = {}
        for key in ("native", "prior_control"):
            emitted = base[key, "emitted"] + values["emitted"]
            exact = base[key, "exact"] + values["exact"]
            merged[key] = {"emitted": emitted, "exact": exact, "mismatch": emitted - exact,
                           "coverage": ratio(emitted, all_n), "exact_among_emitted": ratio(exact, emitted),
                           "exact_among_all": ratio(exact, all_n),
                           "old_nonempty_decisions_changed": 0, "old_nonempty_exact_lost": 0}
        combined[method] = merged
    return {"all_scored": all_n, "originally_nonempty": base["native", "emitted"],
            "frozen_controls": frozen, "partitions": partitions, "whole_population": combined}


def validate_model_choice(project, slot, method, decision, scope):
    """Check the stored post-parser outcome independently, without executing any expression."""
    value = decision["type"]
    status = decision["status"]
    if status not in {"predicted", "abstained", "invalid"} or (value is not None) != (status == "predicted"):
        raise ValueError(f"Prediction type and status disagree at {project}/{slot}/{method}")
    if value is None:
        return None
    from run import valid_type
    if not isinstance(value, str) or not valid_type(value):
        raise ValueError(f"Type outside the frozen grammar at {project}/{slot}/{method}")
    canonical = normalize_type(value, scope)
    # The historical scorer treats an unsupported candidate expression as a
    # mismatch against each normalizable gold. Preserve it in the precision denominator.
    return canonical if canonical is not None else ("unresolved_emission", value)


def evaluate_project(project, wheels, inputs_dir, predictions_dir):
    input_path = inputs_dir / (project + ".json")
    prediction_path = predictions_dir / (project + ".json")
    if sha256(input_path.read_bytes()).hexdigest() != read(HERE / "manifests" / input_path.name)["input_file_sha256"]:
        raise ValueError(f"Recovery input no longer matches its frozen manifest: {project}")
    inputs = indexed(read(input_path))
    decisions = indexed(read(prediction_path))
    refs, scopes, previous_choices = reference_data(project, wheels)
    empty = {slot for slot, row in refs.items() if row["baseline_type"] is None}
    if decisions.keys() != empty or inputs.keys() != empty:
        raise ValueError(f"Expected exactly every native-empty slot in {project}, including failed/abstained outcomes")
    slices = {part: Counter() for part in PARTITIONS}
    base = Counter()
    examples = defaultdict(list)
    for slot, row in sorted(refs.items()):
        scope = scopes[row["slot"][0]]
        gold = normalize_type(row["gold_annotation"], scope)
        if gold is None:
            raise ValueError(f"Invalid reference at {slot}")
        native = row["baseline_type"]
        prior = previous_choices.get(slot, {}).get("cg", row.get("hybrid_type", native))
        native_exact = native is not None and normalize_type(native, scope) == gold
        if native_exact != row["baseline_exact"]:
            raise ValueError(f"Historical native exact-match flag differs for {slot}")
        base["all_scored"] += 1
        for key, spelling in (("native", native), ("prior_control", prior)):
            base[key, "emitted"] += spelling is not None
            base[key, "exact"] += spelling is not None and normalize_type(spelling, scope) == gold
        if slot not in empty:
            continue
        if prior is not None or inputs[slot]["slot"] != row["slot"]:
            raise ValueError(f"Original empty cohort or input identity differs at {slot}")
        item, decision = inputs[slot], decisions[slot]
        has_caller = bool(item["caller_facts"])
        arm_choices = {method: item[method] for method in METHODS[:2]}
        statuses = {method: "predicted" if value is not None else "abstained"
                    for method, value in arm_choices.items()}
        canonicals = {method: normalize_type(value, scope) if value is not None else None
                      for method, value in arm_choices.items()}
        if any(arm_choices[m] is not None and canonicals[m] is None for m in METHODS[:2]):
            raise ValueError(f"Invalid caller consensus type at {slot}")
        for method in ("local", "caller"):
            arm_choices[method] = decision[method]["type"]
            statuses[method] = decision[method]["status"]
            canonicals[method] = validate_model_choice(project, slot, method, decision[method], scope)
        if not has_caller and ((arm_choices["local"], statuses["local"])
                               != (arm_choices["caller"], statuses["caller"])):
            raise ValueError(f"Identical no-caller input received different outcomes: {slot}")
        outcomes = {method: ("empty" if value is None else "exact" if value == gold else "wrong")
                    for method, value in canonicals.items()}
        subset = "with_caller" if has_caller else "without_caller"
        for part in ("all_empty", subset):
            record_partition(slices[part], outcomes, canonicals, statuses, gold)
        tags = [f"{subset}:{outcomes['local']}_to_{outcomes['caller']}"]
        if canonicals["caller"] != canonicals["local"]:
            tags.append(f"{subset}:changed_{outcomes['local']}_to_{outcomes['caller']}")
        if has_caller and outcomes["strict_static"] != outcomes["caller"]:
            tags.append(f"static_vs_caller:{outcomes['strict_static']}_to_{outcomes['caller']}")
        for tag in tags:
            if len(examples[tag]) < 3:
                examples[tag].append({"slot": row["slot"], "source": row.get("original_source"),
                                      "gold": row["gold_annotation"], "choices": arm_choices,
                                      "statuses": statuses, "outcomes": outcomes,
                                      "caller_facts": item["caller_facts"]})
    evidence = {"input_sha256": sha256(input_path.read_bytes()).hexdigest(),
                "predictions_sha256": sha256(prediction_path.read_bytes()).hexdigest()}
    return base, slices, dict(examples), evidence


def save(path, data):
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as handle:
        json.dump(data, handle, ensure_ascii=False, allow_nan=False, indent=2)
        handle.write("\n")
        staged = Path(handle.name)
    staged.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheels-dir", type=Path, required=True)
    parser.add_argument("--heldout-wheels-dir", type=Path, required=True)
    parser.add_argument("--inputs-dir", type=Path, default=HERE / "inputs")
    parser.add_argument("--predictions-dir", type=Path, default=HERE / "predictions")
    parser.add_argument("--output", type=Path, default=HERE / "results.json")
    args = parser.parse_args()
    results = {"schema": 1,
               "score": "Structural full-annotation exact agreement with the developer using each frozen package's namespace.",
               "denominators": "Coverage and exact_among_all_empty use every native abstention in that stratum. "
                               "exact_among_emitted excludes abstentions and errors. Wrong emitted expressions remain in its denominator.",
               "caller_strata": "with_caller means at least one recognized concrete argument class at a statically "
                                "resolved call. without_caller includes both unobserved calls and resolved calls "
                                "whose supplied arguments had no recognized class.",
               "controls": "Recovery only runs at empty native slots. Prior control preserves CG on the ten development "
                           "projects and equals native QuAC on the new held-out projects.",
               "projects": {}, "cohorts": {}, "case_samples": {}, "input_hashes": {}}
    for cohort, projects, wheels in (("development", PROJECTS, args.wheels_dir), ("heldout", HELDOUT, args.heldout_wheels_dir)):
        totals = Counter()
        slices = {part: Counter() for part in PARTITIONS}
        for project in projects:
            base, groups, cases, hashes = evaluate_project(project, wheels, args.inputs_dir, args.predictions_dir)
            results["projects"][project] = {"cohort": cohort, **summarize(base, groups)}
            results["case_samples"][project] = cases
            results["input_hashes"][project] = hashes
            totals.update(base)
            for part in PARTITIONS:
                slices[part].update(groups[part])
        results["cohorts"][cohort] = summarize(totals, slices)
        if args.predictions_dir.resolve() == (HERE / "predictions").resolve():
            resources = read(HERE / f"generation_{cohort}.json")
            protocol_hash = sha256((HERE / "protocol.json").read_bytes()).hexdigest()
            if (resources["slots"] != slices["all_empty"]["n"] or resources["protocol_sha256"] != protocol_hash
                    or set(resources["projects"]) != set(projects)):
                raise ValueError(f"Inference resource manifest disagrees with evaluation cohort: {cohort}")
            results["cohorts"][cohort]["generation_resources"] = resources
    dev = results["cohorts"]["development"]
    if (dev["all_scored"], dev["partitions"]["all_empty"]["n"], dev["frozen_controls"]["native"]["exact"],
            dev["frozen_controls"]["prior_control"]["exact"]) != (12379, 6037, 2112, 2464):
        raise ValueError("The development reference or preserved controls changed")
    for name, expected in {"strict_static": (152, 117), "known_only_static": (305, 198)}.items():
        arm = dev["partitions"]["all_empty"]["methods"][name]
        if (arm["emitted"], arm["exact"]) != expected:
            raise ValueError(f"Stored {name} benchmark on the development corpus failed")
    save(args.output, results)
    for name, cohort in results["cohorts"].items():
        group = cohort["partitions"]["all_empty"]
        print(name, group["n"], {arm: (v["exact"], v["emitted"]) for arm, v in group["methods"].items()})


if __name__ == "__main__":
    main()
