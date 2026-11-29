"""Run the pinned QuAC CLI and export its candidate classes and annotations."""

import argparse
import inspect
import json
from pathlib import Path
import runpy
import sys


def observe(quac_dir, masked_root, baseline_file, candidates_file, project="flake8"):
    sys.path.insert(0, str(quac_dir / "quac"))
    import type_inference as quac

    native_builder = quac.get_type_inference_function
    observations = {}
    infer_type = None
    internals = {}

    def instrumented_builder(*args, **kwargs):
        nonlocal infer_type, internals
        infer_type = native_builder(*args, **kwargs)
        internals = inspect.getclosurevars(infer_type).nonlocals
        type_cache = internals["type_inference_cache"]

        def record(node_set, **options):
            context = sys._getframe(1).f_locals
            location = tuple(context[name] for name in (
                "module_name_", "class_name_or_global_", "function_name_", "parameter_name_or_return_"
            ))
            if location[-1] == "return":
                return infer_type(node_set, **options)

            # Save the cache as it was at this slot, before any counterfactual.
            prior_cache = type_cache.copy()
            baseline = infer_type(node_set, **options)
            observations[location] = (node_set, baseline, prior_cache, options)
            return baseline

        return record

    quac.get_type_inference_function = instrumented_builder
    cli = quac_dir / "quac" / "main.py"
    sys.argv = [str(cli), "--module-search-path", str(masked_root),
                "--module-prefix", project, "--output-file", str(baseline_file)]
    try:
        runpy.run_path(str(cli), run_name="__main__")
    finally:
        quac.get_type_inference_function = native_builder

    # Probe alternatives only after the upstream CLI has written all top-1 results.
    assert infer_type is not None
    for name, module in sys.modules.copy().items():
        if name == project or name.startswith(project + "."):
            module_file = getattr(module, "__file__", None)
            if module_file and not Path(module_file).resolve().is_relative_to(masked_root):
                raise RuntimeError(f"Imported an unmasked benchmark module: {module_file}")

    cached_types = internals["type_inference_cache"]
    final_cache = cached_types.copy()
    infer_classes = internals["infer_classes_for_augmented_node_set"]
    get_subset_nodes = internals["get_subset_nodes_callback"]
    get_relations = internals["get_relations_callback"]
    client = internals["client"]
    rows = []
    for location, (node_set, baseline, prior_cache, options) in observations.items():
        nodes = frozenset().union(*(get_subset_nodes(node) for node in node_set))
        ranked_classes, can_be_none = infer_classes(nodes, 1, 0.1)
        candidates = []
        for rank, (score, candidate_class) in enumerate(ranked_classes[:5], start=1):
            cached_types.clear()
            cached_types.update(prior_cache)
            cached_types.pop(node_set, None)
            relation_sets = quac.query_relation_sets_of_type_parameters(
                candidate_class, nodes, get_relations, client
            )
            parameters = []
            for relations in relation_sets:
                related = quac.get_all_nodes_related_by_relation_set(nodes, relations, get_relations)
                parameters.append(infer_type(frozenset(related), depth=1, **options))
            annotation = quac.subscribe(candidate_class, tuple(parameters)) if parameters else candidate_class
            candidates.append({
                "rank": rank,
                "class": str(candidate_class),
                "score": float(score),
                # Rank one is the actual CLI result, including the native cache behavior.
                "annotation": str(baseline if rank == 1 else annotation),
                "reconstructed_top1_agrees": annotation == baseline if rank == 1 else None,
            })
        rows.append({
            "slot": location,
            "can_be_none": can_be_none,
            "native_annotation": str(baseline),
            "candidates": candidates,
        })
    cached_types.clear()
    cached_types.update(final_cache)
    candidates_file.write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("quac_checkout", type=Path)
    parser.add_argument("masked_root", type=Path)
    parser.add_argument("baseline_file", type=Path)
    parser.add_argument("candidates_file", type=Path)
    parser.add_argument("--project", default="flake8")
    args = parser.parse_args()
    observe(*(value.resolve() for value in (
        args.quac_checkout, args.masked_root, args.baseline_file, args.candidates_file
    )), project=args.project)
