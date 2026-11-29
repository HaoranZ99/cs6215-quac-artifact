"""Audit and summarize the ten completed QuAC reranking evaluations locally."""

import argparse
from collections import Counter
from hashlib import sha256
import json

from estimate_token_budget import CALIBRATION, DEVELOPMENT, RESULTS, batches
from model_scoring import by_slot, score_run
from model_transport import USAGE_FIELDS
from run_model_rerank import HERE, digest, read


EXTENSION = RESULTS / "extension-2026-11-19"
OFFLINE = RESULTS / "offline-2026-11-18"
PROJECTS = {
    # Display name, release, scored parameters, model-routed parameters.
    "click": ("Click", "8.1.6", 709, 160),
    "flake8": ("Flake8", "4.0.1", 197, 62),
    "flask": ("Flask", "2.3.2", 337, 58),
    "ipython": ("IPython", "8.14.0", 298, 117),
    "jinja2": ("Jinja2", "3.1.2", 978, 320),
    "pre_commit": ("pre-commit", "3.3.3", 531, 173),
    "pylint": ("Pylint", "2.17.4", 2546, 1365),
    "sphinx": ("Sphinx", "7.1.0", 5256, 1694),
    "urllib3": ("urllib3", "2.0.4", 534, 140),
    "werkzeug": ("Werkzeug", "2.3.6", 993, 308),
}
ARMS = ("baseline", "static", "hybrid")
COMPARISONS = ("static_vs_baseline", "hybrid_vs_static", "hybrid_vs_baseline")


def run_directory(project):
    return CALIBRATION.get(project, EXTENSION / project)


def check_hashes(directory, files):
    for filename, expected in files.items():
        path = directory / filename
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Hash differs from the manifest for {path}")


def load_requests(run, items, protocol, backend):
    predictions = read(run / "predictions.json")
    summary = read(run / "requests-summary.json")
    ordered = sorted(items, key=lambda row: tuple(row["slot"]))
    groups = list(batches(predictions, protocol))
    count = len(groups)
    failed = sum(all(row["status"] == "request_failure" for row in batch) for batch in groups)
    succeeded = count - failed
    if ([(row["slot"], row["slot_id"]) for row in predictions]
            != [(row["slot"], row["slot_id"]) for row in ordered]
            or (summary["slots"], summary["batches"]) != (len(items), count)
            or summary["inputs_sha256"] != digest(ordered)
            or summary["protocol_sha256"] != digest(protocol)
            or summary["status_counts"] != dict(Counter(row["status"] for row in predictions))):
        raise ValueError(f"Saved requests differ from the frozen inputs or predictions under {run}")

    if (not count <= summary["attempts"] <= count * protocol["max_attempts"]
            or not 0 <= summary["usage_available_batches"] <= count
            or not 0 <= summary["sum_request_seconds"]
            or not succeeded <= summary["model_versions"].get(backend, 0) <= count
            or not succeeded <= sum(summary["model_versions"].values()) <= count
            or any(key not in USAGE_FIELDS or type(value) is not int or value < 0
                   for key, value in summary["usage"].items())):
        raise ValueError(f"Inconsistent backend, attempt or usage totals under {run}")
    return predictions, {**summary, "successful_batches": succeeded, "failed_batches": failed}


def replay_scores(run, archive, manifest, slots, predictions):
    check_hashes(archive, manifest["archive_sha256"])
    frozen_rows = by_slot(read(archive / "scored-parameters.json"))
    saved_rows = read(run / "score-parameters.json")
    if by_slot(saved_rows).keys() != frozen_rows.keys():
        raise ValueError(f"Frozen and scored slot sets differ under {run}")

    reference = []
    for row in saved_rows:
        slot = tuple(row["slot"])
        frozen = frozen_rows[slot]
        exact = row["exact_ranks"]
        candidates = frozen["candidates"]
        if (sorted(set(exact)) != exact
                or not set(exact) <= {candidate["rank"] for candidate in candidates}
                or min(exact, default=None) != frozen["first_exact_rank"]):
            raise ValueError(f"Scored exact ranks differ from the frozen reference for {slot}")
        reference.append({**frozen, "exact_ranks": exact})

    result = score_run(reference, slots, predictions)
    if result["parameters"] != saved_rows or result["summary"] != read(run / "score-summary.json"):
        raise ValueError(f"Replayed scores differ from the saved scores under {run}")
    return {
        **result["summary"],
        "changed_head": sum(row["hybrid_rank"] != row["static_rank"] for row in saved_rows),
        "changed_head_still_wrong": sum(
            row["hybrid_rank"] != row["static_rank"] and not row["hybrid_exact"] and not row["static_exact"]
            for row in saved_rows
        ),
    }


def audit_project(project, protocol, freeze, budget):
    name, version, scored, routed = PROJECTS[project]
    run = run_directory(project)
    inputs = run / "inputs"
    manifest = read(inputs / "manifest.json")
    module = manifest["dataset"]
    if (module.casefold(), manifest["version"], manifest["scored_slots"], manifest["routed_slots"]) != (
        project, version, scored, routed
    ):
        raise ValueError(f"Unexpected project identity or frozen counts under {inputs}")
    check_hashes(inputs, manifest["output_sha256"])
    slots = read(inputs / "slots.json")
    items = read(inputs / "model-inputs.json")
    if (len(slots) != scored or len(items) != routed
            or by_slot(items).keys() != {key for key, row in by_slot(slots).items() if row["eligible"]}
            or any(item["slot"][0].split(".")[0] != module for item in items)):
        raise ValueError(f"Unexpected input or eligible slot set under {inputs}")
    predictions, requests = load_requests(run, items, protocol, freeze["required_response_model"])

    if project in budget["projects"]:
        approved = budget["projects"][project]
        if (requests["inputs_sha256"], requests["slots"], requests["batches"]) != (
            approved["inputs_digest"], approved["slots"], approved["batches"]
        ):
            raise ValueError(f"Run differs from the authorized extension payloads under {run}")
        archive = run / "offline" / module
    elif project == "flake8":
        if requests["inputs_sha256"] != freeze["development_inputs_digest"]:
            raise ValueError("Archived Flake8 inputs differ from the freeze")
        archive = RESULTS / "flake8-2026-11-18"
    else:
        archive = OFFLINE / project

    counts = replay_scores(run, archive, manifest, slots, predictions)
    return {
        "name": name,
        "version": version,
        "score_path": (run / "score-summary.json").relative_to(HERE).as_posix(),
        "scores": counts,
        "requests": requests,
    }


def add_counts(rows):
    total = Counter()
    for row in rows:
        total.update(row)
    return dict(total)


def combine(projects):
    scores = [row["scores"] for row in projects.values()]
    requests = [row["requests"] for row in projects.values()]
    score_keys = ("scored", "eligible", "recoverable", "at_risk", "eligible_without_exact_candidate",
                  "changed_head", "changed_head_still_wrong")
    request_keys = ("slots", "batches", "successful_batches", "failed_batches", "attempts", "usage_available_batches")
    return {
        "scores": {
            **{key: sum(row[key] for row in scores) for key in score_keys},
            "arms": {arm: add_counts(row["arms"][arm] for row in scores) for arm in ARMS},
            **{key: add_counts(row[key] for row in scores) for key in COMPARISONS},
        },
        "requests": {
            **{key: sum(row[key] for row in requests) for key in request_keys},
            **{key: add_counts(row[key] for row in requests)
               for key in ("usage", "status_counts", "model_versions")},
            "sum_request_seconds": round(sum(row["sum_request_seconds"] for row in requests), 3),
        },
    }


def audit_all():
    freeze = read(DEVELOPMENT / "freeze.json")
    protocol = read(HERE / freeze["protocol_file"])
    budget = read(EXTENSION / "token-budget.json")
    extension = PROJECTS.keys() - CALIBRATION.keys()
    if (budget["projects"].keys() != extension
            or (budget["totals"]["slots"], budget["totals"]["batches"]) != (3977, 997)
            or digest(protocol) != freeze["development_requests_config_digest"]
            or budget["protocol_sha256"] != digest(protocol)
            or budget["backend"] != freeze["required_response_model"]):
        raise ValueError("Extension scope or protocol differs from the frozen specification")

    completed_files = ("predictions.json", "requests-summary.json", "score-parameters.json", "score-summary.json")
    pending = [name for name in PROJECTS
               if any(not (run_directory(name) / filename).is_file() for filename in completed_files)]
    if pending:
        raise ValueError(f"Incomplete projects: {', '.join(pending)}")

    projects = {name: audit_project(name, protocol, freeze, budget) for name in PROJECTS}
    total = combine(projects)
    added = combine({name: row for name, row in projects.items() if name in extension})
    if (total["scores"]["scored"], total["requests"]["slots"], total["requests"]["batches"]) != (12379, 4397, 1103):
        raise ValueError("The completed ten-project totals differ from the frozen scope")
    if (added["requests"]["slots"], added["requests"]["batches"]) != (3977, 997):
        raise ValueError("The extension totals differ from the approved scope")
    return {"backend": freeze["required_response_model"], "projects": projects, "total": total, "extension": added}


def table(report):
    header = "| Project | Scorable parameters | Routed parameters | Native → static → model | Repairs | Regressions | Net change |"
    lines = [header, "|---|---:|---:|---:|---:|---:|---:|"]
    projects = [
        (f"[{row['name']} {row['version']}]({row['score_path']})", row["scores"])
        for row in report["projects"].values()
    ]
    for name, score in [*projects, ("**Total**", report["total"]["scores"])]:
        exact = " → ".join(f"{score['arms'][arm]['exact']:,}" for arm in ARMS)
        paired = score["hybrid_vs_static"]
        lines.append(f"| {name} | {score['scored']:,} | {score['eligible']:,} | {exact} | "
                     f"{paired['repairs']:,} | {paired['regressions']:,} | {paired['net']:+,} |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--format", choices=("markdown", "json"), default="markdown")
    args = parser.parse_args()
    try:
        report = audit_all()
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(report, ensure_ascii=False, indent=2) if args.format == "json" else table(report))


if __name__ == "__main__":
    main()
