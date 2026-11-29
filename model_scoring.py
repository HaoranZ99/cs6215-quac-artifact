"""Score validated model decisions against the frozen Flake8 parameter reference."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory, NamedTemporaryFile

from run_pilot import prepare_input, score_candidates, slots_from_baseline
from type_normalization import normalize_type


FALLBACK_STATUSES = {"abstained", "invalid_response", "request_failure"}


def load_flake8_reference(source, archive, manifest):
    """Verify the frozen inputs, then determine every rank equivalent to the label."""
    for name in ("scored-parameters.json", "baseline.json", "summary.json"):
        if hashlib.sha256((archive / name).read_bytes()).hexdigest() != manifest["archive_sha256"][name]:
            raise ValueError(f"The archive differs from the model inputs: {name}")
    rows = json.loads((archive / "scored-parameters.json").read_text())
    summary = json.loads((archive / "summary.json").read_text())
    baseline = slots_from_baseline(json.loads((archive / "baseline.json").read_text()))
    with TemporaryDirectory() as masked:
        annotations, bindings, checksums, duplicate_scopes = prepare_input(source, Path(masked))
    if duplicate_scopes or checksums != summary["source_checksums"]:
        raise ValueError("The scoring source does not match the frozen Flake8 release")

    # Rebuild the original scoring universe, including positions without candidates.
    reference, excluded = score_candidates(rows, baseline, annotations, bindings)
    if len(reference) != len(rows) or dict(excluded) != summary["excluded_annotations"]:
        raise ValueError("The reference denominator or exclusions differ from the offline run")
    for record, frozen in zip(reference, rows):
        if tuple(frozen["slot"]) != record["slot"] or any(
            record[field] != frozen[field] for field in ("gold_annotation", "first_exact_rank", "native_annotation")
        ):
            raise ValueError(f"The reference differs at {record['slot']}")
        scope = bindings[record["slot"][0]]
        label = normalize_type(record["gold_annotation"], scope)
        record["exact_ranks"] = [
            candidate["rank"] for candidate in record["candidates"]
            if normalize_type(candidate["annotation"], scope) == label
        ]
    return reference


def by_slot(rows):
    indexed = {tuple(row["slot"]): row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError("A slot was supplied more than once")
    return indexed


def score_run(reference, slots, predictions):
    policies = by_slot(slots)
    eligible = {key for key, row in policies.items() if row["eligible"]}
    decisions = by_slot(predictions)
    if policies.keys() != by_slot(reference).keys():
        raise ValueError("The inference and scoring universes differ")
    if decisions.keys() != eligible:
        raise ValueError(f"Expected one outcome per eligible slot; missing={sorted(eligible-decisions.keys())}, "
                         f"unexpected={sorted(decisions.keys()-eligible)}")

    scored = []
    for row in reference:
        slot = tuple(row["slot"])
        policy = policies[slot]
        # Respect native abstentions, including suppressed trivial Any predictions.
        baseline_rank = 1 if row["native_annotation"] is not None else None
        types = {candidate["rank"]: candidate["annotation"] for candidate in row["candidates"]} if baseline_rank else {}
        static_rank = policy["static_rank"]
        if (types and static_rank not in types) or (not types and static_rank is not None):
            raise ValueError(f"Invalid static rank at {slot}")
        survivors = set(policy["eligible_ids"])
        if not survivors <= {f"c{rank}" for rank in types}:
            raise ValueError(f"Unknown candidate ID in the dispatch policy at {slot}")
        if policy["eligible"] and (policy["static_rule"] != "unresolved" or len(survivors) < 2):
            raise ValueError(f"Invalid dispatch policy at {slot}")

        final_rank = static_rank
        status = "not_routed"
        if slot in decisions:
            rank = decisions[slot]["rank"]
            status = decisions[slot]["status"]
            if status == "ranked":
                if type(rank) is not int or f"c{rank}" not in survivors:
                    raise ValueError(f"Ranked decision contains an unavailable candidate at {slot}")
                final_rank = rank
            elif status not in FALLBACK_STATUSES or rank is not None:
                raise ValueError(f"Invalid status/rank combination at {slot}")

        exact = row["exact_ranks"]
        static_exact = static_rank in exact
        hybrid_exact = final_rank in exact
        scored.append({
            "slot": list(slot), "original_source": row["original_source"], "gold_annotation": row["gold_annotation"],
            "candidate_types": list(types.values()), "exact_ranks": exact, "static_rule": policy["static_rule"],
            "eligible": policy["eligible"], "status": status,
            "baseline_rank": baseline_rank, "static_rank": static_rank, "hybrid_rank": final_rank,
            "baseline_type": types.get(baseline_rank), "static_type": types.get(static_rank), "hybrid_type": types.get(final_rank),
            "baseline_exact": baseline_rank in exact, "static_exact": static_exact, "hybrid_exact": hybrid_exact,
            "recoverable": policy["eligible"] and not static_exact and any(f"c{rank}" in survivors for rank in exact),
            "at_risk": policy["eligible"] and static_exact,
        })

    def paired_counts(rows, before, after):
        repairs = sum(not row[before] and row[after] for row in rows)
        regressions = sum(row[before] and not row[after] for row in rows)
        return {"repairs": repairs, "regressions": regressions, "net": repairs - regressions}

    routed = [row for row in scored if row["eligible"]]
    summaries = {}
    for arm in ("baseline", "static", "hybrid"):
        summaries[arm] = {
            "exact": sum(row[f"{arm}_exact"] for row in scored),
            "with_prediction": sum(row[f"{arm}_rank"] is not None for row in scored),
            "eligible_exact": sum(row[f"{arm}_exact"] for row in routed),
        }
    recoverable = sum(row["recoverable"] for row in routed)
    at_risk = sum(row["at_risk"] for row in routed)
    summary = {
        "scored": len(scored), "eligible": len(routed), "recoverable": recoverable, "at_risk": at_risk,
        "eligible_without_exact_candidate": len(routed) - recoverable - at_risk,
        "arms": summaries, "eligible_status_counts": dict(sorted(Counter(row["status"] for row in routed).items())),
        "static_vs_baseline": paired_counts(scored, "baseline_exact", "static_exact"),
        "hybrid_vs_static": paired_counts(scored, "static_exact", "hybrid_exact"),
        "hybrid_vs_baseline": paired_counts(scored, "baseline_exact", "hybrid_exact"),
    }
    return {"summary": summary, "parameters": scored}


def save_atomic(path, payload):
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as staged:
        json.dump(payload, staged, indent=2, ensure_ascii=False)
        staged.write("\n")
    Path(staged.name).replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", required=True, type=Path, help="Original Flake8 4.0.1 package directory")
    parser.add_argument("--offline-dir", required=True, type=Path, help="Frozen Flake8 offline archive")
    parser.add_argument("--slots", required=True, type=Path, help="Label-free slots.json beside the input manifest")
    parser.add_argument("--predictions", required=True, type=Path, help="Completed list of slot, rank, status outcomes")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    manifest = json.loads(args.slots.with_name("manifest.json").read_text())
    if hashlib.sha256(args.slots.read_bytes()).hexdigest() != manifest["output_sha256"]["slots.json"]:
        raise ValueError("The routing table differs from the frozen inference manifest")
    reference = load_flake8_reference(args.source_dir, args.offline_dir, manifest)
    result = score_run(reference, json.loads(args.slots.read_text()), json.loads(args.predictions.read_text()))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_atomic(args.output_dir / "score-parameters.json", result["parameters"])
    save_atomic(args.output_dir / "score-summary.json", result["summary"])
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
