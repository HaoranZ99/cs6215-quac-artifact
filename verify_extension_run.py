"""Check completed extension reranking archives without contacting the provider."""

import argparse
from collections import Counter
import hashlib
import json
from math import ceil
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from model_transport import BASE_URL, Provider, USAGE_FIELDS, request_body
from run_extension_preflight import FREEZE, SUBJECTS
from run_model_rerank import HERE, digest, parse_batch, read


DEFAULT_ROOT = HERE / "results" / "extension-2026-11-19"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_attempts(response, maximum, backend, path):
    attempts = response["attempts"]
    require(0 < len(attempts) <= maximum, f"Invalid number of attempts at {path}")
    require([a["number"] for a in attempts] == list(range(1, len(attempts) + 1)),
            f"Nonsequential attempts at {path}")
    require(all(a["error"] == "HTTP_429" and 0 <= a["backoff_seconds"] <= 30 for a in attempts[:-1]),
            f"Unexpected retry at {path}")
    fields = ("error", "model", "usage", "http_status", "finish_reason", "reasoning_observed")
    require(all(response[field] == attempts[-1][field] for field in fields),
            f"Final response differs from its attempt at {path}")
    if response["status"] == "ok":
        require(response["model"] == backend and response["http_status"] == 200
                and response["error"] is None and response["finish_reason"] == "stop"
                and not response["reasoning_observed"]
                and not (response["usage"] or {}).get("completion_tokens_details", {}).get("reasoning_tokens", 0),
                f"Successful response violated the frozen backend or stream at {path}")
    else:
        require(response["status"] == "error" and bool(response["error"]),
                f"Inconsistent unsuccessful response at {path}")


def verify_wire(project, run, protocol, backend, approved, preflight):
    inputs = run / "inputs" / "model-inputs.json"
    manifest = read(inputs.with_name("manifest.json"))
    require((manifest["dataset"], manifest["version"]) == SUBJECTS[project],
            f"Wrong archived dataset for {project}")
    for file, expected in manifest["output_sha256"].items():
        require(file_hash(inputs.with_name(file)) == expected, f"Changed input file for {project}: {file}")

    items = read(inputs)
    batch_size = protocol["batch_size"]
    require(items == sorted(items, key=lambda item: tuple(item["slot"])),
            f"Unexpected input ordering for {project}")
    require(digest(items) == approved["inputs_digest"]
            and len(items) == approved["slots"] == manifest["routed_slots"]
            and ceil(len(items) / batch_size) == approved["batches"],
            f"Changed approved payload for {project}")
    require(sum(len(item["caller_facts"]) for item in items)
            == preflight["routed_with_public_constructor_fact"],
            f"Changed approved caller evidence for {project}")
    for item in items:
        require(set(item) == {"slot", "slot_id", "local_code", "caller_facts", "candidates"}
                and item["slot"][0].split(".")[0] == SUBJECTS[project][0]
                and all(set(candidate) == {"id", "type"} for candidate in item["candidates"])
                and all(set(fact) == {"constructor_class", "observed_calls"} for fact in item["caller_facts"]),
                f"Unexpected fields in transmitted item for {project}")

    batch_paths = sorted((run / "batches").glob("batch-*.json"))
    names = [f"batch-{i + 1:03}.json" for i in range(approved["batches"])]
    require([p.name for p in batch_paths] == names, f"Incomplete or unexpected batch archive for {project}")
    provider = Provider(BASE_URL, protocol["request_model"], "offline-verification-only")
    responses, predictions = [], []
    for index, path in enumerate(batch_paths):
        batch = items[index * batch_size:(index + 1) * batch_size]
        messages = [
            {"role": "system", "content": protocol["system"]},
            {"role": "user", "content": json.dumps({"items": batch}, ensure_ascii=False)},
        ]
        record = read(path)
        require(record["messages"] == messages
                and record["fingerprint"] == digest({"protocol": protocol, "messages": messages}),
                f"Batch messages differ from the approved inputs at {path}")
        encoded = json.dumps(request_body(provider, messages, protocol["max_tokens"]),
                             ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        response = record["response"]
        require(response["request_sha256"] == hashlib.sha256(encoded).hexdigest(),
                f"Request body hash differs at {path}")
        verify_attempts(response, protocol["max_attempts"], backend, path)
        responses.append(response)
        predictions.extend(parse_batch(batch, response))

    usage = Counter()
    for response in responses:
        usage.update({key: n for key, n in (response["usage"] or {}).items() if key in USAGE_FIELDS})
    summary = {
        "slots": len(items),
        "batches": len(responses),
        "attempts": sum(len(response["attempts"]) for response in responses),
        "model_versions": dict(Counter(response["model"] for response in responses if response["model"])),
        "status_counts": dict(Counter(item["status"] for item in predictions)),
        "usage_available_batches": sum(bool(response["usage"]) for response in responses),
        "usage": dict(usage),
        "sum_request_seconds": round(sum(response["elapsed_seconds"] for response in responses), 3),
        "protocol_sha256": digest(protocol),
        "inputs_sha256": digest(items),
    }
    require(read(run / "predictions.json") == predictions, f"Prediction archive differs for {project}")
    require(read(run / "requests-summary.json") == summary, f"Request summary differs for {project}")
    return summary, dict(Counter(r["error"] for r in responses if r["error"]))


def replay_and_score(project, run, interpreter, collection, quac, backend, strict_scores):
    with TemporaryDirectory(prefix=f"quac-{project}-verification-") as directory:
        scratch = Path(directory)
        shutil.copytree(run / "batches", scratch / "batches")
        (scratch / "inputs").symlink_to(run / "inputs", target_is_directory=True)
        (scratch / "offline").symlink_to(run / "offline", target_is_directory=True)
        subprocess.run(
            [sys.executable, "-B", str(HERE / "run_model_rerank.py"), "--replay", "--expected-backend", backend,
             "--inputs", str(run / "inputs" / "model-inputs.json"), "--run-dir", str(scratch)],
            check=True, stdout=subprocess.DEVNULL,
        )
        subprocess.run(
            [interpreter, "-B", str(HERE / "run_extension_preflight.py"), "--project", project,
             "--quac-checkout", str(quac), "--work-dir", collection, "--output-dir", str(scratch),
             "--stage", "score", "--predictions", str(scratch / "predictions.json")],
            check=True, stdout=subprocess.DEVNULL,
        )
        exact = []
        for file in ("predictions.json", "requests-summary.json", "score-summary.json", "score-parameters.json"):
            existing = run / file
            if not existing.is_file() and not strict_scores and file.startswith("score-"):
                continue
            require((scratch / file).read_bytes() == existing.read_bytes(),
                    f"Replay did not reproduce {project}/{file} byte-for-byte")
            exact.append(file)
        return read(scratch / "score-summary.json"), exact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--quac-checkout", type=Path, required=True)
    parser.add_argument("--environment-locks", type=Path,
                        help="Environment manifest with paths to the local collections and Python interpreters")
    parser.add_argument("--require-canonical-scores", action="store_true")
    parser.add_argument("--project", choices=SUBJECTS, action="append")
    args = parser.parse_args()

    root = args.root.resolve()
    budget = read(root / "token-budget.json")
    authority = read(root / "preflight-summary.json")
    environments = read(args.environment_locks or root / "environment-locks.json")
    protocol = read(HERE / "rerank_protocol.json")
    freeze = read(FREEZE)
    backend = freeze["required_response_model"]
    require(digest(protocol) == freeze["development_requests_config_digest"] == budget["protocol_sha256"]
            and backend == budget["backend"] and protocol["provider_url"] == BASE_URL
            and protocol["batch_size"] == 4 and freeze["concurrency"] == 1,
            "The experimental protocol or backend differs from the approval")
    require(set(budget["projects"]) == set(authority["projects"]) == set(environments) == set(SUBJECTS)
            and sum(p["slots"] for p in budget["projects"].values()) == 3977
            and sum(p["batches"] for p in budget["projects"].values()) == 997
            and sum(p["routed_with_public_constructor_fact"] for p in authority["projects"].values()) == 1,
            "Unexpected approval scope")
    results = {}
    for project in args.project or SUBJECTS:
        run = root / project
        approved = budget["projects"][project]
        preflight = authority["projects"][project]
        require(approved["slots"] == preflight["routed"], f"Approval row count differs for {project}")
        request_summary, errors = verify_wire(project, run, protocol, backend, approved, preflight)
        environment = environments[project]
        score, exact = replay_and_score(project, run, environment["python_executable"],
                                        environment["collection_directory"], args.quac_checkout.resolve(),
                                        backend, args.require_canonical_scores)
        require(score["scored"] == preflight["scored"] and score["eligible"] == preflight["routed"]
                and score["arms"]["baseline"]["exact"] == preflight["baseline_exact"]
                and score["arms"]["static"]["exact"] == preflight["static_exact"]
                and score["recoverable"] == preflight["recoverable"] and score["at_risk"] == preflight["at_risk"]
                and score["eligible_without_exact_candidate"] == preflight["without_exact_candidate"]
                and score["eligible_status_counts"] == request_summary["status_counts"],
                f"Replay scores drifted from the authorized preflight for {project}")
        results[project] = {"requests": request_summary, "request_errors": errors,
                            "score": score, "byte_identical_files": exact}
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
