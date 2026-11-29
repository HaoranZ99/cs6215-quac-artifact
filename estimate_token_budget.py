"""Estimate the frozen QuAC reranker's token usage from completed SoCLaaS runs."""

import argparse
from hashlib import sha256
import json
from math import ceil, floor
from pathlib import Path
from statistics import linear_regression

from model_transport import Provider, request_body
from run_model_rerank import HERE, digest, read, save


RESULTS = HERE / "results"
DEVELOPMENT = RESULTS / "flake8-model-2026-11-19"
CALIBRATION = {
    "flake8": DEVELOPMENT,
    **{project: RESULTS / "main-model-2026-11-19" / project
       for project in ("click", "flask", "urllib3")},
}
PLANNING_MARGIN = 0.10


def compact_json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def batches(items, protocol):
    ordered = sorted(items, key=lambda item: tuple(item["slot"]))
    if len({item["slot_id"] for item in ordered}) != len(ordered):
        raise ValueError("Duplicate model input slot IDs")
    size = protocol["batch_size"]
    for start in range(0, len(ordered), size):
        yield ordered[start:start + size]


def request_messages(batch, protocol):
    return [
        {"role": "system", "content": protocol["system"]},
        {"role": "user", "content": json.dumps({"items": batch}, ensure_ascii=False)},
    ]


def features(batch, messages):
    # The fixed system message and chat template contribute to the fitted intercept.
    prompt_bytes = len(messages[1]["content"].encode("utf-8"))
    decisions = [
        {"slot_id": item["slot_id"], "ranking": [candidate["id"] for candidate in item["candidates"]]}
        for item in batch
    ]
    # An all-ranked output gives the length proxy without assuming future abstention decisions.
    return prompt_bytes, len(compact_json({"decisions": decisions}))


def load_calibration(protocol, freeze):
    protocol_hash = digest(protocol)
    backend = freeze["required_response_model"]
    provider = Provider(protocol["provider_url"], protocol["request_model"], "offline-placeholder")
    observations = {}
    for project, path in CALIBRATION.items():
        inputs = read(path / "inputs" / "model-inputs.json")
        summary = read(path / "requests-summary.json")
        samples = []
        paths = sorted((path / "batches").glob("batch-*.json"))
        for batch, record_path in zip(batches(inputs, protocol), paths, strict=True):
            record = read(record_path)
            response = record["response"]
            messages = request_messages(batch, protocol)
            wire = request_body(provider, messages, protocol["max_tokens"])
            if (record["messages"] != messages
                    or record["fingerprint"] != digest({"protocol": protocol, "messages": messages})
                    or response["request_sha256"] != sha256(compact_json(wire)).hexdigest()
                    or (response["status"], response["model"]) != ("ok", backend)):
                raise ValueError(f"Calibration request differs from the frozen experiment: {record_path}")
            usage = response["usage"]
            if usage["prompt_tokens"] + usage["completion_tokens"] != usage["total_tokens"]:
                raise ValueError(f"Calibration token counts disagree: {record_path}")
            samples.append((features(batch, messages), (usage["prompt_tokens"], usage["completion_tokens"])))
        actual = [sum(usage[i] for _, usage in samples) for i in range(2)]
        if (summary["protocol_sha256"] != protocol_hash
                or summary["batches"] != len(samples)
                or summary["usage_available_batches"] != len(samples)
                or actual != [summary["usage"][key] for key in ("prompt_tokens", "completion_tokens")]):
            raise ValueError(f"Calibration summary differs from batch archives: {path}")
        observations[project] = samples
    return observations


def fit(samples):
    return [
        linear_regression([x[i] for x, _ in samples], [y[i] for _, y in samples])
        for i in range(2)
    ]


def predict(features_by_batch, coefficients, max_tokens):
    prompt_tokens = 0.0
    completion_tokens = 0.0
    prompt_fit, completion_fit = coefficients
    for prompt_bytes, completion_bytes in features_by_batch:
        prompt_tokens += max(0.0, prompt_fit.intercept + prompt_fit.slope * prompt_bytes)
        completion_tokens += min(max_tokens, max(0.0, completion_fit.intercept
                                                 + completion_fit.slope * completion_bytes))
    return round(prompt_tokens), round(completion_tokens)


def calibrate_report(observations, max_tokens):
    validation = {}
    for project, samples in observations.items():
        other = [sample for name, values in observations.items() if name != project for sample in values]
        actual = sum(sum(y) for _, y in samples)
        predicted = sum(predict([x for x, _ in samples], fit(other), max_tokens))
        validation[project] = {
            "actual_total_tokens": actual,
            "predicted_total_tokens": predicted,
            "relative_error": round((predicted - actual) / actual, 4),
        }
    return validation


def estimate(paths):
    protocol = read(HERE / "rerank_protocol.json")
    freeze = read(DEVELOPMENT / "freeze.json")
    if digest(protocol) != freeze["development_requests_config_digest"]:
        raise ValueError("The protocol changed after the Flake8 freeze")
    max_tokens = protocol["max_tokens"]
    observations = load_calibration(protocol, freeze)
    samples = [sample for group in observations.values() for sample in group]
    coefficients = fit(samples)
    prompt_min = min(x[0] for x, _ in samples)
    prompt_max = max(x[0] for x, _ in samples)

    rows = {}
    for path in paths:
        manifest = read(path.with_name("manifest.json"))
        project = manifest["dataset"].casefold()
        if project in rows or sha256(path.read_bytes()).hexdigest() != manifest["output_sha256"]["model-inputs.json"]:
            raise ValueError(f"Duplicate project or model input hash mismatch: {path}")
        items = read(path)
        if len(items) != manifest["routed_slots"]:
            raise ValueError(f"Model input row count differs from manifest: {path}")
        request_features = [features(batch, request_messages(batch, protocol))
                            for batch in batches(items, protocol)]
        prompt, completion = predict(request_features, coefficients, max_tokens)
        rows[project] = {
            "slots": len(items),
            "batches": len(request_features),
            "estimated_prompt_tokens": prompt,
            "estimated_completion_tokens": completion,
            "estimated_total_tokens": prompt + completion,
            "maximum_completion_tokens_one_attempt_per_batch": max_tokens * len(request_features),
            "batches_outside_calibration_prompt_size": sum(
                not prompt_min <= x[0] <= prompt_max for x in request_features
            ),
            "inputs_digest": digest(sorted(items, key=lambda item: tuple(item["slot"]))),
        }
    totals = {key: sum(row[key] for row in rows.values()) for key in (
        "slots", "batches", "estimated_prompt_tokens", "estimated_completion_tokens", "estimated_total_tokens",
        "maximum_completion_tokens_one_attempt_per_batch", "batches_outside_calibration_prompt_size",
    )}
    point = totals["estimated_total_tokens"]
    return {
        "method": "Fit prompt and completion tokens separately against archived UTF-8 length proxies.",
        "backend": freeze["required_response_model"],
        "protocol_sha256": digest(protocol),
        "calibration_batches": len(samples),
        "calibration_actual_tokens": sum(sum(usage) for _, usage in samples),
        "calibration_prompt_user_bytes": [prompt_min, prompt_max],
        "leave_one_project_out": calibrate_report(observations, max_tokens),
        "projects": rows,
        "totals": totals,
        "planning_range": {
            "margin": PLANNING_MARGIN,
            "low_tokens": floor(point * (1 - PLANNING_MARGIN)),
            "high_tokens": ceil(point * (1 + PLANNING_MARGIN)),
            "basis": "Operational margin around one successful attempt per batch. Actual usage can differ.",
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path, metavar="MODEL_INPUTS_JSON")
    parser.add_argument("--output", type=Path, help="Optional path for the written budget JSON")
    args = parser.parse_args()
    report = estimate(args.inputs)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        save(args.output, report)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
