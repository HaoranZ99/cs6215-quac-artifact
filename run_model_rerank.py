"""Run or replay a bounded model reranking experiment from prepared public inputs."""

import argparse
from collections import Counter
import fcntl
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def save(path, value):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    os.replace(handle.name, path)


def strict_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def parse_batch(items, response):
    by_id = {}
    if response["status"] == "ok":
        try:
            payload = json.loads(response["content"], object_pairs_hook=strict_object)
            if not isinstance(payload, dict) or set(payload) != {"decisions"}:
                raise ValueError("expected a decisions object")
            decisions = payload["decisions"]
            if not isinstance(decisions, list):
                raise ValueError("expected a decisions list")
            expected = {item["slot_id"] for item in items}
            for row in decisions:
                if not isinstance(row, dict) or not isinstance(row.get("slot_id"), str):
                    raise ValueError("unaddressable decision")
                key = row["slot_id"]
                if key not in expected:
                    raise ValueError("unexpected slot")
                by_id[key] = None if key in by_id else row
        except (TypeError, ValueError):
            by_id.clear()
    predictions = []
    for item in items:
        key = item["slot_id"]
        decision = by_id.get(key)
        ranking = None
        rank = None
        status = "invalid_response" if response["status"] == "ok" else "request_failure"
        if decision is not None and set(decision) == {"slot_id", "abstain"} and decision["abstain"] is True:
            status = "abstained"
        elif decision is not None and set(decision) == {"slot_id", "ranking"}:
            offered = [candidate["id"] for candidate in item["candidates"]]
            order = decision["ranking"]
            if (isinstance(order, list) and all(isinstance(x, str) for x in order)
                    and sorted(order) == sorted(offered)):
                ranking = order
                rank = int(order[0][1:])
                status = "ranked"
        predictions.append({"slot": item["slot"], "slot_id": key, "status": status,
                            "rank": rank, "ranking": ranking})
    return predictions


def run(args):
    items = read(args.inputs)
    config = read(args.protocol)
    if (config["temperature"], config["reasoning_effort"], config["response_format"]) != (0, "none", "json_object"):
        raise ValueError("Transport does not support this protocol")
    items = sorted(items, key=lambda item: tuple(item["slot"]))
    if not items or len({item["slot_id"] for item in items}) != len(items):
        raise ValueError("Expected a nonempty list of distinct slots")
    for item in items:
        if set(item) != {"slot", "slot_id", "local_code", "caller_facts", "candidates"}:
            raise ValueError("Unexpected model input fields")
        ids = [c["id"] for c in item["candidates"]]
        if item["slot_id"] != "/".join(item["slot"]):
            raise ValueError("Slot ID does not match the four-part position")
        if (len(ids) < 2 or len(ids) != len(set(ids))
                or any(x not in {"c1", "c2", "c3", "c4", "c5"} for x in ids)
                or any(set(c) != {"id", "type"} for c in item["candidates"])):
            raise ValueError("Invalid candidate set")
    batch_size = config["batch_size"]
    out = args.run_dir
    batches = out / "batches"
    batches.mkdir(exist_ok=True)
    provider = None
    predictions, archives = [], []
    for offset in range(0, len(items), batch_size):
        index = offset // batch_size + 1
        if args.limit_batches and index > args.limit_batches:
            break
        batch = items[offset:offset+batch_size]
        messages = [{"role":"system", "content":config["system"]},
                    {"role":"user", "content":json.dumps({"items":batch}, ensure_ascii=False)}]
        fingerprint = digest({"protocol": config, "messages": messages})
        path = batches / f"batch-{index:03}.json"
        if path.exists():
            record = read(path)
            if record["fingerprint"] != fingerprint or record["messages"] != messages:
                raise RuntimeError(f"Inputs or protocol changed at batch {index}")
        else:
            if args.replay:
                raise RuntimeError(f"No cached response for batch {index}")
            from model_transport import load_provider, call_chat
            if provider is None:
                provider = load_provider()
                if (provider.model, provider.base_url) != (config["request_model"], config["provider_url"]):
                    raise ValueError("Provider differs from protocol")
            response = call_chat(provider, messages, max_tokens=config["max_tokens"],
                                 timeout_seconds=config["timeout_seconds"], max_attempts=config["max_attempts"])
            if response.get("error") in {"DNS_FAILURE", "CONNECT_FAILURE", "HTTP_401", "HTTP_403"}:
                raise RuntimeError(f"Batch {index} infrastructure error: {response['error']}")
            record = {"fingerprint": fingerprint, "messages": messages, "response": response}
            save(path, record)
        response = record["response"]
        if (args.expected_backend and response["status"] == "ok"
                and response.get("model") != args.expected_backend):
            raise RuntimeError(f"Batch {index} returned a different backend; its response is archived")
        rows = parse_batch(batch, response)
        predictions.extend(rows)
        archives.append(response)
        print(f"Batch {index}: {response['status']} {dict(Counter(r['status'] for r in rows))}",
              flush=True)
    if len(predictions) == len(items):
        expected_batches = {f"batch-{i+1:03}.json" for i in range(len(archives))}
        if {p.name for p in batches.glob("batch-*.json")} != expected_batches:
            raise RuntimeError("Run directory contains batches from another input set")
        usage = Counter()
        for response in archives:
            usage.update({k: v for k, v in (response.get("usage") or {}).items()
                          if k in {"prompt_tokens", "completion_tokens", "total_tokens"} and isinstance(v, int)})
        save(out/"predictions.json", predictions)
        save(out/"requests-summary.json", {
            "slots":len(items), "batches":len(archives), "attempts":sum(len(r["attempts"]) for r in archives),
            "model_versions":dict(Counter(r["model"] for r in archives if r.get("model"))),
            "status_counts":dict(Counter(r["status"] for r in predictions)),
            "usage_available_batches":sum(bool(r.get("usage")) for r in archives),
            "usage":dict(usage), "sum_request_seconds":round(sum(r["elapsed_seconds"] for r in archives),3),
            "protocol_sha256":digest(config), "inputs_sha256":digest(items)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, default=HERE/"rerank_protocol.json")
    parser.add_argument("--expected-backend", help="require this model version for successful responses")
    parser.add_argument("--limit-batches", type=int)
    parser.add_argument("--replay", action="store_true", help="use cached responses exclusively")
    args = parser.parse_args()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    with (args.run_dir/".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args)
