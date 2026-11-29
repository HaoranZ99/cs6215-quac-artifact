"""Run or replay content-addressed SoCLaaS requests on masked benchmark inputs."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import sleep, time_ns

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from model_transport import Provider, call_chat, load_provider, request_body
from run_model_rerank import read, save


PROTOCOL = read(ROOT / "rerank_protocol.json")
BACKEND = "deepseek-v4.1-flash-1017"
CONFIG = Provider(PROTOCOL["provider_url"], PROTOCOL["request_model"], "")


def request(system, items):
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": json.dumps({"items": items}, ensure_ascii=False)}]
    body = request_body(CONFIG, messages, PROTOCOL["max_tokens"])
    encoded = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode()
    return sha256(encoded).hexdigest(), messages


def run_jobs(jobs, stage, live, workers, *, response_root=None):
    cache = (response_root if response_root is not None else HERE / "responses") / stage
    if live:
        cache.mkdir(parents=True, exist_ok=True)
    provider = load_provider() if live else None
    if provider and (provider.base_url, provider.model) != (CONFIG.base_url, CONFIG.model):
        raise ValueError("SoCLaaS endpoint or configured model alias differs from the frozen protocol")

    def run_one(entry):
        key, messages = entry
        path = cache / f"{key}.json"
        if path.exists():
            record = read(path)
        else:
            if not live:
                raise RuntimeError(f"No recorded {stage} response for {key}")
            for retry in range(3):
                record = call_chat(provider, messages, max_tokens=PROTOCOL["max_tokens"],
                                   timeout_seconds=PROTOCOL["timeout_seconds"], max_attempts=2)
                if record["status"] == "ok":
                    break
                # Keep transport diagnostics and retry only transient provider failures.
                save(cache / f"{key}.error-{time_ns()}.json", record)
                if (record["error"] not in {"HTTP_429", "HTTP_502", "HTTP_503", "HTTP_504", "TIMEOUT"}
                        or retry == 2):
                    raise RuntimeError(f"{stage} {key[:12]}: {record['error']}")
                sleep(4 * (retry + 1))
            save(path, record)
        if (record["request_sha256"] != key or record["status"] != "ok"
                or record["model"] != BACKEND):
            raise ValueError(f"{stage} {key[:12]}: response or actual backend differs: {record['model']}")
        return key, record

    results = {}
    # Bound outstanding network calls; stop submitting groups on infrastructure errors.
    entries = list(jobs.items())
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(entries), workers):
            results.update(pool.map(run_one, entries[start:start + workers]))
            if live and (start // workers % 8 == 0 or len(results) == len(entries)):
                print(f"{stage} {len(results)}/{len(entries)}", flush=True)
    return results


def resource_summary(records):
    return {"batches": len(records), "tokens": sum(r["usage"]["total_tokens"] for r in records.values()),
            "wall_time_summed_seconds": round(sum(r["elapsed_seconds"] for r in records.values()), 2)}
