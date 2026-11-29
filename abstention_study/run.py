"""Run or replay matched open-type generation on native QuAC abstentions."""

import argparse
import ast
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from full_study.model_jobs import BACKEND, request, resource_summary, run_jobs
from run_model_rerank import read, save, strict_object


PROTOCOL = read(HERE / "protocol.json")
ARMS = ("local", "caller")
SLOT_FIELDS = {"slot", "slot_id", "local_code", "caller_facts", "strict_static", "known_only_static"}
GENERIC_GUESSES = {"Any", "typing.Any", "typing_extensions.Any", "object", "builtins.object",
                   "None", "NoneType", "types.NoneType", "builtins.NoneType"}


def valid_type(value):
    if not isinstance(value, str) or not 0 < len(value.strip()) <= 384:
        return False
    try:
        tree = ast.parse(value.strip(), mode="eval").body
    except (SyntaxError, ValueError, RecursionError):
        return False
    if not isinstance(tree, (ast.Name, ast.Attribute, ast.Subscript, ast.BinOp)):
        return False
    allowed = (ast.Name, ast.Attribute, ast.Subscript, ast.BinOp, ast.BitOr, ast.Load,
               ast.Constant, ast.Tuple, ast.List, ast.UnaryOp, ast.USub, ast.UAdd)
    return ast.unparse(tree) not in GENERIC_GUESSES and all(isinstance(n, allowed) for n in ast.walk(tree))


def parse(content, size):
    indices = set(range(1, size + 1))
    result = {i: {"type": None, "status": "invalid"} for i in indices}
    try:
        payload = json.loads(content, object_pairs_hook=strict_object)
    except (ValueError, TypeError, RecursionError):
        return result
    if not isinstance(payload, dict) or set(payload) != {"decisions"} or not isinstance(payload["decisions"], list):
        return result
    ids = [row.get("id") if isinstance(row, dict) else None for row in payload["decisions"]]
    if any(type(i) is not int or i not in indices for i in ids):
        return result
    counts = Counter(ids)
    for row in payload["decisions"]:
        i = row["id"]
        if counts[i] != 1 or set(row) != {"id", "type"}:
            continue
        value = row["type"]
        if value is None:
            result[i] = {"type": None, "status": "abstained"}
        elif valid_type(value):
            result[i] = {"type": value.strip(), "status": "predicted"}
    return result


def project_jobs(project):
    path = HERE / "inputs" / f"{project}.json"
    if sha256(path.read_bytes()).hexdigest() != read(HERE / "manifests" / path.name)["input_file_sha256"]:
        raise ValueError(f"{project} public input checksum differs")
    rows = read(path)
    if any(set(r) != SLOT_FIELDS or "/".join(r["slot"]) != r["slot_id"] for r in rows):
        raise ValueError(f"{project} public input schema differs")
    if len({r["slot_id"] for r in rows}) != len(rows):
        raise ValueError(f"{project} has duplicate input slots")
    jobs, mapping = {}, []
    size = PROTOCOL["batch_size"]
    for with_facts in (False, True):
        group = sorted((r for r in rows if bool(r["caller_facts"]) == with_facts), key=lambda r: r["slot"])
        for start in range(0, len(group), size):
            batch = group[start:start + size]
            keys = {}
            for arm in ARMS:
                # Only these four explicitly selected public fields enter the actual request.
                items = [{"id": i, "target": r["slot"], "code": r["local_code"],
                          "callers": r["caller_facts"] if arm == "caller" else []}
                         for i, r in enumerate(batch, 1)]
                key, messages = request(PROTOCOL["system"], items)
                jobs[key] = messages
                keys[arm] = key
            mapping.append(([r["slot_id"] for r in batch], keys))
    return jobs, mapping


def run_projects(cohort, projects, live, plan, workers):
    jobs, mappings = {}, {}
    for project in projects:
        one, mappings[project] = project_jobs(project)
        jobs.update(one)
    n = sum(len(slots) for groups in mappings.values() for slots, _ in groups)
    print(f"{cohort}: {len(projects)} projects, {n} slots, {len(jobs)} unique requests.", flush=True)
    if plan:
        return
    records = run_jobs(jobs, "generation", live, workers, response_root=HERE / "responses")
    dest = HERE / "predictions"
    dest.mkdir(exist_ok=True)
    for project, groups in mappings.items():
        predictions = []
        for slots, keys in groups:
            choices = {key: parse(records[key]["content"], len(slots)) for key in set(keys.values())}
            for i, slot in enumerate(slots, 1):
                predictions.append({"slot_id": slot, **{arm: choices[keys[arm]][i] for arm in ARMS}})
        save(dest / f"{project}.json", sorted(predictions, key=lambda r: r["slot_id"]))
    summary = {**resource_summary(records), "cohort": cohort, "projects": projects, "slots": n,
               "backend": BACKEND, "protocol_sha256": sha256((HERE / "protocol.json").read_bytes()).hexdigest(),
               "requests_sha256": sha256("\n".join(sorted(jobs)).encode()).hexdigest()}
    save(HERE / f"generation_{cohort}.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=tuple(PROTOCOL["cohorts"]), required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--live", action="store_true")
    modes.add_argument("--plan", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    args = parser.parse_args()
    run_projects(args.cohort, PROTOCOL["cohorts"][args.cohort], args.live, args.plan, args.workers)
