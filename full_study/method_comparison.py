"""Run the paired caller-context × candidate-generation comparison."""

import argparse
from collections import defaultdict
import json

from candidate_study import frozen_candidates
from model_jobs import HERE, PROTOCOL, read, request, resource_summary, run_jobs, save
from run_model_rerank import parse_batch
from sources import PROJECTS, run_directory
from type_normalization import normalize_type


ARMS = ("r", "c", "g", "cg")


def new_options(slot, original, rule, neural):
    # Purely syntactic normalization here. The scoring module alone resolves
    # project-specific aliases using the original annotated packages.
    known = {normalize_type(t, {}) for t in original}
    seen = {}
    for source, proposals in (("rule", rule), ("neural", neural)):
        item = proposals.get(slot)
        if item is None:
            continue
        expression = item["type"]
        key = normalize_type(expression, {})
        if key is None or key in known:
            continue
        if key in seen:
            seen[key]["sources"].append(source)
        else:
            seen[key] = {"type": expression, "sources": [source]}
    return list(seen.values())


def policies(project, sites, facts, rule, neural):
    directory = run_directory(project) / "inputs"
    old_inputs = {item["slot_id"]: item for item in read(directory / "model-inputs.json")}
    frozen = frozen_candidates(project)
    changes = {}
    for policy in read(directory / "slots.json"):
        slot = policy["slot_id"]
        original = frozen[tuple(policy["slot"])]
        extra = new_options(slot, original, rule, neural)
        routed = policy["eligible"]
        old = old_inputs.get(slot)
        if routed != bool(old):
            raise ValueError("Original routing differs")
        caller = facts[slot]["caller_facts"]
        old_facts = old["caller_facts"] if old else []
        novel_fact = bool(caller) and caller != old_facts
        if not extra and not (routed and novel_fact):
            continue
        rank = policy["static_rank"]
        initial = original[rank - 1] if rank is not None else None
        options = [{"id": cid, "type": original[int(cid[1:]) - 1]} for cid in policy["eligible_ids"]]
        if old and options != old["candidates"]:
            raise ValueError(f"Original candidate order changed at {slot}")
        code = old["local_code"] if old else sites[slot]["local_code"]
        new = [{"id": f"c{i}", "type": p["type"]} for i, p in enumerate(extra, len(original) + 1)]
        states = {}
        for arm in ARMS:
            extended = "g" in arm and bool(new)
            offered = options + new if extended else options
            # Outside the historical router, reopen a decision only for a genuinely
            # new type. A single admissible new option is selected deterministically.
            active = routed or (extended and len(offered) >= 2)
            default = offered[0]["type"] if extended and len(offered) == 1 else initial
            item = {"slot_id": slot, "slot": policy["slot"], "local_code": code,
                    "caller_facts": caller if "c" in arm and novel_fact else old_facts,
                    "candidates": offered} if active else None
            states[arm] = (default, item)
        changes[slot] = (states, extra, routed, novel_fact)
    return changes


def prepare():
    sites = read(HERE / "candidate_sites.json")["projects"]
    rules = read(HERE / "candidate_proposals.json")["projects"]
    neural = read(HERE / "neural_proposals.json")["projects"]
    facts = read(HERE / "caller_all_slots.json")["projects"]
    projects, dispatch, jobs = {}, [], {}
    for project in PROJECTS:
        changes = policies(project, sites[project], facts[project], rules[project], neural[project])
        projects[project] = {}
        groups = defaultdict(list)
        for slot, (states, extra, routed, novel_fact) in sorted(changes.items()):
            projects[project][slot] = {arm: states[arm][0] for arm in ARMS} | {
                "options_added": extra, "control_refreshed": routed}
            # Match the four peers across all active arms. Grouping uses only
            # original routing and whether the two source interventions apply.
            active = tuple(arm for arm in ARMS if states[arm][1] is not None)
            groups[active, bool(extra), novel_fact].append(slot)
        for (active, _, _), slots in groups.items():
            for start in range(0, len(slots), 4):
                batch = slots[start:start + 4]
                for arm in active:
                    items = [changes[slot][0][arm][1] for slot in batch]
                    key, messages = request(PROTOCOL["system"], items)
                    jobs[key] = messages
                    dispatch.append((project, arm, key, items))
    return projects, dispatch, jobs


def execute(args):
    projects, dispatch, jobs = prepare()
    counts = {k: len(v) for k, v in projects.items()}
    print(json.dumps({"touched": sum(counts.values()), "by_project": counts, "unique_batches": len(jobs)}),
          flush=True)
    if args.plan:
        return
    records = run_jobs(jobs, "rerank", args.live, args.workers)
    statuses = defaultdict(lambda: defaultdict(int))
    for project, arm, key, items in dispatch:
        for item, decision in zip(items, parse_batch(items, records[key]), strict=True):
            row = projects[project][item["slot_id"]]
            statuses[arm][decision["status"]] += 1
            if decision["status"] == "ranked":
                selected = {c["id"]: c["type"] for c in item["candidates"]}
                row[arm] = selected[f"c{decision['rank']}"]
    output = {"projects": projects,
              "resources": {"branch_facts": read(HERE / "neural_proposals.json")["resources"],
                            "rerank": resource_summary(records)}, "statuses": dict(statuses)}
    path = HERE / "arm_predictions.json"
    if args.live:
        save(path, output)
    elif read(path) != output:
        raise ValueError("Paired decisions differ from the recorded run")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--plan", action="store_true")
    parser.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=4)
    execute(parser.parse_args())
