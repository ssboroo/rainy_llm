"""Split extra chain cases by exact plan against the actual training export."""
import argparse
import json
from pathlib import Path

from scripts.build_rainydive_lens_dataset import normalize, read_jsonl, validate_dive_json


def split_cases(training, cases):
    prompts = {normalize(r["messages"][1]["content"]) for r in training}
    plans = {json.dumps(json.loads(r["messages"][2]["content"]), sort_keys=True)
             for r in training if r["product"] == "rainydive"}
    novel, familiar = [], []
    ids = set()
    for case in cases:
        key = normalize(case["messages"][1]["content"])
        if not key or key in prompts or case["id"] in ids:
            raise ValueError(f"Repeated prompt or ID, or empty prompt: {case['id']}")
        prompts.add(key)
        ids.add(case["id"])
        plan = json.dumps(case["expected"], sort_keys=True)
        if (case["product"] != "rainydive" or validate_dive_json(plan)
                or not 2 <= len(case["expected"].get("steps", [])) <= 20):
            raise ValueError(f"Invalid chain: {case['id']}")
        (familiar if plan in plans else novel).append(case)
    return novel, familiar


def split_by_actions(training, novel):
    """Separate parameter changes from previously unseen action sequences."""
    def actions(plan):
        return tuple(step["action"] for step in plan.get("steps", []))

    known = {actions(json.loads(row["messages"][2]["content"]))
             for row in training if row["product"] == "rainydive"}
    unseen, changed = [], []
    for case in novel:
        (changed if actions(case["expected"]) in known else unseen).append(case)
    return unseen, changed


def unique_sequences(cases):
    """Keep the first case per action sequence and retain variants for diagnostics."""
    seen = set()
    unique, variants = [], []
    for case in cases:
        key = tuple(step["action"] for step in case["expected"]["steps"])
        (variants if key in seen else unique).append(case)
        seen.add(key)
    return unique, variants


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument("cases", nargs="+", type=Path)
    parser.add_argument("--by-actions", action="store_true",
                        help="Split novel plans into unseen sequences and changed parameters")
    parser.add_argument("--unique-actions", action="store_true",
                        help="Keep one unseen case per sequence and export repeats separately")
    args = parser.parse_args()
    if args.unique_actions and not args.by_actions:
        parser.error("--unique-actions requires --by-actions")
    training = read_jsonl(args.train)
    cases = [r for path in args.cases for r in read_jsonl(path)]
    if not any(r["product"] == "rainydive" for r in training) or not cases:
        parser.error("RainyDive training data and evaluation cases required")
    novel, familiar = split_cases(training, cases)
    args.out.mkdir(exist_ok=False)
    groups = {"novel": novel, "familiar": familiar}
    if args.by_actions:
        groups["unseen_actions"], groups["changed_params"] = split_by_actions(
            training, groups.pop("novel"))
    if args.unique_actions:
        groups["unseen_actions"], groups["repeated_actions"] = unique_sequences(
            groups["unseen_actions"])
    for name, rows in groups.items():
        with (args.out / (name + ".jsonl")).open("x", encoding="utf-8") as stream:
            for row in rows:
                print(json.dumps(row, ensure_ascii=False), file=stream)
        print(name, len(rows))


if __name__ == "__main__":
    main()
