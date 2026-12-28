#!/usr/bin/env python3
"""Prepare a validated SFT file from the baseline and explicit additions."""
import argparse
import json
from pathlib import Path

from build_rainydive_lens_dataset import normalize, read_jsonl, validate, write_jsonl


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--add", required=True, action="append", type=Path)
    parser.add_argument("--eval", required=True, type=Path)
    parser.add_argument("--extra-eval", action="append", type=Path, default=[])
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    inputs = [args.base, *args.add, args.eval, *args.extra_eval]
    if args.out.exists() or args.out.resolve() in {path.resolve() for path in inputs}:
        parser.error("--out must be a new file")

    baseline = read_jsonl(args.base)
    additions = [row for path in args.add for row in read_jsonl(path)]
    if not additions:
        parser.error("no training additions found")
    rows = baseline + additions
    try:
        report = validate(rows, read_jsonl(args.eval))
        train_keys = {normalize(row["messages"][1]["content"]) for row in rows}
        for path in args.extra_eval:
            for row in read_jsonl(path):
                if normalize(row["messages"][1]["content"]) in train_keys:
                    report["errors"].append(f"Held-out overlap in {path}: {row.get('id')}")
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        parser.error(f"Invalid dataset row: {exc}")
    if report["errors"]:
        parser.error("\n".join(report["errors"]))

    write_jsonl(args.out, rows)
    print(json.dumps({
        "baseline": len(baseline),
        "additions": len(additions),
        "rainydive": report["train_rainydive"],
        "rainylens": report["train_rainylens"],
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
