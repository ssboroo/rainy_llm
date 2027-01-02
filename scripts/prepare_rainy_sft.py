#!/usr/bin/env python3
"""Prepare a validated SFT file from the baseline and explicit additions."""
import argparse
from collections import Counter
import re
import json
from pathlib import Path

from build_rainydive_lens_dataset import normalize, validate, validate_dive_json, write_jsonl


# Match whole fields before their embedded numbers or capital letters.
CUE_RANGE = re.compile(
    r"(?<!\d)(\d{2}:\d{2}:\d{2}[.,]\d{3})[ \t]*-->[ \t]*(\d{2}:\d{2}:\d{2}[.,]\d{3})(?!\d)"
)


# Preserve case and distinguish rates from storage sizes.
TRANSFER_RATE = r"(?:[kKMGT]i?[bB]/s|[kKMGT][bB]ps|[bB]/s|bps)"

FIELDS = re.compile(
    rf"{TRANSFER_RATE}\b|"
    r"#(?:[a-fA-F0-9]{3,4}|[a-fA-F0-9]{6}|[a-fA-F0-9]{8})(?![a-zA-Z0-9_])"
    r"|(?<!\d)\d+(?:\.\d+){2,}(?!\d)"
    r"|(?<!\d)(?:\d{4}-\d{2}-\d{2}|\d{1,2}:\d{2}(?::\d{2})?(?:[.,]\d{3})?)(?!\d)"
    r"|(?:\$\{\w+\}|\{\{\w+\}\}|\{\w*(?:![rsa])?(?::[^{}\n]*)?\}|%(?:\d+\$|\(\w+\))?\d*(?:\.\d+)?[sdf]|%L?(?:[1-9]\d?|n)(?![A-Za-z0-9_$]))(?:\.(?:7[zZ]|[a-zA-Z][a-zA-Z0-9]{0,9})\b)*"
    r"|%%|%[YymbBHIMSpzZaAjUwWVGu]|\*\.\*|\*?(?:\.(?:7[zZ]|[a-zA-Z][a-zA-Z0-9]{0,9})\b)+"
    r"|[⌘⌥⇧⌃]+(?:F(?:1[0-9]|2[0-4]|[1-9])|[A-Za-z0-9←↑→↓↩⌫⎋+\-=/.,;\[\]])"
    r"|(?<![A-Za-z0-9])(?:(?:Ctrl|Shift|Cmd|Command|Alt|Win|Option|Opt|Fn)[ \t]*\+[ \t]*)+"
    r"(?:[A-Za-z0-9]+|[←↑→↓↩⌫⎋+\-=/.,;\[\]])"
    r"|\b(?:F(?:[1-9]|1[0-9]|2[0-4])|Esc)\b"
    r"|#(?:N/A|DIV/0!|REF!|NAME\?|VALUE!|NULL!|NUM!|SPILL!|CALC!)"
    r"|(?<![A-Za-z0-9])[A-Z]{2,}[0-9]*(?![A-Za-z0-9])|\b(?:KiB|MiB|GiB|TiB|mm|ms|kHz|Hz|MHz|fps|dBFS|dB|LUFS|kg|mg|km|cm|g|m)\b|(?:(?<![A-Za-z0-9])[+−-])?\d+(?:\.\d+)?%?"
)


MEASURES = re.compile(
    r"(\$\{\w+\}|\{\{\w+\}\}|\{\w*(?:![rsa])?(?::[^{}\n]*)?\}"
    r"|%(?:\d+\$|\(\w+\))?\d*(?:\.\d+)?[sdf]|(?:(?<![A-Za-z0-9])[+−-])?\d+(?:\.\d+)?)\s*"
    rf"({TRANSFER_RATE}\b|(?<!\s)%%?(?![a-zA-Z0-9.(%])|(?:KiB|MiB|GiB|TiB|TB|MB|GB|KB|DPI|mm|ms|kHz|Hz|MHz|fps|dBFS|dB|LUFS|kg|mg|km|cm|g|m)\b)"
)


def unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON field: {key}")
        result[key] = value
    return result


# Keep this standalone validator usable without the optional executor.
UNSAFE_PARAM = re.compile(r"[\x00\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069\ud800-\udfff]")


def training_plan(text):
    plan = json.loads(text, object_pairs_hook=unique_fields)
    if validate_dive_json(text) or len(plan.get("steps", [])) > 20:
        raise ValueError("Invalid or oversized training command")
    for step in plan.get("steps", [plan]):
        for value in step["params"].values():
            if isinstance(value, str) and UNSAFE_PARAM.search(value):
                raise ValueError("Unsafe command parameter in training data")
    return json.dumps(plan, sort_keys=True)


# Unnumbered printf arguments consume values in appearance order.
# Skip escaped percent signs and allow explicit named/numbered reordering.
PRINTF = re.compile(r"%%|%\d*(?:\.\d+)?[sdf]")


def positional_fields(text):
    return [field for field in PRINTF.findall(text) if field != "%%"]


def automatic_fields(text):
    # Anonymous Python fields consume arguments in occurrence order.
    return [field for field in FIELDS.findall(text)
            if field.startswith(("{}", "{:", "{!"))]


# A numeric multiset alone misses width/height swaps.
DIMENSIONS = re.compile(
    r"(?<![\w.])(\d+)[ \t]*[xX×][ \t]*(\d+)(?:[ \t]*[xX×][ \t]*(\d+))?(?!\d)"
)


WEB_LINK = re.compile(r"""https?://[^\s<>"'«»“”]+""", re.I)


def web_links(text):
    return Counter(url.rstrip(".,") for url in WEB_LINK.findall(text))


CELL = r"\$?[A-Z]{1,3}\$?[1-9][0-9]{0,6}"
CELL_REF = re.compile(rf"(?<![A-Za-z0-9_$]){CELL}(?::{CELL})?(?![A-Za-z0-9_])")


# Compare common mailbox literals, including plus tags and subdomains.
MAILBOX = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,}(?![A-Za-z0-9])"
)


# Preserve complete lookup paths, including their template delimiters.
LOOKUP = r"\w+(?:\.\w+|\[\w+\])+"
LOOKUP_FIELD = re.compile(
    r"\{\{[ \t]*" + LOOKUP + r"[ \t]*\}\}|\$?\{" + LOOKUP + r"(?:![rsa])?(?::[^{}\n]*)?\}"
)


APP_LABEL = re.compile(r"\b(?:Git|Gitea|Kanboard)\b|'(?:Home|_Sidebar|_Footer)'")


def same_fields(source, translation):
    # Match the runtime's narrow Task Id alias without altering field names.
    source = re.sub(r"\bTask Id\b", "Task ID", source)
    translation = re.sub(r"\bTask Id\b", "Task ID", translation)
    translation = re.sub(r"\bМБ\b", "MB", translation)
    return (Counter(FIELDS.findall(source)) == Counter(FIELDS.findall(translation))
            and Counter(APP_LABEL.findall(source)) == Counter(APP_LABEL.findall(translation))
            and Counter(LOOKUP_FIELD.findall(source)) == Counter(LOOKUP_FIELD.findall(translation))
            and Counter(CELL_REF.findall(source)) == Counter(CELL_REF.findall(translation))
            and Counter(MAILBOX.findall(source)) == Counter(MAILBOX.findall(translation))
            and web_links(source) == web_links(translation)
            and Counter(DIMENSIONS.findall(source)) == Counter(DIMENSIONS.findall(translation))
            and Counter(CUE_RANGE.findall(source)) == Counter(CUE_RANGE.findall(translation))
            and automatic_fields(source) == automatic_fields(translation)
            and positional_fields(source) == positional_fields(translation)
            and Counter(MEASURES.findall(source)) == Counter(MEASURES.findall(translation)))


def action_sequence(plan):
    return tuple(step["action"] for step in plan.get("steps", []))


def missing_declaration(value):
    # Detect placeholders only. A non-placeholder does not establish rights.
    key = "".join(ch for ch in value.casefold() if ch.isalnum())
    return key in {"", "none", "noassertion", "unknown", "pending", "tbd", "na",
                   "unspecified", "notspecified", "notprovided", "null", "undefined",
                   "notavailable", "notapplicable", "tobedetermined"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict-chain-eval", action="store_true",
                        help="Reject extra evaluation chains with training action sequences, ignoring parameters")
    parser.add_argument("--strict-lens-provenance", action="store_true",
                        help="Require provenance on every Lens row, including legacy batches")
    parser.add_argument("--dive-only", action="store_true",
                        help="Validate both products but export only RainyDive rows")
    parser.add_argument("--review-locations", action="store_true",
                        help="Include file, physical line and reasons for blocked rows in check-only JSON")
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--add", required=True, action="append", type=Path)
    parser.add_argument("--eval", required=True, type=Path)
    parser.add_argument("--extra-eval", action="append", type=Path, default=[])
    output = parser.add_mutually_exclusive_group(required=True)
    output.add_argument("--out", type=Path)
    output.add_argument("--check-only", action="store_true",
                        help="Validate candidate rows without exporting training data")
    args = parser.parse_args()

    if args.review_locations and not args.check_only:
        parser.error("--review-locations requires --check-only")
    locations = {}
    inputs = [args.base, *args.add, args.eval, *args.extra_eval]
    if args.out and (args.out.exists() or args.out.resolve() in {path.resolve() for path in inputs}):
        parser.error("--out must be a new file")

    def read_jsonl(path):
        # Reject ambiguous review flags before JSON decoding can discard them.
        records = []
        with path.open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line, object_pairs_hook=unique_fields)
                    if not isinstance(row, dict):
                        raise ValueError("Expected a JSON object")
                except ValueError as exc:
                    parser.error(f"{path}:{number}: {exc}")
                if args.review_locations:
                    locations[id(row)] = (str(path), number)
                records.append(row)
        return records

    baseline = read_jsonl(args.base)
    training_batches = [baseline]
    additions = []
    batches = []
    seen_paths = {args.base.resolve()}
    for path in args.add:
        if path.resolve() in seen_paths:
            parser.error(f"Repeated training input: {path}")
        seen_paths.add(path.resolve())
        batch = read_jsonl(path)
        if not batch:
            parser.error(f"Empty training batch: {path}")
        batches.append({"path": str(path), "rows": len(batch)})
        training_batches.append(batch)
        additions.extend(batch)
    rows = baseline + additions
    try:
        primary = read_jsonl(args.eval)
        report = validate(rows, primary)
        held_keys = {normalize(row["messages"][1]["content"]) for row in primary}
        held_ids = {row["id"] for row in primary}
        for index, row in enumerate(additions):
            if row["product"] == "rainylens":
                _, prompt, answer = row["messages"]
                if not same_fields(prompt["content"], answer["content"]):
                    report["errors"].append(f"Lens field mismatch in addition {index}")
        train_plans = {
            training_plan(r["messages"][2]["content"])
            for r in rows if r["product"] == "rainydive"
        }
        train_sequences = {action_sequence(json.loads(plan)) for plan in train_plans}
        shared_sequences = []
        shared_plans = []
        train_keys = {normalize(row["messages"][1]["content"]) for row in rows}
        for path in args.extra_eval:
            extra = read_jsonl(path)
            if not extra:
                parser.error(f"Empty held-out file: {path}")
            for row in extra:
                key = normalize(row["messages"][1]["content"])
                case_id = row["id"]
                if not key or not isinstance(case_id, str) or not case_id.strip():
                    parser.error(f"Missing held-out prompt or ID in {path}")
                if key in held_keys or case_id in held_ids:
                    parser.error(f"Duplicate held-out prompt or ID in {path}: {case_id}")
                held_keys.add(key)
                held_ids.add(case_id)
                if key in train_keys:
                    report["errors"].append(f"Held-out overlap in {path}: {row.get('id')}")
                if row["product"] == "rainydive":
                    expected = row.get("expected")
                    if (isinstance(expected, dict) and "steps" in expected
                            and json.dumps(expected, sort_keys=True) in train_plans):
                        shared_plans.append(case_id)
                    if validate_dive_json(json.dumps(expected)) or len(expected.get("steps", [])) > 20:
                        report["errors"].append(f"Invalid held-out command in {path}: {case_id}")
                    elif "steps" in expected and action_sequence(expected) in train_sequences:
                        shared_sequences.append(case_id)
                        if args.strict_chain_eval:
                            report["errors"].append(f"Training action sequence in {path}: {case_id}")
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        parser.error(f"Invalid dataset row: {exc}")
    if report["errors"]:
        parser.error("\n".join(report["errors"]))

    # Legacy batches have no per-row provenance. Do not infer approval for
    # explicitly tagged candidates from successful schema checks.
    # A partially tagged batch cannot silently treat missing labels as legacy.
    missing_lens = 0
    pending = 0
    pending_dive = 0
    review_locations = []
    for batch in training_batches:
        require_lens = args.strict_lens_provenance or any(
            r["product"] == "rainylens" and "provenance" in r for r in batch)
        for row in batch:
            reasons = []
            if "provenance" not in row:
                if row["product"] != "rainylens":
                    continue
                missing_lens += 1
                if require_lens:
                    reasons.append("missing_provenance")
            else:
                meta = row["provenance"]
                if not isinstance(meta, dict) or not all(
                    isinstance(meta.get(k), str) and meta[k].strip()
                    for k in ("source", "license", "review")
                ):
                    parser.error("Invalid provenance metadata")
                if meta["review"] != "approved":
                    reasons.append("review")
                reasons.extend(k for k in ("license", "source") if missing_declaration(meta[k]))
            if reasons:
                pending += 1
                if row["product"] == "rainydive":
                    pending_dive += 1
                if args.review_locations:
                    path, number = locations[id(row)]
                    review_locations.append({"path": path, "line": number,
                                             "product": row["product"], "reasons": reasons})

    selected = [r for r in rows if r["product"] == "rainydive"] if args.dive_only else rows
    blocked = pending_dive if args.dive_only else pending
    if args.out:
        if not selected:
            parser.error("No training rows selected")
        if blocked:
            parser.error(f"{blocked} rows require review or license information")
        write_jsonl(args.out, selected)
    print(json.dumps({
        **({"review_locations": review_locations} if args.review_locations else {}),
        "exported_rows": len(selected) if args.out else 0,
        "selected_pending_review": blocked,
        "baseline": len(baseline),
        "batches": batches,
        "pending_review": pending,
        "lens_without_provenance": missing_lens,
        "extra_chain_ids_with_training_actions": sorted(shared_sequences),
        "extra_chain_ids_seen_in_training": sorted(shared_plans),
        "held_out": len(held_keys),
        "additions": len(additions),
        "rainydive": report["train_rainydive"],
        "rainylens": report["train_rainylens"],
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
