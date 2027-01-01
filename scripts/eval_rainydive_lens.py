#!/usr/bin/env python3
"""Score predictions on the RainyDive + Rainy Lens held-out benchmark.

Metrics
-------
RAINY_DIVE_JSON_VALID      share of RainyDive outputs that are valid schema JSON
RAINY_DIVE_ACTION_ACC      share whose action (or step actions) match the expected action
RAINY_DIVE_EXACT_ACC       share matching after trimming and lowercasing string params
RAINY_LENS_PLACEHOLDER_ACC share of Rainy Lens outputs preserving every required token
RAINY_LENS_TRANSLATION     mean chrF (character 3-gram F1) against the reference
RAINY_LENS_EXACT           share of Rainy Lens outputs equal to the reference (normalized)
overall                    mean of JSON_VALID, ACTION_ACC, PLACEHOLDER_ACC, TRANSLATION

Separate diagnostics compare parsed commands without normalizing their values
and check raw translations against the line protocol. Neither measures intent
or changes the historical metrics.

Usage
-----
  # Score a predictions file (JSONL with {"id": ..., "prediction": ...}):
  python scripts/eval_rainydive_lens.py --predictions preds.jsonl

  # Self-test: score the gold answers (references) -> should be 1.0 everywhere
  python scripts/eval_rainydive_lens.py --gold

  # Also re-validate the dataset files:
  python scripts/eval_rainydive_lens.py --gold --validate-data

  # Rescore two saved reports under one schema, printing only aggregates:
  python scripts/eval_rainydive_lens.py --compare-reports previous.json candidate.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVAL_PATH = ROOT / "evaluation" / "rainydive_lens_eval.jsonl"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_rainydive_lens_dataset import (  # noqa: E402
    dumps,
    normalize,
    read_jsonl,
    validate,
    validate_dive_json,
)
from translation_lines import checked_translation  # noqa: E402

THINK_RE = re.compile(r"<think>.*?</think>", re.S)


def clean_output(text: str) -> str:
    text = THINK_RE.sub("", text or "")
    text = text.replace("<think>", "")
    text = text.strip()
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.S)
    if fence:
        text = fence.group(1).strip()
    return text


def _unique_keys(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("duplicate field")
        obj[key] = value
    return obj


def extract_json(text: str):
    """Require one complete command. Never salvage a partial plan."""
    if not isinstance(text, str):
        return None
    try:
        obj = json.loads(text, object_pairs_hook=_unique_keys)
        if not isinstance(obj, dict):
            return None
        # Invalid field types can be unhashable in action and enum lookups.
        if validate_dive_json(json.dumps(obj, ensure_ascii=False)):
            return None
        return obj
    except (ValueError, TypeError, RecursionError):
        return None


def action_list(obj) -> list:
    if not isinstance(obj, dict):
        return []
    if "steps" in obj and isinstance(obj["steps"], list):
        return [s.get("action") if isinstance(s, dict) else None for s in obj["steps"]]
    return [obj.get("action")]


def canon(obj):
    """Canonical form for exact comparison (params compared case-insensitively)."""
    def one(s):
        params = s.get("params", {}) if isinstance(s, dict) else {}
        norm = {k: (v.strip().lower() if isinstance(v, str) else v) for k, v in (params or {}).items()} \
            if isinstance(params, dict) else params
        return (s.get("action") if isinstance(s, dict) else None, json.dumps(norm, sort_keys=True, ensure_ascii=False))
    if isinstance(obj, dict) and "steps" in obj and isinstance(obj["steps"], list):
        return ("steps", tuple(one(s) for s in obj["steps"]))
    return ("single", one(obj) if isinstance(obj, dict) else None)


def chr_f(hyp: str, ref: str, n: int = 3) -> float:
    def grams(s):
        s = re.sub(r"\s+", " ", unicodedata.normalize("NFC", s).strip().lower())
        return Counter(s[i:i + n] for i in range(max(len(s) - n + 1, 0)))
    h, r = grams(hyp), grams(ref)
    if not h or not r:
        return 1.0 if hyp.strip().lower() == ref.strip().lower() else 0.0
    overlap = sum((h & r).values())
    p = overlap / sum(h.values())
    rc = overlap / sum(r.values())
    return 0.0 if p + rc == 0 else 2 * p * rc / (p + rc)


def score(eval_rows: list, predictions: dict) -> dict:
    details = []
    dive_total = dive_valid = dive_action = dive_exact = 0
    lens_total = lens_tokens_ok = lens_exact = 0
    lens_chrf = 0.0
    lens_with_tokens = 0
    for row in eval_rows:
        pred_raw = predictions.get(row["id"], "")
        item = {"id": row["id"], "product": row["product"], "input": row["messages"][1]["content"],
                "prediction": pred_raw}
        if row["product"] == "rainydive":
            dive_total += 1
            obj = extract_json(pred_raw)
            valid = obj is not None
            expected = row["expected"]
            act_ok = valid and action_list(obj) == action_list(expected)
            exact = valid and canon(obj) == canon(expected)
            strict = valid and obj == expected
            dive_valid += bool(valid)
            dive_action += bool(act_ok)
            dive_exact += bool(exact)
            item.update({"expected": expected, "json_valid": bool(valid), "action_ok": bool(act_ok),
                         "exact": bool(exact), "strict_command_ok": strict,
                         "parameter_mismatch": act_ok and not strict})
        else:
            lens_total += 1
            out = clean_output(pred_raw) if isinstance(pred_raw, str) else ""
            req = row.get("required_tokens", [])
            missing = [t for t in req if t not in out]
            if req:
                lens_with_tokens += 1
            ok = not missing
            # Check before stripping whitespace, reasoning blocks or fences.
            format_ok = ok and bool(checked_translation(item["input"], pred_raw))
            lens_tokens_ok += ok
            cf = chr_f(out, row["reference"])
            lens_chrf += cf
            ex = normalize(out) == normalize(row["reference"])
            lens_exact += ex
            item.update({"reference": row["reference"], "required_tokens": req, "missing_tokens": missing,
                         "tokens_ok": ok, "format_ok": format_ok, "chrf": round(cf, 4), "exact": ex})
        details.append(item)

    def ratio(a, b):
        return round(a / b, 4) if b else 0.0

    m = {
        "RAINY_DIVE_JSON_VALID": ratio(dive_valid, dive_total),
        "RAINY_DIVE_ACTION_ACC": ratio(dive_action, dive_total),
        "RAINY_DIVE_EXACT_ACC": ratio(dive_exact, dive_total),
        "RAINY_LENS_PLACEHOLDER_ACC": ratio(lens_tokens_ok, lens_total),
        "RAINY_LENS_TRANSLATION": round(lens_chrf / lens_total, 4) if lens_total else 0.0,
        "RAINY_LENS_EXACT": ratio(lens_exact, lens_total),
    }
    m["overall"] = round((m["RAINY_DIVE_JSON_VALID"] + m["RAINY_DIVE_ACTION_ACC"]
                          + m["RAINY_LENS_PLACEHOLDER_ACC"] + m["RAINY_LENS_TRANSLATION"]) / 4, 4)
    return {"metrics": m, "counts": {"dive": dive_total, "lens": lens_total,
                                     "lens_with_required_tokens": lens_with_tokens,
                                     "missing_predictions": sum(1 for r in eval_rows if r["id"] not in predictions)},
            "diagnostics": {
                "strict_command_failures": sum(d.get("strict_command_ok") is False for d in details),
                "parameter_mismatches": sum(d.get("parameter_mismatch", False) for d in details),
                "format_failures": sum(d.get("format_ok") is False for d in details),
            },
            "details": details}


def load_predictions(path: Path, *, translation_ids=()) -> dict:
    """Reject ambiguous records before JSON decoding can discard a command."""
    preds = {}
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line, object_pairs_hook=_unique_keys)
                pid = row["id"]
                if type(pid) not in (str, int) or not str(pid).strip() or pid in preds:
                    raise ValueError
                field, = row.keys() & {"prediction", "output", "response"}
                text = row[field]
            except (KeyError, TypeError, ValueError, RecursionError):
                raise ValueError(f"Invalid or ambiguous prediction on line {number}") from None
            # A JSON object containing Mongolian text is not a translation line.
            if pid in translation_ids and not isinstance(text, str):
                text = ""
            preds[pid] = text if isinstance(text, str) else json.dumps(text, ensure_ascii=False)
    return preds


def gold_predictions(eval_rows: list) -> dict:
    return {r["id"]: (dumps(r["expected"]) if r["product"] == "rainydive" else r["reference"]) for r in eval_rows}


def rescore_report(eval_rows, report):
    """Match every saved input and target to the pinned suite before scoring."""
    cases = _unique_keys((r["id"], r) for r in eval_rows)
    if not cases or not isinstance(report, dict) or not isinstance(report.get("details"), list):
        raise ValueError("Incomplete report")
    predictions = {}
    for item in report["details"]:
        if not isinstance(item, dict):
            raise ValueError("Invalid case")
        key = item.get("id")
        if not isinstance(key, str) or key not in cases or key in predictions:
            raise ValueError("Unexpected or repeated case")
        row = cases[key]
        if (item.get("product") != row["product"]
                or item.get("input") != row["messages"][1]["content"]
                or not isinstance(item.get("prediction"), str)):
            raise ValueError("Mismatched input or missing prediction")
        if row["product"] == "rainydive":
            # Keep JSON types distinct, including true vs 1.
            if json.dumps(item.get("expected"), sort_keys=True) != json.dumps(row["expected"], sort_keys=True):
                raise ValueError("Mismatched command")
        elif (row["product"] != "rainylens" or item.get("reference") != row["reference"]
              or item.get("required_tokens", []) != row.get("required_tokens", [])):
            raise ValueError("Mismatched translation reference")
        predictions[key] = item["prediction"]
    if predictions.keys() != cases.keys():
        raise ValueError("Missing cases")
    # Historical reports may have checked only the outer JSON structure.
    return score(eval_rows, predictions)


def compare_reports(eval_rows, previous, candidate):
    """Compare matched outputs without exposing prompts, replies or identifiers."""
    old, new = (rescore_report(eval_rows, report) for report in (previous, candidate))
    # Both score calls use eval_rows order, even when reports are shuffled.
    pairs = list(zip(old["details"], new["details"]))
    changes = {}
    for metric in ("json_valid", "strict_command_ok", "format_ok", "chrf"):
        values = [(a[metric], b[metric]) for a, b in pairs if metric in a]
        changes[metric] = dict(higher=sum(b > a for a, b in values),
                               lower=sum(b < a for a, b in values),
                               equal=sum(b == a for a, b in values))
    return dict(previous=old["metrics"], candidate=new["metrics"], changes=changes)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", type=Path, default=EVAL_PATH)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--predictions", type=Path)
    mode.add_argument("--gold", action="store_true", help="score gold answers as a scorer self-test")
    mode.add_argument("--compare-reports", nargs=2, type=Path, metavar=("PREVIOUS", "CANDIDATE"))
    ap.add_argument("--out", type=Path, help="write full results JSON here")
    ap.add_argument("--validate-data", action="store_true")
    args = ap.parse_args()

    eval_rows = read_jsonl(args.eval)
    if args.validate_data:
        train = read_jsonl(ROOT / "datasets" / "rainydive_lens_sft.jsonl")
        rep = validate(train, eval_rows)
        print(f"DATA_VALIDATION ok={rep['ok']} train={rep['train_total']} eval={rep['eval_total']} "
              f"overlap={rep['train_eval_overlap_exact'] + rep['train_eval_overlap_normalized']}")
        if not rep["ok"]:
            print(json.dumps(rep["errors"], ensure_ascii=False, indent=2))
            return 1

    if args.compare_reports:
        if args.out:
            ap.error("Report comparison only prints aggregate results")
        try:
            reports = [json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_keys)
                       for path in args.compare_reports]
            summary = compare_reports(eval_rows, *reports)
        except (OSError, ValueError, KeyError, TypeError, RecursionError):
            ap.error("Invalid reports or different evaluation cases")
        print(json.dumps(summary, sort_keys=True))
        return 0
    if args.gold:
        preds = gold_predictions(eval_rows)
    else:
        translation_ids = {r["id"] for r in eval_rows if r["product"] == "rainylens"}
        preds = load_predictions(args.predictions, translation_ids=translation_ids)

    result = score(eval_rows, preds)
    for k, v in result["metrics"].items():
        print(f"{k}: {v:.4f}" if k != "overall" else f"RAINY_DIVE_LENS_OVERALL: {v:.4f}")
    for name, count in result["diagnostics"].items():
        print(f"Diagnostic {name}: {count}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.gold and result["metrics"]["overall"] < 0.999:
        print("GOLD SELF-TEST FAILED", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
