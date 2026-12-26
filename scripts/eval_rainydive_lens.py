#!/usr/bin/env python3
"""Score predictions on the RainyDive + Rainy Lens held-out benchmark.

Metrics
-------
RAINY_DIVE_JSON_VALID      share of RainyDive outputs that are valid schema JSON
RAINY_DIVE_ACTION_ACC      share whose action (or step actions) match the expected action
RAINY_DIVE_EXACT_ACC       share whose full JSON (actions + params) matches exactly
RAINY_LENS_PLACEHOLDER_ACC share of Rainy Lens outputs preserving every required token
RAINY_LENS_TRANSLATION     mean chrF (character 3-gram F1) against the reference
RAINY_LENS_EXACT           share of Rainy Lens outputs equal to the reference (normalized)
overall                    mean of JSON_VALID, ACTION_ACC, PLACEHOLDER_ACC, TRANSLATION

Usage
-----
  # Score a predictions file (JSONL with {"id": ..., "prediction": ...}):
  python scripts/eval_rainydive_lens.py --predictions preds.jsonl

  # Self-test: score the gold answers (references) -> should be 1.0 everywhere
  python scripts/eval_rainydive_lens.py --gold

  # Also re-validate the dataset files:
  python scripts/eval_rainydive_lens.py --gold --validate-data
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

THINK_RE = re.compile(r"<think>.*?</think>", re.S)


def clean_output(text: str) -> str:
    text = THINK_RE.sub("", text or "")
    text = text.replace("<think>", "")
    text = text.strip()
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.S)
    if fence:
        text = fence.group(1).strip()
    return text


def extract_json(text: str):
    """Return the first balanced JSON object found in text, or None."""
    text = clean_output(text)
    try:
        return json.loads(text)
    except Exception:  # noqa: BLE001
        pass
    start = text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            c = text[i]
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    in_str = False
                continue
            if c == '"':
                in_str = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:i + 1])
                    except Exception:  # noqa: BLE001
                        break
        start = text.find("{", start + 1)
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
            valid = obj is not None and not validate_dive_json(json.dumps(obj, ensure_ascii=False))
            expected = row["expected"]
            act_ok = valid and action_list(obj) == action_list(expected)
            exact = valid and canon(obj) == canon(expected)
            dive_valid += bool(valid)
            dive_action += bool(act_ok)
            dive_exact += bool(exact)
            item.update({"expected": expected, "json_valid": bool(valid), "action_ok": bool(act_ok),
                         "exact": bool(exact)})
        else:
            lens_total += 1
            out = clean_output(pred_raw)
            req = row.get("required_tokens", [])
            missing = [t for t in req if t not in out]
            if req:
                lens_with_tokens += 1
            ok = not missing
            lens_tokens_ok += ok
            cf = chr_f(out, row["reference"])
            lens_chrf += cf
            ex = normalize(out) == normalize(row["reference"])
            lens_exact += ex
            item.update({"reference": row["reference"], "required_tokens": req, "missing_tokens": missing,
                         "tokens_ok": ok, "chrf": round(cf, 4), "exact": ex})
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
            "details": details}


def load_predictions(path: Path) -> dict:
    preds = {}
    for row in read_jsonl(path):
        pid = row.get("id")
        text = row.get("prediction", row.get("output", row.get("response", "")))
        if pid is not None:
            preds[pid] = text if isinstance(text, str) else json.dumps(text, ensure_ascii=False)
    return preds


def gold_predictions(eval_rows: list) -> dict:
    return {r["id"]: (dumps(r["expected"]) if r["product"] == "rainydive" else r["reference"]) for r in eval_rows}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", type=Path, default=EVAL_PATH)
    ap.add_argument("--predictions", type=Path)
    ap.add_argument("--gold", action="store_true", help="score gold answers as a scorer self-test")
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

    if args.gold:
        preds = gold_predictions(eval_rows)
    elif args.predictions:
        preds = load_predictions(args.predictions)
    else:
        ap.error("pass --predictions FILE or --gold")

    result = score(eval_rows, preds)
    for k, v in result["metrics"].items():
        print(f"{k}: {v:.4f}" if k != "overall" else f"RAINY_DIVE_LENS_OVERALL: {v:.4f}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.gold and result["metrics"]["overall"] < 0.999:
        print("GOLD SELF-TEST FAILED", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
