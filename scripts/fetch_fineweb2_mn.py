"""Stream and filter Halh Mongolian (khk_Cyrl) documents from FineWeb-2 for RAINY LLM."""
import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

from datasets import load_dataset

PII_PATTERNS = {
    "possible_email": re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b"),
    "possible_phone": re.compile(r"(?<!\d)(?:\+976[ -]?)?\d{8}(?!\d)"),
    "possible_secret": re.compile(r"(?:api[_-]?key|password|token)\s*[:=]\s*\S+", re.I),
}
MN_SPECIFIC = set("өүӨҮ")


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    lines = [" ".join(line.split()) for line in text.splitlines()]
    return "\n".join(line for line in lines if line).strip()


def cyrillic_ratio(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    cyr = sum("\u0400" <= c <= "\u052f" for c in letters)
    return cyr / len(letters)


def filter_doc(
    row: dict,
    min_lang_score: float,
    min_chars: int,
    max_chars: int,
    min_cyrillic: float,
    require_mn_chars: bool,
    drop_pii: bool,
) -> tuple[str | None, str | None]:
    score = float(row.get("language_score") or 0.0)
    if score < min_lang_score:
        return None, "low_lang_score"

    text = normalize_text(row.get("text") or "")
    if len(text) < min_chars:
        return None, "too_short"
    if len(text) > max_chars:
        return None, "too_long"

    if cyrillic_ratio(text) < min_cyrillic:
        return None, "low_cyrillic_ratio"

    if require_mn_chars and not any(c in MN_SPECIFIC for c in text):
        return None, "no_mn_specific_letters"

    if drop_pii:
        for name, pattern in PII_PATTERNS.items():
            if pattern.search(text):
                return None, name

    return text, None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, help="Output JSONL path")
    parser.add_argument("--split", default="train", choices=("train", "test"))
    parser.add_argument("--max-docs", type=int, default=50000, help="Target kept documents")
    parser.add_argument("--min-lang-score", type=float, default=0.90)
    parser.add_argument("--min-chars", type=int, default=200)
    parser.add_argument("--max-chars", type=int, default=50000)
    parser.add_argument("--min-cyrillic", type=float, default=0.80)
    parser.add_argument("--allow-no-mn-chars", action="store_true")
    parser.add_argument("--keep-pii", action="store_true")
    args = parser.parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ds = load_dataset(
        "HuggingFaceFW/fineweb-2",
        name="khk_Cyrl",
        split=args.split,
        streaming=True,
    )

    stats = Counter()
    seen_hashes: set[str] = set()

    with out_path.open("w", encoding="utf-8") as out:
        for row in ds:
            stats["scanned"] += 1
            text, reason = filter_doc(
                row=row,
                min_lang_score=args.min_lang_score,
                min_chars=args.min_chars,
                max_chars=args.max_chars,
                min_cyrillic=args.min_cyrillic,
                require_mn_chars=not args.allow_no_mn_chars,
                drop_pii=not args.keep_pii,
            )
            if reason:
                stats[f"dropped:{reason}"] += 1
                continue

            text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if text_hash in seen_hashes:
                stats["dropped:exact_duplicate"] += 1
                continue
            seen_hashes.add(text_hash)

            record = {
                "id": f"fw2-khk-{stats['kept'] + 1:07d}",
                "text": text,
                "url": row.get("url") or "",
                "date": row.get("date") or "",
                "language_score": round(float(row.get("language_score") or 0.0), 4),
                "text_sha256": text_hash,
                "source": "HuggingFaceFW/fineweb-2:khk_Cyrl",
                "license": "ODC-By-1.0",
            }
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            stats["kept"] += 1

            if stats["kept"] >= args.max_docs:
                break

    stats_path = out_path.with_suffix(".stats.json")
    stats_path.write_text(
        json.dumps(dict(stats), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Done: scanned={stats['scanned']}, kept={stats['kept']}, saved={out_path}")


if __name__ == "__main__":
    main()
