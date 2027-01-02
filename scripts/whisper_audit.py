"""Offline checks for saved evaluation samples and optional PCM split snapshots.

Usage: python scripts/whisper_audit.py report.json [--train DIR --test DIR --train-count N]
Use dedicated flat directories of mono 16 kHz PCM16 WAVs, one per example.
PCM comparisons ignore exact zero frames at the edges. They do not
detect other near duplicates or shared speakers.
Digit runs are a review signal, not a test of numerical equivalence.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import struct
import wave


def audit_report(report):
    """Count digit differences only on the pairs actually supplied."""
    if not isinstance(report, dict):
        raise ValueError("Expected a report")
    total = report.get("held_out_examples")
    rows = report.get("samples")
    if type(total) is not int or not isinstance(rows, list) or not 0 < len(rows) <= total:
        raise ValueError("Invalid sample coverage")
    with_digits = changed = missing = added = 0
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Expected a sample")
        ref, hyp = row.get("reference"), row.get("prediction")
        if not isinstance(ref, str) or not ref.strip() or not isinstance(hyp, str):
            raise ValueError("Invalid transcript pair")
        expected = re.findall(r"\d+", ref)
        actual = re.findall(r"\d+", hyp)
        if expected:
            with_digits += 1
            if not actual:
                missing += 1
            elif expected != actual:
                changed += 1
        elif actual:
            added += 1
    return dict(held_out_examples=total, pairs_checked=len(rows),
                references_with_digits=with_digits, digit_runs_differ=changed,
                all_digits_absent=missing, digits_only_in_prediction=added)


def split_digest(blocks):
    """Hash PCM16 without digital edge padding, keeping internal pauses."""
    running = hashlib.sha256()
    last_signal = None
    for block in blocks:
        if len(block) % 2:
            raise ValueError("Incomplete PCM frame")
        if last_signal is None:
            leading = len(block) - len(block.lstrip(b"\0"))
            block = block[leading - leading % 2:]
        # Round outward to retain both bytes of each nonzero sample.
        end = len(block.rstrip(b"\0"))
        end += end % 2
        if end:
            running.update(block[:end])
            last_signal = running.copy()
        # A later nonzero block turns these frames into an internal pause.
        running.update(block[end:])
    return (last_signal or running).digest()


def _pcm_blocks(path):
    with wave.open(str(path), "rb") as audio:
        if (audio.getnchannels(), audio.getframerate(), audio.getsampwidth()) != (1, 16000, 2):
            raise ValueError("Unsupported WAV format")
        remaining = audio.getnframes()
        if not remaining:
            raise ValueError("Empty WAV")
        while remaining:
            frames = min(remaining, 16384)
            block = audio.readframes(frames)
            if len(block) != frames * 2:
                raise ValueError("Truncated WAV")
            yield block
            remaining -= frames
        if audio.readframes(1):
            raise ValueError("Incomplete PCM frame")


def pcm_digest(path):
    return split_digest(_pcm_blocks(path))


def split_counts(directory):
    counts = Counter()
    for path in directory.iterdir():
        if path.is_symlink() or not path.is_file() or path.suffix.lower() != ".wav":
            raise ValueError("Expected a dedicated WAV directory")
        counts[pcm_digest(path)] += 1
    if not counts:
        raise ValueError("Empty split")
    return counts


def audit_splits(train_dir, test_dir, expected_train, expected_test):
    train, test = split_counts(train_dir), split_counts(test_dir)
    if sum(train.values()) != expected_train or sum(test.values()) != expected_test:
        raise ValueError("Unexpected split size")
    return dict(train_files=sum(train.values()), test_files=sum(test.values()),
                train_duplicates=sum(train.values()) - len(train),
                test_duplicates=sum(test.values()) - len(test),
                shared_unique_pcm=len(train.keys() & test.keys()),
                test_files_in_train=sum(test[key] for key in test if key in train))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--train", type=Path)
    parser.add_argument("--test", type=Path)
    parser.add_argument("--train-count", type=int)
    args = parser.parse_args(argv)
    if sum(x is not None for x in (args.train, args.test, args.train_count)) not in (0, 3):
        parser.error("Supply both split directories and the training count together")
    try:
        result = audit_report(json.loads(args.report.read_text(encoding="utf-8")))
        splits = None
        if args.train:
            splits = audit_splits(args.train, args.test, args.train_count, result["held_out_examples"])
        result["pcm_audit"] = splits
    except (OSError, ValueError, EOFError, wave.Error, struct.error):
        parser.error("Invalid report or incomplete PCM inputs")
    print(json.dumps(result, sort_keys=True))
    return 1 if splits and splits["shared_unique_pcm"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
