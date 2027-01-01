"""Offline paired CPU evaluation of whole WAVs, separate from command input.

python -m scripts.whisper_compare BASE PREVIOUS CANDIDATE MANIFEST --count N \
    --previous-train DIR --previous-count P --candidate-train DIR --candidate-count C

Use a reviewed, held-out JSONL manifest beside the clips. Each row supplies
file (basename), pcm_sha256 (raw little-endian PCM16) and reference. Supply
complete, independently verified training snapshots as dedicated directories
of mono 16 kHz PCM16 WAVs. Use the same directory twice for identical splits.
This checks exact PCM matches only. Only aggregate metrics are printed.
"""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import struct
import time
import unicodedata
import wave

from .whisper_audit import split_counts
from .whisper_stdio import RATE, has_variation, load


def normalize(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


def load_cases(root, rows, count):
    """Freeze one identical set in memory before either model runs."""
    if type(count) is not int or count < 1:
        raise ValueError("Invalid evaluation count")
    seen, cases = set(), []
    for row in rows:
        name = row["file"]
        if (len(cases) >= count or not name.lower().endswith(".wav")
                or "/" in name or "\\" in name or ":" in name or (root / name).is_symlink()):
            raise ValueError("Unexpected evaluation file")
        reference = normalize(row["reference"])
        with wave.open(str(root / name), "rb") as stream:
            if (stream.getframerate(), stream.getnchannels(), stream.getsampwidth()) != (RATE, 1, 2):
                raise ValueError("Expected mono 16 kHz PCM16")
            frames = stream.getnframes()
            if not 0 < frames <= 30 * RATE:
                raise ValueError("Outside the single Whisper window")
            pcm = stream.readframes(frames + 1)
            if len(pcm) != frames * 2:
                raise ValueError("Incomplete WAV")
        # The decoder returns immediately on stuck audio. Counting it as
        # speech would distort both error rates and timing. Compare whole
        # samples for equality only, independent of host byte order.
        if not has_variation(memoryview(pcm).cast("h")):
            raise ValueError("Constant PCM in evaluation set")
        digest = hashlib.sha256(pcm).hexdigest()
        if not reference or digest != row["pcm_sha256"] or digest in seen:
            raise ValueError("Missing reference, audio mismatch or duplicate")
        seen.add(digest)
        cases.append((pcm, reference))
    if len(cases) != count:
        raise ValueError("Incomplete evaluation set")
    return tuple(cases)


def distance(ref, hyp):
    previous = list(range(len(hyp) + 1))
    for i, a in enumerate(ref, 1):
        current = [i]
        for j, b in enumerate(hyp, 1):
            current.append(min(previous[j] + 1, current[-1] + 1, previous[j-1] + (a != b)))
        previous = current
    return previous[-1]


def benchmark(cases, decode):
    """Compute utterance-level edit counts with corpus-level denominators."""
    words = chars = word_errors = char_errors = frames = 0
    elapsed = 0.
    for pcm, ref in cases:
        audio = [v / 32768 for v, in struct.iter_unpack("<h", pcm)]
        start = time.perf_counter()
        prediction = decode(audio)
        elapsed += time.perf_counter() - start
        hyp = normalize(prediction)
        frames += len(audio)
        words += len(ref.split())
        chars += len(ref)
        word_errors += distance(ref.split(), hyp.split())
        char_errors += distance(ref, hyp)
    seconds = frames / RATE
    return dict(examples=len(cases), seconds=seconds, decode_rtf=elapsed / seconds,
                wer_percent=round(100 * word_errors / words, 4),
                cer_percent=round(100 * char_errors / chars, 4))


def verify_separation(cases, directory, count):
    """Compare the actual frozen inputs with one adapter's training split."""
    train = split_counts(directory)
    if sum(train.values()) != count:
        raise ValueError("Unexpected training count")
    if any(hashlib.sha256(pcm).digest() in train for pcm, _ in cases):
        raise ValueError("Evaluation audio found in training split")
    return dict(train_files=count, train_duplicates=count - len(train),
                shared_unique_pcm=0)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "previous", "candidate", "manifest"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--count", required=True, type=int)
    labels = ("previous", "candidate")
    for label in labels:
        parser.add_argument(f"--{label}-train", required=True, type=Path)
        parser.add_argument(f"--{label}-count", required=True, type=int)
    args = parser.parse_args(argv)
    if args.previous.samefile(args.candidate):
        parser.error("Expected distinct adapters")
    with args.manifest.open(encoding="utf-8") as source:
        cases = load_cases(args.manifest.parent, (json.loads(line) for line in source), args.count)
    audits = {}
    for label in labels:
        try:
            audits[label] = verify_separation(
                cases, getattr(args, label + "_train"), getattr(args, label + "_count"))
        except (OSError, EOFError, ValueError, wave.Error, struct.error):
            parser.error(f"Invalid {label} training snapshot or evaluation overlap")
    results = {}
    for label in labels:
        decode = load(args.base, getattr(args, label))
        results[label] = benchmark(cases, decode)
        results[label]["pcm_audit"] = audits[label]
        del decode
        gc.collect()
    print(json.dumps(results))


if __name__ == "__main__":
    main()
