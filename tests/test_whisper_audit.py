import io
import json
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import struct
import tempfile
import unittest
import wave

from scripts.whisper_audit import audit_report, audit_splits, main, pcm_digest


def report(*pairs, total=8):
    return {"held_out_examples": total, "samples": [
        {"reference": ref, "prediction": hyp} for ref, hyp in pairs
    ]}


class DigitAudit(unittest.TestCase):
    def test_partial_report_and_order(self):
        result = audit_report(report(
            ("А7 Б9", "А9 Б7"), ("03 03", "03"), ("67", "68"),
            ("5-р", "5 р"), ("хоёр", "2"), ("3", "гурав"), ("4", ""),
        ))
        self.assertEqual(result, dict(held_out_examples=8, pairs_checked=7,
                                      references_with_digits=6, digit_runs_differ=3,
                                      all_digits_absent=2, digits_only_in_prediction=1))

    def test_invalid_coverage_or_missing_fields(self):
        for bad in (report(), report(("а", "б"), total=0),
                    report(("а", "б"), total=True), report((" ", "")),
                    report(("а", None)), {"held_out_examples": 1, "samples": [{}]}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                audit_report(bad)


def write_wav(path, value, rate=16000):
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        stream.writeframes(struct.pack("<h", value) * 17000)


class AudioAudit(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.train, self.test = root / "train", root / "test"
        self.train.mkdir()
        self.test.mkdir()
        self.report = root / "eval.json"
        self.report.write_text(json.dumps(report(("private text", ""), total=2)),
                               encoding="utf-8")

    def test_pcm_overlap_independent_of_filename_and_header(self):
        write_wav(self.train / "a.wav", 17)
        write_wav(self.train / "b.wav", 17)
        write_wav(self.test / "c.wav", 17)
        other = self.test / "d.WAV"
        write_wav(other, 17)
        data = other.read_bytes()
        junk = b"JUNK" + struct.pack("<I", 4) + b"abcd"
        other.write_bytes(b"RIFF" + struct.pack("<I", len(data) - 8 + len(junk))
                          + data[8:12] + junk + data[12:])
        self.assertEqual(audit_splits(self.train, self.test, 2, 2),
                         dict(train_files=2, test_files=2, train_duplicates=1,
                              test_duplicates=1, shared_unique_pcm=1, test_files_in_train=2))
        with redirect_stdout(io.StringIO()) as out:
            self.assertEqual(main([str(self.report), "--train", str(self.train),
                                   "--test", str(self.test), "--train-count", "2"]), 1)
        self.assertNotIn("private", out.getvalue())
        self.assertNotIn(str(self.train), out.getvalue())

    def test_distinct_and_incomplete(self):
        write_wav(self.train / "a.wav", 13)
        with self.assertRaises(ValueError):
            audit_splits(self.train, self.test, 1, 1)
        write_wav(self.test / "a.wav", 14)
        with self.assertRaises(ValueError):
            audit_splits(self.train, self.test, 1, 2)
        with self.assertRaises(ValueError):
            audit_splits(self.train, self.test, 2, 1)
        self.assertEqual(audit_splits(self.train, self.test, 1, 1)["shared_unique_pcm"], 0)

    def test_wrong_rate_and_truncation(self):
        path = self.train / "a.wav"
        write_wav(path, 8, 8000)
        with self.assertRaises(ValueError):
            pcm_digest(path)
        write_wav(path, 9)
        path.write_bytes(path.read_bytes()[:-2])
        with self.assertRaises(ValueError):
            pcm_digest(path)

    def test_no_splits_is_unknown(self):
        with redirect_stdout(io.StringIO()) as out:
            self.assertEqual(main([str(self.report)]), 0)
        self.assertIsNone(json.loads(out.getvalue())["pcm_audit"])
        with redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
            main([str(self.report), "--test", str(self.test)])
        self.assertNotIn(str(self.test), err.getvalue())
