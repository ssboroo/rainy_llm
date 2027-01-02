import hashlib
import io
import json
import struct
import tempfile
import unittest
import wave
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from scripts.whisper_compare import benchmark, load_cases, main, verify_separation
from scripts.whisper_stdio import serve


class Comparison(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def clip(self, n, name="a.wav", rate=16000):
        pcm = struct.pack("<hh", -32768, 32767) * (n // 2)
        with wave.open(str(self.root / name), "wb") as w:
            w.setparams((1, 2, rate, 0, "NONE", ""))
            w.writeframes(pcm)
        return dict(file=name, pcm_sha256=hashlib.sha256(pcm).hexdigest(), reference="Хоёр үг")

    def test_edge_padding_cannot_hide_reused_pcm(self):
        train = self.root / "train"
        train.mkdir()

        def write(path, audio):
            with wave.open(str(path), "wb") as stream:
                stream.setparams((1, 2, 16000, 0, "NONE", ""))
                stream.writeframes(audio)
            return dict(file=path.name, pcm_sha256=hashlib.sha256(audio).hexdigest(),
                        reference="Жишээ")

        # Both ends contain one zero byte inside a nonzero PCM16 sample.
        silence = b"\0\0" * 17000
        signal = struct.pack("<hh", 256, -1) + silence + struct.pack("<h", 1)
        padded = silence + signal + silence
        plain = write(self.root / "a.wav", signal)
        extra = write(self.root / "b.wav", padded)
        cases = load_cases(self.root, [extra], 1)
        self.assertEqual(cases[0][0], padded)
        with self.assertRaises(ValueError):
            load_cases(self.root, [dict(extra, pcm_sha256=plain["pcm_sha256"])], 1)
        with self.assertRaises(ValueError):
            load_cases(self.root, [plain, extra], 2)
        write(train / "c.wav", signal)
        with self.assertRaises(ValueError):
            verify_separation(cases, train, 1)
        write(train / "c.wav", padded)
        with self.assertRaises(ValueError):
            verify_separation(load_cases(self.root, [plain], 1), train, 1)
        write(train / "c.wav", signal[:4] + signal[6:])
        self.assertEqual(verify_separation(cases, train, 1)["shared_unique_pcm"], 0)

    def test_complete_long_clip_without_raising_command_limit(self):
        n = 12 * 16000
        cases = load_cases(self.root, [self.clip(n)], 1)
        decode = Mock(return_value=" Хоёр  үг ")
        result = benchmark(cases, decode)
        audio, = decode.call_args.args
        self.assertEqual((len(audio), audio[0], audio[-1]), (n, -1., 32767/32768))
        self.assertEqual(result["seconds"], 12)
        self.assertEqual(result["wer_percent"], 0)
        self.assertNotIn("Хоёр", str(result))
        with self.assertRaises(ValueError):
            serve(io.BytesIO(struct.pack("<I", n)), io.BytesIO(), decode)
        decode.assert_called_once()

    def test_equal_edit_rates_can_hide_a_new_preview_target(self):
        row = dict(self.clip(16000), reference="Нотпад бүү нээ")
        cases = load_cases(self.root, [row], 1)
        opened = benchmark(cases, lambda _: "Нотпад нээ")
        blocked = benchmark(cases, lambda _: "Нотпад бүү")
        for metric in ("wer_percent", "cer_percent"):
            self.assertEqual(opened[metric], blocked[metric])
        for report, count in ((opened, 1), (blocked, 0)):
            self.assertEqual(report["preview_gate"]["unexpected_target"], count)
            self.assertEqual(report["preview_gate"]["prohibition_markers"], 1)
            self.assertEqual(report["preview_gate"]["marker_to_target"], count)
            self.assertNotIn("Нотпад", json.dumps(report, ensure_ascii=False))

    def test_manifest_keeps_raw_reference_until_after_gate(self):
        row = self.clip(16000)
        for sep in ("\n", "\t", "\u2028", "\u2029", " " * 128):
            with self.subTest(sep=sep):
                raw = "Нотпад" + sep + "нээ"
                cases = load_cases(self.root, [dict(row, reference=raw)], 1)
                score = benchmark(cases, lambda _: "Нотпад нээ")
                self.assertEqual(score["preview_gate"]["reference_targets"], 0)
                self.assertEqual(score["preview_gate"]["unexpected_target"], 1)
                self.assertEqual(score["wer_percent"], 0)
                self.assertEqual(score["cer_percent"], 0)
                same = benchmark(cases, lambda _: raw)
                self.assertEqual(same["preview_gate"]["missed_target"], 0)
                self.assertEqual(same["preview_gate"]["unexpected_target"], 0)

    def test_cancellation_markers_are_whole_words(self):
        pcm = struct.pack("<hh", 0, 1) * 8000
        references = ["Нотпад нээх хэрэггүй.", "Болиорой!", "БОЛЬ", "Больсон", "Хэрэггүйгээр"]
        score = benchmark([(pcm, text) for text in references], lambda _: "Нотпад нээ")
        self.assertEqual(score["preview_gate"]["prohibition_markers"], 3)
        self.assertEqual(score["preview_gate"]["marker_to_target"], 3)

    def test_gate_uses_raw_prediction_and_short_audio_only(self):
        short = b"\x01\x00\x00\x00" * 80000
        cases = [(short, "Нотпад нээ"), (short, "Тооны машин нээ"),
                 (short, "Тэмдэглэлийн дэвтэр нээ"), (short, "БИТГИЙ нээ!"),
                 (short, "Баярлалаа"), (short + b"\0\0", "Бүү нээ")]
        decode = Mock(side_effect=["Тооны машин нээ", "Тооны машин\nнээ",
                                   "Нотпад нээ.", "Тооны машин нээ",
                                   "Нотпад нээ", "Тооны машин нээ"])
        result = benchmark(cases, decode)
        self.assertEqual(result["examples"], 6)
        self.assertEqual(decode.call_count, 6)
        self.assertEqual(result["preview_gate"], {
            "eligible_length": 5, "reference_targets": 3, "missed_target": 1,
            "changed_target": 1, "unexpected_target": 2,
            "prohibition_markers": 1, "marker_to_target": 1,
        })

    def test_constant_audio_invalidates_entire_comparison(self):
        valid = self.clip(16000)
        for level in (0, 1, -1, 1234, -32768, 32767):
            pcm = struct.pack("<h", level) * 16000
            with wave.open(str(self.root / "flat.wav"), "wb") as stream:
                stream.setparams((1, 2, 16000, 0, "NONE", ""))
                stream.writeframes(pcm)
            row = dict(file="flat.wav", pcm_sha256=hashlib.sha256(pcm).hexdigest(),
                       reference="Тест")
            with self.subTest(level=level), self.assertRaises(ValueError):
                load_cases(self.root, [valid, row], 2)

    def test_quiet_changing_samples_do_not_trigger_flat_check(self):
        pcm = struct.pack("<hh", 0, 1) * 8000
        with wave.open(str(self.root / "quiet.wav"), "wb") as stream:
            stream.setparams((1, 2, 16000, 0, "NONE", ""))
            stream.writeframes(pcm)
        row = dict(file="quiet.wav", pcm_sha256=hashlib.sha256(pcm).hexdigest(),
                   reference="Тест")
        self.assertEqual(load_cases(self.root, [row], 1), ((pcm, "Тест"),))

    def test_corpus_weighted_and_normalized(self):
        rows = [self.clip(16000), self.clip(32000, "b.wav")]
        rows[1]["reference"] = "ё"
        cases = load_cases(self.root, rows, 2)
        result = benchmark(cases, Mock(side_effect=["Хоёр", "е\u0308"]))
        self.assertAlmostEqual(result["wer_percent"], 33.3333)
        self.assertEqual(result["cer_percent"], 37.5)
        self.assertEqual(benchmark(cases, lambda x: "")["wer_percent"], 100)

    def comparison_args(self):
        for name in ("old", "new", "first", "second"):
            (self.root / name).mkdir()
        manifest = self.root / "cases.jsonl"
        manifest.write_text(json.dumps(self.clip(16000)), encoding="utf-8")
        self.clip(8000, "first/one.wav")
        self.clip(9000, "second/two.wav")
        return [str(self.root), str(self.root / "old"), str(self.root / "new"),
                str(manifest), "--count", "1",
                "--previous-train", str(self.root / "first"), "--previous-count", "1",
                "--candidate-train", str(self.root / "second"), "--candidate-count", "1"]

    @patch("scripts.whisper_compare.load")
    def test_both_splits_checked_before_loading_either_adapter(self, load):
        args = self.comparison_args()
        for split in ("first", "second"):
            path, = (self.root / split).iterdir()
            original = path.read_bytes()
            path.write_bytes((self.root / "a.wav").read_bytes())
            with self.subTest(split=split), redirect_stderr(io.StringIO()) as err, \
                    redirect_stdout(io.StringIO()) as out, self.assertRaises(SystemExit):
                main(args)
            self.assertEqual(out.getvalue(), "")
            self.assertNotIn(str(self.root), err.getvalue())
            path.write_bytes(original)
        for bad in (args[:-4], args[:-1] + ["2"]):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(bad)
        load.assert_not_called()

    @patch("scripts.whisper_compare.load")
    def test_verified_splits_print_only_aggregates(self, load):
        args = self.comparison_args()
        load.return_value = lambda audio: "Хоёр үг"
        with redirect_stdout(io.StringIO()) as out:
            main(args)
        self.assertEqual(load.call_count, 2)
        self.assertNotIn(str(self.root), out.getvalue())
        for label in ("previous", "candidate"):
            result = json.loads(out.getvalue())[label]
            self.assertEqual(result["pcm_audit"], dict(
                train_files=1, train_duplicates=0, shared_unique_pcm=0))
            self.assertEqual(result["wer_percent"], 0)

    def test_reject_mismatched_duplicate_or_truncated_inputs(self):
        row = self.clip(16000)
        for other in (dict(row, pcm_sha256="0"*64), dict(row, reference=" "),
                      dict(row, file="../a.wav"), self.clip(20000, "b.wav", 8000),
                      self.clip(480002, "c.wav")):
            with self.assertRaises(ValueError):
                load_cases(self.root, [other], 1)
        for rows in ([row], [row, self.clip(16000, "copy.wav")]):
            with self.assertRaises(ValueError):
                load_cases(self.root, rows, 2)
        path = self.root / row["file"]
        path.write_bytes(path.read_bytes()[:-2])
        with self.assertRaises(ValueError):
            load_cases(self.root, [row], 1)
