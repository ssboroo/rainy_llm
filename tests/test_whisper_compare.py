import hashlib
import io
import struct
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import Mock

from scripts.whisper_compare import benchmark, load_cases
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

    def test_corpus_weighted_and_normalized(self):
        rows = [self.clip(16000), self.clip(32000, "b.wav")]
        rows[1]["reference"] = "ё"
        cases = load_cases(self.root, rows, 2)
        result = benchmark(cases, Mock(side_effect=["Хоёр", "е\u0308"]))
        self.assertAlmostEqual(result["wer_percent"], 33.3333)
        self.assertEqual(result["cer_percent"], 37.5)
        self.assertEqual(benchmark(cases, lambda x: "")["wer_percent"], 100)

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
