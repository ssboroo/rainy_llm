import io
import struct
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from whisper_stdio import check_frontend, check_prompt, serve


class Partial(io.BytesIO):
    def read(self, n):
        return super().read(min(n, 3))


class Protocol(unittest.TestCase):
    def test_flat_pcm_keeps_next_reply_aligned(self):
        quiet = [struct.pack("<I", 16000) + struct.pack("<f", x) * 16000
                 for x in (.125, -.25, 1., -1.)]
        # Keep even very quiet changing audio. This is not a volume threshold.
        audio = struct.pack("<Iff", 2, 0., 1 / 32768)
        output, decode = io.BytesIO(), Mock(return_value="за")
        serve(io.BytesIO(b"".join(quiet) + audio), output, decode)
        word = "за".encode()
        self.assertEqual(output.getvalue(), b"RD01" + bytes(4 * len(quiet))
                         + struct.pack("<I", len(word)) + word)
        decode.assert_called_once_with([0., 1 / 32768])

    def test_prompt_matches_tokenizer(self):
        tokens = {"<|mn|>": 12, "<|transcribe|>": 27}
        tokenizer = SimpleNamespace(convert_tokens_to_ids=tokens.get)
        config = SimpleNamespace(lang_to_id={"<|mn|>": 12}, task_to_id={"transcribe": 27})
        check_prompt(tokenizer, config)
        for mismatch in (SimpleNamespace(), SimpleNamespace(lang_to_id=config.lang_to_id),
                         SimpleNamespace(lang_to_id={"<|mn|>": 13}, task_to_id=config.task_to_id)):
            with self.assertRaises(ValueError):
                check_prompt(tokenizer, mismatch)

    def test_two_requests_with_fragmented_reads(self):
        audio = struct.pack("<Iff", 2, -.5, .25)
        output = io.BytesIO()
        decode = Mock(side_effect=["  Өглөөний\nмэнд  ", "е\u0308с"])
        serve(Partial(audio * 2), output, decode)
        expected = b"RD01"
        for word in ("Өглөөний мэнд", "ёс"):
            data = word.encode()
            expected += struct.pack("<I", len(data)) + data
        self.assertEqual(output.getvalue(), expected)
        self.assertEqual(decode.call_count, 2)
        decode.assert_called_with([-.5, .25])

    def test_bad_frames_never_reach_decoder(self):
        for payload in [b"\x03", struct.pack("<I", 0), struct.pack("<I", 160001),
                        struct.pack("<I", 2), struct.pack("<If", 2, .3),
                        struct.pack("<If", 1, float("nan")), struct.pack("<If", 1, float("inf"))]:
            output, decode = io.BytesIO(), Mock()
            with self.subTest(size=len(payload)), self.assertRaises(ValueError):
                serve(Partial(payload), output, decode)
            self.assertEqual(output.getvalue(), b"RD01")
            decode.assert_not_called()

    def test_silent_limit(self):
        output, decode = io.BytesIO(), Mock()
        serve(io.BytesIO(struct.pack("<I", 160000) + bytes(640000)), output, decode)
        self.assertEqual(output.getvalue(), b"RD01" + bytes(4))
        decode.assert_not_called()

    def test_features_follow_base_config(self):
        for width in (80, 128):
            extractor = SimpleNamespace(sampling_rate=16000, feature_size=width)
            check_frontend(extractor, SimpleNamespace(num_mel_bins=width))
            with self.assertRaises(ValueError):
                check_frontend(extractor, SimpleNamespace(num_mel_bins=208 - width))
            extractor.sampling_rate = 8000
            with self.assertRaises(ValueError):
                check_frontend(extractor, SimpleNamespace(num_mel_bins=width))
