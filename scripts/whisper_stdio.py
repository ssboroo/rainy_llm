"""Offline CPU transcription over RD01. Supply local base and adapter directories.

The client sends a little-endian uint32 sample count and mono 16 kHz float32
PCM in [-1, 1]. Replies carry a byte count followed by UTF-8 text. No commands are run.
"""
import argparse
import math
import os
from pathlib import Path
import struct
import sys
import unicodedata

RATE = 16000
MAX_SAMPLES = RATE * 10
UINT = struct.Struct("<I")


def read_exact(stream, size):
    data = bytearray()
    while len(data) < size:
        chunk = stream.read(size - len(data))
        if not chunk:
            if not data:
                return None
            raise ValueError("Truncated frame")
        data.extend(chunk)
    return data


def has_variation(samples):
    """Reject silent and stuck PCM without imposing a loudness threshold."""
    return len(samples) > 1 and any(value != samples[0] for value in samples)


def serve(stream, output, transcribe):
    output.write(b"RD01")
    output.flush()
    while True:
        header = read_exact(stream, UINT.size)
        if header is None:
            return
        count, = UINT.unpack(header)
        if not 0 < count <= MAX_SAMPLES:
            raise ValueError("Invalid sample count")
        payload = read_exact(stream, 4 * count)
        if payload is None:
            raise ValueError("Missing PCM")
        samples = memoryview(payload)
        audio = [v for v, in struct.iter_unpack("<f", samples)]
        if not all(math.isfinite(v) and abs(v) <= 1 for v in audio):
            raise ValueError("Invalid normalized PCM")
        # A stuck input still needs an empty response frame.
        text = transcribe(audio) if has_variation(audio) else ""
        # Match the single-phrase preview before folding spaces. A rejected
        # transcript still consumes exactly one response on the wire.
        if any(unicodedata.category(c).startswith("C") or c in "\u2028\u2029" for c in text):
            text = ""
        result = " ".join(unicodedata.normalize("NFC", text).split()).encode("utf-8")
        output.write(UINT.pack(len(result)) + result)
        output.flush()


def check_frontend(extractor, config):
    if extractor.sampling_rate != RATE or extractor.feature_size != config.num_mel_bins:
        raise ValueError("Incompatible feature extractor")


def check_prompt(tokenizer, generation):
    """Check the full multilingual transcription prefix before serving audio."""
    language = (getattr(generation, "lang_to_id", None) or {}).get("<|mn|>")
    task = (getattr(generation, "task_to_id", None) or {}).get("transcribe")
    prefix = (
        ("<|startoftranscript|>", getattr(generation, "decoder_start_token_id", None)),
        ("<|mn|>", language),
        ("<|transcribe|>", task),
        ("<|notimestamps|>", getattr(generation, "no_timestamps_token_id", None)),
    )
    seen = set()
    for token, value in prefix:
        actual = tokenizer.convert_tokens_to_ids(token)
        if (type(value) is not int or value < 0 or value in seen
                or type(actual) is not int or actual != value):
            raise ValueError("Incompatible transcription prompt")
        seen.add(value)


def load(base, adapter):
    if not base.is_dir() or not adapter.is_dir():
        raise ValueError("Local model directories required")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from peft import PeftModel
    import torch
    from transformers import WhisperConfig, WhisperForConditionalGeneration, WhisperProcessor

    config = WhisperConfig.from_pretrained(str(base), local_files_only=True)
    processor = WhisperProcessor.from_pretrained(str(adapter), local_files_only=True)
    check_frontend(processor.feature_extractor, config)
    model = WhisperForConditionalGeneration.from_pretrained(
        str(base), local_files_only=True, torch_dtype=torch.float32, use_safetensors=True
    )
    if not (adapter / "adapter_model.safetensors").is_file():
        raise ValueError("Expected local safetensors adapter")
    model = PeftModel.from_pretrained(model, str(adapter), local_files_only=True)
    model = model.merge_and_unload(safe_merge=True).cpu().eval()
    check_prompt(processor.tokenizer, model.generation_config)
    model.generation_config.forced_decoder_ids = None

    def decode(audio):
        if not has_variation(audio):
            return ""
        with torch.inference_mode():
            batch = processor.feature_extractor(
                audio, sampling_rate=RATE, return_tensors="pt", return_attention_mask=True
            )
            tokens = model.generate(input_features=batch.input_features.to(dtype=model.dtype),
                                    attention_mask=batch.attention_mask, language="mongolian",
                                    task="transcribe", max_new_tokens=225)
            return processor.batch_decode(tokens, skip_special_tokens=True)[0]

    return decode


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("adapter", type=Path)
    args = parser.parse_args()
    # Keep third-party progress messages out of the binary response stream.
    from contextlib import redirect_stdout
    binary = sys.stdout.buffer
    with redirect_stdout(sys.stderr):
        serve(sys.stdin.buffer, binary, load(args.base, args.adapter))
