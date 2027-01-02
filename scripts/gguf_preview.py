"""Local CPU inference for isolated previews. Never dispatch a command.

Use with open_preview(path, sha256) as engine, then call engine.dive(text)
or engine.lens(text). Only the Lens translation can go on a line stream.
"""
from contextlib import contextmanager
import re

from .ask_offline import verify_model
from .build_rainydive_lens_dataset import DIVE_SYSTEM, LENS_SYSTEM
from .dive_preview import preview, _target
from .translation_lines import checked_translation, single_line

# Keep the text worker's input exclusions. The broader translation benchmark
# also covers placeholders that the worker deliberately does not accept.
_PROTECTED = re.compile(r"[{}%<>@\\/]|https?:|\$", re.I)
_SUFFIX = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
_LIMIT = 192


class _Preview:
    def __init__(self, model):
        self.model = model
        meta = model.metadata
        template = meta.get("tokenizer.chat_template", "")
        if (meta.get("general.architecture") != "qwen3"
                or not isinstance(template, str) or "enable_thinking" not in template):
            raise ValueError("Unsupported chat format")
        for marker, token in (("<|im_start|>", 151644), ("<|im_end|>", 151645),
                              ("<think>", 151667), ("</think>", 151668)):
            if model.tokenize(marker.encode(), add_bos=False, special=True) != [token]:
                raise ValueError("Unexpected chat token")

    def _reply(self, system, source):
        prompt = (f"<|im_start|>system\n{system}<|im_end|>\n"
                  f"<|im_start|>user\n{source}<|im_end|>\n" + _SUFFIX)
        ids = self.model.tokenize(prompt.encode(), add_bos=False, special=True)
        if len(ids) + _LIMIT > self.model.n_ctx():
            return ""
        response = self.model(ids, max_tokens=_LIMIT, temperature=0.0,
                              repeat_penalty=1.0, stop=["<|im_end|>", "<|endoftext|>"])
        choice, = response["choices"]
        text = choice["text"]
        # A length-limited reply can contain a complete but partial plan.
        if choice["finish_reason"] != "stop" or not single_line(text):
            return ""
        return text

    def dive(self, transcript):
        if not _target(transcript):
            return None
        return preview(transcript, self._reply(DIVE_SYSTEM, transcript))

    def lens(self, source):
        if not single_line(source):
            return ""
        source = source.strip()
        if (not 2 <= len(source) <= 320 or not re.search("[a-zA-Z]", source)
                or _PROTECTED.search(source)):
            return ""
        answer = checked_translation(source, self._reply(LENS_SYSTEM, source))
        if (not re.search("[А-Яа-яӨөҮүЁё]", answer)
                or re.findall(r"\d+", answer) != re.findall(r"\d+", source)):
            return ""
        return answer


@contextmanager
def open_preview(path, sha256, *, threads=1):
    """Verify once and keep one CPU session for sequential local requests."""
    if type(threads) is not int or threads < 1:
        raise ValueError("Invalid thread count")
    verified = verify_model(path, sha256)
    from llama_cpp import Llama

    model = Llama(model_path=str(verified), n_ctx=1536, n_batch=512,
                  n_threads=threads, n_threads_batch=threads,
                  n_gpu_layers=0, seed=42, verbose=False)
    try:
        yield _Preview(model)
    finally:
        model.close()
