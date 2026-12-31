"""Non-executing offline adapter for a narrow single-app voice test.

Pass a transcript and raw model reply to preview(). The returned intent is
for comparison with the Rust wire format only. Never route it to a dispatcher.
A transcript cannot prove what was said or grant permission to act.
"""
import unicodedata

from .eval_rainydive_lens import extract_json

# Full phrases only. Substring matching would also accept negated requests.
_TARGETS = {
    "тооны машин нээ": "Calculator",
    "тооны машиныг нээгээрэй": "Calculator",
    "тооны машин нээгээд өг": "Calculator",
    "тэмдэглэлийн дэвтэр нээ": "Notepad",
    "тэмдэглэлийн дэвтрийг нээгээрэй": "Notepad",
    "нотпад нээ": "Notepad",
}
_REPLIES = {
    "Calculator": "Тооны машин нээх хүсэлт танигдлаа.",
    "Notepad": "Тэмдэглэлийн дэвтэр нээх хүсэлт танигдлаа.",
}


def _target(text):
    if not isinstance(text, str) or len(text) > 128:
        return None
    if any(unicodedata.category(c).startswith("C") or c in "\u2028\u2029" for c in text):
        return None
    phrase = " ".join(unicodedata.normalize("NFC", text).lower().split())
    return _TARGETS.get(phrase.removesuffix("."))


def preview(transcript, prediction):
    """Return a dry-run result only if both inputs agree on one target."""
    target = _target(transcript)
    if not target or not isinstance(prediction, str) or len(prediction) > 512:
        return None
    if len(prediction.splitlines()) != 1:
        return None
    # Compare the whole object. Never pick the first acceptable step.
    if extract_json(prediction) != {"action": "open_app", "params": {"app": target}}:
        return None
    return {
        "dry_run": True,
        "intent": {"kind": "open_app", "app": target.lower()},
        "reply_mn": _REPLIES[target],
    }


def preview_audio(samples, *, transcribe, predict, render):
    """Use injected offline models. Only fixed reply text reaches the renderer.

    Input is decoded mono 16 kHz float PCM. The caller provides a local decoder,
    a raw text generator taking chat messages, and a WAV preview renderer.
    """
    import math
    from .whisper_stdio import MAX_SAMPLES, has_variation
    from .build_rainydive_lens_dataset import DIVE_SYSTEM

    if not 0 < len(samples) <= MAX_SAMPLES:
        return None
    if not all(math.isfinite(x) and abs(x) <= 1 for x in samples) or not has_variation(samples):
        return None
    transcript = transcribe(samples)
    if not _target(transcript):
        return None
    prediction = predict([{"role": "system", "content": DIVE_SYSTEM},
                          {"role": "user", "content": transcript}])
    result = preview(transcript, prediction)
    if result is not None:
        render(result["reply_mn"])
    return result
