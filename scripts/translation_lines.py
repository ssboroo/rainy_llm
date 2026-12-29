"""Validate short translations before returning them over a line stream."""
import re
import unicodedata
from collections import Counter


# Capture the entire chord, including horizontal spacing and any extra keys.
# Otherwise a changed chord can still match the original as a prefix.
_SHORTCUT = (
    r"(?<![A-Za-z0-9_])(?ai:Ctrl|Control|Alt|Shift|Cmd|Command|Win|Meta|Option)"
    r"(?:[ \u00a0]*\+[ \u00a0]*(?a:[A-Za-z0-9]+|[+\-]))+\+*"
)
_TOKEN = re.compile(
    _SHORTCUT + r"|\{[A-Za-z0-9_.:-]+\}"
    r"|%(?:\d+\$)?[-+#]*\d*(?:\.\d+)?[diufgesxX]|%%|%"
    r"|[+−-]?\d+(?:[.,:/]\d+)*"
    r"|(?<!\.)\.[A-Za-z][A-Za-z0-9]{0,9}\b"
    r"|[{}]", re.IGNORECASE
)


def single_line(text):
    return (isinstance(text, str) and bool(text.strip())
            and all(unicodedata.category(ch) not in {"Cc", "Cf", "Cs", "Zl", "Zp"}
                    for ch in text))


def checked_translation(source, answer):
    """Return an empty reply on format errors. This does not assess meaning."""
    if not single_line(source) or not single_line(answer):
        return ""
    if not re.search("[А-Яа-яӨөҮүЁё]", answer):
        return ""
    before, after = _TOKEN.findall(source), _TOKEN.findall(answer)
    if Counter(before) != Counter(after):
        return ""

    # Keep shortcut order independent of number placement in the translation.
    def positional(seq):
        return [t for t in seq if t[0] in "+−-" or t[0].isdigit() or (t.startswith("%") and "$" not in t)]

    def shortcuts(seq):
        return [t for t in seq if t[0].isalpha() and "+" in t]

    if positional(before) != positional(after) or shortcuts(before) != shortcuts(after):
        return ""
    return answer.strip()


def serve_lines(reader, writer, translate, *, input_bytes, output_bytes):
    """One UTF-8 line in, one UTF-8 line out. Never log the source or reply."""
    for line in reader:
        source = line.removesuffix("\n").removesuffix("\r")
        reply = ""
        try:
            if single_line(source) and len(source.encode("utf-8")) <= input_bytes:
                candidate = checked_translation(source, translate(source))
                if len(candidate.encode("utf-8")) <= output_bytes:
                    reply = candidate
        except Exception:
            # Preserve request/reply alignment after a failed prediction.
            reply = ""
        writer.write(reply + "\n")
        writer.flush()
