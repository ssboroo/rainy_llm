"""Validate short translations before returning them over a line stream."""
import re
import unicodedata
from collections import Counter


# Capture the entire chord, including horizontal spacing and any extra keys.
# Otherwise a changed chord can still match the original as a prefix.
_SHORTCUT = (
    r"(?<![A-Za-z0-9_])(?ai:Ctrl|Control|Alt|Shift|Cmd|Command|Win|Meta|Option|Opt|Fn)"
    r"(?:[ \u00a0]*\+[ \u00a0]*(?a:[A-Za-z0-9]+|[+\-=,./\\`\[\];']))+\+*"
)
# Keep the denominator with the byte unit. A bare capacity and a transfer
# rate have different meanings even when the number and numerator agree.
_DENOMINATOR = r"(?!\w)(?:[ \u00a0]*/\w*)*"
_BYTES = r"(?:(?a:(?:[kmgt]i?)?B)|[КМГТ]Б)" + _DENOMINATOR
# Match a unit with its value so that swapping two units cannot preserve
# the token counts. Keep the original spelling, case and spacing.
_VALUE = (
    r"(?:\{[A-Za-z0-9_.:-]+\}|%(?:\d+\$)?[-+#]*\d*(?:\.\d+)?"
    # Keep the printf length modifier attached to its conversion.
    r"(?a:(?:hh|ll|[hljzt])?[diuox]|l?[cs]|L?[fega]|v)"
    r"|[+−-]?\d+(?:[.,:/]\d+)*)"
    r"(?:[ \u00a0]*(?:(?:кг|км|(?a:kg|km))(?!\w)"
    + "|" + _BYTES
    + r"|(?a:(?:px|pt|dpi|ppi|fps|mm|cm|ms|[kmg]?Hz|[kmg]?Pa|°[CF]?)"
    r"(?![a-z0-9_]))))?"
)
_SHEET_ERROR = re.compile(r"#(?:NULL!|REF!|DIV/0!|N/A\b|VALUE!|NAME\?|NUM!|CALC!|SPILL!)")
# Type names can legitimately trade places in a Mongolian sentence. Check
# their multiplicities separately from ordered channel labels and shortcuts.
_MESH_TYPE = re.compile(
    r"\b(?:ArrayMesh|MeshInstance3D|StaticBody3D|Skeleton3D|SkeletonProfile|PRIMITIVE_TRIANGLES)\b"
)
_TOKEN = re.compile(
    _SHORTCUT + "|" + _SHEET_ERROR.pattern
    + r"|(?-i:\bUV(?:[0-9]+)?\b|\bUV(?=s\b))"
    + r"|(?a-i:\b(?:CSS|JSX|OBJ|UTF-(?:8|(?:16|32)(?:LE|BE)?))\b)"
    + r"|(?a-i:\b(?:SQL|MySQL|InnoDB|SSL)\b)"
    + r"|(?-i:\b(?:Eye of GNOME|GNOME|Nautilus|Metacity|MIME|libgtop|HTTPS?|URL|URI|ID|RSS|OK)\b)"
    + r"|(?-i:\b(?:JPEG|PNG|GIF|WebP|TIFF)\b)"
    + r"|(?-i:\b(?:API|GraphQL|JavaScript|Hoppscotch|Interceptor)\b)"
    + r"|(?-i:\b(?:Penpot|Syncthing|PDF|Kanboard)\b)"
    + r"|(?-i:\b(?:Git|Gitea)\b|'(?:Home|_Sidebar|_Footer)')"
    # Keep the operator and delimiters of paired file formats together.
    + r"|\(\.[a-z][a-z0-9]{0,9} *\+ *\.[a-z][a-z0-9]{0,9}\)"
    # Keep uppercase environment names whole, including their underscores.
    + r"|(?-i:\b[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+\b)"
    + r"|(?-i:\b(?:[KMGT]i?B|[КМГТ]Б))" + _DENOMINATOR
    + r"|(?a:\[(?:mm|cm|[kmg]?Pa)\]|\b(?:[23]D|DXF|SVG|BIM|ASMT|CSV|ASCII)\b)"
    # A key chord takes precedence. Preserve uppercase axis and vector
    # labels in order without matching the English verb "shift" or pronoun I.
    + r"|(?a-i:\b(?:[XYZ]|I,J,K|I,K|SHIFT)\b)"
    + r"|(?-i:\bB-)(?=spline\b|сплайн[а-яёөү]*\b)"
    + r"|(?-i:\b(?:u/v|[uv]))(?=(?:-|\s+)(?:directions?|чиглэл(?:үүд)?)\b)"
    + r"|\((?:=|GROUP BY|ORDER BY|ZIP|TAR\.GZ)\)"
    + "|" + _VALUE
    + r"|(?a:\b(?:F(?:[1-9]|1[0-9]|2[0-4])|Esc|Enter|Del|Delete|Backspace)\b)"
    # Keep zero-based arguments intact. printf widths take precedence.
    r"|%%|%0(?!\d)|%L?(?:n|[1-9][0-9]?)|%"
    r"|(?<!\.)\*?\.[A-Za-z][A-Za-z0-9]{0,9}\b"
    r"|[{}]", re.IGNORECASE
)
_KEY_PREFIX = re.compile(r"\b(?:press|hit|tap|hold)\s+(?:the\s+)?$", re.I)
_KEY_SEQUENCE = re.compile(r"(?:,|\bthen|\bor|\band)\s*$", re.I)
_MODEL_MARKER = re.compile(r"<\s*/?\s*think\b|<\||\|>|```", re.I)


def _source_tokens(text):
    # Enter and Delete can be verbs. A bare Delete menu action is translatable.
    # Normalize the protocol name in "mime type", not the English verb.
    text = re.sub(r"\bmime(?=\s+types?\b)", "MIME", text)
    text = re.sub(r"\bTask Id\b", "Task ID", text)
    last_key_end = None
    for match in _TOKEN.finditer(text):
        if match[0].lower() in {"enter", "delete"}:
            left, right = text[:match.start()].rstrip(), text[match.end():].lstrip()
            sequence = (last_key_end is not None
                        and _KEY_SEQUENCE.fullmatch(text[last_key_end:match.start()].strip())
                        and (not right or re.match(r"(?:to\b|[.,;:!?])", right, re.I)))
            if not (sequence or (not left and not right and match[0].lower() == "enter")
                    or _KEY_PREFIX.search(text, 0, match.start())
                    or re.match(r"key\b", right, re.I)
                    or (left.endswith("(") and right.startswith(")"))
                    or (left.endswith("[") and right.startswith("]"))):
                continue
        if match[0][0].isalpha():
            last_key_end = match.end()
        yield match[0]


def single_line(text):
    return (isinstance(text, str) and bool(text.strip())
            and all(unicodedata.category(ch) not in {"Cc", "Cf", "Cs", "Zl", "Zp"}
                    for ch in text))


def checked_translation(source, answer):
    """Return an empty reply on format errors. This does not assess meaning."""
    if not single_line(source) or not single_line(answer):
        return ""
    # Never display reasoning, chat delimiters or fenced output. Stripping
    # them could silently accept a partial response.
    if _MODEL_MARKER.search(answer):
        return ""
    # A cell containing only an error code needs no translated prose.
    if _SHEET_ERROR.fullmatch(source):
        return source if answer == source else ""
    if not re.search("[А-Яа-яӨөҮүЁё]", answer):
        return ""
    if Counter(_MESH_TYPE.findall(source)) != Counter(_MESH_TYPE.findall(answer)):
        return ""
    # Compare the full product name, without changing the displayed text
    # or interpreting the common noun "gnome" as a product.
    def titles(text):
        return re.sub(r"\bEye of Gnome\b", "Eye of GNOME", text)

    before, after = list(_source_tokens(titles(source))), _TOKEN.findall(titles(answer))
    if Counter(before) != Counter(after):
        return ""

    # Keep shortcut order independent of number placement in the translation.
    def positional(seq):
        return [t for t in seq if t[0] in "+−-" or t[0].isdigit() or (t.startswith("%") and "$" not in t)]

    def labels(seq):
        return [t for t in seq if t[0].isalpha() or t.startswith(("#", "[", "*.", ".", "(", "'"))]

    if positional(before) != positional(after) or labels(before) != labels(after):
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
