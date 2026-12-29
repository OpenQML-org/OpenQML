"""Frontend-independent source limits and comment handling."""

import re

from ..errors import conversion_error
from ..ir._serialization import register_bit_budget, resolve_serialization_limit
from ..ir._traversal import run_frames
from ..ir.core import integer

_DECIMAL = r"[0-9](?:_?[0-9])*"
_UNSIGNED_LITERAL = (
    rf"(?:0[xX][0-9a-fA-F](?:_?[0-9a-fA-F])*|0[bB][01](?:_?[01])*|"
    rf'0[oO][0-7](?:_?[0-7])*|"[01](?:_?[01])*"|{_DECIMAL})'
)
_STRING = r"""(?:"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')"""
_MAX_INTEGER_LITERAL_CHARS = 4096
_QASM_KEYWORDS = frozenset(
    "OPENQASM include qreg creg opaque qubit bit input output float int uint angle bool "
    "complex const gate def extern defcalgrammar defcal cal if else for in while switch "
    "case default break continue return end let measure reset barrier gphase delay "
    "duration durationof stretch array readonly mutable ctrl negctrl inv pow "
    "box pragma im pi tau euler void true false".split()
)


def decimal_integer(text, location=None):
    if len(text) > _MAX_INTEGER_LITERAL_CHARS:
        raise conversion_error("EXPRESSION_LIMIT", "Decimal literal is too long.", location)
    try:
        return int(text)
    except ValueError as exc:
        raise conversion_error("EXPRESSION_LIMIT", "Invalid decimal literal.", location) from exc


def unsigned_literal(text, location=None):
    if len(text) > _MAX_INTEGER_LITERAL_CHARS:
        raise conversion_error("EXPRESSION_LIMIT", "Integer literal is too long.", location)
    try:
        if text.startswith('"'):
            if len(text) < 3 or not text.endswith('"'):
                raise ValueError("invalid bitstring literal")
            return int(text[1:-1], 2)
        if text[:2].lower() in {"0x", "0o", "0b"}:
            return int(text, 0)
    except ValueError as exc:
        raise conversion_error("EXPRESSION_LIMIT", "Invalid integer literal.", location) from exc
    return decimal_integer(text, location)


_CLEAN_SCAN_RE = re.compile(r"""//[^\n]*|/\*|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|["']""")


def clean_source(text, max_source_bytes=None):
    max_source_bytes = (
        resolve_serialization_limit()
        if max_source_bytes is None
        else integer(max_source_bytes, "max_source_bytes", 1)
    )
    if not isinstance(text, str):
        raise conversion_error("SOURCE_TYPE", "OpenQASM source must be a string.")
    if len(text) > max_source_bytes:
        raise conversion_error("SOURCE_LIMIT", "OpenQASM source exceeds the configured byte limit.")
    if not text.isascii():
        try:
            size = len(text.encode("utf-8"))
        except UnicodeError as exc:
            raise conversion_error(
                "SOURCE_ENCODING", "OpenQASM source must be valid UTF-8."
            ) from exc
        if size > max_source_bytes:
            raise conversion_error(
                "SOURCE_LIMIT", "OpenQASM source exceeds the configured byte limit."
            )
    if "//" not in text and "/*" not in text and '"' not in text and "'" not in text:
        return text
    # Remove comments without changing strings, line numbers or character offsets.
    output, pos = [], 0
    for match in _CLEAN_SCAN_RE.finditer(text):
        start, end = match.span()
        if start < pos:
            continue
        if start > pos:
            output.append(text[pos:start])
        token = match.group(0)
        if token.startswith("//"):
            output.append(" " * (end - start))
            pos = end
        elif token == "/*":
            close = text.find("*/", end)
            if close < 0:
                raise conversion_error("SYNTAX", "Unterminated block comment.")
            close += 2
            block = text[start:close]
            output.append("\n".join(" " * len(part) for part in block.split("\n")))
            pos = close
        elif len(token) == 1:
            raise conversion_error("SYNTAX", "Unterminated source string.")
        else:
            output.append(token)
            pos = end
    if pos < len(text):
        output.append(text[pos:])
    return "".join(output)


def validate_header(text, version=None):
    header = re.match(r"\s*OPENQASM\s+(2(?:\.0)?|3(?:\.[01])?)\s*;", text)
    if not header:
        raise conversion_error("QASM_VERSION", "Expected an OpenQASM 2.0 or 3.0 header.")
    actual = int(header.group(1)[0])
    if version is not None and (type(version) is not int or version != actual):
        raise conversion_error(
            "QASM_VERSION", "Source header differs from requested source format."
        )
    return actual


def check_literal_registers(text, max_register_bits):
    """Reject oversized literal declarations before an SDK constructs their storage.

    SDK-resolved constant/expression sizes also receive a post-parse width check.
    SDK parsing runs within the caller's separate process-memory budget.
    """
    max_register_bits = register_bit_budget(max_register_bits)
    code = re.sub(_STRING, '""', text)
    declarations = re.finditer(
        rf"\b(?:qreg|creg)\s+[^\W\d]\w*\s*\[\s*({_DECIMAL})\s*\]"
        rf"|\b(?:qubit|bit)\s*(?:\[\s*({_DECIMAL})\s*\])?\s+[^\W\d]\w*",
        code,
    )
    total = 0
    for declaration in declarations:
        total += decimal_integer(declaration[1] or declaration[2] or "1")
        if total > max_register_bits:
            raise conversion_error("REGISTER_LIMIT", "Register size exceeds the configured limit.")
    return max_register_bits


def expand_includes(text, include_paths, version, max_source_bytes, max_include_depth):
    """Inline custom files from explicit roots with cumulative read/expansion limits."""
    from pathlib import Path

    if max_include_depth is not None:
        integer(max_include_depth, "max_include_depth")
    if isinstance(include_paths, (str, bytes)):
        raise conversion_error("INCLUDE_PATH", "include_paths must be a sequence of directories.")
    try:
        roots = tuple(Path(p).resolve(strict=True) for p in include_paths)
    except (TypeError, OSError, ValueError, RuntimeError) as exc:
        raise conversion_error(
            "INCLUDE_PATH", "Include roots must be existing directories."
        ) from exc
    if any(not p.is_dir() for p in roots):
        raise conversion_error("INCLUDE_PATH", "Include roots must be directories.")
    remaining = max_source_bytes - len(text.encode("utf-8"))
    if remaining < 0:
        raise conversion_error("SOURCE_LIMIT", "OpenQASM source exceeds the configured byte limit.")
    directive = re.compile(rf"\binclude\b(?:\s*({_STRING})\s*;)?|{_STRING}")
    standard = "qelib1.inc" if version == 2 else "stdgates.inc"

    def expand(code, parent, stack):
        nonlocal remaining
        pieces, end = [], 0
        for match in directive.finditer(code):
            quoted_path = match[1]
            if quoted_path is None:
                if match.group()[0] not in {'"', "'"}:
                    raise conversion_error("SYNTAX", "Malformed include directive.")
                continue
            filename = quoted_path[1:-1]
            if filename == standard:
                continue
            if not roots:
                raise conversion_error(
                    "INCLUDE_PATH", "Custom includes require explicit include_paths."
                )
            if max_include_depth is not None and len(stack) >= max_include_depth:
                raise conversion_error(
                    "INCLUDE_DEPTH_LIMIT", "Custom include nesting exceeds max_include_depth."
                )
            target = Path(filename)
            searches = ((parent,) if parent is not None else ()) + roots
            candidates = (target,) if target.is_absolute() else tuple(p / target for p in searches)
            resolved = None
            for candidate in candidates:
                try:
                    candidate = candidate.resolve()
                except (OSError, ValueError, RuntimeError):
                    continue
                if any(candidate.is_relative_to(root) for root in roots) and candidate.is_file():
                    resolved = candidate
                    break
            if resolved is None:
                raise conversion_error(
                    "INCLUDE_PATH", "Include file is missing or outside the explicit roots."
                )
            if resolved in stack:
                raise conversion_error("INCLUDE_CYCLE", "Custom include files contain a cycle.")
            try:
                with resolved.open("rb") as stream:
                    payload = stream.read(remaining + 1)
            except OSError as exc:
                raise conversion_error(
                    "INCLUDE_PATH", "Cannot read the requested include file."
                ) from exc
            if len(payload) > remaining:
                raise conversion_error(
                    "SOURCE_LIMIT", "Source and included files exceed max_source_bytes."
                )
            remaining -= len(payload) + 2
            if remaining < 0:
                raise conversion_error(
                    "SOURCE_LIMIT", "Source and included files exceed max_source_bytes."
                )
            try:
                child = clean_source(payload.decode("utf-8"), max_source_bytes)
            except UnicodeError as exc:
                raise conversion_error("INCLUDE_ENCODING", "Include files must use UTF-8.") from exc
            pieces.extend(
                (
                    code[end : match.start()],
                    "\n",
                    (yield (child, resolved.parent, stack + (resolved,))),
                    "\n",
                )
            )
            end = match.end()
        pieces.append(code[end:])
        return "".join(pieces)

    output = run_frames(expand, text, None, ())
    if len(output.encode("utf-8")) > max_source_bytes:
        raise conversion_error("SOURCE_LIMIT", "Expanded source exceeds max_source_bytes.")
    return output
