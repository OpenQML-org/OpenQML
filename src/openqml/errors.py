"""Structured, actionable exceptions shared across OpenQML APIs, runtimes, and adapters."""

from collections.abc import Mapping
from dataclasses import dataclass
from difflib import get_close_matches
from typing import TypeVar

_T = TypeVar("_T")


def format_error_message(
    message: str,
    *,
    hint: str | None = None,
    code: str | None = None,
) -> str:
    """Format a human-readable error message with optional error code and actionable hint."""
    parts: list[str] = []
    if code:
        parts.append(f"[{code}]")
    parts.append(message.strip())
    formatted = " ".join(p for p in parts if p)
    if hint:
        hint_text = hint.strip()
        if hint_text:
            if not formatted:
                formatted = f"Hint: {hint_text}"
            else:
                sep = "" if formatted.endswith((".", "!", "?")) else "."
                formatted = f"{formatted}{sep} Hint: {hint_text}"
    return formatted


class OpenQMLError(Exception):
    """Base class for public OpenQML exceptions with optional error code and hint."""

    def __init__(
        self,
        *args: object,
        hint: str | None = None,
        code: str | None = None,
    ) -> None:
        self.hint = hint
        self.code = code
        if hint is None and code is None:
            super().__init__(*args)
            return
        if len(args) == 1 and isinstance(args[0], str):
            self._raw_message: str | None = args[0]
            super().__init__(format_error_message(args[0], hint=hint, code=code))
        elif not args:
            self._raw_message = ""
            super().__init__(format_error_message("", hint=hint, code=code))
        else:
            self._raw_message = None
            super().__init__(*args)

    def __reduce__(self):
        if self.hint is None and self.code is None:
            return super().__reduce__()
        raw = getattr(self, "_raw_message", None)
        args = (raw,) if raw is not None else self.args
        return (_rebuild_openqml_error, (type(self), args, self.hint, self.code))


def _rebuild_openqml_error(cls, args, hint, code):
    return cls(*args, hint=hint, code=code)


class ValidationError(OpenQMLError, ValueError):
    """Invalid input shape, configuration, parameters, or runtime options."""


def _require_instance(value: object, expected: type[_T], name: str) -> _T:
    """Validate public input types before dispatch, without coercing user data."""
    if not isinstance(value, expected):
        raise ValidationError(
            f"{name} must be a {expected.__name__} instance; got {type(value).__name__}."
        )
    return value


def _require_mapping(value, name="bindings"):
    if not isinstance(value, Mapping):
        raise ValidationError(f"{name} must be a mapping; got {type(value).__name__}.")
    return value


def _require_choice(value, choices, name):
    _require_instance(value, str, name)
    choices = tuple(choices)
    if value not in choices:
        shown = repr(value[:80]) + ("..." if len(value) > 80 else "")
        matches = get_close_matches(value, [str(c) for c in choices], n=1, cutoff=0.5)
        suggestion = f" Did you mean {matches[0]!r}?" if matches else ""
        raise ValidationError(f"{name} must be one of {tuple(choices)}; got {shown}.{suggestion}")
    return value


def _as_tuple(value, name, *, max_items=None):
    if isinstance(value, (str, bytes, Mapping)):
        raise ValidationError(f"{name} must be an iterable of items; got {type(value).__name__}.")
    try:
        iterator = iter(value)
    except TypeError as exc:
        raise ValidationError(
            f"{name} must be an iterable of items; got {type(value).__name__}."
        ) from exc
    if max_items is None:
        return tuple(iterator)
    from itertools import islice

    try:
        count = len(value) if hasattr(value, "__len__") else None
    except OverflowError as exc:
        raise ResourceError(
            f"{name} exceeds the configured item budget (max {max_items})."
        ) from exc
    if count is not None and count > max_items:
        raise ResourceError(
            f"{name} exceeds the configured item budget (max {max_items}, got {count})."
        )
    items = tuple(islice(iterator, max_items + 1))
    if len(items) > max_items:
        raise ResourceError(f"{name} exceeds the configured item budget (max {max_items}).")
    return items


class ResourceError(OpenQMLError):
    """Execution exceeds a configured memory, size, or compute budget."""


class MissingDependencyError(OpenQMLError):
    """An optional integration package is not installed or could not be imported."""


class BackendError(OpenQMLError):
    """An execution backend failed or returned an invalid result."""


class NumericalError(BackendError):
    """A numerical routine failed or produced a non-finite value."""


class ConvergenceError(NumericalError):
    """An iterative solver did not satisfy its residual tolerance within the iteration budget."""


@dataclass(frozen=True)
class Diagnostic:
    code: str
    message: str
    location: str = "circuit"
    severity: str = "error"
    hint: str = ""

    def __str__(self) -> str:
        suffix = f" Hint: {self.hint}" if self.hint else ""
        return f"[{self.code}] {self.location}: {self.message}{suffix}"


class ConversionError(OpenQMLError):
    def __init__(self, diagnostics: list[Diagnostic] | tuple[Diagnostic, ...]):
        self.diagnostics = tuple(diagnostics)
        message = "\n".join(str(d) for d in self.diagnostics) or "Conversion failed."
        super().__init__(message)

    def __reduce__(self):
        return type(self), (self.diagnostics,)


def conversion_error(code: str, message: str, location: str = "circuit", hint: str = ""):
    return ConversionError([Diagnostic(code, message, location, hint=hint)])


def dimension_error(
    name: str,
    expected: int | str,
    got: int | str,
    *,
    hint: str | None = None,
) -> ValidationError:
    """Build a clear dimension/shape mismatch ValidationError without physics jargon."""
    default_hint = hint if hint is not None else f"Adjust {name} so its size matches {expected}."
    return ValidationError(
        f"Invalid dimension for {name}: expected {expected}, got {got}.",
        hint=default_hint,
        code="DIMENSION_MISMATCH",
    )


def backend_error(
    backend: str,
    reason: str,
    *,
    hint: str | None = None,
) -> BackendError:
    """Build an actionable BackendError with automatic fallback guidance."""
    default_hint = (
        hint
        if hint is not None
        else "Use backend='auto' or backend='cpu' for automatic local fallback."
    )
    return BackendError(
        f"Backend {backend!r} failed: {reason}",
        hint=default_hint,
        code="BACKEND_EXECUTION_ERROR",
    )


def dependency_error(
    package: str,
    extra: str | None = None,
    *,
    feature: str | None = None,
) -> MissingDependencyError:
    """Build an actionable MissingDependencyError with the exact pip install command."""
    target = f"openqml[{extra}]" if extra else package
    scope = f" for {feature}" if feature else ""
    return MissingDependencyError(
        f"Optional package {package!r} is required{scope} but is not installed.",
        hint=f'Install it with: python -m pip install "{target}"',
        code="MISSING_DEPENDENCY",
    )


__all__ = [
    "BackendError",
    "ConvergenceError",
    "ConversionError",
    "Diagnostic",
    "MissingDependencyError",
    "NumericalError",
    "OpenQMLError",
    "ResourceError",
    "ValidationError",
    "backend_error",
    "conversion_error",
    "dependency_error",
    "dimension_error",
    "format_error_message",
]
