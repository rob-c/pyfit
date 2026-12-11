"""Exception hierarchy and host-override seam for ``pyfit``."""

from __future__ import annotations

from typing import Any

from pyformula.errors import FormulaError as _BaseFormulaError

__all__ = [
    "FitError",
    "FormatError",
    "UnsupportedFeatureError",
    "FormulaError",
    "use_error_types",
    "format_error",
    "unsupported_error",
    "formula_error",
    "formula_error_types",
    "unsupported_error_types",
]


class FitError(Exception):
    """Base error for ``pyfit`` functions, graphs and fitting."""


class FormatError(FitError, ValueError):
    """Raised when a saved function, graph or stack structure is malformed."""


class UnsupportedFeatureError(FitError, NotImplementedError):
    """Raised when a formula, option or minimiser feature is unsupported."""


class FormulaError(_BaseFormulaError, FitError):
    """An expression that is not valid: syntax error, unknown name or wrong arity."""


_FORMAT_ERROR: type[Exception] = FormatError
_UNSUPPORTED_ERROR: type[Exception] = UnsupportedFeatureError
_FORMULA_ERROR: type[Exception] = FormulaError


def use_error_types(
    format_error_type: type[Exception] | None = None,
    unsupported_error_type: type[Exception] | None = None,
    formula_error_type: type[Exception] | None = None,
) -> None:
    """Install host exception types raised by ``pyfit``."""
    global _FORMAT_ERROR, _UNSUPPORTED_ERROR, _FORMULA_ERROR
    if format_error_type is not None:
        _FORMAT_ERROR = format_error_type
    if unsupported_error_type is not None:
        _UNSUPPORTED_ERROR = unsupported_error_type
    if formula_error_type is not None:
        _FORMULA_ERROR = formula_error_type


def format_error(message: str) -> Exception:
    """Construct the active format-error exception."""
    return _FORMAT_ERROR(message)


def unsupported_error(message: str) -> Exception:
    """Construct the active unsupported-feature exception."""
    return _UNSUPPORTED_ERROR(message)


def formula_error(message: str, name: str | None = None) -> Exception:
    """Construct the active formula-error exception."""
    err_cls: Any = _FORMULA_ERROR
    if name is not None:
        return err_cls(message, name=name)
    return err_cls(message)


def formula_error_types() -> tuple[type[Exception], ...]:
    """Tuple of formula-error classes to catch across standalone and host runs."""
    return (_BaseFormulaError, FormulaError, _FORMULA_ERROR)


def unsupported_error_types() -> tuple[type[Exception], ...]:
    """Tuple of unsupported-feature error classes to catch."""
    return (UnsupportedFeatureError, _UNSUPPORTED_ERROR)
