"""Pure-Python scientific formula functions, graphs, stacks and binned/unbinned fitting."""

from __future__ import annotations

from pyhist import hooks as _pyhist_hooks

from . import fit, function
from .errors import (
    FitError,
    FormatError,
    FormulaError,
    UnsupportedFeatureError,
    use_error_types,
)
from .fit import FitOptions, FitResult, backends, fit_object, minimize, parse, unbinned
from .function import FUNCTIONS, Function
from .function.attached import listed as _listed
from .function.library import register_extra
from .function.sampling import use_default_rng
from .graph import GRAPHS, TEXT_ORDERS, Graph, read_text, text_delimiter, text_lines
from .graph2d import Graph2D
from .scatterplot import ScatterPlot
from .stacks import MultiGraph, Stack

_pyhist_hooks.use_fit_hook(fit_object)
_pyhist_hooks.use_listed_hook(_listed)
_pyhist_hooks.use_function_hooks(lambda: Function)

__all__ = [
    "FUNCTIONS",
    "GRAPHS",
    "TEXT_ORDERS",
    "FitError",
    "FitOptions",
    "FitResult",
    "FormatError",
    "FormulaError",
    "Function",
    "Graph",
    "Graph2D",
    "MultiGraph",
    "ScatterPlot",
    "Stack",
    "UnsupportedFeatureError",
    "backends",
    "fit",
    "fit_object",
    "function",
    "minimize",
    "parse",
    "read_text",
    "register_extra",
    "text_delimiter",
    "text_lines",
    "unbinned",
    "use_default_rng",
    "use_error_types",
]
