"""What a fit minimises: ``FitUtil``'s chi-squares and Poisson likelihood, term for term.

The implementation lives in :mod:`pyminuit.minuit2.cost.binned`; this module wires xrdroot's quiet
arithmetic guard and pymaths' fused arithmetic of arrays, and aliases itself to the engine module.
"""

from __future__ import annotations

import importlib as _importlib
import sys as _sys

from pymaths.contraction import fmuladd
from pyminuit.minuit2.cost.binned import (
    GAUSS_NODES as GAUSS_NODES,
)
from pyminuit.minuit2.cost.binned import (
    GAUSS_WEIGHTS as GAUSS_WEIGHTS,
)
from pyminuit.minuit2.cost.binned import (
    TINY as TINY,
)
from pyminuit.minuit2.cost.binned import (
    Array as Array,
)
from pyminuit.minuit2.cost.binned import (
    Cost as Cost,
)
from pyminuit.minuit2.cost.binned import (
    Predictor as Predictor,
)
from pyminuit.minuit2.cost.binned import (
    chi2 as chi2,
)
from pyminuit.minuit2.cost.binned import (
    chi2_gradient as chi2_gradient,
)
from pyminuit.minuit2.cost.binned import (
    chi2_hessian as chi2_hessian,
)
from pyminuit.minuit2.cost.binned import (
    effective_chi2 as effective_chi2,
)
from pyminuit.minuit2.cost.binned import (
    eval_log as eval_log,
)
from pyminuit.minuit2.cost.binned import (
    poisson as poisson,
)
from pyminuit.minuit2.cost.binned import (
    poisson_gradient as poisson_gradient,
)
from pyminuit.minuit2.cost.binned import (
    poisson_hessian as poisson_hessian,
)
from pyminuit.minuit2.cost.binned import (
    threads as threads,
)
from pyminuit.minuit2.cost.binned import (
    use_fused_arrays as _use_fused_arrays,
)
from pyminuit.minuit2.cost.binned import (
    use_quiet as _use_quiet,
)

from ..function.numeric import arithmetic_quiet

_use_quiet(arithmetic_quiet)
_use_fused_arrays(fmuladd)

__all__ = [
    "Predictor",
    "chi2",
    "chi2_gradient",
    "chi2_hessian",
    "effective_chi2",
    "eval_log",
    "poisson",
    "poisson_gradient",
    "poisson_hessian",
    "threads",
]

_sys.modules[__name__] = _importlib.import_module("pyminuit.minuit2.cost.binned")
