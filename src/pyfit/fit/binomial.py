"""Fitting an efficiency, bin by bin, by the binomial likelihood of what passed.

An efficiency is a ratio of two histograms of which one is counted in the other, so its errors
are not Gaussian where few entries passed or few failed, and a chi-square of the ratio is
biased there. ROOT's ``TBinomialEfficiencyFitter`` fits the two histograms themselves: the
likelihood of ``k`` passing out of ``n`` with the function's efficiency, over that of ``k / n``,
which makes twice its minimum Baker and Cousins's chi-square.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from pymaths.contraction import accumulate
from pyrandom.libm import log

from .minuit import minimize
from .result import FitResult

__all__ = ["fit_efficiency", "negative_log_likelihood"]

#: The error definition of a negative log-likelihood.
ERRORDEF = 0.5
#: What an efficiency outside nought to one is charged, for each entry of the fullest bin.
IMPOSSIBLE = 1e30


def _charged(count: Any, share: Any, total: Any, most: Any) -> tuple[Any, Any]:
    """One outcome's factors in each bin: its count, and the logarithm it is multiplied by.

    A bin without the outcome has no term. Where the function leaves the outcome no chance the
    term is a number so large that the minimiser turns back, as ROOT has it.
    """
    here, possible = count != 0, share > 0
    ratio = np.divide(share * total, count, out=np.ones_like(total), where=here & possible)
    logged = np.asarray(log(ratio), dtype=np.float64)
    heads = np.where(possible, -count, most)
    return np.where(here, heads, 0.0), np.where(possible, logged, IMPOSSIBLE)


def negative_log_likelihood(passed: Any, total: Any, efficiency: Any) -> float:
    """Minus the logarithm of the likelihood ratio, over bins that have entries.

    The terms are added one bin after another, what passed before what failed, each fused into
    the sum where ROOT's compiler fuses it.
    """
    passed, total = np.asarray(passed, dtype=np.float64), np.asarray(total, dtype=np.float64)
    efficiency = np.asarray(efficiency, dtype=np.float64)
    most = np.maximum.accumulate(total)
    terms = (
        _charged(passed, efficiency, total, most),
        _charged(total - passed, 1.0 - efficiency, total, most),
    )
    heads, lasts = (np.column_stack([term[part] for term in terms]) for part in (0, 1))
    return float(accumulate(0.0, heads, lasts))


def fit_efficiency(
    efficiency: Callable[[Any], Any],
    passed: Any,
    total: Any,
    start: Sequence[float],
    *,
    names: Sequence[str],
    errors: Sequence[float],
    limits: Sequence[Any] | None = None,
    fixed: Sequence[bool] | None = None,
) -> FitResult:
    """The parameters at which ``efficiency(p)`` - one number for each bin - is likeliest.

    ``passed`` and ``total`` are the bins that have entries. The chi-square of the result is
    Baker and Cousins's, and its degrees of freedom the bins less the parameters left free.
    """

    def objective(parameters: Any) -> float:
        return negative_log_likelihood(passed, total, efficiency(parameters))

    found = minimize(objective, start, names=names, errors=errors, limits=limits, fixed=fixed,
                     errordef=ERRORDEF)  # fmt: skip
    found.chi2 = 2 * found.fcn
    found.npoints = len(total)
    found.ndf = max(found.npoints - found.fixed.count(False), 0)
    return found
