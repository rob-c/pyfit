"""``TF1::GetQuantiles``: where a function, as a density, has had given shares of its integral.

It is not the table :mod:`.sampling` draws from: ROOT integrates over an even grid of at least
twice as many steps as there are quantiles to find, never a logarithmic one, keeps every step's
curvature however small, and allows for the integral's own precision in choosing the step.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
from pymaths.contraction import fmuladd

from .sampling import _search

__all__ = ["Quantiles", "quantiles"]

#: How near two shares of the integral are taken as one.
TOLERANCE = 1e-12


class Quantiles(NamedTuple):
    """The quantiles, and how many of the steps were negative and taken at their size."""

    values: Any
    negative: int


class _Steps(NamedTuple):
    """``x = alpha + beta r + gamma r**2`` in each step, and the integral up to each end."""

    integral: Any
    alpha: Any
    beta: Any
    gamma: Any


def _alike(a: float, b: float) -> bool:
    """``TMath::AreEqualRel`` to :data:`TOLERANCE`."""
    return abs(a - b) <= 0.5 * TOLERANCE * (abs(a) + abs(b))


def _steps(integrals: Callable[[Any, Any], Any], low: float, dx: float, npx: int
           ) -> tuple[_Steps, int]:  # fmt: skip
    """The table, and how many of its steps were negative."""
    starts = fmuladd(np.arange(npx, dtype=np.float64), dx, low)
    signed = np.asarray(integrals(starts, starts + dx))
    integral = np.add.accumulate(np.concatenate(([0.0], np.abs(signed))))
    total = float(integral[npx])
    if total == 0:
        raise ValueError("Integral of function is zero")
    integral[1:] /= total
    whole = np.diff(integral)
    half = np.asarray(integrals(starts, starts + 0.5 * dx)) / total
    gamma = (2 * whole - 4 * half) / (dx * dx)
    beta = fmuladd(-gamma, dx, whole / dx)
    return _Steps(integral, starts, beta, 2 * gamma), int((signed < 0).sum())


def _step_of(integral: Any, share: float) -> int:
    """The step a share falls in: past those at whose end the integral is already as good as it."""
    last = len(integral) - 1
    step = max(int(_search(integral, last + 1, share)), 0)
    while step < last - 1 and all(_alike(float(integral[step + k]), share) for k in (1, 2)):
        step += 1
    return step


def _within(found: _Steps, step: int, rest: float) -> float:
    """How far into a step its parabola reaches the rest of the share.

    A step the function starts at nothing in has no straight part, ``beta`` nought, and the
    bend is then infinite: below one for a function that rises, which the parabola answers.
    """
    beta, gamma = found.beta[step], found.gamma[step]
    with np.errstate(divide="ignore", invalid="ignore"):
        bend = -2.0 * gamma * rest / beta / beta
        if bend != 0 and bend <= 1:
            return float((-beta + np.sqrt(fmuladd(beta, beta, 2 * gamma * rest))) / gamma)
    return float(rest / beta) if beta != 0 else 0.0


def quantiles(
    integrals: Callable[[Any, Any], Any], span: tuple[float, float], npx: int, chances: Any
) -> Quantiles:
    """The quantiles at ``chances`` of what ``integrals(lows, highs)`` integrates over ``span``."""
    shares = np.ravel(np.asarray(chances, dtype=np.float64)).tolist()
    npx = max(npx, 2 * len(shares))
    dx = (span[1] - span[0]) / npx
    found, negative = _steps(integrals, span[0], dx, npx)
    values = []
    for share in shares:
        step = _step_of(found.integral, share)
        if step == npx:
            values.append(span[1])
            continue
        rest = share - float(found.integral[step])
        into = _within(found, step, rest) if rest != 0 else dx * (found.integral[step + 1] == share)
        values.append(float(found.alpha[step]) + into)
    return Quantiles(np.array(values), negative)
