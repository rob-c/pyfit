"""The functions a fit in several variables is made of, and the order they are tried in.

A function is a product of one polynomial in each variable, and is written as its powers *plus
one*, as ROOT keeps them: ``(1, 3)`` is the second power of the second variable. Every product
is computed factor by factor and every sum in order, each multiply-add fused where the
processor fuses, so a coefficient is the double ROOT's is.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from pymaths.contraction import fmuladd

__all__ = ["CHEBYSHEV", "LEGENDRE", "MONOMIALS", "candidates", "control", "factor", "scaled"]

MONOMIALS, CHEBYSHEV, LEGENDRE = range(3)
#: What keeps the control parameter of a variable held at its nought-th power a number.
_LITTLE = 1e-6


def factor(kind: int, power: int, x: Any) -> Any:
    """The polynomial of the ``kind`` and of degree ``power - 1``, at ``x``."""
    if power == 1:
        return np.ones_like(x)
    before, value = np.ones_like(x), x
    for i in range(3, power + 1):
        if kind == LEGENDRE:
            after = fmuladd((2 * i - 3) * value, x, -((i - 2) * before)) / (i - 1)
        elif kind == CHEBYSHEV:
            after = fmuladd(2 * x, value, -before)
        else:
            after = value * x
        before, value = value, after
    return value


def scaled(x: Any, low: Any, high: Any) -> Any:
    """``x`` moved to where ``low`` is minus one and ``high`` is one."""
    return fmuladd(2.0 / (high - low), x - high, np.ones_like(x))


def control(powers: Any, most: Any) -> float:
    """``EvalControl``: how much of the powers allowed a function uses, a variable counting one
    when it is at its highest."""
    total = 0.0
    for power, highest in zip(powers, most, strict=True):
        if highest != 1:
            total += (_LITTLE + int(power) - 1) / (_LITTLE + int(highest) - 1)
    return total


def _every(most: list[int], limit: float, count: int, wanted: Callable[[Any], Any]) -> Any:
    """Every function within the ``limit``, the first variable's power running fastest."""
    made: list[tuple[int, ...]] = []
    for at in np.ndindex(*reversed(most)):
        powers = tuple(int(power) + 1 for power in reversed(at))
        if control(powers, most) <= limit and wanted(powers):
            if len(made) == count:
                break
            made.append(powers)
    return np.array(made, dtype=np.int64).reshape(len(made), len(most))


def _order(controls: list[int]) -> list[int]:
    """The order ROOT's exchange sort leaves: smallest first, and of equals the last found is
    brought forward, whatever stood in its way going where it was."""
    left, order = np.array(controls), list(range(len(controls)))
    for i in range(len(order)):
        k = len(order) - 1 - int(np.argmin(left[i:][::-1]))
        left[[i, k]] = left[[k, i]]
        order[i], order[k] = order[k], order[i]
    return order


def candidates(
    most: list[int], limit: float, count: int, wanted: Callable[[Any], Any], given: Any = None
) -> Any:
    """``MakeCandidates``: the functions to try, or those ``given``, the simplest first."""
    powers = _every(most, limit, count, wanted) if given is None else np.asarray(given)
    return powers[_order([int(1.0e6 * control(row, most)) for row in powers])]
