"""The coefficients of the functions chosen, how well they are known, and what they miss."""

from __future__ import annotations

from typing import Any

import numpy as np
from pymaths.contraction import accumulate, fmuladd
from pymaths.linalg import decompose_cholesky, invert_cholesky

__all__ = ["chi_square", "coefficients", "correlation", "residuals", "uncertainties"]

#: The least square of an error: a point without one would otherwise weigh without limit.
_LEAST = 1e-20


def _undone(within: list[list[float]]) -> Any:
    """The orthogonal functions' shares inverted: what each of them is of the ones chosen."""
    count = len(within)
    shares = np.zeros((count, count))
    for row, made in enumerate(within):
        shares[row, : len(made)] = made
    for column in range(1, count):
        for row in range(column - 1, -1, -1):
            shares[row, column] = 0.0
            between = slice(row, column + 1)
            shares[row, column] = accumulate(
                0.0, -shares[between, row], shares[between, column].copy()
            )
    return shares


def coefficients(within: list[list[float]], orthogonal: list[float]) -> Any:
    """``MakeCoefficients``: of the functions as they are, from those of the orthogonal ones."""
    shares, along = _undone(within), np.array(orthogonal)
    return np.array(
        [float(accumulate(0.0, shares[i, i:], along[i:])) for i in range(len(along))]
    )


def residuals(quantity: Any, found: Any, functions: list[Any]) -> Any:
    """What is left of the ``quantity`` at every point."""
    left = quantity
    for value, function in zip(found, functions, strict=True):
        left = fmuladd(np.full_like(left, -value), function, left)
    return left


def chi_square(quantity: Any, fitted: Any, squares: Any) -> float:
    """``sum (quantity - fitted)^2 / squares``, where ``squares`` are the errors', squared."""
    away = quantity - fitted
    return float(accumulate(0.0, 1.0 / np.maximum(squares, _LEAST) * away, away))


def uncertainties(functions: list[Any], squares: Any) -> Any:
    """``MakeCoefficientErrors``: the roots of the diagonal of the curvature's inverse. The
    curvature is brought to ones on its diagonal to be inverted."""
    count = len(functions)
    curvature = np.zeros((count, count))
    weights = 1.0 / np.maximum(squares, _LEAST)
    for i, one in enumerate(functions):
        for j, other in enumerate(functions[: i + 1]):
            curvature[i, j] = curvature[j, i] = accumulate(0.0, weights * one, other)
    diagonal = np.diag(curvature)
    by = np.sqrt(np.abs(np.outer(diagonal, diagonal)))
    return np.sqrt(np.diag(invert_cholesky(decompose_cholesky(curvature / by)) / by))


def correlation(x: Any, means: Any, quantity: Any) -> Any:
    """``MakeCorrelation``: of each variable with the quantity, and then with those before it."""
    count = len(means)
    away = x - means
    made = np.zeros((count, count + 1))
    square = accumulate(0.0, quantity, quantity)
    norms = [accumulate(0.0, column, column) for column in away.T]
    for i in range(count):
        made[i, 0] = accumulate(0.0, quantity, away[:, i]) / np.sqrt(square * norms[i])
        for j in range(i):
            along = accumulate(0.0, away[:, i], away[:, j])
            made[i, j + 1] = along / np.sqrt(norms[i] * norms[j])
    return made
