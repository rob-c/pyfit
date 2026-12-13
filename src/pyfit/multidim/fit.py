"""The fit in several variables as a whole: points in, a parameterisation out."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from pymaths.contraction import accumulate, fmuladd

from .search import Kept, Limits, Search
from .solution import chi_square, coefficients, residuals, uncertainties
from .terms import MONOMIALS, candidates, factor, scaled

__all__ = ["MultiDim", "Sample"]


class Sample:
    """Points: where each is, the quantity there, and the square of its error."""

    def __init__(self, dimensions: int) -> None:
        self._rows: list[tuple[Any, float, float]] = []
        self._dimensions = dimensions

    def add(self, x: Any, quantity: float, square: float = 0.0) -> None:
        """One point more; its error is the quantity itself if it is given none."""
        self._rows.append((tuple(map(float, x)), float(quantity), float(square or quantity)))

    def __len__(self) -> int:
        return len(self._rows)

    @property
    def x(self) -> Any:
        """Where the points are, one to a row."""
        rows = [row[0] for row in self._rows]
        return np.array(rows, dtype=np.float64).reshape(len(rows), self._dimensions)

    @property
    def quantity(self) -> Any:
        """The quantity at each point."""
        return np.array([row[1] for row in self._rows], dtype=np.float64)

    @property
    def squares(self) -> Any:
        """The square of the quantity's error at each point."""
        return np.array([row[2] for row in self._rows], dtype=np.float64)


class MultiDim:
    """``TMultiDimFit``'s arithmetic, in ``dimensions`` variables to the powers ``most``."""

    def __init__(self, dimensions: int, most: list[int] | None = None,
                 kind: int = MONOMIALS) -> None:  # fmt: skip
        self.dimensions, self.kind = dimensions, kind
        #: The highest powers plus one, the most functions there may be, and their simplicity.
        self.most = [power + 1 for power in most or [0] * dimensions]
        self.count, self.power_limit = 0, 1.0
        self.limits = Limits()
        self.own: Any = None
        self.points, self.tests = Sample(dimensions), Sample(dimensions)
        self.mean = self.largest = self.smallest = self.squares = self.total = 0.0
        self.means, self.low, self.high = (np.zeros(dimensions) for _ in range(3))
        self.search: Search | None = None
        self.powers: Any = np.zeros((0, dimensions), dtype=np.int64)
        self.coefficients: Any = np.zeros(0)
        self.errors: Any = np.zeros(0)
        self.residuals: Any = np.zeros(0)
        self.chi2 = 0.0

    def add(self, x: Any, quantity: float, square: float = 0.0) -> None:
        """``AddRow``: one point to learn from, the means and the extremes kept as it comes."""
        self.points.add(x, quantity, square)
        at, count = np.array(x[: self.dimensions], dtype=np.float64), len(self.points)
        if count == 1:
            self.mean = self.largest = self.smallest = quantity
            self.means, self.low, self.high = at, at, at
        else:
            self.mean = self.mean * (1 - 1.0 / count) + quantity / count
            self.largest, self.smallest = max(self.largest, quantity), min(self.smallest, quantity)
            self.means = self.means * (1 - 1.0 / count) + at / count
            self.low, self.high = np.minimum(self.low, at), np.maximum(self.high, at)
        self.squares = float(fmuladd(quantity, quantity, self.squares))

    def find(self, wanted: Callable[[Any], Any] = lambda powers: True,
             told: Callable[[Kept], Any] = lambda kept: None) -> None:  # fmt: skip
        """``FindParameterization``: the functions ``wanted`` tried, and the coefficients of those
        kept. The quantity is taken from its mean, and each variable from minus one to one."""
        self.x = scaled(self.points.x, self.low, self.high)
        self.quantity = self.points.quantity - self.mean
        self.total = float(accumulate(0.0, self.quantity, self.quantity))
        self.means = fmuladd(2 * (1.0 / (self.high - self.low)), self.means - self.high,
                             np.ones(self.dimensions))  # fmt: skip
        self.powers = candidates(self.most, self.power_limit, self.count, wanted, self.own)
        self.count = len(self.powers)
        self.search = Search(self.kind, self.powers, self.x, self.quantity, self.total,
                             self.limits, self.own is not None, told)  # fmt: skip
        self.search.run()
        self._solve(self.search)

    def _solve(self, search: Search) -> None:
        self.coefficients = coefficients(search.within, [one.coefficient for one in search.kept])
        self.residuals = residuals(self.quantity, self.coefficients, search.functions)
        fitted = np.zeros(len(self.points))
        for value, function in zip(self.coefficients, search.functions, strict=True):
            fitted = fmuladd(np.full_like(fitted, value), function, fitted)
        self.chi2 = chi_square(self.quantity, fitted, self.points.squares)
        self.errors = uncertainties(search.functions, self.points.squares)

    @property
    def error_squares(self) -> float:
        """``GetError``: the squares of the residuals the functions kept did not take."""
        return 0.0 if self.search is None else max(1e-20, self.search.left)

    @property
    def spread(self) -> float:
        """``GetRMS``: the root of those squares' mean."""
        return float(np.sqrt(self.error_squares / max(len(self.points), 1)))

    @property
    def taken(self) -> float:
        """``GetResidualSumSq``: those they did."""
        return 0.0 if self.search is None else self.total - self.error_squares

    @property
    def precision(self) -> float:
        """``GetPrecision``: the residuals beside the quantity, both added in squares."""
        left = accumulate(0.0, self.residuals, self.residuals)
        return float(np.sqrt(left / self.squares)) if self.squares else 0.0

    def furthest(self, sign: int) -> tuple[float, int]:
        """The largest residual (``sign`` one) or the smallest (minus one) and its point, the
        last of those as far."""
        if not len(self.residuals):
            return 0.0, 0
        row = len(self.residuals) - 1 - int(np.argmax(sign * self.residuals[::-1]))
        return float(self.residuals[row]), row

    @property
    def reached(self) -> list[int]:
        """The highest power of each variable in the functions kept."""
        return [int(power) - 1 for power in np.max(self.chosen, axis=0, initial=1)]

    @property
    def chosen(self) -> Any:
        """The powers, plus one, of the functions kept, in the order they were."""
        kept = [] if self.search is None else [one.index for one in self.search.kept]
        return self.powers[kept]

    def factors(self, x: Any) -> list[list[Any]]:
        """Each function kept as its polynomials, at every row of ``x``."""
        at = scaled(np.atleast_2d(np.asarray(x, dtype=np.float64)), self.low, self.high)
        return [
            [factor(self.kind, int(power), at[:, variable]) for variable, power in enumerate(row)]
            for row in self.chosen
        ]

    def _terms(self, factors: list[list[Any]], values: Any) -> Any:
        for value, row in zip(values, factors, strict=False):
            term = value
            for one in row:
                term = term * one
            yield term

    def sum(self, factors: list[list[Any]], values: Any = None) -> Any:
        """``Eval`` where the ``factors`` are, with other coefficients if ``values`` are given."""
        total = self.mean
        for term in self._terms(factors, self.coefficients if values is None else values):
            total = total + term
        return total

    def __call__(self, x: Any, values: Any = None) -> float:
        """``Eval``: the quantity at one point."""
        return float(np.ravel(self.sum(self.factors(x), values))[0])

    def error(self, x: Any, values: Any = None) -> float:
        """``EvalError``: the terms' errors at one point, added in squares."""
        total = 0.0
        terms = self._terms(self.factors(x), self.errors if values is None else values)
        for term in terms:
            total = float(fmuladd(float(term[0]), float(term[0]), total))
        return float(np.sqrt(total))

    def test(self) -> Callable[[Any], float]:
        """``MakeChi2`` as a function of the coefficients, over the points kept for testing."""
        factors = self.factors(self.tests.x)
        quantity, squares = self.tests.quantity, self.tests.squares
        return lambda values: chi_square(quantity, self.sum(factors, values), squares)

    def tested(self) -> tuple[Any, float, float, float]:
        """What the points kept for testing say: how far each is from the fit, those squares
        summed, that beside the quantity's squares, and the multiple correlation."""
        quantity = self.tests.quantity
        away = quantity - self.sum(self.factors(self.tests.x))
        squares, missed = (float(accumulate(0.0, of, of)) for of in (quantity, away))
        whole, left = (
            np.float64(square - float(np.add.accumulate(of)[-1]) ** 2 / len(of))
            for square, of in ((squares, quantity), (missed, away))
        )
        with np.errstate(all="ignore"):
            return away, missed, float(np.float64(missed) / squares), float((whole - left) / whole)
