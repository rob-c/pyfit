"""Which functions a fit in several variables keeps: ``TMultiDimFit::MakeParameterization``.

Each candidate is made orthogonal to those already kept, by Gram and Schmidt's method over the
points. One that is nearly a combination of them is passed over, and so is one that would
take too little from the squares of the residuals; the candidates are gone through again and
again until enough has been taken, or enough tried.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from pymaths.contraction import accumulate, fmuladd

from .terms import factor

__all__ = ["MAX_STUDY", "MAX_TERMS", "RELATIVE_ERROR", "SEVERAL", "Kept", "Limits", "Search"]

#: Why the search ended: ROOT's ``PARAM_*``.
MAX_STUDY, SEVERAL, RELATIVE_ERROR, MAX_TERMS = range(4)
#: What became of a candidate: ROOT's function codes.
_CONSIDERED, _TOO_LITTLE, _ACCEPTED = 1, 2, 3
#: How often the candidates are gone through: by the share of the residuals left, by an angle
#: that is opened every time, and where they are the caller's own.
_PASSES, _PASSES_BY_ANGLE = 3, 100
_DEGREE = np.pi / 180.0


@dataclass
class Limits:
    """What the caller lets the search do, by ROOT's names and from ROOT's beginnings."""

    terms: int = 0
    study: int = 0
    min_angle: float = 1.0
    max_angle: float = 0.0
    relative_error: float = 0.01


@dataclass
class Kept:
    """One function accepted, and the figures ``TMultiDimFit`` prints of it."""

    index: int
    left: float
    taken: float
    angle: float
    coefficient: float
    norm: float


@dataclass
class Search:
    """The candidates ``powers`` tried on the points ``x``, which are from minus one to one, and
    the ``quantity`` at each, less its mean. ``told`` is called with each function kept."""

    kind: int
    powers: Any
    x: Any
    quantity: Any
    total: float
    limits: Limits
    own: bool
    told: Callable[[Kept], Any] = lambda kept: None
    functions: list[Any] = field(default_factory=list)
    orthogonal: list[Any] = field(default_factory=list)
    #: Row by row, how much of each earlier orthogonal function a function had in it.
    within: list[list[float]] = field(default_factory=list)
    kept: list[Kept] = field(default_factory=list)
    reason: int = MAX_STUDY

    def __post_init__(self) -> None:
        self.codes = [0] * len(self.powers)
        self.left = self.total
        self._factors: dict[tuple[int, int], Any] = {}

    def _factor(self, variable: int, power: int) -> Any:
        """One variable's polynomial at every point, which many candidates have in them."""
        key = (variable, power)
        if key not in self._factors:
            self._factors[key] = factor(self.kind, power, self.x[:, variable])
        return self._factors[key]

    def _function(self, index: int) -> Any:
        made = np.ones(len(self.x))
        for variable, power in enumerate(self.powers[index]):
            made = made * self._factor(variable, int(power))
        return made

    def _orthogonal(self, function: Any) -> tuple[Any, list[float]]:
        """``function`` without what it has of the functions kept, and how much that was."""
        rest, shares = function, []
        for other, kept in zip(self.orthogonal, self.kept, strict=True):
            terms = function * other / kept.norm
            share = float(np.add.accumulate(np.append(0.0, terms))[-1])
            rest = fmuladd(np.full_like(rest, -share), other, rest)
            shares.append(share)
        return rest, shares

    def _tried(self, index: int) -> Kept | None:
        """``MakeGramSchmidt``: what the candidate would do, or ``None`` if it is too nearly a
        combination of those kept; its function is the last one when it does anything."""
        function = self._function(index)
        rest, shares = self._orthogonal(function)
        norm = float(accumulate(0.0, rest, rest))
        along = float(accumulate(0.0, self.quantity, rest))
        if not self.own:
            whole = float(accumulate(0.0, function, function))
            if np.sqrt(norm / (whole + 1e-10)) < np.sin(self.limits.min_angle * _DEGREE):
                return None
        with np.errstate(all="ignore"):
            coefficient = float(np.float64(along) / norm)
        self._last = (function, rest, [*shares, 1.0])
        return Kept(index, 0.0, coefficient * along, self.limits.max_angle, coefficient, norm)

    def _enough(self, taken: float) -> bool:
        """``TestFunction``: whether a candidate takes enough; the first one always does."""
        if not self.kept:
            return True
        if self.limits.max_angle == 0:
            return taken >= self.left / (self.limits.terms - len(self.kept) + 1 + 1e-10)
        return bool(np.sqrt(taken / self.total) >= np.cos(self.limits.max_angle * _DEGREE))

    def _accepted(self, index: int) -> bool:
        """Whether the candidate is kept, its code being set to what became of it."""
        tried = self._tried(index)
        self.codes[index] = _CONSIDERED
        if tried is None or tried.taken == 0 or not (self.own or self._enough(tried.taken)):
            return False
        self.codes[index] = _ACCEPTED
        self.left -= tried.taken
        tried.left = self.left
        function, rest, shares = self._last
        self.functions.append(function)
        self.orthogonal.append(rest)
        self.within.append(shares)
        self.kept.append(tried)
        self.told(tried)
        return True

    def _done(self) -> bool:
        """Whether there are as many functions as were wanted, or little enough is left."""
        if len(self.kept) >= self.limits.terms:
            self.reason = MAX_TERMS
            return True
        if np.sqrt(max(1e-20, self.left) / self.total) < self.limits.relative_error:
            self.reason = RELATIVE_ERROR
            return True
        return False

    def _passes(self) -> int:
        if self.own:
            return 1
        return _PASSES_BY_ANGLE if self.limits.max_angle != 0 else _PASSES

    def _pass(self, first: int, studied: int) -> int:
        """Once through the candidates from ``first`` on; how many have been studied by then,
        and nothing, if there is no need to go on."""
        for index in range(first, len(self.codes)):
            if studied >= self.limits.study:
                return 0
            studied += 1
            if self.codes[index] != _ACCEPTED and self._accepted(index) and self._done():
                return 0
        return studied if studied < self.limits.study else 0

    def run(self) -> None:
        """Go through the candidates until there is a reason not to. ROOT begins every pass but
        the first with the second of them, and counts those accepted as studied again."""
        studied = 0
        for number in range(self._passes()):
            studied = self._pass(min(number, 1), studied)
            if not studied:
                return
            if self.limits.max_angle != 0:
                self.limits.max_angle += (90 - self.limits.max_angle) / 2
        self.reason = SEVERAL
