"""Vavilov's energy loss, as CERNLIB's fast ``VAVDEN`` has it, and the non-central chi-square.

Vavilov's density has no closed form. CERNLIB's G115, which ``TMath::Vavilov`` and
``TMath::VavilovI`` are, does not integrate it: Rotondi and Montagna (Nucl. Instr. and Meth.
B47 (1990) 215) wrote it down for each range of ``kappa`` as a shape that is quick to work
out - an Edgeworth series where the loss is nearly Gaussian, a Moyal function with a tail of
its own below that, and Landau's density at the bottom - good to some three per cent about
the peak. What is given here is that approximation, since it is the function ROOT's users
fit with, and not the exact density, which is as much as half as big again in the tails.

The sums are rounded as ROOT's build rounds them: :mod:`pymaths.contraction`.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from pymaths.contraction import fmuladd
from pymaths.rootmath import landau_pdf

from .analytic import landau_cdf
from .vavilovfits import EDGEWORTH, HIGH, INVERSES, LOW, MIDDLE, Fits

__all__ = ["KAPPA", "noncentral_chisquared_pdf", "vavilov_cdf", "vavilov_pdf"]

#: The least and the greatest ``kappa`` the approximation was made for.
KAPPA = (0.01, 12.0)
#: Where the Moyal function's tail is joined on, what is left above it.
_BEYOND = 0.045
#: ``1/sqrt(2 pi)`` to the paper's eight figures.
_NORMAL = 0.39894228


@dataclass(frozen=True)
class _Shape:
    """The density for one ``kappa`` and ``beta2``: a curve between two ends, nought outside."""

    low: float
    high: float
    #: How many steps its integral is tabulated in.
    steps: int
    curve: Callable[[float], float]

    def density(self, x: float) -> float:
        """The density at ``x``."""
        return 0.0 if x < self.low or x > self.high else self.curve(x)


def _edgeworth_ends(kappa: float, beta2: float, root: float) -> tuple[float, float]:
    """Where the Edgeworth series stops being used; ``root`` is ``1/sqrt(kappa)``."""

    def end(a: float, b: float, c: float, d: float, e: float, f: float) -> float:
        with_root = fmuladd(c, beta2, d) * root
        return fmuladd(fmuladd(a, beta2, b), kappa, with_root) + fmuladd(e, beta2, f)

    return (end(-0.032227, -0.074275, 0.24533, 0.070152, -0.55610, -3.1579),
            end(-0.013483, -0.048801, -1.6921, 8.3656, -0.73275, -3.5226))  # fmt: skip


def _edgeworth_terms(kappa: float, beta2: float, root: float) -> tuple[float, list[float]]:
    """The spread's inverse and the factors of the Hermite polynomials from the third on."""
    inverse = root * root
    spread = math.sqrt(kappa / fmuladd(-0.5, beta2, 1.0))
    powers, spreads = [0.0, inverse], [0.0, spread]
    for _ in range(4):
        powers.append(inverse * powers[-1])
        spreads.append(spread * spreads[-1])
    moments = [0.0, 0.0]
    for j in range(1, 5):
        moments.append(fmuladd(-beta2, INVERSES[j + 1], INVERSES[j]) * powers[j])
    _, _, m2, m3, m4, m5 = moments
    second = m3 * spreads[3]
    third = fmuladd(fmuladd(3 * m2, m2, m4), spreads[4], -3.0)
    fourth = fmuladd(fmuladd(10 * m2, m3, m5), spreads[5], -(10 * second))
    square = second * second
    raw = (second, third, fourth, square, second * third, second * square)
    return spread, [term * by for term, by in zip(raw, EDGEWORTH, strict=True)]


def _hermite(x: float) -> list[float]:
    """Hermite's polynomials of ``x`` from the first to the ninth, after a nought."""
    made = [0.0, x, fmuladd(x, x, -1.0)]
    for k in range(2, 9):
        made.append(fmuladd(x, made[k], -(k * made[k - 1])))
    return made


def _edgeworth(kappa: float, beta2: float) -> _Shape:
    """The shape from ``kappa`` of 0.29 on: a Gaussian, put right by its next moments."""
    root = 1.0 / math.sqrt(kappa)
    low, high = _edgeworth_ends(kappa, beta2, root)
    shift = math.log(kappa) + beta2 + 0.42278434
    spread, terms = _edgeworth_terms(kappa, beta2, root)
    scale = _NORMAL * spread

    def curve(at: float) -> float:
        x = (at + shift) * spread
        h = _hermite(x)
        total = fmuladd(terms[5], h[9], 1.0)
        for k in range(5):
            total = fmuladd(terms[k], h[k + 3], total)
        return scale * math.exp(-0.5 * x * x) * max(total, 0.0)

    return _Shape(low, high, 100, curve)


def _products(kappa: float, beta2: float, low: float, high: float) -> tuple[float, ...]:
    """The products the fits are sums of, for a range of ``kappa`` fitted from ``low`` to
    ``high``: Chebyshev's polynomials of it and of ``beta``, each brought to within one."""
    x = fmuladd(kappa - high, 2 / (high - low), 1.0)
    y = fmuladd(math.sqrt(beta2) - 1.0, 2 / (1.0 - 0.05), 1.0)
    x2, y2 = fmuladd(2 * x, x, -1.0), fmuladd(2 * y, y, -1.0)
    x3, y3 = fmuladd(2 * x, x2, -x), fmuladd(2 * y, y2, -y)
    return 1.0, x, x2, x3, y, y2, y3, x * y, x2 * y, x3 * y, y2 * x, y3 * x, x2 * y2


def _fitted(fits: Fits, products: tuple[float, ...]) -> dict[int, float]:
    """Every parameter of ``fits``, summed in the order it is written."""
    made = {}
    for number, row in fits.items():
        total = row[0]
        for by, product in zip(row[1:], products[1:], strict=True):
            total = fmuladd(by, product, total)
        made[number] = total
    return made


def _moyal(p: dict[int, float]) -> Callable[[float], float]:
    """A Moyal function with a square put to each of its exponents."""

    def curve(at: float) -> float:
        square = at * at
        inner = p[3] * math.exp(-p[4] * fmuladd(p[6], square, at))
        return p[1] * math.exp(fmuladd(-p[2], fmuladd(p[5], square, at), -inner))

    return curve


def _tailed(p: dict[int, float]) -> Callable[[float], float]:
    """A Moyal function up to the seventh parameter, and a falling tail from it: one that
    meets it there and leaves the right area under what is left."""
    join, high = p[7], p[8]
    body = _moyal(p)
    x = (join - high) / (join * high)
    y = 1.0 / math.log(high / join)
    square = join * join
    inner = p[3] * math.exp(-p[4] * fmuladd(p[6], square, join))
    peak = math.exp(fmuladd(-p[2], fmuladd(p[5], square, join), -inner))
    steep = square * fmuladd(p[1], peak, -(_BEYOND * y / join)) / fmuladd(x * y, join, 1.0)
    flat = fmuladd(x, steep, _BEYOND) * y

    def curve(at: float) -> float:
        if at < join:
            return body(at)
        inverse = 1.0 / at
        return fmuladd(steep, inverse, flat) * inverse

    return curve


def _landau(high: float) -> Callable[[float], float]:
    """Landau's density, with all but half a per cent of its area below ``high``."""
    scale = 0.995 / landau_cdf(high)
    return lambda at: scale * landau_pdf(at)


@functools.lru_cache(maxsize=64)
def _shape(kappa: float, beta2: float) -> _Shape:
    """``VAVSET``: the shape for a ``kappa`` within :data:`KAPPA`."""
    if kappa >= 0.29:
        return _edgeworth(kappa, beta2)
    if kappa >= 0.22:
        p = _fitted(HIGH, _products(kappa, beta2, 0.22, 0.3))
        return _Shape(-3.05, p[8], 150, _moyal(p))
    if kappa >= 0.12:
        p = _fitted(MIDDLE, _products(kappa, beta2, 0.12, 0.2))
        return _Shape(-3.04, p[8], 200, _tailed(p))
    p = _fitted(LOW, _products(kappa, beta2, 0.02, 0.1))
    return _Shape(-3.03, p[8], 200, _tailed(p) if kappa >= 0.02 else _landau(p[8]))


@functools.lru_cache(maxsize=64)
def _integral(kappa: float, beta2: float) -> tuple[float, ...]:
    """The density's integral up to each step from its low end, by the trapezium rule."""
    shape = _shape(kappa, beta2)
    step = (shape.high - shape.low) / shape.steps
    at, total, before = shape.low, 0.0, shape.density(shape.low)
    sums = [0.0]
    for _ in range(shape.steps):
        at += step
        here = shape.density(at)
        total = total + before + here
        sums.append(total)
        before = here
    return tuple(each * (0.5 * step) for each in sums)


def _told(function: Callable[[float, float, float], float], x: float, kappa: float,
          beta2: float) -> float:  # fmt: skip
    """``function`` of one point, or not a number for a ``beta2`` - one below nought, or of
    two and more - that a fit may try and that the formulas make no density of."""
    try:
        return function(x, kappa, beta2)
    except (ArithmeticError, ValueError):
        return math.nan


def _density(x: float, kappa: float, beta2: float) -> float:
    """The density at one point."""
    return _shape(kappa, beta2).density(x)


def _cumulative(x: float, kappa: float, beta2: float) -> float:
    """The integral up to one point, along a straight line between two steps of the table."""
    shape = _shape(kappa, beta2)
    if x < shape.low:
        return 0.0
    if x >= shape.high:
        return 1.0
    step = (shape.high - shape.low) / shape.steps
    per = 1.0 / step
    table = _integral(kappa, beta2)
    along = x - shape.low
    k = min(int(along * per), shape.steps - 1)
    slope = fmuladd(-k, step, along) * (table[k + 1] - table[k])
    return min(fmuladd(slope, per, table[k]), 1.0)


def _each(function: Callable[[float, float, float], float], x: Any, kappa: float,
          beta2: float) -> Any:  # fmt: skip
    """``function`` of a number or of each number of an array; nought for a ``kappa`` the
    approximation was not made for, where ROOT says so and works on with whatever was in
    memory."""
    if not KAPPA[0] <= kappa <= KAPPA[1]:
        return 0.0 if np.ndim(x) == 0 else np.zeros(np.shape(x))
    if np.ndim(x) == 0:
        return _told(function, float(x), float(kappa), float(beta2))
    given = np.asarray(x, dtype=np.float64)
    told = (_told(function, float(v), float(kappa), float(beta2)) for v in given.ravel())
    return np.fromiter(told, np.float64, given.size).reshape(given.shape)


def vavilov_pdf(x: Any, kappa: float, beta2: float) -> Any:
    """``TMath::Vavilov(x, kappa, beta2)``: the density of the energy loss."""
    return _each(_density, x, kappa, beta2)


def vavilov_cdf(x: Any, kappa: float, beta2: float) -> Any:
    """``TMath::VavilovI(x, kappa, beta2)``: the chance of a loss below ``x``."""
    return _each(_cumulative, x, kappa, beta2)


def _bessel_i_series(nu: float, z: float) -> float:
    """Modified Bessel function ``I_nu(z)`` for ``z >= 0`` via power series."""
    if z == 0.0:
        return 1.0 if nu == 0.0 else 0.0
    quarter = 0.25 * z * z
    term = math.exp(nu * math.log(0.5 * z) - math.lgamma(nu + 1.0))
    total, m = term, 0
    while term > total * 1e-16 or m < quarter:
        m += 1
        term *= quarter / (m * (m + nu))
        total += term
    return total


def noncentral_chisquared_pdf(x: float, r: float, lam: float) -> float:
    """``ROOT::Math::noncentral_chisquared_pdf(x, r, lambda)``: MathMore Bessel-series PDF."""
    xv, rv, lv = float(x), float(r), float(lam)
    if xv <= 0.0:
        return 0.0
    if lv <= 0.0:
        half_r = 0.5 * rv
        exponent = (
            (half_r - 1.0) * math.log(xv) - 0.5 * xv - half_r * math.log(2.0) - math.lgamma(half_r)
        )
        return float(math.exp(exponent))
    z = math.sqrt(lv * xv)
    scale = (xv / lv) ** (0.25 * rv - 0.5)
    return float(0.5 * math.exp(-0.5 * (xv + lv)) * scale * _bessel_i_series(0.5 * rv - 1.0, z))
