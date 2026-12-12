"""Minuit, the older of ROOT's two: what a fit runs when the default minimiser is ``"Minuit"``.

Its steps, its count of calls and its own table of the minimum are not Minuit2's, so a fit
asked of it is made by :mod:`pyminuit.program`, set up as ``TMinuitMinimizer`` sets it up.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from pyminuit.program import Driver

from ..function.numeric import quiet_arithmetic
from .defaults import DEFAULTS, minimizer_type
from .result import FitResult

__all__ = ["chosen", "minimize"]

#: ``TMinuitMinimizer``'s names for its methods, in lower case; any other is MIGRAD.
METHODS = {
    "simplex": "simplex",
    "minimize": "minimize",
    "minimizer": "minimize",
    "scan": "scan",
    "seek": "seek",
}


def chosen() -> bool:
    """Whether the default minimiser is the older Minuit."""
    return minimizer_type() == "Minuit"


def _finite(pair: Any) -> tuple[float | None, float | None] | None:
    """One parameter's limits, ``None`` for an end that has none."""
    if pair is None:
        return None
    low, high = (float(end) if np.isfinite(end) else None for end in pair)
    return None if low is None and high is None else (low, high)


def _minos(driver: Driver, names: Sequence[str]) -> dict[str, tuple[float, float]]:
    """The MINOS errors that were to be had, as ``Fitter::CalculateMinosErrors`` keeps them."""
    found = {}
    for at, name in enumerate(names):
        worked, low, high = driver.minos(at)
        if worked:
            found[name] = (low, high)
    return found


def _written(grad: Callable[[Any], Any] | None) -> Callable[[Any, list[float]], None] | None:
    """A gradient as Minuit asks for one: written into the list it hands over."""
    if grad is None:
        return None

    def write(values: Any, into: list[float]) -> None:
        into[:] = [float(each) for each in grad(np.array(values))]

    return write


def minimize(
    fcn: Callable[[Any], float],
    x0: Any,
    *,
    names: Sequence[str],
    errors: Any,
    limits: Sequence[Any],
    fixed: Sequence[bool],
    errordef: float = 1.0,
    minos: bool = False,
    hesse: bool = False,
    ncall: int = 0,
    level: int = 0,
    grad: Callable[[Any], Any] | None = None,
) -> FitResult:
    """Minimise ``fcn(params)`` from ``x0``; the result's ``driver`` is Minuit as it was left.

    The arguments are :func:`pyfit.fit.minuit.minimize`'s, and ``level`` how much Minuit says.
    """
    algorithm = str(DEFAULTS["Algorithm"] or "Migrad")
    driver = Driver(METHODS.get(algorithm.lower(), "migrad"))
    driver.level, driver.max_calls, driver.error_def = level, ncall, errordef
    driver.strategy, driver.tolerance = int(DEFAULTS["Strategy"]), float(DEFAULTS["Tolerance"])
    driver.valid_errors = hesse
    with quiet_arithmetic():
        driver.set_function(lambda values: fcn(np.array(values)), len(names), _written(grad))
        for at, name in enumerate(names):
            bounds = _finite(limits[at])
            driver.set_variable(at, name, float(x0[at]), float(errors[at]), bounds, fixed[at])
        valid = driver.minimise()
        found = _result(driver, names, fixed, limits, valid, f"Minuit / {algorithm}")
        if minos and valid:
            found.minos = _minos(driver, names)
    return found


def _result(driver: Driver, names: Sequence[str], fixed: Sequence[bool], limits: Sequence[Any],
            valid: bool, minimizer: str) -> FitResult:  # fmt: skip
    size = len(names)
    found = FitResult(
        parameters=driver.values,
        errors=driver.errors,
        covariance=driver.covariance or np.zeros((size, size)),
        names=names,
        fcn=driver.minimum,
        edm=driver.edm,
        nfev=driver.calls,
        status=driver.status,
        valid=valid,
        fixed=fixed,
        bounded=[
            _finite(pair) is not None and not flag
            for pair, flag in zip(limits, fixed, strict=True)
        ],
        minimizer=minimizer,
    )
    found.driver = driver
    return found
