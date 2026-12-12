"""Fumili, for a fit when it is the default minimiser: ROOT has two, and they differ.

``"Fumili"`` is the program, ``TFumili``; ``"Fumili2"``, or ``"Minuit2"`` with the algorithm
``"Fumili"``, is Minuit2's. Both ask the chi-square or the likelihood for its gradient and a
Hessian of the model's first derivatives, so neither can minimise a function that is no sum
over points.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from pyminuit import fumili_program

from ..function.numeric import quiet_arithmetic
from . import minuit
from .defaults import DEFAULTS, minimizer_algo, minimizer_type
from .result import FitResult

__all__ = ["PROGRAM", "SECOND", "chosen", "minimize"]

#: The two, as a fit's result names the one that made it.
PROGRAM, SECOND = "Fumili", "Minuit2 / Fumili"


def chosen() -> str:
    """Which of the two the default minimiser is, or nothing for any other."""
    kind = minimizer_type()
    if kind in ("Fumili", "TFumili"):
        return PROGRAM
    second = kind == "Minuit2" and minimizer_algo().lower() in ("fumili", "fumili2")
    return SECOND if second or kind == "Fumili2" else ""


def minimize(
    fcn: Callable[[Any], float],
    x0: Any,
    products: Callable[[Any], tuple[Any, Any]] | None,
    *,
    likelihood: bool = False,
    **asked: Any,
) -> FitResult:
    """Minimise ``fcn(params)`` from ``x0`` by the one chosen.

    ``products`` is the gradient and the Hessian of it, and ``asked`` what
    :func:`pyfit.fit.minuit.minimize` takes. ``likelihood`` says that ``fcn`` is one, which the
    program counts and scales its own way.
    """
    if products is None:
        raise ValueError(
            f"{chosen()} minimises a sum over points whose errors are in the value alone: it "
            "cannot minimise this function. Choose another minimiser for it, "
            "ROOT::Math::MinimizerOptions::SetDefaultMinimizer(\"Minuit2\") for one."
        )
    if chosen() == SECOND:
        found = minuit.minimize(fcn, x0, products=products, **asked)
        found.minimizer = SECOND
        return found
    return _by_the_program(fcn, x0, products, likelihood, asked)


def _by_the_program(
    fcn: Callable[[Any], float], x0: Any, products: Any, likelihood: bool, asked: dict[str, Any]
) -> FitResult:
    """``TFumiliMinimizer::Minimize``: the value halved, for the program knows no error
    definition, and doubled again where it is said.

    Of a chi-square the gradient and the Hessian are halved as well, and of a likelihood they
    are not, though its value is: so ROOT has it, and only how a step is cut depends on it.
    ROOT counts a call for being asked, one for the points and, for a likelihood, whose value
    is not the sum it makes of them, one more.
    """
    calls, share = 0, 1.0 if likelihood else 0.5

    def halved(values: list[float]) -> tuple[float, Any, Any]:
        nonlocal calls
        calls += 3 if likelihood else 2
        at = np.array(values)
        gradient, hessian = products(at)
        return 0.5 * fcn(at), np.multiply(gradient, share), np.multiply(hessian, share)

    fixed: Sequence[bool] = asked["fixed"]
    with quiet_arithmetic():
        found = fumili_program.minimise(halved, x0, limits=asked["limits"], fixed=fixed,
                                        tolerance=float(DEFAULTS["Tolerance"]),
                                        iterations=int(asked["ncall"]))  # fmt: skip
    return FitResult(
        parameters=found.values,
        errors=found.errors,
        covariance=found.covariance,
        names=asked["names"],
        fcn=2.0 * found.fcn,
        edm=found.slope,
        nfev=calls,
        status=found.status,
        valid=found.status == 0,
        fixed=fixed,
        bounded=[pair is not None and not flag
                 for pair, flag in zip(asked["limits"], fixed, strict=True)],
        minimizer=PROGRAM,
    )  # fmt: skip
