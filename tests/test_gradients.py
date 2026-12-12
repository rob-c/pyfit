"""Option ``G``: a fit that follows the model's own derivatives, with ROOT 6.40.04's numbers."""

from __future__ import annotations

import numpy as np
import pytest
from pyhist import Histogram
from pyminuit.program import Driver

from pyfit import Function, Graph, fit_object
from pyfit.fit import defaults
from pyfit.function.numeric import settled_slope

COUNTS = [3, 9, 22, 48, 81, 97, 104, 78, 45, 27, 8, 2]
#: Written so that it is no ``gaus``, whose starting values a fit would guess for itself.
BELL = "[0]*exp(-0.5*((x-[1])*(x-[1]))/([2]*[2]))"
#: What a probe's errors agree to: the curvature of a formula ROOT has compiled, and the last
#: digits of a two-point one that no two machines share.
CLOSE, MEASURED = 1e-7, 2e-6


def observed() -> Histogram:
    counts = np.array(COUNTS, dtype=np.float64)
    return Histogram.new("h", np.linspace(-3.0, 3.0, 13), counts, variances=counts)


def bell(held: bool = False) -> Function:
    f = Function("f", BELL, range=(-3.0, 3.0), parameters=[90.0, 0.2, 1.1])
    if held:
        f.set_limits(1, -1.0, 1.0)
        f.fix(0, 100.0)
    return f


def test_it_takes_the_calls_and_reaches_the_digits_of_roots(capsys) -> None:
    """The Hessian too: with it MIGRAD differences nothing and needs no HESSE."""
    for option, calls, least, sigma, error in (
        ("SNQG", 12, 1.436291568, 1.008358014, 0.033415386),
        ("SNQLG", 12, 0.7385309092, 1.011325743, 0.033664301),
        ("SNQEG", 12, 1.436291568, 1.008358014, 0.033415386),
        # ROOT's gradient of a Pearson chi-square is Neyman's, and the fit fails by it
        ("SNQPG", 33, 1.499689212, 1.010472119, 0.013088941),
        # ...and it has no Hessian of a bin's integral: all zero, the errors mean nothing
        ("SNQIG", 65, 1.436103188, 0.9979539429, 1.9999999),
    ):
        found = fit_object(observed(), bell(), option)
        assert found.nfev == calls
        assert found.valid == ("P" not in option)
        assert [found.fcn, found.parameters[2]] == pytest.approx([least, sigma], rel=CLOSE)
        assert found.errors[2] == pytest.approx(error, rel=CLOSE)


def test_a_parameter_held_or_bounded_is_left_out_or_bent() -> None:
    for option, calls, mean, errors in (
        ("SNQG", 8, -0.004300937118, [0.045368154, 0.027208312]),
        ("SNQLG", 7, -0.0009767714846, [0.045427237, 0.027873963]),
    ):
        found = fit_object(observed(), bell(held=True), option)
        assert found.nfev == calls
        assert found.parameters[:2] == pytest.approx([100.0, mean], rel=CLOSE)
        assert found.errors[1:] == pytest.approx(errors, rel=CLOSE)


def test_a_model_that_is_no_formula_has_a_gradient_and_no_hessian() -> None:
    def model(x, p):
        return p[0] * np.exp(-0.5 * ((x - p[1]) / p[2]) ** 2)

    f = Function.from_callable("f", model, 3, range=(-3.0, 3.0))
    assert f.curvature([0.5]) is None
    f.parameters = [90.0, 0.2, 1.1]
    found = fit_object(observed(), f, "SNQG")
    assert found.nfev == 54
    assert found.errors[2] == pytest.approx(0.033421736, rel=MEASURED)


def test_the_older_minuit_is_given_the_gradient(monkeypatch) -> None:
    monkeypatch.setattr(Driver, "shared", None)
    for name, value in defaults.DEFAULTS.items():
        monkeypatch.setitem(defaults.DEFAULTS, name, value)
    defaults.set_minimizer("Minuit", "Migrad")
    found = fit_object(observed(), bell(), "SNQG")
    assert found.nfev == 45
    assert found.parameters[2] == pytest.approx(1.008333854, rel=CLOSE)
    assert found.errors[2] == pytest.approx(0.033625036, rel=CLOSE)


def test_errors_in_the_coordinates_leave_no_gradient_to_follow() -> None:
    x = np.arange(5.0)
    graph = Graph.new("g", x, x * x + 1, xerr=np.full(5, 0.1), yerr=np.full(5, 0.2))
    told, untold = (fit_object(graph, "[0]+[1]*x*x", option) for option in ("SNQG", "SNQ"))
    assert (told.nfev, told.fcn) == (untold.nfev, untold.fcn)


def curved(u, height, width):
    """The second derivatives of a bell ``u`` widths from its mean, worked out by hand."""
    g = np.exp(-0.5 * u * u)
    by_height = [0 * g, g * u / width, g * u * u / width]
    scale = height * g / width**2
    mixed = scale * (u**3 - 2 * u)
    by_mean = [by_height[1], scale * (u * u - 1), mixed]
    return np.array([by_height, by_mean, [by_height[2], mixed, scale * (u**4 - 3 * u * u)]])


def test_second_derivatives_are_exact_to_ten_figures_wherever_the_peak_stands() -> None:
    for mean in (0.3, 1e6):
        f = Function("f", BELL)
        points = mean + np.array([-0.7, 0.4, 2.0])
        found = f.curvature(points, [5.0, mean, 1.5])
        # a mean of a million is itself known to 1e-10 of the width
        close = 1e-10 if mean < 1 else 1e-6
        assert found == pytest.approx(curved((points - mean) / 1.5, 5.0, 1.5), abs=close)


def test_a_function_whose_slopes_are_not_known_exactly_has_no_second_ones() -> None:
    assert Function("f", "tgamma([0]*x)").curvature([1.0], [2.0]) is None


def test_a_slope_is_settled_row_by_row() -> None:
    def function(at):
        return np.array([np.sin(1e3 * at[0:1]), 5 * at[0:1], np.full(1, np.nan)])

    with np.errstate(invalid="ignore"):
        found = settled_slope(function, [0.0], 0)
    assert found[:2, 0] == pytest.approx([1e3, 5.0], rel=1e-10)
    assert np.isnan(found[2, 0])
