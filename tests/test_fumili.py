"""Fits by ROOT's two Fumilis, with the numbers ROOT 6.40.04 has."""

from __future__ import annotations

import platform
import sys

import numpy as np
import pytest
from pyhist import Histogram

from pyfit import Function, Graph, fit_object
from pyfit.fit import defaults, fumili

#: Where ROOT 6.40.04's numbers were printed. Fumili stops on the size of its step, short of
#: the minimum, and its steps follow the last digits of the derivatives: with ``exp`` a unit in
#: the last place out, as another C library or an ``exp`` without fused arithmetic has it, 80
#: fits on ROOT's own machine ended within 1e-4 of the least value, 5e-4 of
#: the mean and 3e-4 of its error of one another.
ROOTS_MACHINE = sys.platform == "darwin" and platform.machine() == "arm64"

COUNTS = [3, 9, 22, 48, 81, 97, 104, 78, 45, 27, 8, 2]
BELL = "[0]*exp(-0.5*((x-[1])*(x-[1]))/([2]*[2]))"


@pytest.fixture(autouse=True)
def restored():
    kept = dict(defaults.DEFAULTS)
    yield
    defaults.DEFAULTS.update(kept)


def fitted(option: str, shape=None):
    counts = np.array(COUNTS, dtype=np.float64)
    observed = Histogram.new("h", np.linspace(-3.0, 3.0, 13), counts, variances=counts)
    f = Function("f", BELL, range=(-3.0, 3.0), parameters=[90.0, 0.2, 1.1])
    if shape is not None:
        shape(f)
    return fit_object(observed, f, option)


def held(f: Function) -> None:
    f.fix(0, 100.0)


def bounded(f: Function) -> None:
    f.set_limits(1, 0.1, 1.0)


@pytest.mark.parametrize(
    ("option", "shape", "calls", "least", "edm", "mean", "error"),
    [
        ("SNQ", None, 22, 1.43629176, -4.63528e-07, -0.003698685867, 0.044720216),
        ("SNQL", None, 33, 0.73852824, -1.16715e-07, -0.0009688369939, 0.044804642),
        ("SNQP", None, 22, 1.49589255, -2.3572e-09, -0.0009791538607, 0.018264309),
        ("SNQI", None, 22, 1.436103359, -7.3346e-07, -0.003698052568, 0.044719339),
        ("SNQG", None, 22, 1.43629176, -4.63539e-07, -0.003698683924, 0.04472023),
        ("SNQ", held, 12, 1.86000683, -2.6341e-06, -0.004399185282, 0.045896812),
        ("SNQ", bounded, 22, 6.759698365, -6.7789e-07, 0.1, 0.047743028),
    ],
)
def test_the_program_fits_as_tfumili_does(option, shape, calls, least, edm, mean, error) -> None:
    defaults.set_minimizer("Fumili", "")
    found = fitted(option, shape)
    assert found.valid
    assert (found.minimizer, found.nfev) == ("Fumili", calls)
    assert found.fcn == pytest.approx(least, rel=1e-7 if ROOTS_MACHINE else 1e-4)
    assert found.edm == pytest.approx(edm, rel=1e-3, abs=0 if ROOTS_MACHINE else 2e-4)
    assert found.parameters[1] == pytest.approx(mean, abs=1e-8 if ROOTS_MACHINE else 5e-4)
    assert found.errors[1] == pytest.approx(error, rel=1e-5 if ROOTS_MACHINE else 3e-4)
    assert not found.minos


@pytest.mark.parametrize(
    ("option", "calls", "least", "edm", "mean", "error"),
    [
        ("SNQ", 4, 1.436291308, 7.47313e-09, -0.003700961764, 0.044720041),
        ("SNQL", 5, 0.7385281986, 1.77693e-08, -0.0009765855516, 0.044805549),
        ("SNQG", 4, 1.436291308, 7.47231e-09, -0.003700947011, 0.044720037),
    ],
)
@pytest.mark.parametrize("asked", [("Fumili2", ""), ("Minuit2", "Fumili")])
def test_minuit2s_fits_as_minuit2s_does(asked, option, calls, least, edm, mean, error) -> None:
    defaults.set_minimizer(*asked)
    found = fitted(option)
    assert found.valid
    assert (found.minimizer, found.nfev) == ("Minuit2 / Fumili", calls)
    assert found.fcn == pytest.approx(least, rel=1e-9)
    assert found.edm == pytest.approx(edm, rel=3e-3)
    assert found.parameters[1] == pytest.approx(mean, abs=1e-7)
    assert found.errors[1] == pytest.approx(error, rel=1e-6)


def test_the_programs_edm_is_not_said_and_minuit2s_report_is_not_its(capsys) -> None:
    defaults.set_minimizer("Fumili", "")
    fitted("SNV")
    lines = capsys.readouterr().out
    assert "Minimizer is Fumili\n" in lines
    assert "Edm" not in lines
    assert "Minuit2Minimizer" not in lines


def test_a_function_that_is_no_sum_over_points_is_refused() -> None:
    defaults.set_minimizer("Fumili", "")
    line = Function("f", "[0]+[1]*x", range=(0.0, 4.0), parameters=[1.0, 1.0])
    wide = Graph.new(
        "g", np.arange(4.0), np.array([0.0, 1.1, 1.9, 3.2]), xerr=[0.1] * 4, yerr=[0.2] * 4
    )
    with pytest.raises(ValueError, match="Fumili minimises a sum over points"):
        fit_object(wide, line, "SNQF")
    with pytest.raises(ValueError, match="Choose another minimiser"):
        fit_object(wide, line, "SNQ", objective=lambda p: float(p[0] ** 2 + p[1] ** 2))


def test_any_other_minimiser_is_neither() -> None:
    defaults.set_minimizer("Minuit2", "Migrad")
    assert fumili.chosen() == ""
