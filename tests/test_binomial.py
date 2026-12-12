"""Efficiencies fitted by their binomial likelihood, with the numbers ROOT 6.40.04 has."""

from __future__ import annotations

import math

import numpy as np
import pytest
from pymaths.contraction import CONTRACTS

from pyfit import Function
from pyfit.fit.binomial import fit_efficiency, negative_log_likelihood
from pyfit.function import numeric

PASSED = np.array([0, 1, 4, 9, 14, 21, 25, 24, 30, 22, 18], dtype=np.float64)
TOTAL = np.array([5, 9, 14, 21, 24, 30, 31, 28, 33, 24, 18], dtype=np.float64)
CENTRES = 12.5 + 5.0 * np.arange(11)
TURN_ON = "[0]/(1+exp(([1]-x)/[2]))"
#: ROOT's numbers are to the last bit where the compiler fuses as it did for them.
REL = 0.0 if CONTRACTS else 1e-12


def at(*parameters: float) -> np.ndarray:
    return Function("f", TURN_ON, range=(10, 70), parameters=parameters)(CENTRES)


def fitted(count: int = 11, **options):
    shape = Function("f", TURN_ON, range=(10, 70), parameters=[0.5, 15.0, 2.0])
    return fit_efficiency(lambda p: shape.evaluate(CENTRES[:count], p), PASSED[:count],
                          TOTAL[:count], [0.5, 15.0, 2.0], names=("p0", "p1", "p2"),
                          errors=[0.1, 1.0, 0.6], **options)  # fmt: skip


@pytest.mark.parametrize(
    ("parameters", "wanted"),
    [((0.5, 15, 2), 55.770357321894231), ((0.9, 25, 6), 5.437005619645392)],
)
def test_the_likelihood_is_root_s(parameters, wanted) -> None:
    assert negative_log_likelihood(PASSED, TOTAL, at(*parameters)) == pytest.approx(
        wanted, rel=REL, abs=0
    )


@pytest.mark.parametrize(
    ("parameters", "wanted"),
    [((1.2, 20, 5), 1.8200000000000003e32), ((-0.1, 20, 5), 2.5900000000000001e32)],
)
def test_an_efficiency_that_cannot_be_is_charged_by_the_fullest_bin_so_far(
    parameters, wanted
) -> None:
    found = negative_log_likelihood(PASSED, TOTAL, at(*parameters))
    assert found == pytest.approx(wanted, rel=1e-15)


def test_a_fit_finds_root_s_parameters_in_root_s_calls() -> None:
    found = fitted()
    assert found.parameters == pytest.approx(
        [0.9742731875925128, 30.268140363515016, 7.8802489328768131], rel=1e-9
    )
    assert found.errors == pytest.approx(
        [0.059326957145516057, 2.0881951024113152, 2.2257174372608017], rel=1e-6
    )
    assert (found.nfev, found.ndf, found.npoints) == (112, 8, 11)
    assert found.chi2 == 2 * found.fcn
    assert found.chi2 == pytest.approx(3.2993181992728995, rel=1e-12)


def test_a_parameter_held_is_no_loss_of_freedom() -> None:
    found = fitted(fixed=[False, False, True])
    assert found.ndf == 9
    assert found.errors[2] == 0.0
    assert fitted(2).ndf == 0


def by_halves(f, pairs, epsrel):
    """A rule of its own, which says what precision it was asked for."""
    return [0.5 * (high - low) * (f(np.array([low]))[0] + f(np.array([high]))[0]) + epsrel
            for low, high in pairs]  # fmt: skip


@pytest.fixture
def other_rule():
    numeric.integrate_by(by_halves)
    yield
    numeric.integrate_by(None)


def test_every_bin_is_integrated_as_one_range_is() -> None:
    shape = Function("f", TURN_ON, range=(10, 70), parameters=[0.9, 25.0, 6.0])
    lows, highs = np.arange(10.0, 60.0, 10.0), np.arange(20.0, 70.0, 10.0)
    each = [shape.integral(a, b) for a, b in zip(lows, highs, strict=True)]
    assert shape.integrals(lows, highs).tolist() == each
    line = Function("l", "pol1", range=(0, 1), parameters=[1.0, 2.0])
    assert line.integrals([0.0, 1.0], [1.0, 2.0]).tolist() == pytest.approx([2.0, 4.0])
    assert shape.integral(10, 20, 0.0) == pytest.approx(each[0], rel=1e-9)


def test_a_function_is_integrated_by_the_rule_chosen_but_a_closed_form_by_none(other_rule) -> None:
    shape = Function("f", "x*x", range=(0, 2))
    assert shape.integral(0, 2, 0.25) == 4.25
    assert shape.integrals([0.0, 1.0], [1.0, 2.0], 0.0).tolist() == [0.5, 2.5]
    line = Function("l", "expo", range=(0, 1), parameters=[0.0, 1.0])
    assert line.integral(0, 1) == pytest.approx(math.e - 1)


def test_a_function_divided_by_its_integral_is_integrated_so() -> None:
    bell = Function("n", "gausn", range=(-5, 5), parameters=[1.0, 0.0, 1.0])
    bell.normalized = True
    assert bell.integrals([-5.0], [5.0])[0] == pytest.approx(1.0)
