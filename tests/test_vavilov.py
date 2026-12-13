"""Vavilov's distribution against ROOT 6.40.04's own, which ``tests/data/vavilov.C`` printed."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from pymaths.contraction import CONTRACTS

from pyfit.function import Function, vavilov
from pyfit.function.vavilov import vavilov_cdf, vavilov_pdf

ROOTS = np.loadtxt(Path(__file__).parent / "data" / "vavilov-arm64-6.40.txt")
#: ROOT's numbers were printed where a multiply-add is fused. Elsewhere some dozens of them
#: round twice, and the sums of a fit lose a figure or two where its terms cancel.
CLOSE = {"rtol": 0.0, "atol": 0.0} if CONTRACTS else {"rtol": 1e-11, "atol": 1e-15}

#: The same for two numbers on their own.
PAST = {"rel": CLOSE["rtol"], "abs": CLOSE["atol"]}


@pytest.mark.parametrize("kappa", np.unique(ROOTS[:, 0]))
def test_the_density_and_its_integral_are_roots_for_every_shape(kappa: float) -> None:
    for beta2 in np.unique(ROOTS[:, 1]):
        rows = ROOTS[(ROOTS[:, 0] == kappa) & (ROOTS[:, 1] == beta2)]
        _, _, x, density, below = rows.T
        np.testing.assert_allclose(vavilov_pdf(x, kappa, beta2), density, **CLOSE)
        np.testing.assert_allclose(vavilov_cdf(x, kappa, beta2), below, **CLOSE)


def test_a_number_gives_a_number_and_an_array_one_of_its_own_shape() -> None:
    x = np.array([[-1.0, 0.5], [2.0, 30.0]])
    for function in (vavilov_pdf, vavilov_cdf):
        made = function(x, 0.2, 0.5)
        assert made.tolist() == [[function(v, 0.2, 0.5) for v in row] for row in x]
        assert isinstance(function(0.5, 0.2, 0.5), float)


@pytest.mark.parametrize("kappa", [0.0099, 12.1, -0.1])
def test_a_kappa_the_fits_were_not_made_for_has_no_density(kappa: float) -> None:
    assert (vavilov_pdf(0.0, kappa, 0.5), vavilov_cdf(0.0, kappa, 0.5)) == (0.0, 0.0)
    assert vavilov_pdf(np.zeros((2, 3)), kappa, 0.5).tolist() == [[0.0] * 3] * 2


def test_a_place_between_steps_is_on_the_line_between_them() -> None:
    shape, table = vavilov._shape(0.25, 0.5), vavilov._integral(0.25, 0.5)
    step = (shape.high - shape.low) / shape.steps
    assert len(table) == shape.steps + 1
    halfway = vavilov_cdf(shape.low + 40.5 * step, 0.25, 0.5)
    assert halfway == pytest.approx((table[40] + table[41]) / 2, rel=1e-12)


def test_a_beta_past_one_is_still_worked_out_and_one_past_sense_is_not_a_number() -> None:
    assert vavilov_pdf(-0.2, 0.3, 1.5) == pytest.approx(0.12806421645023913, **PAST)  # ROOT's
    assert vavilov_cdf(-0.2, 0.3, 1.5) == pytest.approx(0.70854177585882139, **PAST)
    for kappa, beta2 in ((0.1, -0.5), (0.02, 3.0), (0.3, 2.0), (0.02, 50.0)):
        assert np.isnan(vavilov_pdf(np.array([0.0, 1.0]), kappa, beta2)).all()
        assert np.isnan(vavilov_cdf(0.0, kappa, beta2))


def test_a_formula_may_name_it() -> None:
    density = Function("f", "[2]*TMath::Vavilov(x, [0], [1])", range=(-3, 11),
                       parameters=[0.3, 0.5, 2.0])  # fmt: skip
    assert float(density(0.6)) == 2.0 * vavilov_pdf(0.6, 0.3, 0.5)
