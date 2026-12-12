"""The Landau's cumulative distribution, in every region CERNLIB's ``DISLAN`` has."""

from __future__ import annotations

import pytest
from pymaths.contraction import CONTRACTS

from pyfit.function.analytic import landau_cdf

#: ROOT 6.40.04's ``ROOT::Math::landau_cdf`` on darwin arm64: one point or two in each region.
ROOTS = [
    (-6.3, 2.7788878645910019e-89),
    (-5.9, 1.6372286553043806e-60),
    (-3.1, 3.7747336190094599e-05),
    (-1.7, 0.032079022276115483),
    (-0.4, 0.21478394501302356),
    (0.6, 0.38961979733551177),
    (1.9, 0.56485422933096618),
    (3.3, 0.6853810687967149),
    (5.2, 0.78063465146453193),
    (11.1, 0.894861568305655),
    (17.3, 0.93404733228553538),
    (44.4, 0.97570868883048212),
    (77.7, 0.98646008596755685),
    (240.5, 0.99575321662862581),
    (411.3, 0.99753526757702859),
]


@pytest.mark.parametrize(("v", "expected"), ROOTS)
def test_the_landau_cdf_is_roots_in_every_region(v: float, expected: float) -> None:
    # Where the processor does not fuse, the terms of its ratios round the other way.
    assert landau_cdf(v) == pytest.approx(expected, rel=0.0 if CONTRACTS else 1e-14, abs=0.0)
