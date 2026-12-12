"""``Function.quantiles``, against ``TF1::GetQuantiles`` of ROOT 6.40.04."""

from __future__ import annotations

import pytest

from pyfit.function import Function

SHARES = [0, 0.01, 0.25, 0.5, 0.75, 0.9, 0.999, 1, 0.5000001]


@pytest.mark.parametrize(
    ("formula", "span", "npx", "values"),
    [
        ("exp(-x)", (0, 10), 100, [0, 0.01005572174055378, 0.2876599540268216, 0.693097013214238,
                                   1.3861507831874662, 2.3021782158080559, 6.863393954777167, 10,
                                   0.69309721330121188]),
        # Twice as many steps as shares, though four were asked for; a flat one has no curvature.
        ("1", (0, 4), 4, [0, 0.04, 0.98765432098765427, 2, 3.001763668430335, 3.6049382716049383,
                          3.9753086419753085, 4, 2]),
        # A share ending a step where the function is nothing is at the step's far end.
        ("(x>1)*(x<2)", (0, 3), 30, [1, 1.01, 1.26, 1.48, 1.7533333333333334, 1.896,
                                     1.9989473684210528, 3, 1.5]),
    ],
)  # fmt: skip
def test_the_quantiles_of_a_density_are_root_s(formula, span, npx, values) -> None:
    f = Function("f", formula, range=span)
    f._f1["fNpx"] = npx
    found = f.quantiles(SHARES)
    assert found.values.tolist() == pytest.approx(values, rel=1e-12, abs=1e-15)
    assert found.negative == 0


def test_a_step_the_function_starts_from_nothing_in_is_all_curve() -> None:
    f = Function("f", "x", range=(0, 1))
    f._f1["fNpx"] = 10
    assert f.quantiles([0.0001, 0.005]).values.tolist() == pytest.approx([0.01, 0.005**0.5])


def test_a_function_of_nothing_has_no_quantiles() -> None:
    with pytest.raises(ValueError, match="Integral of function is zero"):
        Function("f", "0*x", range=(0, 1)).quantiles([0.5])
