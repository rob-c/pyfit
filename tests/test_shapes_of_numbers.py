"""A shape given numbers for some of its parameters: ``gaus(y, 1, [3], [4])``.

The values and the parameters are ROOT 6.40.04's for the same formulas.
"""

from __future__ import annotations

import pytest

from pyfit.errors import FormulaError
from pyfit.function import Function

#: Each formula, its parameters' names, and what it is at x=1, y=2 with them 1.5, 2.5, ...
ROOTS = [
    ("gaus(x,-2,0.5,[0])", ("p0",), -1.8919189378135308),
    ("gaus(x,2e1,.5,[0])", ("p0",), 18.919189378135307),
    ("gaus(x,[1],3,4)", ("p0", "p1"), 2.2062422564614885),
    ("landau(x,1,2,3)", (), 0.1801546762010133),
    ("expo(x,[2],-1.5)", ("p0", "p1", "p2"), 7.3890560989306504),
    ("gaus(x,2,[A],[B])", ("A", "B"), 1.9603973466135105),
    ("gausn(x,[0],0,1)", ("p0",), 0.36295608677871505),
    ("gaus(y,1,[0],[1])", ("p0", "p1"), 0.98019867330675525),
]


@pytest.mark.parametrize(("formula", "names", "value"), ROOTS)
def test_a_number_in_a_parameters_place_is_that_parameters_value(formula, names, value) -> None:
    made = Function("f", formula, parameters=[1.5 + at for at in range(len(names))])
    assert tuple(made.parameter_names) == names
    # the C library's exp, a rounding apart from one platform's to another's
    assert float(made(1.0, 2.0) if "y" in formula else made(1.0)) == pytest.approx(value, rel=4e-16)


@pytest.mark.parametrize("formula", ["pol1(x,[1],3)", "gaus(x,1,2)", "xygaus(1,2,3,4,x)"])
def test_numbers_that_are_not_a_shapes_parameters_are_refused(formula) -> None:
    """Too few of them, something else among them, or a polynomial's, which are places."""
    with pytest.raises(FormulaError, match="a function of its own is TMath::Gaus"):
        Function("f", formula)
