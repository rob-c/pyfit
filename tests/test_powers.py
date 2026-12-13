"""How a formula's powers are written out: each answer is ``GetExpFormula()`` of ROOT 6.40.04."""

from __future__ import annotations

import pytest

from pyfit.function import Function
from pyfit.function.powers import powers
from pyfit.function.shapes import expand, recognised


@pytest.mark.parametrize(
    ("formula", "written"),
    [
        ("1./x+0.2*y^2", "1./x+0.2*TMath::Sq(y)"),
        ("[0]*x^2.5+x**3", "[p0]*pow(x,2.5)+pow(x,3)"),
        ("sqrt(x)^2", "TMath::Sq(sqrt(x))"),
        ("(x+1)^2", "TMath::Sq((x+1))"),
        ("x^2.0", "pow(x,2.0)"),
        ("x^-2", "pow(x,-2)"),
        ("x^(x+1)", "pow(x,(x+1))"),
        ("x^sin(x+y)*2", "pow(x,sin(x+y))*2"),
        ("exp(-x^2)", "exp(-TMath::Sq(x))"),
        ("x^2^3", "pow(x,pow(2,3))"),
        ("x^[0]", "pow(x,[p0])"),
        ("1.e-2^x", "pow(1.e-2,x)"),
        ("x*1.5e+2^y", "x*pow(1.5e+2,y)"),
        ("2e3^x", "pow(2e3,x)"),
        ("x^1.e-2", "pow(x,1.e-2)"),
        ("x^1e2", "pow(x,1e2)"),
        ("((x+1)*(y+2))^3", "pow(((x+1)*(y+2)),3)"),
        ("(x^2+y^2)^0.5", "pow((TMath::Sq(x)+TMath::Sq(y)),0.5)"),
        ("pol0", "[p0]"),
        ("pol3(y,1)", "([p1]+[p2]*y+[p3]*TMath::Sq(y)+[p4]*pow(y,3))"),
        (
            "xyzgaus",
            "[Constant]*exp(-0.5*pow(((x-[MeanX])/[SigmaX]),2 )- 0.5*pow(((y-[MeanY])/[SigmaY]),2 )"
            "- 0.5*TMath::Sq(((z-[MeanZ])/[SigmaZ])))",
        ),
    ],
)
def test_a_power_is_written_as_root_writes_it(formula, written):
    assert expand(formula).text == written


def test_a_comma_ends_a_power_where_root_has_no_formula():
    """ROOT makes ``max(pow(x,2,y))`` of this one, and then cannot compile it."""
    assert powers("max(x^2,y)+max(y,x^3)") == "max(TMath::Sq(x),y)+max(y,pow(x,3))"


def test_a_caret_in_a_parameters_name_is_not_a_power():
    assert powers("[a^b]*x") == "[a^b]*x"


def test_what_has_no_base_or_no_exponent_is_left_to_the_parser_to_refuse():
    assert powers("^2") == "^2"
    assert powers("x^") == "pow(x,)"
    assert powers(")^2") == "TMath::Sq())"


def test_a_shape_an_older_root_wrote_is_still_recognised():
    cubic = "([p0]+[p1]*x+[p2]*TMath::Sq(x)+[p3]*TMath::Power(x,3))"
    assert recognised(cubic, ("p0", "p1", "p2", "p3")) == "pol3"
    names = ("Constant", "MeanX", "SigmaX", "MeanY", "SigmaY")
    assert recognised(expand("xygaus").text, names) == "xygaus"


def test_a_formula_keeps_the_text_it_was_given_as_its_title():
    function = Function("f", "x+[0]*x^3", parameters=[2.0])
    assert (function.title, function.formula) == ("x+[0]*x^3", "x+[p0]*pow(x,3)")
    assert float(function(3.0)) == 57.0


def test_a_predefined_parabola_is_evaluated_with_nothing_but_the_engine() -> None:
    """Its square is ``TMath::Sq``, which no other project has to tell it of."""
    assert Function("f", "pol2", parameters=[1.0, 2.0, 3.0])(2.0) == 17.0
