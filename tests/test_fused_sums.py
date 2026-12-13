"""A formula's sums of products rounded once, as compiled C++ rounds them on arm64.

The values are ROOT 6.40.04's on an arm64 Mac, of ``TF1::Eval`` at one point.
"""

from __future__ import annotations

import platform

import numpy as np
import pytest
from pymaths.contraction import contracts

from pyfit.function import Function, nodes

#: Where the formulas are evaluated, and with what for each of their parameters in turn.
X = float.fromhex("0x1.3f75eca800048p+0")
PARAMETERS = [1.3, 0.7, 0.9, -0.31, 2.1, 0.05, 0.4]
ROOTS = [
    ("expo+[2]*x", "0x1.3d31b368d5b83p+3"),
    ("[0]*x+[1]", "0x1.293fd9d3999c8p+1"),
    ("[0]-[1]*x", "0x1.b4b5cfc33326bp-2"),
    ("[0]*x-[1]*x*x", "0x1.107bdc5931e9ep-1"),
    ("-([0]*x)+[1]", "-0x1.d8329a8199a56p-1"),
    ("2*3*x+1", "0x1.0f98717e00036p+3"),
    ("x/3+x*[0]", "0x1.04e492560003bp+1"),
    ("(x*[0]+1)*(x-[1]*3)", "-0x1.1e02592ca3f7cp+1"),
    ("[0]*exp(-x/[1])+[2]", "0x1.1e5f06cff8723p+0"),
    ("x*x+x*x", "0x1.8ea71a1cdc617p+1"),
    ("[0]+(+x*[1])", "0x1.163612d46668p+1"),
    ("x*[0]>1 ? x*[0]-1 : 1-[0]*x", "0x1.3e9900e8000bcp-1"),
    ("landau+[3]*x", "-0x1.6b22a4b56be1fp-3"),
    ("cheb3", "0x1.69e9aa956d58ap+1"),
    ("[0]*(1-x/[1])+[2]*(x*2+1)", "0x1.1078f93d07505p+1"),
    ("-(x*[0]+[1])+x", "-0x1.1309c6ff33348p+0"),
    ("x-(-[0]*x)", "0x1.6f61368e00053p+1"),
    ("landau", "0x1.ad20877a94293p-3"),
]


def made(formula: str) -> Function:
    count = len(Function("f", formula).parameter_names)
    return Function("f", formula, parameters=PARAMETERS[:count])


@pytest.mark.skipif(not contracts(platform.machine()), reason="nothing is fused here")
@pytest.mark.parametrize(("formula", "value"), ROOTS)
def test_a_formula_is_rounded_as_root_rounds_it_where_the_machine_fuses(
    formula: str, value: str
) -> None:
    assert float(made(formula)(X)).hex() == float.fromhex(value).hex()


@pytest.mark.parametrize("fused", [True, False])
@pytest.mark.parametrize(("formula", "value"), ROOTS)
def test_fused_or_not_a_formula_is_the_same_but_for_its_last_digits(
    formula: str, value: str, fused: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Near nought a rounding of the terms is seen further up than in the last digit."""
    monkeypatch.setattr(nodes, "CONTRACTS", fused)
    assert float(made(formula)(X)) == pytest.approx(float.fromhex(value), rel=1e-14)


@pytest.mark.parametrize(
    ("formula", "kept"),
    [("[0]*x+[1]*x", 1), ("x/[0]+1", 0), ("2*3+x", 0), ("x+(-([0]*x))", 1), ("-x+[0]", 0),
     ("!(x*2)+x", 0), ("x*[0]/2-x", 0)],
)  # fmt: skip
def test_only_a_product_that_is_itself_a_term_is_fused(
    formula: str, kept: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Not a quotient, nor a product of two numbers, which the compiler works out."""
    monkeypatch.setattr(nodes, "CONTRACTS", True)
    tree = made(formula)._tree
    assert sum(isinstance(node, nodes.Fused) for node in tree.walk()) == kept


@pytest.mark.parametrize("formula", ["[0]*x+[1]", "[1]-[0]*x", "[0]*x-[1]*x", "-([0]*x)-[1]",
                                     "x-(-([0]*x))"])  # fmt: skip
def test_a_fused_sum_has_the_derivative_of_the_sum(
    formula: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    at = np.array([0.5, 2.0])
    found = []
    for fused in (True, False):
        monkeypatch.setattr(nodes, "CONTRACTS", fused)
        function = made(formula)
        tree, env = function._tree, nodes.Env([at], np.array([1.5, 2.5]))
        found.append([np.broadcast_to(tree.dual(env, k)[1], at.shape).tolist() for k in (0, 1)])
        assert tree.dual(env, 0)[0].tolist() == tree.evaluate(env).tolist()
    assert found[0] == found[1]
