"""A formula's value, rounded as ROOT's compiler rounds the same text, and what a fit makes of it.

The numbers are ``TF1::Eval``'s of ROOT 6.40.04 on arm64, where a product is fused with the sum
it is in; elsewhere the two roundings differ in the last place, and so may these.
"""

from __future__ import annotations

import numpy as np
import pytest
from pymaths.contraction import CONTRACTS

from pyfit.function import Function

#: The last place, where this machine's compiler does not fuse.
REL = 0.0 if CONTRACTS else 5e-16

#: Each formula at 0.1, 1.7 and 9.3, with the parameters 0.2, 0.27 and 1.05.
VALUES = [
    ("[0]*x+[1]", ["0x1.28f5c28f5c29p-2", "0x1.3851eb851eb85p-1", "0x1.10a3d70a3d70bp+1"]),
    ("[1]-[0]*x", ["0x1p-2", "-0x1.1eb851eb851ebp-4", "-0x1.970a3d70a3d72p+0"]),
    ("[0]*x-[1]", ["-0x1p-2", "0x1.1eb851eb851ebp-4", "0x1.970a3d70a3d72p+0"]),
    ("[0]*x+[1]*x*x", ["0x1.73eab367a0f91p-6", "0x1.1ecbfb15b573fp+0", "0x1.936594af4f0dap+4"]),
    ("[0]*x-[1]*x*x", ["0x1.1b71758e21966p-6", "-0x1.c2de00d1b7175p-2", "-0x1.57e075f6fd222p+4"]),
    ("x+[0]/x", ["0x1.0cccccccccccdp+1", "0x1.d151515151515p+0", "0x1.2a49c5a49c5a5p+3"]),
    ("[0]+x-[1]", ["0x1.eb851eb851ecp-6", "0x1.a147ae147ae14p+0", "0x1.275c28f5c28f6p+3"]),
    ("-[0]*x+[2]", ["0x1.07ae147ae147bp+0", "0x1.6b851eb851eb9p-1", "-0x1.9eb851eb851edp-1"]),
]


@pytest.mark.parametrize(("formula", "values"), VALUES)
def test_a_product_is_rounded_once_with_the_sum_it_is_in(formula, values) -> None:
    f = Function("f", formula)
    f.parameters = [0.2, 0.27, 1.05][: f.npar]
    found = f.evaluate(np.array([0.1, 1.7, 9.3]))
    assert found.tolist() == pytest.approx([float.fromhex(v) for v in values], rel=REL, abs=0)


def test_a_machine_that_does_not_fuse_rounds_the_product_first(monkeypatch) -> None:
    from pyfit.function import nodes

    monkeypatch.setattr(nodes, "CONTRACTS", False)
    f = Function("f", "[0]*x+[1]")
    f.parameters = [0.2, 0.27]
    assert f(0.1) == 0.2 * 0.1 + 0.27
