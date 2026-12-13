"""The fit in several variables against ``TMultiDimFit``: every number here is ROOT 6.40.04's.

The points are fractions any machine makes alike, so what ROOT chose and found is to be found
again, to the digits the machine's fused arithmetic leaves.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from pyfit.multidim import CHEBYSHEV, LEGENDRE, MONOMIALS, MultiDim, correlation
from pyfit.multidim.terms import control

#: What ROOT keeps of the candidates, what became of each, and what it finds. ``rest`` is the
#: chi-square, the RMS, the precision, the largest residual and its row, the smallest and its
#: row, the maximum angle the search ended with, and the value and its error at ``(1, 2, 3)``.
FOUND: dict[str, dict[str, list[float]]] = {
    "by angle": {
        "kept": [0, 1, 5, 3, 4, 7, 9, 2, 6, 8],
        "codes": [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 1],
        "coefficients": [
            -5.1121209383372621, 9.6040036747382196, 7.3308639372785862,
            6.6697918913288659, -9.8425852588248066, 8.0735355316010278,
            13.602303340854844, 3.2053271557473808, -3.5215621037944267,
            -6.0389844730499576,
        ],
        "errors": [
            0.23758610345062642, 0.5438315499374371, 0.21911355618557751,
            0.37965478707319272, 0.3404337028111174, 0.39019368507351276,
            0.68558657688539149, 0.30767184550131249, 0.72992270467840981,
            0.59054841760894849,
        ],
        "rest": [
            657.00194456957115, 3.446079851426334, 0.20730719657635296,
            10.883924402737007, 23, -10.420837819842145, 95, 87.8125,
            1.8796117153732217, 0.39059433955497325,
        ],
    },
    "by share": {
        "kept": [0, 1, 3, 4, 5, 7, 9, 8],
        "codes": [3, 3, 1, 3, 3, 3, 1, 3, 3, 3, 1],
        "coefficients": [
            2.2735636178775498, 13.988001882316384, 3.361145103003119,
            -9.7989401014735105, 7.3860939299160959, 4.0187853955540911,
            6.5900026017634818, -3.1453003576178338,
        ],
        "errors": [
            0.14508036921196049, 0.22230350528381798, 0.18971424895784619,
            0.3400350820971399, 0.21592759798486769, 0.19477117554640089,
            0.33141614334319663, 0.27937214219659096,
        ],
        "rest": [
            715.69085679658303, 3.5001599754037573, 0.2105605161091611,
            10.649146646886832, 23, -10.287069142353687, 95, 0, 2.4500525843692058,
            0.29260451094670337,
        ],
    },
    "few terms": {
        "kept": [0, 1],
        "codes": [3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        "coefficients": [0.098851680749492854, 11.862201689939727],
        "errors": [0.12650654998071773, 0.20448215448702295],
        "rest": [
            3548.7349439722766, 7.617971670003846, 0.4582773524104255,
            29.934176337593719, 23, -14.900273239921351, 114, 0, 9.9708467612240881,
            0.13644492169737299,
        ],
    },
    "little enough": {
        "kept": [0, 1, 3, 4, 5, 7, 9],
        "codes": [3, 3, 1, 3, 3, 3, 1, 3, 1, 3, 0],
        "coefficients": [
            -0.22859022987361322, 11.516606430785433, 4.6479767866006254,
            -9.7784284155441625, 7.1655061936816349, 5.2140344721244665,
            8.1267873014610732,
        ],
        "errors": [
            0.12939727954884633, 0.20692181283139716, 0.25204096839298618,
            0.33982655201290779, 0.21589251448489089, 0.25969128589797968,
            0.43479299408424088,
        ],
        "rest": [
            851.59622098777277, 3.7640045730275733, 0.22643272053372471,
            13.038332266739559, 23, -7.5519461470053342, 7, 0, 4.2393060098563442,
            0.19728218786497762,
        ],
    },
    "the caller's own": {
        "kept": [0, 1, 2, 3],
        "codes": [3, 3, 3, 3],
        "coefficients": [
            -1.7954508421246875, 4.0841193821721022, 20.844110082934076,
            8.4942049607266554,
        ],
        "errors": [
            0.19099511940848996, 0.37543463420338313, 0.41758623018363483,
            0.35197306823768559,
        ],
        "rest": [
            2820.5195633754442, 6.770611776864695, 0.4073023862136298,
            19.387124862501462, 82, -14.96163809101893, 31, 0, 10.988902360314604,
            0.21069235632481229,
        ],
    },
}
#: How each was asked for: the polynomials, the maximum angle, the most terms, the most
#: studied and the relative error, after which ROOT is told its own reason to stop.
ASKED: dict[str, tuple[int, float, int, int, float, int]] = {
    "by angle": (MONOMIALS, 20.0, 20, 60, 0.01, 0),
    "by share": (CHEBYSHEV, 0.0, 20, 200, 0.001, 1),
    "few terms": (LEGENDRE, 0.0, 3, 200, 0.001, 1),
    "little enough": (LEGENDRE, 0.0, 20, 200, 0.4, 2),
    "the caller's own": (MONOMIALS, 0.0, 4, 4, 0.001, 3),
}


def point(i: int) -> tuple[list[float], float, float]:
    """Where the point is, the quantity there, and its error squared."""
    x = [i * 7 % 23 / 4.0, i * 5 % 19 / 3.0, i * 11 % 17 / 2.0]
    return x, x[0] * x[1] + x[2] * x[2] / (1 + x[0]) - 3, 1.0 + i % 4


def made(name: str) -> MultiDim:
    """The fit asked for by this name, its points in it."""
    kind, angle, terms, study, error, _ = ASKED[name]
    fit = MultiDim(3, [2, 1, 3], kind)
    fit.count, fit.power_limit = 40, 1.5
    fit.limits.max_angle, fit.limits.min_angle = angle, 5.0
    fit.limits.terms, fit.limits.study, fit.limits.relative_error = terms, study, error
    if name == "the caller's own":
        fit.own = np.array([[0, 0, 0], [1, 1, 0], [0, 0, 2], [2, 0, 1]]) + 1
    for i in range(120):
        fit.add(*point(i))
    return fit


@pytest.mark.parametrize("name", FOUND)
def test_the_terms_and_their_coefficients_are_roots(name: str) -> None:
    fit, expected = made(name), FOUND[name]
    told: list[Any] = []
    fit.find(told=told.append)
    assert fit.search is not None and fit.search.kept == told
    assert [one.index for one in told] == expected["kept"]
    assert (fit.search.codes, fit.search.reason) == (expected["codes"], ASKED[name][-1])
    assert fit.coefficients == pytest.approx(np.array(expected["coefficients"]), rel=1e-11)
    assert fit.errors == pytest.approx(np.array(expected["errors"]), rel=1e-11)
    at = [1.0, 2.0, 3.0]
    rest = [fit.chi2, fit.spread, fit.precision, *fit.furthest(1), *fit.furthest(-1),
            fit.limits.max_angle, fit(at), fit.error(at)]  # fmt: skip
    assert rest == pytest.approx(expected["rest"], rel=1e-11)


@pytest.fixture
def tried() -> MultiDim:
    """A fit that has found its terms, with thirty other points to try them on."""
    fit = made("by share")
    fit.find()
    for i in range(200, 230):
        fit.tests.add(*point(i))
    return fit


def test_what_was_found_is_tried_on_other_points(tried: MultiDim) -> None:
    away, missed, precision, share = tried.tested()
    quantity = tried.tests.quantity
    by_hand = np.array([tried(x) for x in tried.tests.x])
    assert away == pytest.approx(quantity - by_hand, rel=1e-9)
    assert missed == pytest.approx(float(away @ away))
    assert precision == pytest.approx(missed / float(quantity @ quantity))
    assert share == pytest.approx(1 - away.var() / quantity.var())
    assert tried.test()(None) == pytest.approx(float(away @ (away / tried.tests.squares)))


def test_other_coefficients_can_be_tried(tried: MultiDim) -> None:
    fit = tried
    assert fit.test()(0 * fit.coefficients) > fit.test()(fit.coefficients)
    assert fit([1.0, 2.0, 3.0], [1.0]) == pytest.approx(fit.mean + 1)
    assert fit.error([1.0, 2.0, 3.0], [2.0]) == 2.0


def test_what_was_found_is_summed_up() -> None:
    fit = made("by share")
    assert (fit.error_squares, fit.taken, fit.precision, fit.furthest(1)) == (0, 0, 0, (0, 0))
    assert fit.chosen.shape == (0, 3) and fit.reached == [0, 0, 0] and fit.spread == 0
    fit.find()
    assert fit.reached == [2, 1, 2]
    assert fit.taken + fit.error_squares == pytest.approx(fit.total)
    found = correlation(fit.x, fit.means, fit.quantity)
    x = np.array([point(i)[0] for i in range(120)])
    columns = np.corrcoef(np.column_stack([fit.quantity, x]).T)
    assert found == pytest.approx(np.tril(columns[1:, :], 0)[:, :], abs=1e-12)


def test_the_candidates_can_be_chosen_among() -> None:
    fit = made("by share")
    fit.find(wanted=lambda powers: powers[1] == 1)
    assert fit.count == len(fit.powers) and set(fit.powers[:, 1]) == {1}
    few = made("by share")
    few.count = 3
    few.find()
    assert few.count == 3 and sorted(map(tuple, few.powers)) == [(1, 1, 1), (2, 1, 1), (3, 1, 1)]


def test_a_point_without_an_error_has_the_quantity_for_its_square() -> None:
    fit = MultiDim(1)
    fit.add([1.0], 4.0)
    assert fit.points.squares.tolist() == [4.0] and fit.most == [1]


def test_a_variable_with_no_power_allowed_costs_a_function_nothing() -> None:
    assert control([1, 3], [1, 3]) == 1.0
    assert control([1, 1], [1, 3]) == pytest.approx(0, abs=1e-6)


def on_a_line(own: Any, count: int) -> MultiDim:
    """Two points and three powers, with nothing to stop the search before its passes end."""
    fit = MultiDim(1, [3])
    fit.own, fit.count = own, count
    fit.limits.terms, fit.limits.study, fit.limits.relative_error = 3, 100, 0.0
    fit.add([0.0], 1.0)
    fit.add([1.0], 3.0)
    fit.find()
    return fit


def test_a_function_that_takes_nothing_or_repeats_another_is_passed_over() -> None:
    """The constant takes nothing from a quantity less its mean, and at minus one and one the
    cube is the variable itself."""
    search = on_a_line(None, 10).search
    assert search is not None and (search.codes, search.reason) == ([1, 3, 1, 1], 1)


def test_the_caller_s_functions_are_gone_through_once() -> None:
    search = on_a_line(np.array([[2], [1]]), 2).search
    assert search is not None and search.powers.tolist() == [[1], [2]]
    assert (search.codes, search.reason) == ([1, 3], 1)
