"""Option ``ROB``, the trimmed fit of a graph, against ROOT 6.40.04's: where its search ends
depends on where it starts, so the same minimum is the same search."""

from __future__ import annotations

import numpy as np
import pytest
from pyrandom import Random

from pyfit import Function, Graph, fit_object
from pyfit.fit import robust

SMALL = (0.62799798931223805, 5.8675965935945404, 1.553671168205818)


def spoiled(size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A parabola with one point in five far above it, as a ROOT macro drew it."""
    random, points = Random(7), []
    for i in range(size):
        x, error = random.uniform(-2.0, 2.0), random.uniform(0.5, 2.0)
        y = 1 + 2 * x - x * x + error * random.gaus(0.0, 1.0)
        points.append((x, y + random.landau(10.0, 5.0) if i % 5 == 3 else y, error))
    x, y, error = np.array(points, dtype=np.float64).T
    return x, y, error


def fitted(size: int, formula: str, option: str, with_errors: bool = True):
    x, y, error = spoiled(size)
    graph = Graph.new("g", x, y, yerr=error if with_errors else None)
    return fit_object(graph, formula, option)


@pytest.mark.parametrize(
    ("size", "formula", "option", "chi2", "expected"),
    [
        (20, "pol1", "rob", 262.75583632421416, (1.7703510022518913, -0.072520627455342768)),
        (40, "pol1", "rob=0.75", 9825.906824419093, (-0.28866575451216653, 2.3182648863222721)),
        (40, "pol2", "rob", 8453.0026422349183, SMALL),
        (200, "1++x++x*x", "rob=0.7", 182357.76657979432,
         (0.89471932874441085, 1.9341136355044577, -0.94780717516904289)),
        (700, "pol2", "rob=0.75", 1455809.4619029714,
         (1.0034550701317839, 2.0064980663124654, -1.0322349982099588)),
        (1000, "pol2", "rob=0.75", 1656069.1789340663,
         (0.9894314551673784, 1.9891991147117893, -1.0311286347931499)),
        (1301, "pol2", "rob=0.75", 1766856.8374431238,
         (0.99393533103767162, 1.9987496749781504, -1.0218871394736262)),
        (2500, "pol2", "rob=0.75", 2541724.4320349549,
         (1.0226154713077915, 2.0187299458882713, -1.013078433295453)),
    ],
)  # fmt: skip
def test_the_search_ends_where_roots_does(size, formula, option, chi2, expected) -> None:
    """By itself, and in two, three, four and five groups; the chi-square is of every point."""
    found = fitted(size, formula, f"QN{option}")
    assert found.parameters.tolist() == pytest.approx(expected, rel=1e-10)
    assert (found.chi2, found.ndf) == (pytest.approx(chi2, rel=1e-10), size - len(expected))


def test_points_without_errors_count_alike() -> None:
    found = fitted(40, "pol2", "QNrob=0.75", with_errors=False)
    assert found.chi2 == pytest.approx(7575.8941711805046, rel=1e-10)


def test_under_half_of_the_points_is_not_taken_for_an_answer(capsys) -> None:
    found = fitted(40, "pol2", "QNrob=0.3")
    assert found.parameters.tolist() == pytest.approx(SMALL, rel=1e-10)
    assert capsys.readouterr().err == (
        "Warning in <TLinearFitter::Fitting:>: illegal value of H, default is taken, h = 0.55\n"
    )


def test_a_trimmed_fit_says_no_errors_and_finds_what_was_fixed() -> None:
    """ROOT says a parameter is fixed and gives it the value it has found for it."""
    line = Function("u", "pol2", range=(-5.0, 5.0))
    line.fix(0, 0.5)
    found = fitted(40, line, "QNrob=0.8")
    assert found.parameters.tolist() == pytest.approx(
        (0.90232375100179685, 2.0081632347744205, -0.93820146814753713), rel=1e-10
    )
    assert found.errors.tolist() == [0.0] * 3
    assert found.summary().splitlines()[1:] == [
        "Minimizer is Linear / Robust (h=0.8)",
        "Chi2                      =      10657.6",
        "NDf                       =           38",
        "p0                        =     0.902324                      \t (fixed)",
        "p1                        =      2.00816",
        "p2                        =    -0.938201",
    ]


def test_a_subset_that_settles_nothing_is_added_to_until_it_does() -> None:
    """Most of the points are over one place, and the two drawn first are two of them."""
    x = np.zeros(20)
    x[5] = 1.0
    columns = np.stack([np.ones(20), x], axis=1)
    search = robust._Search(columns, 3.0 + 2.0 * x, np.ones(20))
    search.added = []
    assert search.start(20, 20).tolist() == pytest.approx([3.0, 2.0])
    search.columns = np.stack([np.ones(20), np.zeros(20)], axis=1)
    assert search.start(20, 5).tolist() == [0.0, 0.0]


@pytest.mark.parametrize(
    ("size", "expected"),
    [(600, [300, 300]), (701, [350, 351]), (1000, [333, 334, 333]), (1199, [399, 400, 400]),
     (1303, [325, 326, 326, 326]), (1500, [300] * 5), (9000, [300] * 5)],
)  # fmt: skip
def test_many_points_are_divided_into_groups(size: int, expected: list[int]) -> None:
    assert robust._divided(size) == expected


def test_the_points_of_the_groups_are_drawn_without_one_twice() -> None:
    drawn = robust._drawn(40, 40)
    assert drawn.tolist() == list(range(40))
    assert len(set(robust._drawn(2000, 1500).tolist())) == 1500
