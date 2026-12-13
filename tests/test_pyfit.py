"""Standalone tests for ``pyfit`` without ``xrdroot``."""

from __future__ import annotations

import sys

import numpy as np
from pyhist import Histogram

import pyfit
from pyfit import Function, Graph, Graph2D, MultiGraph, Stack, fit_object, minimize, unbinned
from pyfit.fit.fraction import FractionFit
from pyfit.function import numeric


def test_standalone_without_xrdroot(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "xrdroot", None)
    f = Function("g", "gaus", range=(-5.0, 5.0), parameters=[10.0, 0.5, 1.2])
    assert abs(float(f(0.5)) - 10.0) < 1e-12
    assert abs(f.integral(-10.0, 10.0) - 10.0 * 1.2 * np.sqrt(2.0 * np.pi)) < 1e-6
    sample = f.get_random(20)
    assert len(sample) == 20


def test_histogram_gaussian_and_polynomial_fits() -> None:
    edges = np.linspace(-4.0, 4.0, 81)
    centres = 0.5 * (edges[:-1] + edges[1:])
    counts = 250.0 * np.exp(-0.5 * ((centres - 0.3) / 0.9) ** 2)
    h = Histogram.new("h", edges, counts)
    res = h.fit("gaus")
    assert res.valid
    assert abs(res.parameters[1] - 0.3) < 1e-3
    assert abs(res.parameters[2] - 0.9) < 1e-3

    # Linear polynomial fit on a Graph
    x = np.linspace(0.0, 5.0, 11)
    y = 2.0 + 3.5 * x
    g = Graph.new("g", x, y, yerr=np.full_like(y, 0.1))
    gres = fit_object(g, "pol1")
    assert gres.valid
    assert abs(gres.parameters[0] - 2.0) < 1e-6
    assert abs(gres.parameters[1] - 3.5) < 1e-6


def test_unbinned_minimize_graph2d_and_stacks() -> None:
    rng = np.random.default_rng(42)
    data = rng.normal(1.2, 0.7, 1500)
    res = unbinned(data, "gaus", parameters=[1.0, 1.0, 1.0], range=(-3.0, 5.0))
    assert res.valid
    assert abs(res.parameters[1] - 1.2) < 0.08
    assert abs(res.parameters[2] - 0.7) < 0.08

    m = minimize(lambda p: (p[0] - 2.5) ** 2 + (p[1] + 1.0) ** 2, [0.0, 0.0])
    assert m.valid and abs(m.parameters[0] - 2.5) < 1e-5

    g2 = Graph2D.new(
        "g2",
        np.array([0.0, 1.0, 0.0, 1.0]),
        np.array([0.0, 0.0, 1.0, 1.0]),
        np.array([1.0, 2.0, 3.0, 4.0]),
    )
    assert len(g2) == 4
    h1 = Histogram.new("h1", np.array([0.0, 1.0, 2.0]), np.array([1.0, 2.0]))
    g1 = Graph.new("g1", np.array([0.0, 1.0]), np.array([2.0, 3.0]))
    s = Stack("THStack", {"TNamed": {"fName": "s", "fTitle": ""}, "fHists": [h1]})
    mg = MultiGraph("TMultiGraph", {"TNamed": {"fName": "mg", "fTitle": ""}, "fGraphs": [g1]})
    assert s.name == "s" and len(s) == 1
    assert mg.name == "mg" and len(mg) == 1
    assert pyfit.__all__


def test_an_objective_of_the_callers_is_minimised_instead_of_the_chi_square(capsys) -> None:
    """Option ``U``: ROOT 6.40.04 prints ``MinFCN`` of such a fit, no chi-square - it has none -
    and no degrees of freedom, and gives the same parameters and Minos errors."""
    h = Histogram.new("h", np.linspace(0.0, 10.0, 11), [10.0 + 3 * i + i % 3 for i in range(1, 11)])
    line = Function("line", "[0]+[1]*x", range=(0.0, 10.0), parameters=[8.0, 2.0])
    centres = np.arange(10) + 0.5
    values = np.array([10.0 + 3 * i + i % 3 for i in range(1, 11)])
    errors = 1.0 + 0.1 * np.arange(1, 11)

    def chi2(params) -> float:
        return float(np.sum(((params[0] + params[1] * centres - values) / errors) ** 2))

    found = fit_object(h, line, "UE", objective=chi2)
    assert (found.chi2, found.ndf, found.npoints) == (-1.0, 0, 0)
    assert np.allclose(found.parameters, [12.68873401, 2.962148158], rtol=1e-8)
    assert np.allclose(found.errors, [0.8007892035, 0.1666788749], rtol=1e-6)
    assert line.fit_result["npfits"] == 10
    printed = capsys.readouterr().out
    assert "MinFCN                    =      2.64768" in printed
    assert "Chi2  " not in printed and "(Minos)" in printed


def test_a_built_in_shape_fitted_to_the_callers_objective_starts_from_the_data() -> None:
    h = Histogram.new("h", np.linspace(-4.0, 4.0, 9), [1.0, 4.0, 11.0, 20.0, 20.0, 11.0, 4.0, 1.0])
    starts: list[np.ndarray] = []

    def seen(params) -> float:
        starts.append(np.array(params))
        return float(np.sum((np.asarray(params) - 1.0) ** 2))

    found = fit_object(h, "gaus", "UNQ", objective=seen)
    assert starts[0][0] > 10.0  # the height guessed, not the shape's own 0 or 1
    assert np.allclose(found.parameters, 1.0, atol=2e-3)  # to Migrad's own tolerance
    starts.clear()
    shape = Function("shape", "gaus", parameters=[5.0, 0.5, 2.0])
    fit_object(h, shape, "UNQB", objective=seen)
    assert list(starts[0]) == [5.0, 0.5, 2.0]


def test_minos_leaves_the_parabolic_errors_as_migrad_found_them() -> None:
    """ROOT 6.40.04 prints the same errors for option ``E`` as without it, and Minos's beside
    them: MIGRAD ended this fit with a HESSE of its own, and no other is run in between."""
    edges = np.linspace(-4.0, 4.0, 41)
    centres = 0.5 * (edges[:-1] + edges[1:])
    h = Histogram.new("h", edges, np.floor(250.0 * np.exp(-0.5 * ((centres - 0.3) / 1.1) ** 2)))
    plain = fit_object(h, "gaus", "QN")
    with_minos = fit_object(h, "gaus", "EQN")
    assert list(with_minos.errors) == list(plain.errors)
    assert with_minos.nfev == plain.nfev
    assert set(with_minos.minos) == {"Constant", "Mean", "Sigma"}


def test_valid_errors_are_measured_where_migrad_only_estimated_them() -> None:
    """``Minuit2Minimizer::Minimize``, asked for valid errors by option ``E``, runs HESSE where
    MIGRAD's covariance is its running estimate and not again where MIGRAD ran it, as for a
    ``Dcovar`` still moving at strategy 1; the calls of the one it runs are the fit's."""

    def valley(p):
        return 100.0 * (p[1] - p[0] ** 2) ** 2 + (1.0 - p[0]) ** 2

    plain, asked, minos = (
        minimize(valley, [-1.2, 1.0], strategy=0, **more)
        for more in ({}, {"hesse": True}, {"minos": True})
    )
    x, y = asked.parameters  # the inverse of half the second derivatives, where it stopped
    exact = np.linalg.inv([[600.0 * x * x - 200.0 * y + 1.0, -200.0 * x], [-200.0 * x, 100.0]])
    np.testing.assert_allclose(asked.covariance, exact, rtol=1e-2)  # by strategy 0's steps
    assert abs(plain.covariance[0, 0] / exact[0, 0] - 1.0) > 2e-2
    np.testing.assert_array_equal(asked.covariance, minos.covariance)
    assert asked.nfev == minos.nfev > plain.nfev

    plain, asked = (minimize(valley, [-1.2, 1.0], hesse=hesse) for hesse in (False, True))
    assert asked.nfev == plain.nfev
    np.testing.assert_array_equal(asked.errors, plain.errors)


def test_option_e_runs_hesse_where_migrad_ended_without_one() -> None:
    """ROOT 6.40.04's errors and calls, without option ``E`` and with it: ``Minuit2Minimizer``
    asks the covariance's ``Dcovar`` whether it is HESSE's already."""
    edges = np.linspace(-4.0, 4.0, 41)
    centres = 0.5 * (edges[:-1] + edges[1:])
    peak = np.floor(410.0 * np.exp(-0.5 * ((centres - 0.4) / 1.1) ** 2) + 20)
    h = Histogram.new("h", edges, peak)
    plain, right = (
        fit_object(h, Function("f", "gaus(0)+pol1(3)", parameters=[100.0, 0.1, 1.0, 10.0, 0.0]), o)
        for o in ("QN", "EQN")
    )
    assert (plain.nfev, right.nfev) == (146, 177)
    wanted = [7.073654576, 0.01905410533, 0.01786158109, 1.754674032, 0.4511690223]
    assert np.allclose(plain.errors, wanted, rtol=1e-6)
    wanted = [7.151286148, 0.01812189665, 0.01777749836, 1.762492199, 0.447807598]
    assert np.allclose(right.errors, wanted, rtol=1e-6)


def test_a_fit_of_fractions_is_reported_as_minuit2minimizer_prints_one() -> None:
    """With ``Fitter``'s call limit, 1000 + 100 n + 5 n^2, and none of option ``V``'s matrices."""
    templates = np.array([[50.0, 25.0, 10.0], [10.0, 25.0, 50.0]])
    fit = FractionFit(np.array([60.0, 50.0, 40.0]), templates, None)
    lines = fit.report(fit.solve()).splitlines()
    assert lines[0].startswith("Minuit2Minimizer: Minimize with max-calls 1220 ")
    assert [line.split()[0] for line in lines[5:]] == ["frac0", "frac1"]


def test_a_panel_s_points_are_asked_for_in_gsl_s_order():
    """``gsl_integration_qk21``: the centre, the Gauss nodes, the Kronrod nodes between them."""
    asked = []
    square = lambda x: (asked.extend(x.tolist()), x * x)[1]  # noqa: E731
    value = numeric.integrate_each(square, [(0.0, 2.0)], 0)
    assert abs(value[0] - 8 / 3) < 1e-14
    nodes = numeric.KRONROD_NODES
    pairs = [node for at in (1, 3, 5, 7, 9, 0, 2, 4, 6, 8) for node in (-nodes[at], nodes[at])]
    assert asked == [1.0 + at for at in (0.0, *pairs)]
