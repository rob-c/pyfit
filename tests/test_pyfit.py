"""Standalone tests for ``pyfit`` without ``xrdroot``."""

from __future__ import annotations

import sys

import numpy as np
from pyhist import Histogram

import pyfit
from pyfit import Function, Graph, Graph2D, MultiGraph, Stack, fit_object, minimize, unbinned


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
