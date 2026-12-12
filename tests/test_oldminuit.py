"""The older Minuit as the default minimiser: what a fit by it finds, prints and leaves."""

from __future__ import annotations

import numpy as np
import pytest
from pyhist import Histogram
from pyminuit.program import Driver

from pyfit import Function, Graph, fit_object
from pyfit.fit import defaults, oldminuit


@pytest.fixture(autouse=True)
def older(monkeypatch):
    """The older Minuit chosen, for this test alone."""
    monkeypatch.setattr(Driver, "shared", None)
    for name, value in defaults.DEFAULTS.items():
        monkeypatch.setitem(defaults.DEFAULTS, name, value)
    defaults.set_minimizer("Minuit", "Migrad")


def bell():
    edges = np.linspace(-4.0, 4.0, 41)
    centres = 0.5 * (edges[:-1] + edges[1:])
    return Histogram.new("h", edges, 250.0 * np.exp(-0.5 * ((centres - 0.3) / 0.9) ** 2))


def bowl(values):
    return (values[0] - 3) ** 2 + 2 * (values[1] + 1) ** 2


def minimised(**told):
    asked = {"names": ["a", "b"], "errors": [0.1, 0.1], "limits": [None, None],
             "fixed": [False, False]}  # fmt: skip
    return oldminuit.minimize(bowl, [0.0, 0.0], **{**asked, **told})


def test_a_fit_by_the_older_minuit_prints_minuits_own_table(capsys):
    found = fit_object(bell(), "gaus")
    told = capsys.readouterr().out
    assert told.startswith(" FCN=")
    assert "FROM MIGRAD    STATUS=CONVERGED" in told
    assert "Minimizer is" not in told
    assert found.minimizer == "Minuit / Migrad"
    assert found.parameters[1:] == pytest.approx([0.3, 0.9], abs=1e-3)


def test_a_fit_whose_errors_are_changed_afterwards_is_printed_as_any_other(capsys):
    x = np.arange(5.0)
    fit_object(Graph.new("g", x, np.array([1.0, 3.1, 4.9, 7.2, 8.8])), "[0]+[1]*x+0*[0]*[1]")
    assert "Minimizer is Minuit / Migrad" in capsys.readouterr().out


def test_a_quiet_fit_by_the_older_minuit_says_nothing_and_a_verbose_one_everything(capsys):
    fit_object(bell(), "gaus", "Q")
    assert capsys.readouterr().out == ""
    fit_object(bell(), "gaus", "V")
    told = capsys.readouterr().out
    assert "**MIGRAD" in told
    assert "Minuit2Minimizer" not in told


def test_the_newer_minuit_is_the_one_a_fit_uses_otherwise(capsys):
    defaults.set_minimizer("Minuit2", "Migrad")
    found = fit_object(bell(), "gaus")
    assert (found.minimizer, found.driver) == ("Minuit2 / Migrad", None)
    assert "Minimizer is Minuit2 / Migrad" in capsys.readouterr().out


def test_minos_errors_are_found_where_there_are_any():
    found = minimised(minos=True, fixed=[False, True])
    assert found.valid
    assert found.minos["a"] == pytest.approx((-1, 1), abs=1e-3)
    assert found.minos["b"] == (0, 0)
    assert found.errors.tolist() == [pytest.approx(1, abs=1e-2), 0]


def test_minos_errors_that_could_not_be_had_are_left_out(monkeypatch):
    monkeypatch.setattr(Driver, "minos", lambda self, at: (at == 0, -1.0, 1.0))
    assert minimised(minos=True).minos == {"a": (-1.0, 1.0)}


def test_limits_are_kept_and_one_side_may_have_none():
    nothing = (-np.inf, np.inf)
    found = minimised(limits=[(-1.0, 2.0), (-np.inf, 5.0)])
    assert found.parameters == pytest.approx([2, -1], abs=1e-2)
    assert found.bounded == (True, True)
    assert minimised(limits=[nothing, None]).bounded == (False, False)


def test_a_minimisation_that_ran_out_of_calls_has_no_errors_to_give():
    found = minimised(ncall=5, minos=True)
    assert (found.valid, found.status, found.minos) == (False, 4, {})
    assert found.covariance.tolist() == [[0, 0], [0, 0]]


def test_the_algorithm_asked_for_is_the_one_that_runs():
    defaults.set_minimizer("Minuit", "Simplex")
    found = minimised()
    assert (found.minimizer, found.driver.method) == ("Minuit / Simplex", "simplex")
    defaults.set_minimizer("Minuit", "Nothing of the kind")
    assert minimised().driver.method == "migrad"


def test_an_objective_of_the_callers_goes_to_the_older_minuit_too() -> None:
    """Option ``U`` with ``"Minuit"`` the default: ROOT 6.40.04's parameters and errors."""
    edges = np.linspace(0.0, 10.0, 11)
    values = np.array([10.0 + 3 * i + i % 3 for i in range(1, 11)])
    centres, errors = edges[:-1] + 0.5, 1.0 + 0.1 * np.arange(1, 11)
    line = Function("line", "[0]+[1]*x", range=(0.0, 10.0), parameters=[8.0, 2.0])

    def chi2(params) -> float:
        return float(np.sum(((params[0] + params[1] * centres - values) / errors) ** 2))

    found = fit_object(Histogram.new("h", edges, values), line, "UEQ", objective=chi2)
    assert found.driver is not None and (found.chi2, found.ndf) == (-1.0, 0)
    assert np.allclose(found.errors, [0.8007890209, 0.1666788335], rtol=1e-6)
