"""A quantity as a sum of products of polynomials in several variables, the products chosen
from the data: ``TMultiDimFit``'s method, which was MUDIFI's.

    >>> from pyfit.multidim import MultiDim
    >>> fit = MultiDim(2, [4, 4])                                       # doctest: +SKIP
    >>> for x, quantity, error in points: fit.add(x, quantity, error)   # doctest: +SKIP
    >>> fit.find()                                                      # doctest: +SKIP
    >>> fit(x), fit.chosen, fit.coefficients                            # doctest: +SKIP

:mod:`.terms` has the polynomials and the candidates, :mod:`.search` the choice among them, and
:mod:`.solution` the coefficients of those chosen; :class:`~.fit.MultiDim` is the whole.
"""

from __future__ import annotations

from .fit import MultiDim
from .solution import correlation
from .terms import CHEBYSHEV, LEGENDRE, MONOMIALS

__all__ = ["CHEBYSHEV", "LEGENDRE", "MONOMIALS", "MultiDim", "correlation"]
