"""Least trimmed squares, by the search ``TLinearFitter::EvalRobust`` makes.

The fit of option ``ROB``: the parameters whose ``h`` smallest residuals have the least sum,
found by the FAST-LTS algorithm of Rousseeuw and Van Driessen. A hyperplane is put through as
many points as there are parameters, the ``h`` points nearest it are fitted, and that step is
repeated until the sum stops falling. Which minimum is found depends on where the search
starts, so ROOT's starts are kept, and they are fewer than they look. It asks for five hundred
random subsets, but makes a new ``TRandom2`` for each of them, and so draws the same subset
five hundred times; and the sums the points made when they were added are still there when the
first is fitted, which makes that one the least squares of everything, with the subset counted
twice. There are two starts, then, and the second is worth all the others.

Six hundred points or more are divided into groups, each is searched by itself, and the best of
what they found is tried on the groups pooled and then on everything. ROOT's indices go astray
there, and its answer follows them: a point of a group is divided by the error of the point as
far from the beginning of all of them, and those are the points fitted, not the group's own.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from pyrandom import Random, Tausworthe

__all__ = ["kept", "trimmed"]

#: Two sums closer than this are the same one, and the search is over.
_SETTLED = 1e-13
#: The random subsets tried, and how many of what they lead to are followed to the end.
_TRIALS, _BEST = 500, 10
#: A group has this many points at the least, and there are five of them at the most.
_GROUP, _GROUPS = 300, 5
#: ``TRandom``'s seed.
_SEED = 65539


def kept(size: int, parameters: int, fraction: float) -> int:
    """How many of ``size`` points are fitted: the ``fraction``, or a little over half if there
    is none or it is less."""
    half = (size + parameters + 1) // 2
    return int(size * fraction) if size * fraction > half else half


class _Search:
    """The points, and the steps taken on them."""

    def __init__(self, columns: Any, y: Any, error: Any) -> None:
        self.columns, self.y, self.error = columns, y, error
        self.size = len(y)
        #: The points whose sums are in the matrices already: all of them, until they are used.
        self.added = list(range(self.size))

    def through(self, rows: Any) -> Any:
        """The parameters that fit ``rows`` best, or ``None`` if they do not settle them."""
        rows = [*self.added, *rows]
        self.added = []
        scaled = self.columns[rows] / self.error[rows][:, None]
        matrix = scaled.T @ scaled
        try:
            lower = np.linalg.cholesky(matrix)
        except np.linalg.LinAlgError:
            return None
        half = np.linalg.solve(lower, scaled.T @ (self.y[rows] / self.error[rows]))
        return np.linalg.solve(lower.T, half)

    def start(self, total: int, h: int) -> Any:
        """``CreateSubset``: through as many of the first ``total`` points as there are
        parameters, drawn at random, and through more of them if those leave one undecided."""
        random = Tausworthe(1)
        least, rows = self.columns.shape[1], list[int]()
        found = None
        while len(rows) < least or (found is None and len(rows) < h):
            row = int(random.uniform(0.0, 1.0) * (total - 1))
            if row in rows:
                continue
            rows.append(row)
            found = self.through(rows) if len(rows) >= least else None
        return self._or_zeros(found)

    def _or_zeros(self, found: Any) -> Any:
        return np.zeros(self.columns.shape[1]) if found is None else found

    def step(self, params: Any, h: int, among: Any = None) -> tuple[Any, float]:
        """``CStep``: the ``h`` points nearest ``params`` fitted, and their sum afterwards."""
        rows = np.arange(self.size) if among is None else among
        away = (self.y[rows] - self.columns[rows] @ params) ** 2 / self.error[: len(rows)] ** 2
        nearest = np.sort(np.argsort(away, kind="stable")[:h])
        params = self._or_zeros(self.through(nearest))
        rows = rows[nearest]
        away = (self.y[rows] - self.columns[rows] @ params) ** 2 / self.error[rows] ** 2
        return params, float(np.sum(away))

    def twice(self, params: Any, h: int, among: Any = None) -> tuple[Any, float]:
        """Two steps, which is enough to tell a good start from a bad one."""
        return self.step(self.step(params, h, among)[0], h, among)

    def tried(self, total: int, h: int, trials: int, among: Any = None) -> list[tuple[Any, float]]:
        """The best of ``trials`` starts from subsets of the first ``total`` points."""
        first, again = (self.twice(self.start(total, h), h, among) for _ in range(2))
        return _best([first, *[again] * (trials - 1)])

    def settled(self, params: Any, best: float, h: int) -> tuple[Any, float]:
        """Steps on every point until the sum is the last one again, or there is none left."""
        while True:
            params, total = self.step(params, h)
            if total <= _SETTLED or abs(total - best) < _SETTLED:
                return params, total
            best = total


def _best(tried: list[tuple[Any, float]]) -> list[tuple[Any, float]]:
    """The places of the ten best, each taken from the first of the worst until then."""
    places = [(tried[0][0], 1e30)] * _BEST
    for one in tried:
        worst = max(range(_BEST), key=lambda at: places[at][1])
        if one[1] < places[worst][1]:
            places[worst] = one
    return places


def _divided(size: int) -> list[int]:
    """``Partition``: how many points each group has - as equal as they come, and the first
    group never one of the larger ones."""
    count = min(size // _GROUP, _GROUPS)
    if count == _GROUPS:
        return [_GROUP] * _GROUPS
    each, over = divmod(size, count)
    return [each + (1 <= at <= over) for at in range(count)]


def _drawn(size: int, count: int) -> Any:
    """``RDraw``: ``count`` of the ``size`` points, kept in order as they are drawn, each draw a
    place among those not yet taken. The first is one further on than it was drawn to be."""
    random, taken = Random(_SEED), list[int]()
    for done in range(count):
        number = int(random.uniform(0.0, 1.0) * (size - done)) + (not done)
        at = next((i for i, one in enumerate(taken) if one > number + i), done)
        taken.insert(at, number + at)
    return np.array(taken)


def _by_groups(search: _Search, h: int) -> Any:
    """The groups searched by themselves, then together, and the best of that on every point."""
    sizes = _divided(search.size)
    pooled = _drawn(search.size, sum(sizes))
    found: list[Any] = []
    for end, size in zip(np.cumsum(sizes), sizes, strict=True):
        tried = search.tried(size, h * size // search.size, _TRIALS // len(sizes),
                             pooled[end - size : end])  # fmt: skip
        found += [params for params, _ in tried]
    found += [np.zeros_like(found[0])] * (_BEST * _GROUPS - len(found))  # ROOT tries these too
    share = h * len(pooled) // search.size
    places = _best([(one, search.twice(one, share, pooled)[1]) for one in found])
    params, best = min(
        ((one, search.twice(one, h)[1]) for one, _ in places), key=lambda place: place[1]
    )
    return search.settled(params, best, h)[0]


def _by_all(search: _Search, h: int) -> Any:
    """The ten best starts followed to the end, and the last of them that is as good as any."""
    places = search.tried(search.size, h, _TRIALS)
    sums = [total for _, total in places]
    chosen = places[0][0]
    for at, (params, best) in enumerate(places):
        params, total = search.settled(params, best, h)
        sums[at] = total
        if total <= min(sums) + _SETTLED:
            chosen = params
    return chosen


def trimmed(columns: Any, y: Any, error: Any, fraction: float) -> Any:
    """The parameters of ``y = columns @ p`` by the points nearest it: ``fraction`` of them if
    that is more than half, and otherwise a little over half."""
    search = _Search(columns, y, error)
    h = kept(search.size, columns.shape[1], fraction)
    return _by_all(search, h) if search.size < 2 * _GROUP else _by_groups(search, h)
