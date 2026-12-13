"""``TF1::GetRandom``'s numbers to the last digit, beside what ROOT 6.40.04 drew on arm64."""

from __future__ import annotations

import pytest
from pymaths.contraction import CONTRACTS
from pyrandom import MersenneTwister

from pyfit.function import Function


class Generator:
    """``gRandom`` as the engine asks it for numbers, so many at a time."""

    def __init__(self, seed: int) -> None:
        self.twister = MersenneTwister(seed)

    def rndm(self, count: int) -> object:
        return self.twister.random(count)

    def _sequential(self, count: int, decode: object, columns: int, per: float) -> object:
        """``count`` numbers, whatever each takes: here all from more than enough draws."""
        return decode(self.twister.random(64), count)[0]


#: Six draws of ``gRandom->SetSeed(4357)``, one of ``GetRandom(-1, 2)``, and ``Integral(-4,
#: -3.92)``, of a shape integrated in closed form and of one the Kronrod rule integrates.
DRAWN = {
    "gaus": [
        3.4408909659866147, -0.98248194928672583, -0.57503901710194616, 1.6180442795558792,
        -0.73334488199454118, -0.037671468372110217, 1.6360767542987451, 3.1591643949768505e-05,
    ],
    "x*x": [
        3.9993111670591182, -3.5073996557516303, -3.030245896328926, 3.8539345282066635,
        -3.2506254173878224, -1.2436201052512024, 1.9321656125422562, 1.2545706666666678,
    ],
}  # fmt: skip


@pytest.mark.parametrize("shape", DRAWN)
def test_a_function_is_drawn_from_with_roots_digits(shape: str) -> None:
    function = Function("f", shape, range=(-4, 4), parameters=[1, 0, 1] if shape == "gaus" else [])
    rng = Generator(4357)
    ours = [function.get_random(rng=rng) for _ in range(6)]
    ours += [function.get_random(rng=rng, range=(-1, 2)), function.integral(-4, -3.92)]
    if CONTRACTS:
        assert ours == DRAWN[shape]
    # where products are not fused with the sums they go into, the last digit or two differ
    assert ours == pytest.approx(DRAWN[shape], rel=1e-12)
