"""Powers as ``TFormula`` keeps them: ``x^2`` is ``TMath::Sq(x)``, any other ``pow(x,n)``.

ROOT rewrites ``^`` while it prepares a formula, and it is the rewritten text that
``GetExpFormula`` answers with and a file keeps. What stands to the left and to the right of
the operator is found by walking the text, not by parsing it, which leaves marks of its own:
``-x^2`` is ``-TMath::Sq(x)``, and ``x^-2`` is ``pow(x,-2)``.
"""

from __future__ import annotations

import re

__all__ = ["powers"]

#: What ends the exponent. ROOT walks over a comma, and so has no formula for ``max(x^2,y)``:
#: here it ends a power as an operator does, and the formula stays one.
_OPERATORS = frozenset("+^-/*<>|&!=?%,")
#: What ends the base, to the left of it.
_STOPS = _OPERATORS | frozenset("(){}")
#: A number's exponent, whose sign is no operator.
_EXPONENT = re.compile(r"[0-9.][eE][-+0-9]")


def _exponent(text: str, at: int) -> bool:
    """Whether the character at ``at`` is the ``e`` of a number."""
    return at > 0 and _EXPONENT.match(text, at - 1) is not None


def _named(text: str, at: int) -> bool:
    """Whether a place is inside a parameter's brackets."""
    opened, closed = text.rfind("[", 0, at), text.rfind("]", 0, at)
    return opened > closed and "]" in text[at:]


def _opened(text: str, at: int) -> int:
    """The bracket that the one at ``at`` closes."""
    depth = 1
    while depth and at > 0:
        at -= 1
        depth += (text[at] == ")") - (text[at] == "(")
    return at


def _before(text: str, at: int) -> int:
    """One place further left, a number's signed exponent being passed in one step."""
    at -= 1
    return at - 3 if at >= 2 and _exponent(text, at - 1) else at


def _left(text: str, caret: int) -> int:
    """Where what is raised to the power starts: a bracket, with the function it belongs to."""
    at = caret - 1
    if text[at] == ")":
        at = _opened(text, at)
    at = _before(text, at)
    while at >= 0 and text[at] not in _STOPS:
        at = _before(text, at)
    return at + 1


def _right(text: str, at: int) -> int:
    """Where the exponent that starts at ``at`` ends: one past it."""
    at += text[at : at + 1] in ("-", "+")
    depth = 0
    while at < len(text) and (depth or text[at] not in _OPERATORS):
        depth += (text[at] == "(") - (text[at] == ")")
        if depth < 0:
            break
        at += 2 if _exponent(text, at) else 1
        if text[at - 1 : at] == ")" and not depth:
            break
    return min(at, len(text))


def powers(text: str) -> str:
    """``text`` with every ``^`` and ``**`` written out, the last first, as ROOT does."""
    text = text.replace("**", "^")
    caret = text.rfind("^")
    while caret > 0 and not _named(text, caret):
        start, stop = _left(text, caret), _right(text, caret + 1)
        base, exponent = text[start:caret], text[caret + 1 : stop]
        spelled = f"TMath::Sq({base})" if exponent == "2" else f"pow({base},{exponent})"
        text = text[:start] + spelled + text[stop:]
        caret = text.rfind("^")
    return text
