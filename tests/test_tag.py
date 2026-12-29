from __future__ import annotations

import boost_histogram as bh
import numpy as np
import pytest

from uhi.tag import loc, overflow, rebin, underflow


def test_locator_offset_arithmetic() -> None:
    assert (loc(1.0) + 2).offset == 2
    assert (loc(1.0) - 2).offset == -2
    assert (overflow + 1).offset == 1
    assert (underflow - 1).offset == -1


@pytest.mark.parametrize("offset", [0.5, 1.0, "1"])
def test_locator_offset_must_be_int(offset: object) -> None:
    with pytest.raises(TypeError):
        loc(0.5, offset)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        loc(0.5) + offset  # type: ignore[operator]
    with pytest.raises(TypeError):
        loc(0.5) - offset  # type: ignore[operator]
    with pytest.raises(TypeError):
        overflow + offset  # type: ignore[operator]


# mypy reports an unused ignore here if it accepts a tag as an integer.
def test_tags_are_not_integers() -> None:
    with pytest.raises(TypeError):
        loc(1) + loc(2)  # type: ignore[operator]
    with pytest.raises(TypeError):
        loc(1) + rebin(2)  # type: ignore[operator]
    with pytest.raises(TypeError):
        overflow - loc(1)  # type: ignore[operator]
    with pytest.raises(TypeError):
        loc(1, overflow)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        rebin(overflow)  # type: ignore[arg-type]


def test_rebin() -> None:
    assert rebin(1).factor == 1
    assert rebin(3).factor == 3


def test_rebin_factor_must_be_int() -> None:
    with pytest.raises(TypeError):
        rebin(2.0)  # type: ignore[arg-type]


@pytest.mark.parametrize("factor", [0, -1, -2])
def test_rebin_factor_must_be_positive(factor: int) -> None:
    with pytest.raises(ValueError, match="positive"):
        rebin(factor)


def test_locator_with_numpy_offset() -> None:
    h = bh.Histogram(bh.axis.Regular(6, 0, 6))
    h.fill([0.5, 1.5, 1.5, 2.5, 4.5, 5.5])
    offset = np.argmax([2, 5, 1])

    assert h[loc(0.5, offset)] == 2
    assert h[loc(0.5) + offset] == 2
    assert h[loc(2.5) - offset] == 2


def test_rebin_with_numpy_factor() -> None:
    h = bh.Histogram(bh.axis.Regular(6, 0, 6))
    h.fill([0.5, 1.5, 1.5, 2.5, 4.5, 5.5])
    factor = np.gcd(6, 2)

    rebinned = h[:: rebin(factor)]
    assert isinstance(rebinned, bh.Histogram)
    assert rebinned.values().tolist() == [3, 1, 2]
