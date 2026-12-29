from __future__ import annotations

import numpy as np
import pytest
from pytest import approx

from uhi.numpy_plottable import NumPyPlottableHistogram, ensure_plottable_histogram
from uhi.typing.plottable import PlottableHistogram


def test_from_numpy() -> None:
    hist1 = ((1, 2, 3), (0, 1, 2, 3))

    h = ensure_plottable_histogram(hist1)

    assert h.values() == approx(np.array(hist1[0]))
    assert len(h.axes) == 1
    assert len(h.axes[0]) == 3
    assert h.axes[0][0] == (0.0, 1.0)
    assert h.axes[0][1] == (1.0, 2.0)
    assert h.axes[0][2] == (2.0, 3.0)


def test_from_numpy_2d() -> None:
    np.random.seed(42)
    x = np.random.normal(1, 2, 1000)
    y = np.random.normal(-1, 1, 1000)
    result = np.histogram2d(x, y)

    h = ensure_plottable_histogram(result)

    assert h.values() == approx(result[0])
    assert len(h.axes) == 2
    assert len(h.axes[0]) == 10
    assert h.axes[0][0] == approx(result[1][0:2])
    assert h.axes[0][1] == approx(result[1][1:3])
    assert h.axes[1][0] == approx(result[2][0:2])
    assert h.axes[1][1] == approx(result[2][1:3])


def test_from_numpy_dd() -> None:
    np.random.seed(42)
    x = np.random.normal(1, 2, 1000)
    y = np.random.normal(-1, 1, 1000)
    z = np.random.normal(3, 3, 1000)
    result = np.histogramdd((x, y, z))

    h = ensure_plottable_histogram(result)

    assert h.values() == approx(result[0])
    assert len(h.axes) == 3
    assert len(h.axes[0]) == 10
    assert h.axes[0][0] == approx(result[1][0][0:2])
    assert h.axes[0][1] == approx(result[1][0][1:3])
    assert h.axes[1][0] == approx(result[1][1][0:2])
    assert h.axes[1][1] == approx(result[1][1][1:3])
    assert h.axes[2][0] == approx(result[1][2][0:2])
    assert h.axes[2][1] == approx(result[1][2][1:3])


def test_from_bh_regular() -> None:
    bh = pytest.importorskip("boost_histogram")
    h1 = bh.Histogram(bh.axis.Regular(5, 0, 5))
    h1[...] = (3, 2, 1, 2, 3)

    h = ensure_plottable_histogram(h1)

    assert h is h1

    assert h.values() == approx(np.array((3, 2, 1, 2, 3)))
    assert len(h.axes) == 1
    assert len(h.axes[0]) == 5
    assert h.axes[0][0] == approx(np.array((0, 1)))
    assert h.axes[0][1] == approx(np.array((1, 2)))
    assert h.axes[0][2] == approx(np.array((2, 3)))


def test_from_bh_integer() -> None:
    bh = pytest.importorskip("boost_histogram")
    h1 = bh.Histogram(bh.axis.Integer(1, 6))
    h1[...] = (3, 2, 1, 2, 3)

    h = ensure_plottable_histogram(h1)

    assert h is h1

    assert h.values() == approx(np.array((3, 2, 1, 2, 3)))
    assert len(h.axes) == 1
    assert len(h.axes[0]) == 5
    assert h.axes[0][0] == 1
    assert h.axes[0][1] == 2
    assert h.axes[0][2] == 3


def test_from_numpy_stacked() -> None:
    """Regression test for issue #233.

    A tuple of (list_of_value_arrays, bin_edges) — a stacked histogram format
    used by histoprint — was mishandled: the list was converted to a 2D array
    but only one bin dimension was supplied, causing zip() to raise ValueError.
    """
    rng = np.random.default_rng(42)
    bins = np.linspace(-5, 5, 16)  # 15 bins → 16 edges
    values = [rng.integers(0, 300, size=15) for _ in range(3)]
    hist = (values, bins)

    h = ensure_plottable_histogram(hist)

    assert h.values() == approx(np.asarray(values))
    assert len(h.axes) == 1
    assert len(h.axes[0]) == 15
    assert h.axes[0][0] == approx(bins[0:2])
    assert h.axes[0][-1] == approx(bins[-2:])


def test_from_numpy_excess_bins_raises() -> None:
    """If more bin arrays are provided than histogram dimensions, raise.

    This exercises the new guard that prevents passing e.g. two bin arrays
    for a 1-D values array.
    """
    values = np.arange(5)
    bins1 = np.linspace(0, 5, 6)
    bins2 = np.linspace(0, 5, 6)
    # Provide two bin arrays for a 1-D histogram
    hist = (values, (bins1, bins2))

    with pytest.raises(ValueError, match="Too many bin arrays"):
        ensure_plottable_histogram(hist)


def test_from_numpy_mixed_none_bins() -> None:
    """Mixed None entries in a standard tuple should use the default integer axis.

    A tuple like (vals, edges0, None) was broken: np.asarray(None) produced a
    0-d object array, which bypassed _bin_helper's ``bins is None`` check and
    raised ValueError.  The fix preserves None values so _bin_helper produces
    a 0..N integer-edges axis for those dimensions.
    """
    values = np.zeros((3, 4))
    edges0 = np.array([0.0, 1.0, 2.0, 3.0])
    hist = (values, edges0, None)

    h = ensure_plottable_histogram(hist)

    assert h.values() == approx(values)
    assert len(h.axes) == 2
    # Axis 0 should use the provided edges
    assert len(h.axes[0]) == 3
    assert h.axes[0][0] == approx((0.0, 1.0))
    assert h.axes[0][2] == approx((2.0, 3.0))
    # Axis 1 should be the default integer axis (0..N)
    assert len(h.axes[1]) == 4
    assert h.axes[1][0] == approx((0.0, 1.0))
    assert h.axes[1][3] == approx((3.0, 4.0))


def test_from_numpy_first_none_bins() -> None:
    """Leading None in a multi-axis tuple must not discard subsequent axis edges."""
    values = np.zeros((2, 3))
    edges1 = np.array([10.0, 20.0, 30.0, 40.0])
    hist = (values, None, edges1)

    h = ensure_plottable_histogram(hist)

    assert h.values() == approx(values)
    assert len(h.axes) == 2
    assert len(h.axes[0]) == 2
    assert h.axes[0][0] == approx((0.0, 1.0))
    assert h.axes[0][1] == approx((1.0, 2.0))
    assert len(h.axes[1]) == 3
    assert h.axes[1][0] == approx((10.0, 20.0))
    assert h.axes[1][2] == approx((30.0, 40.0))


def test_from_numpy_single_none_shorthand() -> None:
    """A 2-tuple (values, None) should create default integer axes for all dimensions."""
    values = np.zeros((2, 3))
    h = ensure_plottable_histogram((values, None))

    assert h.values() == approx(values)
    assert len(h.axes) == 2
    assert len(h.axes[0]) == 2
    assert list(h.axes[0]) == [(0, 1), (1, 2)]
    assert len(h.axes[1]) == 3
    assert list(h.axes[1]) == [(0, 1), (1, 2), (2, 3)]


def test_axis_eq_non_axis_object() -> None:
    """Comparing a NumPyPlottableAxis to a non-axis object must not raise.

    __eq__ should return NotImplemented (which Python reflects to False) when
    the other side has no .edges attribute.
    """
    from uhi.numpy_plottable import NumPyPlottableAxis

    edges = np.array([[0.0, 1.0], [1.0, 2.0], [2.0, 3.0]])
    axis = NumPyPlottableAxis(edges)

    # Must not raise — Python reflects NotImplemented to False
    assert (axis == "foo") is False
    assert (axis == 42) is False
    assert (axis == None) is False


def test_axis_eq_different_shape() -> None:
    """Comparing axes with different numbers of bins should return False, not raise."""
    from uhi.numpy_plottable import NumPyPlottableAxis

    edges_3 = np.array([[0.0, 1.0], [1.0, 2.0], [2.0, 3.0]])
    edges_4 = np.array([[0.0, 1.0], [1.0, 2.0], [2.0, 3.0], [3.0, 4.0]])
    axis_3 = NumPyPlottableAxis(edges_3)
    axis_4 = NumPyPlottableAxis(edges_4)

    assert axis_3 != axis_4


def test_axis_eq_list_edges() -> None:
    """Comparing to an object whose .edges is a list should not raise."""
    from types import SimpleNamespace

    from uhi.numpy_plottable import NumPyPlottableAxis

    axis = NumPyPlottableAxis(np.array([[0.0, 1.0], [1.0, 2.0]]))

    assert axis == SimpleNamespace(edges=[[0.0, 1.0], [1.0, 2.0]])
    assert axis != SimpleNamespace(edges=[[0.0, 1.0]])


def test_from_bh_str_cat() -> None:
    bh = pytest.importorskip("boost_histogram")
    h1 = bh.Histogram(bh.axis.StrCategory(["hi", "ho"]))
    h1.fill(["hi", "hi", "hi", "ho"])

    h = ensure_plottable_histogram(h1)

    assert h is h1

    assert h.values() == approx(np.array((3, 1)))
    assert len(h.axes) == 1
    assert len(h.axes[0]) == 2

    assert h.axes[0][0] == "hi"
    assert h.axes[0][1] == "ho"


def test_0d_plottable() -> None:
    h = NumPyPlottableHistogram(np.array(3.0), variances=np.array(2.0))

    assert isinstance(h, PlottableHistogram)
    assert ensure_plottable_histogram(h) is h
    assert len(h.axes) == 0
    assert h.values().shape == ()
    assert h.values() == approx(3.0)
    assert h.variances() == approx(2.0)


def test_0d_from_bh() -> None:
    bh = pytest.importorskip("boost_histogram")

    h = bh.Histogram()
    h.fill()
    h.fill()

    ph = ensure_plottable_histogram(h)

    assert isinstance(ph, PlottableHistogram)
    assert len(ph.axes) == 0
    assert np.asarray(ph.values()).shape == ()
    assert ph.values() == approx(2.0)


def test_0d_from_tuple() -> None:
    # boost-histogram's to_numpy() returns a 1-tuple for a 0D histogram
    ph = ensure_plottable_histogram((np.array(5.0),))

    assert isinstance(ph, PlottableHistogram)
    assert len(ph.axes) == 0
    assert ph.values() == approx(5.0)


def test_1_tuple_with_axes_raises() -> None:
    with pytest.raises(TypeError, match="less than 2D tuple"):
        ensure_plottable_histogram((np.zeros(3),))


@pytest.mark.parametrize(
    "hist",
    [
        (np.zeros(3), np.arange(10.0)),
        (np.zeros(3), np.arange(3.0)),
        (np.zeros((3, 4)), np.arange(4.0), np.arange(4.0)),
        (np.zeros(3), (np.arange(5.0),)),
        (np.zeros(3), np.zeros((4, 2))),
        (np.zeros(3), np.zeros((3, 3))),
    ],
)
def test_edges_mismatch_raises(hist: tuple[object, ...]) -> None:
    with pytest.raises(ValueError, match="bins"):
        ensure_plottable_histogram(hist)


def test_2d_edges() -> None:
    edges = np.array([[0.0, 1.0], [1.0, 3.0], [5.0, 6.0]])
    h = NumPyPlottableHistogram(np.zeros(3), edges)

    assert len(h.axes[0]) == 3
    assert h.axes[0][1] == approx((1.0, 3.0))
