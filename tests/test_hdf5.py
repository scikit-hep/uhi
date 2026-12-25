from __future__ import annotations

import importlib.metadata
import json
from pathlib import Path
from typing import Any

import numpy as np
import packaging.version
import pytest
from helpers import convert_histogram_to_32bit

import uhi.io.json
from uhi.io import to_sparse

h5py = pytest.importorskip("h5py", reason="h5py is not installed")
uhi_io_hdf5 = pytest.importorskip("uhi.io.hdf5")

BHVERSION = packaging.version.Version(importlib.metadata.version("boost_histogram"))
HISTVERSION = packaging.version.Version(importlib.metadata.version("hist"))


def test_valid_json(valid: Path, tmp_path: Path, sparse: bool) -> None:
    data = valid.read_text(encoding="utf-8")
    hists = json.loads(data, object_hook=uhi.io.json.object_hook)
    if sparse:
        hists = {name: to_sparse(hist) for name, hist in hists.items()}

    tmp_file = tmp_path / "test.h5"
    with h5py.File(tmp_file, "w") as h5_file:
        for name, hist in hists.items():
            uhi_io_hdf5.write(h5_file.create_group(name), hist)

    with h5py.File(tmp_file, "r") as h5_file:
        rehists = {name: uhi_io_hdf5.read(h5_file[name]) for name in hists}

    assert hists.keys() == rehists.keys()

    for name in hists:
        hist = hists[name]
        rehist = rehists[name]

        # Check that the JSON representation is the same
        data = json.dumps(hist, default=uhi.io.json.default, sort_keys=True)
        redata = json.dumps(rehist, default=uhi.io.json.default, sort_keys=True)

        redata = redata.replace(" ", "").replace("\n", "")
        data = data.replace(" ", "").replace("\n", "")

        assert redata == data


def test_reg_load(tmp_path: Path, resources: Path) -> None:
    data = resources / "valid/reg.json"
    hists = json.loads(
        data.read_text(encoding="utf-8"), object_hook=uhi.io.json.object_hook
    )

    tmp_file = tmp_path / "test.h5"
    with h5py.File(tmp_file, "w") as h5_file:
        uhi_io_hdf5.write(
            h5_file.create_group("one"), hists["one"], min_compress_elements=0
        )

    with h5py.File(tmp_file, "r") as h5_file:
        one = uhi_io_hdf5.read(h5_file["one"])

    assert one["metadata"] == {"one": True, "two": 2, "three": "three"}

    assert len(one["axes"]) == 1
    assert one["axes"][0]["type"] == "regular"
    assert one["axes"][0]["lower"] == pytest.approx(0)
    assert one["axes"][0]["upper"] == pytest.approx(5)
    assert one["axes"][0]["bins"] == 3
    assert one["axes"][0]["underflow"]
    assert one["axes"][0]["overflow"]
    assert not one["axes"][0]["circular"]

    assert one["storage"]["type"] == "int"
    assert one["storage"]["values"] == pytest.approx([1, 2, 3, 4, 5])


def test_scalar_storage(tmp_path: Path) -> None:
    hist: dict[str, Any] = {
        "uhi_schema": 1,
        "axes": [],
        "storage": {"type": "double", "values": 3.0},
    }

    tmp_file = tmp_path / "test.h5"
    with h5py.File(tmp_file, "w") as h5_file:
        uhi_io_hdf5.write(h5_file.create_group("scalar"), hist)

    with h5py.File(tmp_file, "r") as h5_file:
        rehist = uhi_io_hdf5.read(h5_file["scalar"])

    assert rehist["axes"] == []
    assert rehist["storage"]["values"] == pytest.approx(3.0)


def test_scalar_storage_compress_all(tmp_path: Path) -> None:
    hist: dict[str, Any] = {
        "uhi_schema": 1,
        "axes": [],
        "storage": {"type": "int", "values": 5},
    }

    tmp_file = tmp_path / "test.h5"
    with h5py.File(tmp_file, "w") as h5_file:
        uhi_io_hdf5.write(h5_file.create_group("h"), hist, min_compress_elements=0)

    with h5py.File(tmp_file, "r") as h5_file:
        rehist = uhi_io_hdf5.read(h5_file["h"])

    assert rehist["storage"]["values"] == 5


def test_fixed_length_storage_type(tmp_path: Path) -> None:
    hist: dict[str, Any] = {
        "uhi_schema": 1,
        "axes": [],
        "storage": {"type": "int", "values": 5},
    }

    tmp_file = tmp_path / "test.h5"
    with h5py.File(tmp_file, "w") as h5_file:
        uhi_io_hdf5.write(h5_file.create_group("h"), hist)
        # C and Fortran writers often use fixed-length strings
        h5_file["h/storage"].attrs["type"] = np.bytes_("int")

    with h5py.File(tmp_file, "r") as h5_file:
        rehist = uhi_io_hdf5.read(h5_file["h"])

    assert rehist["storage"]["type"] == "int"
    assert isinstance(rehist["storage"]["type"], str)


def test_create_dataset_nested_list_size(tmp_path: Path) -> None:
    with h5py.File(tmp_path / "test.h5", "w") as h5_file:
        uhi_io_hdf5._create_dataset(
            h5_file,
            "nested",
            [[1, 2], [3, 4]],
            compression="gzip",
            compression_opts=4,
            min_compress_elements=3,
        )
        assert h5_file["nested"].compression == "gzip"


@pytest.mark.parametrize("compression", ["lzf", None])
def test_write_with_filter_defaults(tmp_path: Path, compression: str | None) -> None:
    edges = np.arange(1_025, dtype=float)
    values = np.arange(1_024, dtype=float)
    hist = {
        "uhi_schema": 1,
        "axes": [
            {
                "type": "variable",
                "edges": edges,
                "underflow": False,
                "overflow": False,
                "circular": False,
            }
        ],
        "storage": {"type": "double", "values": values},
    }
    tmp_file = tmp_path / "filter.h5"
    with h5py.File(tmp_file, "w") as h5_file:
        group = h5_file.create_group("h")
        uhi_io_hdf5.write(group, hist, compression=compression)
        for path in ("ref_axes/axis_0/edges", "storage/values"):
            assert group[path].compression == compression
            assert group[path].compression_opts is None

    with h5py.File(tmp_file, "r") as h5_file:
        restored = uhi_io_hdf5.read(h5_file["h"])
    np.testing.assert_array_equal(restored["axes"][0]["edges"], edges)
    np.testing.assert_array_equal(restored["storage"]["values"], values)


@pytest.mark.parametrize("level", [None, 1])
def test_gzip_preserves_default_and_explicit_level(
    tmp_path: Path, level: int | None
) -> None:
    hist = {
        "uhi_schema": 1,
        "axes": [{"type": "boolean"}],
        "storage": {"type": "double", "values": np.arange(2, dtype=float)},
    }
    with h5py.File(tmp_path / "gzip.h5", "w") as h5_file:
        group = h5_file.create_group("h")
        if level is None:
            uhi_io_hdf5.write(group, hist, min_compress_elements=0)
        else:
            uhi_io_hdf5.write(
                group, hist, compression_opts=level, min_compress_elements=0
            )
        values = group["storage/values"]
        assert values.compression == "gzip"
        assert values.compression_opts == (4 if level is None else level)


def test_axis_order_many_axes(tmp_path: Path) -> None:
    """Axis order must be preserved past 10 axes (issue #241).

    h5py yields group members alphabetically (axis_0, axis_1, axis_10, axis_11,
    axis_2, ...), so reading must dereference the ordered ``axes`` dataset.
    """
    n_axes = 12
    uppers = [float(i + 1) for i in range(n_axes)]
    hist = {
        "uhi_schema": 1,
        "axes": [
            {
                "type": "regular",
                "lower": 0.0,
                "upper": upper,
                "bins": 1,
                "underflow": False,
                "overflow": False,
                "circular": False,
            }
            for upper in uppers
        ],
        "storage": {"type": "double", "values": np.ones((1,) * n_axes)},
    }

    tmp_file = tmp_path / "test.h5"
    with h5py.File(tmp_file, "w") as h5_file:
        uhi_io_hdf5.write(h5_file.create_group("h"), hist)

    with h5py.File(tmp_file, "r") as h5_file:
        rehist = uhi_io_hdf5.read(h5_file["h"])

    assert [ax["upper"] for ax in rehist["axes"]] == pytest.approx(uppers)


@pytest.mark.skipif(
    packaging.version.Version("1.6.1") > BHVERSION,
    reason="Requires boost-histogram 1.6+",
)
def test_convert_bh(tmp_path: Path) -> None:
    import boost_histogram as bh

    h = bh.Histogram(
        bh.axis.Regular(3, 13, 10, __dict__={"name": "x"}), storage=bh.storage.Weight()
    )
    tmp_file = tmp_path / "test.h5"
    with h5py.File(tmp_file, "w") as h5_file:
        uhi_io_hdf5.write(h5_file.create_group("histogram"), h)

    with h5py.File(tmp_file, "r") as h5_file:
        rehist = uhi_io_hdf5.read(h5_file["histogram"])

    h2 = bh.Histogram(rehist)

    assert h == h2


@pytest.mark.skipif(
    packaging.version.Version("1.7.2") > BHVERSION,
    reason="Requires boost-histogram 1.7.2+ for keep_storage=False support",
)
def test_convert_bh_no_storage(tmp_path: Path) -> None:
    """Test HDF5 serialization with keep_storage=False (structure-only histograms)."""
    import boost_histogram as bh
    import boost_histogram.serialization

    h = bh.Histogram(
        bh.axis.Regular(3, 0, 10, __dict__={"name": "x"}), storage=bh.storage.Weight()
    )
    h.fill([0.1, 0.3, 0.5], weight=[1.5, 2.5, 3.5])

    # Convert to UHI format without storage values
    uhi_dict = boost_histogram.serialization.to_uhi(h, keep_storage=False)

    # Verify storage has type but no values
    assert "storage" in uhi_dict
    assert uhi_dict["storage"]["type"] == "weighted"
    assert "values" not in uhi_dict["storage"]

    # Write to HDF5
    tmp_file = tmp_path / "test.h5"
    with h5py.File(tmp_file, "w") as h5_file:
        uhi_io_hdf5.write(h5_file.create_group("histogram"), uhi_dict)

    # Read back from HDF5
    with h5py.File(tmp_file, "r") as h5_file:
        rehist = uhi_io_hdf5.read(h5_file["histogram"])

    # Should be able to reconstruct a histogram with the same structure
    h2 = bh.Histogram(rehist)
    assert h.axes == h2.axes
    assert isinstance(h2.storage_type(), bh.storage.Weight)


@pytest.mark.skipif(
    packaging.version.Version("1.6.1") > BHVERSION
    or packaging.version.Version("2.9.0") > HISTVERSION,
    reason="Requires boost-histogram 1.6+ / Hist 2.9+",
)
def test_convert_hist(tmp_path: Path) -> None:
    import hist

    h = hist.Hist(
        hist.axis.Regular(10, 0, 1, name="a", label="A"),
        hist.axis.Integer(7, 13, overflow=False, name="b", label="B"),
        storage=hist.storage.Weight(),
        name="h",
        label="H",
    )
    tmp_file = tmp_path / "test.h5"
    with h5py.File(tmp_file, "w") as h5_file:
        uhi_io_hdf5.write(h5_file.create_group("histogram"), h)

    with h5py.File(tmp_file, "r") as h5_file:
        rehist = uhi_io_hdf5.read(h5_file["histogram"])
    h2 = hist.Hist(rehist)
    assert h == h2


@pytest.mark.skipif(
    packaging.version.Version("1.6.1") > BHVERSION,
    reason="Requires boost-histogram 1.6+",
)
@pytest.mark.parametrize(
    "storage_type",
    [
        pytest.param("int", id="int_storage"),
        pytest.param("double", id="double_storage"),
        pytest.param("weighted", id="weighted_storage"),
        pytest.param("mean", id="mean_storage"),
    ],
)
def test_convert_bh_32bit_hdf5(tmp_path: Path, storage_type: str) -> None:
    """Test serialization of 32-bit histograms via HDF5."""
    import boost_histogram as bh

    # Create histogram with appropriate storage type
    axis = bh.axis.Regular(5, 0, 1, __dict__={"name": "x"})
    h: bh.Histogram[Any]

    if storage_type == "int":
        h = bh.Histogram(axis, storage=bh.storage.Int64())
        # Fill with some data
        for i in range(5):
            h.fill([0.1 + i * 0.15] * 10)
    elif storage_type == "double":
        h = bh.Histogram(axis, storage=bh.storage.Double())
        h.fill([0.1, 0.3, 0.5, 0.7, 0.9])
    elif storage_type == "weighted":
        h = bh.Histogram(axis, storage=bh.storage.Weight())
        h.fill([0.1, 0.3, 0.5], weight=[1.5, 2.5, 3.5])
    elif storage_type == "mean":
        h = bh.Histogram(axis, storage=bh.storage.Mean())
        h.fill([0.1, 0.3, 0.5], sample=[10.0, 20.0, 30.0])
    else:
        msg = f"Unknown storage type: {storage_type}"
        raise ValueError(msg)

    # Convert to UHI format
    uhi_dict = h._to_uhi_()

    # Convert to 32-bit
    uhi_32bit = convert_histogram_to_32bit(uhi_dict)

    # Write to HDF5
    tmp_file = tmp_path / "test_32bit.h5"
    with h5py.File(tmp_file, "w") as h5_file:
        uhi_io_hdf5.write(h5_file.create_group("histogram"), uhi_32bit)

    # Read back from HDF5
    with h5py.File(tmp_file, "r") as h5_file:
        rehist_32bit = uhi_io_hdf5.read(h5_file["histogram"])

    # Verify storage type and data integrity
    assert rehist_32bit["storage"]["type"] == storage_type
    assert "values" in rehist_32bit["storage"]

    # Verify JSON representation is consistent
    redata = json.dumps(rehist_32bit, default=uhi.io.json.default, sort_keys=True)
    assert len(redata) > 0
