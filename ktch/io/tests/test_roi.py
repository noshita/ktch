"""Tests for ImageJ ROI I/O functions."""

import struct
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_array_equal

from ktch.io import RoiData, read_roi

DATA = Path(__file__).parent / "data"

_TYPE_CODES = {
    "polygon": 0,
    "rect": 1,
    "oval": 2,
    "line": 3,
    "freeline": 4,
    "polyline": 5,
    "freehand": 7,
    "traced": 8,
    "angle": 9,
    "point": 10,
}


def _roi_bytes(
    x,
    y,
    roi_type="polygon",
    *,
    version=227,
    options=0,
    subtype=0,
    shape_length=0,
    position=0,
    name=None,
    csf=(0, 0, 0),
    xf=None,
    yf=None,
    large_count=False,
):
    """A .roi file laid out as ImageJ's RoiDecoder reads it.

    ``x`` and ``y`` are absolute integer coordinates; ``xf`` and ``yf``, if
    given, the sub-pixel coordinates that follow them.
    """
    x, y = np.asarray(x, dtype=int), np.asarray(y, dtype=int)
    n = len(x)
    left, top = (int(x.min()), int(y.min())) if n else (0, 0)
    right, bottom = (int(x.max()), int(y.max())) if n else (0, 0)
    header = bytearray(64)
    header[0:4] = b"Iout"
    struct.pack_into(">h", header, 4, version)
    header[6] = _TYPE_CODES[roi_type]
    # The 16 bits of each bound; ImageJ reads values above 32767 back unsigned.
    struct.pack_into(
        ">HHHH", header, 8, *(v & 0xFFFF for v in (top, left, bottom, right))
    )
    if large_count:
        struct.pack_into(">H", header, 16, 0)
        struct.pack_into(">i", header, 18, n)
    else:
        struct.pack_into(">H", header, 16, n)
    struct.pack_into(">i", header, 36, shape_length)
    struct.pack_into(">hh", header, 48, subtype, options)
    struct.pack_into(">i", header, 56, position)
    body = (x - left).astype(">i2").tobytes() + (y - top).astype(">i2").tobytes()
    if xf is not None:
        body += np.asarray(xf, ">f4").tobytes() + np.asarray(yf, ">f4").tobytes()
    data = bytes(header) + body
    if name is None and csf == (0, 0, 0):
        return data
    header2_offset = len(data)
    header2 = bytearray(64)
    struct.pack_into(">iii", header2, 4, *csf)
    name_bytes = b""
    if name is not None:
        name_bytes = name.encode("utf-16-be")
        struct.pack_into(">ii", header2, 16, header2_offset + 64, len(name))
    data = bytearray(data + bytes(header2) + name_bytes)
    struct.pack_into(">i", data, 60, header2_offset)
    return bytes(data)


def _write(tmp_path, data, filename="sample.roi"):
    path = tmp_path / filename
    path.write_bytes(data)
    return path


SQUARE_X = [10, 14, 14, 10]
SQUARE_Y = [20, 20, 25, 25]


class TestReadRoi:
    @pytest.mark.parametrize(
        "roi_type",
        ["polygon", "freehand", "traced", "polyline", "freeline", "angle", "point"],
    )
    def test_the_types_with_a_coordinate_list(self, tmp_path, roi_type):
        path = _write(tmp_path, _roi_bytes(SQUARE_X, SQUARE_Y, roi_type))
        roi = read_roi(path)
        assert isinstance(roi, RoiData)
        assert roi.roi_type == roi_type
        assert roi.specimen_name == "sample"
        assert_array_equal(roi.coords, np.column_stack([SQUARE_X, SQUARE_Y]))
        assert roi.coords.dtype == float
        assert roi.name is None and roi.position is None
        assert not roi.subpixel and not roi.spline_fit

    def test_subpixel_coordinates_are_absolute(self, tmp_path):
        xf, yf = [10.25, 14.5, 14.0, 9.75], [20.0, 20.5, 25.25, 24.5]
        data = _roi_bytes(SQUARE_X, SQUARE_Y, version=228, options=128, xf=xf, yf=yf)
        roi = read_roi(_write(tmp_path, data))
        assert roi.subpixel
        assert_array_equal(roi.coords, np.column_stack([xf, yf]))

    def test_the_subpixel_flag_of_an_older_version_is_ignored(self, tmp_path):
        data = _roi_bytes(SQUARE_X, SQUARE_Y, version=221, options=128)
        roi = read_roi(_write(tmp_path, data))
        assert not roi.subpixel
        assert_array_equal(roi.coords, np.column_stack([SQUARE_X, SQUARE_Y]))

    def test_spline_fit_keeps_the_control_points(self, tmp_path):
        data = _roi_bytes(SQUARE_X, SQUARE_Y, "polyline", options=1)
        roi = read_roi(_write(tmp_path, data))
        assert roi.spline_fit
        assert_array_equal(roi.coords, np.column_stack([SQUARE_X, SQUARE_Y]))

    def test_name_and_stack_position(self, tmp_path):
        data = _roi_bytes(SQUARE_X, SQUARE_Y, position=7, name="cell 3", csf=(2, 5, 9))
        roi = read_roi(_write(tmp_path, data, "0007-0003.roi"))
        assert roi.specimen_name == "0007-0003"
        assert roi.name == "cell 3"
        assert roi.position == 7
        assert (roi.channel, roi.slice, roi.frame) == (2, 5, 9)

    def test_coordinates_above_32767(self, tmp_path):
        # ImageJ reads a 16-bit value below -5000 as unsigned.
        x, y = [40000, 40010, 40010], [5, 5, 9]
        roi = read_roi(_write(tmp_path, _roi_bytes(x, y)))
        assert_array_equal(roi.coords, np.column_stack([x, y]))

    def test_more_than_65535_points(self, tmp_path):
        n = 70000
        x, y = np.arange(n) % 300, np.arange(n) // 300
        data = _roi_bytes(x, y, "point", large_count=True)
        roi = read_roi(_write(tmp_path, data))
        assert_array_equal(roi.coords, np.column_stack([x, y]))

    @pytest.mark.parametrize(
        "kwargs, label",
        [
            ({"roi_type": "rect"}, "rect"),
            ({"roi_type": "oval"}, "oval"),
            ({"roi_type": "line"}, "line"),
            ({"roi_type": "rect", "shape_length": 12}, "composite"),
            ({"roi_type": "freehand", "subtype": 3}, "freehand ellipse"),
            ({"roi_type": "freehand", "subtype": 5}, "freehand rotated rectangle"),
        ],
    )
    def test_types_without_a_coordinate_list_raise(self, tmp_path, kwargs, label):
        path = _write(tmp_path, _roi_bytes(SQUARE_X, SQUARE_Y, **kwargs))
        with pytest.raises(ValueError, match=rf"sample\.roi: a {label} ROI has no"):
            read_roi(path)

    def test_not_an_imagej_roi(self, tmp_path):
        path = _write(tmp_path, b"Oops" + bytes(60))
        with pytest.raises(ValueError, match="is not an ImageJ ROI"):
            read_roi(path)

    def test_a_truncated_file(self, tmp_path):
        path = _write(tmp_path, _roi_bytes(SQUARE_X, SQUARE_Y)[:-2])
        with pytest.raises(ValueError, match="is truncated"):
            read_roi(path)

    def test_the_suffix_is_checked(self, tmp_path):
        path = _write(tmp_path, _roi_bytes(SQUARE_X, SQUARE_Y), "sample.txt")
        with pytest.raises(ValueError, match="not an ImageJ ROI file"):
            read_roi(path)

    def test_a_missing_file(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            read_roi(tmp_path / "missing.roi")


class TestReadRoiSet:
    def _zip(self, tmp_path, entries):
        path = tmp_path / "RoiSet.zip"
        with zipfile.ZipFile(path, "w") as zf:
            for entry, data in entries:
                zf.writestr(entry, data)
        return path

    def test_the_rois_in_the_order_of_the_set(self, tmp_path):
        path = self._zip(
            tmp_path,
            [
                ("b.roi", _roi_bytes(SQUARE_X, SQUARE_Y, name="B")),
                ("notes.txt", b"not a ROI"),
                ("a.roi", _roi_bytes([1, 2, 3], [4, 5, 6], "point", name="A")),
            ],
        )
        rois = read_roi(path)
        assert [r.specimen_name for r in rois] == ["b", "a"]
        assert [r.name for r in rois] == ["B", "A"]
        assert [r.roi_type for r in rois] == ["polygon", "point"]

    def test_a_set_without_rois(self, tmp_path):
        path = self._zip(tmp_path, [("notes.txt", b"")])
        with pytest.raises(ValueError, match="holds no .roi file"):
            read_roi(path)

    def test_an_unsupported_roi_names_its_entry(self, tmp_path):
        path = self._zip(
            tmp_path,
            [
                ("a.roi", _roi_bytes(SQUARE_X, SQUARE_Y)),
                ("box.roi", _roi_bytes(SQUARE_X, SQUARE_Y, "rect")),
            ],
        )
        with pytest.raises(ValueError, match=r"RoiSet\.zip:box\.roi: a rect ROI"):
            read_roi(path)

    def test_as_frame(self, tmp_path):
        path = self._zip(
            tmp_path,
            [
                ("1-1.roi", _roi_bytes(SQUARE_X, SQUARE_Y, name="1", position=1)),
                ("2-1.roi", _roi_bytes([1, 2, 3], [4, 5, 6], name="1", position=2)),
                ("x.roi", _roi_bytes([7, 8], [9, 9])),
            ],
        )
        df = read_roi(path, as_frame=True)
        assert df.index.names == ["specimen_id", "coord_id"]
        assert list(df.columns) == ["x", "y", "name", "position"]
        assert df.index.get_level_values("specimen_id").tolist() == (
            ["1-1"] * 4 + ["2-1"] * 3 + ["x"] * 2
        )
        assert df.loc["2-1", "x"].tolist() == [1.0, 2.0, 3.0]
        assert df["position"].tolist() == [1] * 4 + [2] * 3 + [pd.NA] * 2
        assert df.loc["x", "name"].isna().all()


class TestCellPheRois:
    """ROIs exported by Phasefocus CATbox (see data/README.md).

    The expected values were read with roifile 2026.11.6, independently of
    ktch.
    """

    EXPECTED = {
        # specimen: (name, position, n_coords, first point, coordinate sums)
        "1-1": ("1", 1, 115, (34, 184), (6379, 21692)),
        "2-1": ("1", 2, 115, (34, 179), (6394, 21452)),
        "1-10": ("10", 1, 89, (204, 279), (19339, 25375)),
        "2-10": ("10", 2, 90, (206, 275), (19598, 25355)),
        "42-90": ("90", 42, 54, (1, 215), (676, 11652)),
        "344-1067": ("1067", 344, 1, (219, 424), (219, 424)),
    }

    def test_every_roi(self):
        rois = read_roi(DATA / "cellphe_rois.zip")
        assert [r.specimen_name for r in rois] == list(self.EXPECTED)
        for roi in rois:
            name, position, n, first, sums = self.EXPECTED[roi.specimen_name]
            assert roi.roi_type == "traced"
            assert (roi.name, roi.position) == (name, position)
            assert roi.coords.shape == (n, 2)
            assert tuple(roi.coords[0]) == first
            assert tuple(roi.coords.sum(axis=0)) == sums
            assert not roi.subpixel

    def test_as_frame(self):
        df = read_roi(DATA / "cellphe_rois.zip", as_frame=True)
        assert len(df) == sum(v[2] for v in self.EXPECTED.values())
        assert df.loc["2-10", "position"].unique().tolist() == [2]
        assert df.loc["2-10", "name"].unique().tolist() == ["10"]


class TestRoiData:
    def test_coords_are_checked(self):
        with pytest.raises(ValueError, match="coords must have shape"):
            RoiData("a", np.zeros((3, 3)))

    def test_roi_type_is_checked(self):
        with pytest.raises(ValueError, match="roi_type must be one of"):
            RoiData("a", np.zeros((3, 2)), roi_type="rect")

    def test_numpy_and_dataframe(self):
        roi = RoiData("a", [[1, 2], [3, 4]], name="cell", position=5)
        assert_array_equal(np.asarray(roi), [[1.0, 2.0], [3.0, 4.0]])
        df = roi.to_dataframe()
        assert df.index.tolist() == [("a", 0), ("a", 1)]
        assert df["name"].tolist() == ["cell", "cell"]
        assert df["position"].tolist() == [5, 5]
        assert repr(roi) == "RoiData(specimen_name='a', roi_type='polygon', n_coords=2)"
