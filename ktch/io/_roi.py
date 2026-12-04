"""ImageJ ROI file I/O functions."""

# Copyright 2026 Koji Noshita
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import struct
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd

from ._protocols import MorphoDataMixin

# The layout follows ImageJ's ij/io/RoiDecoder.java. Every field is big-endian.
_MAGIC = b"Iout"
_HEADER_SIZE = 64
_HEADER2_SIZE = 64

_TYPE_NAMES = {
    0: "polygon",
    1: "rect",
    2: "oval",
    3: "line",
    4: "freeline",
    5: "polyline",
    6: "noRoi",
    7: "freehand",
    8: "traced",
    9: "angle",
    10: "point",
}
# The types that store a list of coordinates.
_COORDINATE_TYPES = (
    "polygon",
    "freehand",
    "traced",
    "polyline",
    "freeline",
    "angle",
    "point",
)
# Subtypes that replace the coordinate list with parameters of a shape.
_SUBTYPE_NAMES = {
    1: "text",
    2: "arrow",
    3: "ellipse",
    4: "image",
    5: "rotated rectangle",
}

_SPLINE_FIT = 1
_SUB_PIXEL_RESOLUTION = 128
# Sub-pixel coordinates are stored from this version on.
_SUB_PIXEL_VERSION = 222


@dataclass(repr=False)
class RoiData(MorphoDataMixin):
    """One ImageJ region of interest (ROI) with a list of coordinates.

    ImageJ and Fiji save a selection as a ``.roi`` file, and the ROI Manager
    saves a set of them as a ``.zip`` of ``.roi`` files. Other programs, such
    as cell-tracking software, export outlines in the same format.

    Attributes
    ----------
    specimen_name : str
        The name of the ``.roi`` file, or of its entry in a ROI set, without
        the ``.roi`` suffix. It is unique within a ROI set.
    coords : ndarray of shape (n_coords, 2)
        The coordinates as the file stores them, in pixels: x to the right
        and y downward from the top-left of the image. A closed outline does
        not repeat its first point.
    roi_type : str
        ``"polygon"``, ``"freehand"`` or ``"traced"`` for a closed outline,
        ``"polyline"`` or ``"freeline"`` for an open curve, ``"angle"`` for
        the three points of an angle, or ``"point"`` for points.
    name : str or None
        The name stored in the ROI, if any. Cell-tracking software, for
        example, can store the identifier of a tracked object here.
    position : int or None
        The position in an image stack (1-based), if stored.
    channel, slice, frame : int or None
        The channel, slice and frame of a hyperstack (1-based), if stored.
    subpixel : bool
        Whether the file stores sub-pixel (floating-point) coordinates.
    spline_fit : bool
        Whether ImageJ fits a spline through the coordinates when it shows
        the ROI. The coordinates are then the control points.

    Notes
    -----
    Which point of a pixel an integer coordinate refers to depends on the
    program that wrote the file. ImageJ places the integer coordinates of an
    area ROI (polygon, freehand, traced) at the top-left corner of a pixel,
    and those of line and point ROIs at its centre. OpenCV's drawing
    functions and :func:`matplotlib.pyplot.imshow` place integer coordinates
    at pixel centres. An outline that ImageJ's wand tool traced along pixel
    edges is therefore drawn by those libraries half a pixel down and to the
    right of the edges it follows: subtract 0.5 from its coordinates to
    overlay it. Outlines that list their boundary pixels, as
    ``cv2.findContours`` does, need no shift.
    """

    specimen_name: str
    coords: np.ndarray
    roi_type: str = "polygon"
    name: str | None = None
    position: int | None = None
    channel: int | None = None
    slice: int | None = None
    frame: int | None = None
    subpixel: bool = False
    spline_fit: bool = False

    def __post_init__(self):
        if self.roi_type not in _COORDINATE_TYPES:
            raise ValueError(
                f"roi_type must be one of {_COORDINATE_TYPES}, got {self.roi_type!r}"
            )
        coords = np.asarray(self.coords, dtype=float)
        if coords.ndim != 2 or coords.shape[1] != 2:
            raise ValueError(
                f"coords must have shape (n_coords, 2); got {coords.shape}"
            )
        self.coords = coords

    def _repr_detail(self):
        return f"roi_type={self.roi_type!r}, n_coords={len(self.coords)}"

    def to_numpy(self):
        """Return the coordinates.

        Returns
        -------
        coords : ndarray of shape (n_coords, 2)
            The x and y coordinates.
        """
        return self.coords

    def to_dataframe(self):
        """Return the coordinates as a DataFrame.

        Returns
        -------
        df : pd.DataFrame
            Columns ``x``, ``y``, ``name`` and ``position``. Index is a
            MultiIndex ``(specimen_id, coord_id)``.
        """
        return _to_frame([self])


def read_roi(file_path, as_frame=False):
    """Read an ImageJ ROI file (.roi) or ROI set (.zip).

    Reads the ROI types that store a list of coordinates: closed outlines
    (polygon, freehand, traced), open curves (polyline, freeline), angles and
    points. The coordinates are returned as the file stores them, in pixels
    with y downward (see :class:`RoiData` for where an integer coordinate
    lies in a pixel).

    Parameters
    ----------
    file_path : str or pathlib.Path
        Path to a ``.roi`` file, or to a ``.zip`` of ``.roi`` files such as
        the ROI Manager saves. Entries of the ``.zip`` that are not ``.roi``
        files are skipped.
    as_frame : bool, default=False
        If True, return a :class:`~pandas.DataFrame`.

    Returns
    -------
    result : RoiData or list of RoiData or pd.DataFrame
        A :class:`RoiData` for a single ROI, a list of them, in the order of
        the ROI set, for several, or, with ``as_frame=True``, one DataFrame
        with columns ``x``, ``y``, ``name`` and ``position`` and a MultiIndex
        ``(specimen_id, coord_id)``.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If the file is not a ``.roi`` or ``.zip`` file, if a ROI set holds
        no ``.roi`` file, if a ROI is not in the ImageJ format or is
        truncated, or if a ROI is of a type without a coordinate list
        (rectangle, oval, straight line, composite, text, image, or a
        freehand ellipse or rotated rectangle). The message names the ROI.

    Examples
    --------
    >>> from ktch.io import read_roi
    >>> rois = read_roi("RoiSet.zip")  # doctest: +SKIP
    >>> rois[0].coords  # doctest: +SKIP
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist.")

    suffix = path.suffix.lower()
    if suffix == ".roi":
        rois = [_decode(path.read_bytes(), path.stem, str(path))]
    elif suffix == ".zip":
        with zipfile.ZipFile(path) as zf:
            entries = [
                info
                for info in zf.infolist()
                if not info.is_dir() and info.filename.lower().endswith(".roi")
            ]
            if not entries:
                raise ValueError(f"{path} holds no .roi file.")
            rois = [
                _decode(
                    zf.read(info),
                    PurePosixPath(info.filename).stem,
                    f"{path}:{info.filename}",
                )
                for info in entries
            ]
    else:
        raise ValueError(f"{path} is not an ImageJ ROI file (.roi) or ROI set (.zip).")

    if as_frame:
        return _to_frame(rois)
    if len(rois) == 1:
        return rois[0]
    return rois


def _short(values):
    """Signed 16-bit values, as ImageJ's ``RoiDecoder.getShort`` reads them.

    A value below -5000 is taken to be an unsigned value above 32767.
    """
    values = np.asarray(values, dtype=np.int64)
    return np.where(values < -5000, values + 65536, values)


def _decode(data, specimen_name, source):
    """Decode the bytes of one ``.roi`` file into a :class:`RoiData`."""
    if len(data) < _HEADER_SIZE or data[:4] != _MAGIC:
        raise ValueError(f"{source} is not an ImageJ ROI.")
    (version,) = struct.unpack(">h", data[4:6])
    type_code = data[6]
    top, left = (int(v) for v in _short(struct.unpack(">hh", data[8:12])))
    (n_coords,) = struct.unpack(">H", data[16:18])
    (shape_length,) = struct.unpack(">i", data[36:40])
    subtype, options = struct.unpack(">hh", data[48:52])
    position, header2_offset = struct.unpack(">ii", data[56:64])

    roi_type = _TYPE_NAMES.get(type_code, f"unknown ({type_code})")
    if shape_length > 0:
        roi_type = "composite"
    elif roi_type == "freehand" and subtype in _SUBTYPE_NAMES:
        roi_type = f"freehand {_SUBTYPE_NAMES[subtype]}"
    if roi_type not in _COORDINATE_TYPES:
        raise ValueError(
            f"{source}: a {roi_type} ROI has no coordinate list; read_roi reads "
            f"the types {', '.join(_COORDINATE_TYPES)}."
        )

    if n_coords == 0:
        # A count above 65535 is stored as a 32-bit integer.
        (n_coords,) = struct.unpack(">i", data[18:22])
    subpixel = bool(options & _SUB_PIXEL_RESOLUTION) and version >= _SUB_PIXEL_VERSION
    end = _HEADER_SIZE + (12 if subpixel else 4) * n_coords
    if n_coords < 0 or end > len(data):
        raise ValueError(f"{source} is truncated.")

    base = _HEADER_SIZE
    if subpixel:
        # The floats follow the integers and are absolute coordinates.
        base += 4 * n_coords
        x = np.frombuffer(data, ">f4", n_coords, base)
        y = np.frombuffer(data, ">f4", n_coords, base + 4 * n_coords)
    else:
        # The integers are relative to the left and top of the bounding box.
        x = left + _short(np.frombuffer(data, ">i2", n_coords, base))
        y = top + _short(np.frombuffer(data, ">i2", n_coords, base + 2 * n_coords))
    coords = np.column_stack([x, y]).astype(float)

    name = channel = slice_ = frame = None
    if 0 < header2_offset and header2_offset + _HEADER2_SIZE <= len(data):
        channel, slice_, frame = (
            v or None
            for v in struct.unpack(
                ">iii", data[header2_offset + 4 : header2_offset + 16]
            )
        )
        name_offset, name_length = struct.unpack(
            ">ii", data[header2_offset + 16 : header2_offset + 24]
        )
        if 0 < name_offset and 0 < name_length:
            name_end = name_offset + 2 * name_length
            if name_end <= len(data):
                name = data[name_offset:name_end].decode("utf-16-be")

    return RoiData(
        specimen_name=specimen_name,
        coords=coords,
        roi_type=roi_type,
        name=name,
        position=position or None,
        channel=channel,
        slice=slice_,
        frame=frame,
        subpixel=subpixel,
        spline_fit=bool(options & _SPLINE_FIT),
    )


def _to_frame(rois):
    """One DataFrame of the coordinates of ``rois``."""
    counts = [len(roi.coords) for roi in rois]
    coords = np.concatenate([roi.coords for roi in rois])
    index = pd.MultiIndex.from_arrays(
        [
            np.repeat(
                np.array([roi.specimen_name for roi in rois], dtype=object), counts
            ),
            np.concatenate([np.arange(n) for n in counts]),
        ],
        names=["specimen_id", "coord_id"],
    )
    return pd.DataFrame(
        {
            "x": coords[:, 0],
            "y": coords[:, 1],
            "name": np.repeat(
                np.array([roi.name for roi in rois], dtype=object), counts
            ),
            "position": pd.array(
                np.repeat(
                    np.array([roi.position for roi in rois], dtype=object), counts
                ),
                dtype="Int64",
            ),
        },
        index=index,
    )
