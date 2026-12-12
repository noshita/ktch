"""Shared registration utilities for harmonic methods.

Registration removes nuisance similarity transforms of the codomain
(translation, rotation, scale) and the symmetry of the parameter domain (the
starting point of a contour, or the orientation of the parameter sphere).
"""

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

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.utils.parallel import Parallel, delayed
from sklearn.utils.validation import check_is_fitted, validate_data

from ktch.registration._invariance import GROUPS, PARAMETER_GROUPS, check_invariant_to

from .._warnings import user_stacklevel

# Tolerance for detecting a near-zero shape size.
_SIZE_TOL = 1e-12

# Largest ratio sigma_min / sigma_max of the first-order singular values at
# which the first-order block is read as degenerate (its ellipse a segment):
# its second axis, and with it a frame built from that axis (the polar factor
# of align_parameter=False, the EFA-3D frame), is then not determined.
_DEGREE1_RATIO_TOL = 1e-12

# Rules that choose an element of the residual group after degree 1
# (sign_method).
_SIGN_METHODS = ("auto", "parameter", "codomain", "shape")

# Values of reversal: whether first_order may reverse the parameterization.
_REVERSALS = ("auto", "never", "align")

# Score difference within which two candidates of the residual group tie
# under a rule; the next anchor of the route then decides between them.
_TIE_TOL = 1e-10

# Default sign_tol: the size at or below which sign_method="shape" reads a
# skewness, or a moment of the hierarchy, as zero. It absorbs the rounding of
# an exactly symmetric axis (about 1e-11 on smooth shapes), not the noise of
# the data.
_SIGN_TOL = 1e-9

# Highest order of the moment hierarchy of sign_method="shape". A centrally
# symmetric shape has every odd moment zero. After order 2, the next
# statistic that can tell its candidates apart is therefore of order 4.
_SHAPE_MAX_ORDER = 4

# Multiple of the smallest node counts (those that integrate the cube of a
# band-limited shape exactly) of the coarse grid of sign_method="shape". The
# density of the shape's own measure is not band-limited, and its integrals
# converge with the node count rather than being exact. The rule decides on
# the grid with twice as many nodes per variable, and the change of its
# statistics from the coarse grid is their numerical floor. At 8 that change
# stays below 3e-8 on the shapes of ktch.datasets.
_SHAPE_REFINE = 8

# Multiple of the numerical floor below which sign_method="shape" does not
# trust its choice. The margin and the floor are both the largest change of
# one statistic (L-infinity). A margin above the floor therefore guarantees
# that the two grids choose the same element, and a margin above twice the
# floor that the limit does too when each doubling at least halves the
# change. The factor 3 leaves room over that.
_SHAPE_FLOOR_MULTIPLE = 3.0

# Doublings of the grid, at most, for a sample whose margin stays below
# _SHAPE_FLOOR_MULTIPLE floors. A sample still below after one doubling lies
# at the boundary of the choice itself, which a finer grid only confirms.
_SHAPE_REFINE_STEPS = 1

# Smallest numerical floor: the rounding of a normalized moment summed over up
# to millions of nodes, where the two grids agree to the last bits.
_SHAPE_FLOOR_MIN = 64 * np.finfo(float).eps

# Largest number of quadrature nodes evaluated at once, which bounds the
# memory of sign_method="shape" whatever the degree.
_SHAPE_CHUNK_NODES = 2**15

# Fraction of the largest variance below which an axis has no extent: its
# skewness and its moments are read as zero (an EFA-3D ellipse has no extent
# along its normal).
_NO_EXTENT = 1e-20

# SPHARM-PDM's flip indices as signs on the axes (x, y, z), x the longest
# (doc/explanation/harmonic.md). The odd patterns 4-7 reverse the parameter
# sphere and are not in the residual group when reflect=False.
SPHARM_PDM_FLIP_SIGNS = {
    0: (1, 1, 1),
    1: (1, -1, -1),
    2: (-1, 1, -1),
    3: (-1, -1, 1),
    4: (1, -1, 1),
    5: (1, 1, -1),
    6: (-1, -1, -1),
    7: (-1, 1, 1),
}

# Registration methods reserved (contract only) but not implemented yet.
_RESERVED_REGISTRATIONS = {"landmark", "rotational_match"}
_VALID_REGISTRATIONS = {None, "first_order", "moment"} | _RESERVED_REGISTRATIONS


def call_for_sample(index, func, *args):
    """Call ``func(*args)`` for the sample at ``index``.

    A ``ValueError`` is raised again with the index in front: a call over
    many samples then says which one it stopped on.
    """
    try:
        return func(*args)
    except ValueError as err:
        raise ValueError(f"Sample {index}: {err}") from err


def negligible_size(nonconstant):
    """The size at or below which a first-order block is read as zero.

    It is ``_DEGREE1_RATIO_TOL`` times the Frobenius norm of the shape's
    non-constant coefficients. Being relative to the shape, the reading does
    not depend on the units. The size is zero, which makes nothing
    negligible, only for a shape whose coefficients are all zero.

    Parameters
    ----------
    nonconstant : array-like
        The non-constant coefficients of one shape, in any layout.

    Returns
    -------
    float
    """
    return _DEGREE1_RATIO_TOL * float(np.linalg.norm(nonconstant))


def size_measure(mat, block, scale_method):
    """The size that ``scale_method`` names, read from one sample's coefficients.

    Every measure is unchanged by rotations, the parameter groups and
    translation, and multiplies by the factor of a scaling. The first-order
    measures read the semi-axes of the first-order ellipse or ellipsoid, the
    singular values of ``block``.

    Parameters
    ----------
    mat : ndarray of shape (n_dim, n_coeffs)
        The sample's coefficients, the constant term in column 0.
    block : ndarray of shape (n_dim, k)
        The first-order block: the images of the parameter axes.
    scale_method : {"centroid_size", "semi_major_axis", "ellipse_area", \
"ellipsoid_volume"}
        The measure. ``"centroid_size"`` is the norm of the non-constant
        coefficients; the area and the volume give their square and cube
        roots, so that every measure is a length.

    Returns
    -------
    float

    Raises
    ------
    ValueError
        For a size too small to divide by, or ``"ellipsoid_volume"`` with
        fewer than three semi-axes.
    """
    nonconstant = mat[:, 1:]
    if scale_method == "centroid_size":
        size = float(np.sqrt(np.sum(nonconstant**2)))
    else:
        axes = np.linalg.svd(block, compute_uv=False)
        # The number of semi-axes the measure multiplies: an area or a volume
        # is zero when its last one is negligible against the first.
        n_axes = {"semi_major_axis": 1, "ellipse_area": 2, "ellipsoid_volume": 3}[
            scale_method
        ]
        if len(axes) < n_axes:
            raise ValueError(
                f"scale_method={scale_method!r} needs {n_axes} semi-axes of the "
                f"first-order block; these data have {len(axes)}."
            )
        if (
            n_axes > 1
            and 0 < axes[0]
            and axes[n_axes - 1] <= _DEGREE1_RATIO_TOL * axes[0]
        ):
            ratio = axes[n_axes - 1] / axes[0]
            raise ValueError(
                f"Degenerate first-order block (semi-axis ratio {ratio:.2e} <= "
                f"{_DEGREE1_RATIO_TOL:.0e}): scale_method={scale_method!r} "
                "measures zero. Use scale_method='semi_major_axis'."
            )
        size = float(np.prod(axes[:n_axes]))
        if scale_method == "ellipse_area":
            size = float(np.sqrt(np.pi * size))
        elif scale_method == "ellipsoid_volume":
            size = float((4.0 / 3.0 * np.pi * size) ** (1.0 / 3.0))
    if not size > negligible_size(nonconstant):
        raise ValueError(
            f"Degenerate shape: scale_method={scale_method!r} gives a size of "
            f"{size:.2e}, too small to divide by. Choose another scale_method, "
            "or keep the size."
        )
    return size


def remove_without_method(mat, removed, size):
    """Remove translation and scale from one sample, with no method.

    Parameters
    ----------
    mat : ndarray of shape (n_dim, n_coeffs)
        The sample's coefficients, the constant term in column 0.
    removed : tuple of str
        The removed groups: ``"translation"``, and ``"scale"`` with it.
    size : float
        The divisor when ``"scale"`` is removed.

    Returns
    -------
    ndarray of shape (n_dim * n_coeffs,)
    """
    out = np.array(mat, dtype=float)
    if "translation" in removed:
        out[:, 0] = 0.0
    if "scale" in removed:
        out /= size
    return out.ravel()


def infer_l_max(n_features, n_dim):
    """Infer ``l_max`` from the width of a flat coefficient vector.

    The width is ``n_dim * (l_max + 1) ** 2``: a width of 48 reads as
    ``n_dim=3, l_max=3`` or ``n_dim=12, l_max=1``.

    Parameters
    ----------
    n_features : int
        Width of one flat coefficient vector.
    n_dim : int
        Codomain dimension of the shape data.

    Returns
    -------
    int
        Maximum harmonic degree.

    Raises
    ------
    ValueError
        If ``n_dim`` is not positive, if the width is not divisible by
        ``n_dim``, or if the per-axis count is not a perfect square.
    """
    if n_dim < 1:
        raise ValueError(f"n_dim must be a positive integer, got {n_dim}")
    if n_features % n_dim != 0:
        raise ValueError(
            f"Input width ({n_features}) is not divisible by n_dim "
            f"({n_dim}); cannot interpret it as harmonic coefficients."
        )
    n_per_axis = n_features // n_dim
    l_max = int(round(n_per_axis**0.5)) - 1
    if (l_max + 1) ** 2 != n_per_axis:
        raise ValueError(
            f"Input width per axis ({n_per_axis}) is not a perfect square "
            "(l_max + 1) ** 2; cannot infer l_max."
        )
    return l_max


def check_coefficients(X, *, n_coef, n_extras=0, flatten_3d=False):
    """The coefficients an ``inverse_transform`` reconstructs from.

    Every harmonic ``inverse_transform`` reads its input here, and all of
    them raise the same messages. A DataFrame is read by position.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        The input of ``inverse_transform``.
    n_coef : int
        Number of coefficient columns.
    n_extras : int, default=0
        Number of columns that may follow the coefficients. They are dropped
        without being checked.
    flatten_3d : bool, default=False
        Whether a 3-D array ``(n_samples, n_dim, n_coeffs)`` is read as flat.

    Returns
    -------
    ndarray of shape (n_samples, n_coef)

    Raises
    ------
    ValueError
        If ``X`` is not 2-D, if its width is neither ``n_coef`` nor
        ``n_coef + n_extras``, or if its coefficients are not all finite.
    """
    X = np.asarray(X, dtype=float)
    if flatten_3d and X.ndim == 3:
        X = X.reshape(len(X), -1)
    if X.ndim != 2:
        hint = " For one sample, pass X.reshape(1, -1)." if X.ndim == 1 else ""
        raise ValueError(
            "X_transformed must be 2-D (n_samples, n_features); "
            f"got shape {X.shape}.{hint}"
        )
    if X.shape[1] not in (n_coef, n_coef + n_extras):
        expected = f"{n_coef} or {n_coef + n_extras}" if n_extras else f"{n_coef}"
        raise ValueError(
            f"X_transformed has {X.shape[1]} columns; expected {expected}."
        )
    coef = X[:, :n_coef]
    finite = np.isfinite(coef).all(axis=1)
    if not finite.all():
        raise ValueError(
            "X_transformed has coefficients that are not finite in samples "
            f"{np.flatnonzero(~finite).tolist()}."
        )
    return coef


REFLECT_NOT_IMPLEMENTED = (
    "reflect=True is not implemented: registration keeps the orientation (a "
    "proper codomain rotation) in every method. To compare mirror images, "
    "mirror one side before registration."
)


def validate_registration(
    method,
    scale_method,
    scale_methods_by_registration,
    *,
    n_dim,
    return_transform,
    allow_first_order,
    reflect=False,
    sign_method="auto",
    sign_axes=None,
    align_parameter=True,
    flip=None,
    allow_flip_index=False,
    normal_axis_kept=False,
    reversal="auto",
    allow_reversal=False,
    param="registration",
):
    """Validate registration settings for SPHARM/DHA-style estimators.

    Registration applies to 2D/3D shape data only; for non-shape codomains
    (``n_dim`` not in ``(2, 3)``) it must be ``None``.

    Parameters
    ----------
    method : {None, "first_order", "moment", ...}
        Requested registration method.
    scale_method : str or None
        Requested size measure.
    scale_methods_by_registration : dict
        Maps each implemented method name to its set of valid ``scale_method``
        values.
    n_dim : int
        Codomain dimension.
    return_transform : bool
        Whether the estimated transform is requested (not yet implemented).
    allow_first_order : bool
        Whether ``"first_order"`` is implemented for this estimator.
    reflect : bool, default=False
        Whether reflection removal is requested. Not implemented for any
        method; ``True`` raises.
    sign_method : str, default="auto"
        Rule choosing the element of the residual group; see
        :func:`validate_sign_method`.
    sign_axes : sequence of int or None, default=None
        Axes ``sign_method="shape"`` decides, in order; see
        :func:`validate_sign_axes`.
    align_parameter : bool, default=True
        Whether ``first_order`` aligns the parameter domain.
    flip : None, sequence of int or int, default=None
        Explicit element of the residual group; see :func:`validate_flip`.
    allow_flip_index : bool, default=False
        Whether ``flip`` may be a SPHARM-PDM flip index.
    normal_axis_kept : bool, default=False
        Whether the ``first_order`` candidates keep the sign of axis 2, the
        normal of a planar first-order ellipse (EFA and DHA in 3D).
    reversal : str, default="auto"
        Whether ``first_order`` may reverse the parameterization; see
        :func:`validate_reversal`.
    allow_reversal : bool, default=False
        Whether this estimator's ``first_order`` can reverse it.
    param : str, default="registration"
        The name of the estimator's method argument, which the messages use.

    Raises
    ------
    ValueError
        For unknown methods, registration on non-2D/3D data, incompatible
        ``scale_method``, or ``return_transform`` with ``method=None``.
    NotImplementedError
        For reserved methods, unimplemented ``first_order``,
        ``return_transform``, or ``reflect=True``.
    """
    validate_method_name(method, param=param)
    # Each argument's own values are checked whatever the method: a mistake
    # shows before registration is switched on.
    validate_values(
        sign_method=sign_method,
        sign_axes=sign_axes,
        flip=flip,
        reversal=reversal,
        n_dim=n_dim,
        allow_flip_index=allow_flip_index,
    )
    if method is None:
        if return_transform:
            raise ValueError(f"return_transform requires {param} != None.")
        return
    if reflect:
        raise NotImplementedError(REFLECT_NOT_IMPLEMENTED)
    validate_sign_method(sign_method, method, align_parameter=align_parameter)
    validate_flip(
        flip,
        method,
        n_dim=n_dim,
        allow_index=allow_flip_index,
        align_parameter=align_parameter,
    )
    validate_reversal(
        reversal,
        method,
        align_parameter=align_parameter,
        allow=allow_reversal,
        param=param,
    )
    if method == "first_order" and not allow_first_order:
        raise NotImplementedError(
            f"{param}='first_order' is not yet implemented for this "
            f"estimator; use {param}='moment' or {param}=None."
        )
    if n_dim not in (2, 3):
        raise ValueError(
            f"{param}='{method}' applies to 2D/3D shape data only; got "
            f"n_dim={n_dim}. Use {param}=None for non-shape data "
            "(normalization of n-D fields belongs to a separate interface)."
        )
    validate_sign_axes(
        sign_axes, method, n_dim=n_dim, normal_axis_kept=normal_axis_kept
    )
    allowed = scale_methods_by_registration[method]
    if scale_method not in allowed:
        raise ValueError(
            f"scale_method='{scale_method}' is not valid for "
            f"{param}='{method}'; valid options: "
            f"{sorted(str(m) for m in allowed)}."
        )
    if return_transform:
        raise NotImplementedError(
            "return_transform is not yet implemented for this estimator."
        )


def validate_method_name(method, *, allow_auto=False, param="registration"):
    """Validate a registration method's name.

    ``param`` is the name of the estimator's method argument, which the
    messages use.

    Raises
    ------
    ValueError
        For an unknown name (``"auto"`` is known only with ``allow_auto``).
    NotImplementedError
        For a reserved name.
    """
    if method not in _VALID_REGISTRATIONS and not (allow_auto and method == "auto"):
        raise ValueError(
            f"{param} must be one of "
            f"{sorted(str(m) for m in _VALID_REGISTRATIONS)}, got '{method}'"
        )
    if method in _RESERVED_REGISTRATIONS:
        raise NotImplementedError(
            f"{param}='{method}' is reserved and not implemented yet."
        )


def validate_sign_method(sign_method, method, *, align_parameter=True):
    """Validate ``sign_method`` against the resolved registration ``method``.

    Its value on its own is checked by :func:`validate_values`.

    Raises
    ------
    ValueError
        For a value other than ``"auto"`` with ``first_order`` and
        ``align_parameter=False``, which keeps the input's parameterization
        and so leaves nothing to choose.
    """
    if method == "first_order" and not align_parameter and sign_method != "auto":
        raise ValueError(
            "align_parameter=False keeps the input's parameterization and "
            f"leaves nothing to choose. sign_method={sign_method!r} applies "
            "to align_parameter=True only; pass sign_method='auto'."
        )


def validate_values(
    *,
    sign_method,
    sign_axes=None,
    flip=None,
    reversal="auto",
    n_dim=None,
    allow_flip_index=False,
):
    """Check each registration argument's own values, whatever the method.

    The checks that depend on the method or on other arguments stay in
    :func:`validate_registration`; arguments that ``registration=None``
    ignores are still checked here. A mistake then shows before
    registration is switched on.
    """
    if sign_method not in _SIGN_METHODS:
        raise ValueError(
            f"sign_method must be one of {_SIGN_METHODS}, got {sign_method!r}"
        )
    if reversal not in _REVERSALS:
        raise ValueError(f"reversal must be one of {_REVERSALS}, got {reversal!r}")
    if sign_axes is not None:
        # An order is the meaning of the argument: a set has none.
        if isinstance(sign_axes, (set, frozenset)) or np.ndim(sign_axes) != 1:
            raise ValueError(
                f"sign_axes must be a sequence of axis indices, got {sign_axes!r}"
            )
        validate_sign_axes(sign_axes, None, n_dim=n_dim)
    if flip is not None:
        if isinstance(flip, (int, np.integer)) and not isinstance(flip, bool):
            if not allow_flip_index:
                raise ValueError(
                    f"flip={flip!r}: a flip index is SPHARM-PDM's and applies to "
                    "SPHARM first_order only; pass the signs on the codomain axes."
                )
            if int(flip) not in SPHARM_PDM_FLIP_SIGNS:
                raise ValueError(f"flip index must be in 0-7, got {flip!r}")
        else:
            try:
                signs = np.asarray(flip)
                bad = (
                    isinstance(flip, (str, bytes))
                    or signs.dtype == bool
                    or signs.shape != (n_dim,)
                    or not np.all(np.isin(signs.astype(float), (-1.0, 1.0)))
                )
            except (TypeError, ValueError):
                bad = True
            if bad:
                raise ValueError(
                    f"flip must be {n_dim} signs (-1 or 1) on the codomain axes, "
                    f"got {flip!r}"
                )


def validate_sign_axes(sign_axes, method, *, n_dim, normal_axis_kept=False):
    """Validate ``sign_axes`` and return it as a tuple of axis indices.

    ``sign_axes`` names the axes whose skewness ``sign_method="shape"`` makes
    positive, in the order it tries them, in place of the order of
    descending ``|gamma|``.

    Parameters
    ----------
    sign_axes : sequence of int or None
        Distinct indices of codomain axes, or ``None``.
    method : str or None
        The resolved registration method.
    n_dim : int
        Codomain dimension.
    normal_axis_kept : bool, default=False
        Whether the ``first_order`` candidates keep the sign of axis 2, the
        normal of a planar first-order ellipse (EFA and DHA in 3D): the side
        of the curve or surface that faces +z follows the running direction
        or the disk's orientation, and no rule chooses it.

    Returns
    -------
    tuple of int or None

    Raises
    ------
    ValueError
        For a value that is not a non-empty sequence of distinct integers in
        ``range(n_dim)``, and for axis 2 when ``normal_axis_kept`` and
        ``method`` is ``"first_order"``.
    """
    if sign_axes is None:
        return None
    if isinstance(sign_axes, (str, bytes)) or not hasattr(sign_axes, "__iter__"):
        raise ValueError(
            f"sign_axes must be a sequence of axis indices, got {sign_axes!r}"
        )
    axes = tuple(sign_axes)
    if (
        not axes
        or any(
            isinstance(a, bool) or not isinstance(a, (int, np.integer)) for a in axes
        )
        or len(set(axes)) != len(axes)
        or any(not 0 <= a < n_dim for a in axes)
    ):
        raise ValueError(
            f"sign_axes must be distinct axis indices in 0-{n_dim - 1}, "
            f"got {sign_axes!r}"
        )
    if normal_axis_kept and method == "first_order" and 2 in axes:
        raise ValueError(
            "sign_axes names axis 2, the normal of the first-order plane: the "
            "candidates keep the side that faces +z, which follows the running "
            "direction (or the disk's orientation). Its sign is not chosen. "
            "Name x (0) or y (1)."
        )
    return tuple(int(a) for a in axes)


def validate_flip(flip, method, *, n_dim, allow_index=False, align_parameter=True):
    """Validate ``flip`` and return it as codomain signs.

    ``flip`` names one element of the residual group by the signs it puts on
    the codomain axes; the registration applies it to the element its rule
    chose. A SPHARM-PDM flip index (``allow_index``, ``first_order`` only)
    stands for the signs in ``SPHARM_PDM_FLIP_SIGNS``.

    Parameters
    ----------
    flip : None, sequence of {-1, 1} of length ``n_dim``, or int
        The explicit element, or ``None``.
    method : str or None
        The resolved registration method.
    n_dim : int
        Codomain dimension.
    allow_index : bool, default=False
        Whether an int (a SPHARM-PDM flip index) is accepted.
    align_parameter : bool, default=True
        Whether ``first_order`` aligns the parameter domain.

    Returns
    -------
    ndarray of shape (n_dim,) or None
        The signs, or ``None`` when ``flip`` is ``None`` or ``method`` is
        ``None`` (nothing is registered).

    Raises
    ------
    ValueError
        For ``flip`` with ``first_order`` and ``align_parameter=False``
        (nothing is chosen), an index where none is accepted or out of 0-7,
        signs of the wrong length or not in {-1, 1}, and an odd number of
        negations, which with ``reflect=False`` is not in the residual group.
    """
    if flip is None or method is None:
        return None
    if method == "first_order" and not align_parameter:
        raise ValueError(
            "align_parameter=False keeps the input's parameterization and "
            f"leaves nothing to choose. flip={flip!r} applies to "
            "align_parameter=True only; pass flip=None."
        )
    if isinstance(flip, (int, np.integer)) and not isinstance(flip, bool):
        if not (allow_index and method == "first_order"):
            raise ValueError(
                f"flip={flip!r}: a flip index is SPHARM-PDM's and applies to "
                "SPHARM first_order only; pass the signs on the codomain axes."
            )
        if int(flip) not in SPHARM_PDM_FLIP_SIGNS:
            raise ValueError(f"flip index must be in 0-7, got {flip!r}")
        signs = np.array(SPHARM_PDM_FLIP_SIGNS[int(flip)], dtype=float)
    else:
        signs = np.asarray(flip, dtype=float)
        if signs.shape != (n_dim,) or not np.all(np.isin(signs, (-1.0, 1.0))):
            raise ValueError(
                f"flip must be {n_dim} signs (-1 or 1) on the codomain axes, "
                f"got {flip!r}"
            )
    if np.prod(signs) < 0:
        raise ValueError(
            f"flip={flip!r} has an odd number of negations. Registration keeps "
            "the orientation, and the residual group has no such element."
        )
    return signs


def flip_parts(signs):
    """The parameter half of the residual element with codomain ``signs`` (EFA, DHA).

    The element keeps the registered first-order block ``diag(a, b)``: it
    moves the start point (disk origin) by pi when the first axis is negated,
    and reverses the parameter when the first two signs differ.

    Returns
    -------
    shift : bool
    reverse : bool
    """
    return bool(signs[0] < 0), bool(signs[0] != signs[1])


def residual_patterns(n_dim, *, reversal=False):
    """Codomain signs of the candidates of a curve's or a disk's first order.

    The identity and the half turn (``-I`` in 2D, the half turn about the
    normal in 3D), which keep the direction of the parameterization; in 3D
    with ``reversal``, also the two that turn the shape over and reverse the
    parameterization. :func:`flip_parts` gives the parameter half of each.
    """
    if n_dim == 2:
        return [np.array([1.0, 1.0]), np.array([-1.0, -1.0])]
    patterns = [np.array([1.0, 1.0, 1.0]), np.array([-1.0, -1.0, 1.0])]
    if reversal:
        patterns += [np.array([1.0, -1.0, -1.0]), np.array([-1.0, 1.0, -1.0])]
    return patterns


def parameter_scores(shift, patterns):
    """The ``"parameter"`` scores of curve or disk candidates ``patterns``.

    ``shift`` is the start point (disk angle) of the first candidate. A
    candidate that moves it by pi scores :func:`shift_score` of the moved
    angle. One that reverses the parameterization scores ``-inf``: it is
    farther from the input's parameterization than any shift, and the rule
    keeps the input's direction.
    """
    scores = []
    for signs in patterns:
        moves, reverses = flip_parts(signs)
        scores.append(-math.inf if reverses else shift_score(shift + math.pi * moves))
    return scores


def validate_reversal(
    reversal, method, *, align_parameter=True, allow=True, param="registration"
):
    """Validate ``reversal`` for a resolved registration ``method``.

    Parameters
    ----------
    reversal : {"auto", "never", "align"}
        Whether ``first_order`` may reverse the parameterization.
    method : str or None
        The resolved registration method.
    align_parameter : bool, default=True
        Whether ``first_order`` aligns the parameter domain.
    allow : bool, default=True
        Whether the estimator's ``first_order`` can reverse its
        parameterization (curves and disks; not the sphere).
    param : str, default="registration"
        The name of the estimator's method argument, which the messages use.

    Raises
    ------
    ValueError
        For an unknown value; for a value other than ``"auto"`` with
        ``moment`` or where ``allow`` is false; for ``"align"`` with
        ``align_parameter=False``.
    """
    if reversal not in _REVERSALS:
        raise ValueError(f"reversal must be one of {_REVERSALS}, got {reversal!r}")
    if reversal == "auto" or method is None:
        return
    if method == "moment":
        raise ValueError(
            f"{param}='moment' keeps the parameterization of the input and "
            "takes reversal='auto' only."
        )
    if not allow:
        raise ValueError(
            "This registration reflects the parameter sphere exactly when the "
            "degree-1 block is left-handed, as the input decides. It takes "
            "reversal='auto' only."
        )
    if reversal == "align" and not align_parameter:
        raise ValueError(
            "reversal='align' requires align_parameter=True: "
            "align_parameter=False keeps the parameterization of the input, its "
            "direction included."
        )


def resolve_sign_method(method, sign_method):
    """The rule that ``sign_method`` names for the registration ``method``.

    ``"auto"`` is ``"parameter"`` for ``"first_order"`` and ``"shape"`` for
    ``"moment"``; any other value names itself.
    """
    if sign_method != "auto":
        return sign_method
    return "shape" if method == "moment" else "parameter"


def sign_route(sign_method):
    """The anchors that ``sign_method`` tries, in order.

    ``"parameter"`` and ``"shape"`` fall back to ``"codomain"``; what no
    anchor decides goes to stage 3, the first remaining candidate (see
    :func:`choose_candidate`).
    """
    if sign_method in ("parameter", "shape"):
        return (sign_method, "codomain")
    return ("codomain",)


def removed_groups(
    domain, n_dim, method, *, scale, align_parameter, reversal, sign_method
):
    """The groups that a resolved registration setting removes.

    A group is removed when every element of it leaves the output unchanged.
    These rules were measured by applying random elements of each group to
    the inputs of every valid setting; ``test_invariant_to.py`` repeats the
    measurement.

    Parameters
    ----------
    domain : {"circle", "disk", "sphere"}
        The parameter domain of the basis.
    n_dim : int
        Codomain dimension.
    method : {None, "first_order", "moment"}
        The resolved registration method.
    scale : bool
        Whether the method divides by a size.
    align_parameter, reversal, sign_method
        As the estimators take them.

    Returns
    -------
    tuple of str
        The removed groups, in the order of
        :data:`ktch.registration._invariance.GROUPS`.
    """
    if method is None:
        return ()
    removed = {"translation"}
    if scale:
        removed.add("scale")
    rule = resolve_sign_method(method, sign_method)
    # The rule decides the half turn that degree 1 leaves open: "codomain"
    # reads it from the pose, "parameter" from the input's parameterization.
    if rule != "codomain":
        removed.add("rotation")
    if method == "first_order" and align_parameter:
        if rule != "parameter":
            removed.add("parameter_rotation")
        if domain != "sphere" and n_dim == 2:
            # A clockwise curve or disk is reversed whatever the rule.
            if reversal != "never":
                removed.add("parameter_reflection")
        elif rule != "parameter" and (domain == "sphere" or reversal == "align"):
            removed.add("parameter_reflection")
    return tuple(group for group in GROUPS if group in removed)


@dataclass(frozen=True)
class Invariance:
    """What an estimator removes, and the settings its kernel runs with.

    Attributes
    ----------
    removed : tuple of str
        The removed groups, in the order of
        :data:`ktch.registration._invariance.GROUPS`.
    method : {None, "first_order", "moment"}
        The method the kernel runs. Without one, ``"translation"`` and
        ``"scale"`` in ``removed`` are removed by centring and dividing by a
        size.
    scale : bool
        Whether the size is removed.
    reversal : str
        The ``reversal`` value the kernel reads.
    sign_method : str
        The ``sign_method`` value the kernel reads.
    """

    removed: tuple
    method: str | None
    scale: bool
    reversal: str
    sign_method: str


def resolve_invariance(
    invariant_to,
    *,
    domain,
    n_dim,
    method,
    auto_method,
    scale,
    align_parameter,
    reversal,
    sign_method,
    first_order_keeps_scale,
    param="registration",
):
    """Resolve ``invariant_to`` together with the other registration settings.

    With ``invariant_to="auto"`` the other settings decide, as before
    ``invariant_to`` existed, and the result names the groups they remove.
    With a tuple, the result removes exactly the listed groups: the method
    runs only where a group needs one, and ``sign_method="auto"`` and the
    direction of the parameterization are chosen to match the tuple.

    Parameters
    ----------
    invariant_to : "auto" or iterable of str
        The requested groups.
    domain : {"circle", "disk", "sphere"}
        The parameter domain of the basis.
    n_dim : int
        Codomain dimension.
    method : {"auto", None, "first_order", "moment"}
        The requested method (``registration`` or ``method``).
    auto_method : {None, "first_order"}
        What ``method="auto"`` resolves to for this estimator and its data.
    scale, align_parameter, reversal, sign_method
        As the estimators take them.
    first_order_keeps_scale : bool
        Whether this estimator's ``first_order`` can keep the size.
    param : str, default="registration"
        The name of the estimator's method argument, which the messages use.

    Returns
    -------
    Invariance

    Raises
    ------
    ValueError
        For settings that contradict the tuple, or a tuple that no setting
        of this estimator removes exactly.
    NotImplementedError
        For a valid tuple without an implementation.
    """
    requested = check_invariant_to(invariant_to)
    resolved = auto_method if method == "auto" else method
    if requested == "auto":
        removed = removed_groups(
            domain,
            n_dim,
            resolved,
            scale=scale,
            align_parameter=align_parameter,
            reversal=reversal,
            sign_method=sign_method,
        )
        return Invariance(removed, resolved, scale, reversal, sign_method)

    if scale is not True:
        raise ValueError(
            "scale=False and invariant_to both say whether the size is "
            "removed. Leave scale at its default, and leave 'scale' out of "
            "invariant_to to keep the size."
        )
    if reversal != "auto":
        raise ValueError(
            f"reversal={reversal!r} and invariant_to both say whether the "
            "direction of the parameterization is removed. Leave reversal at "
            "its default, and list 'parameter_reflection' in invariant_to to "
            "remove it."
        )
    keeps_scale = "scale" not in requested
    needs_method = [g for g in requested if g == "rotation" or g in PARAMETER_GROUPS]
    if not needs_method:
        if "scale" in requested and "translation" not in requested:
            raise NotImplementedError(
                "Removing 'scale' while keeping 'translation' is not "
                "implemented. Add 'translation' to invariant_to."
            )
        return Invariance(requested, None, not keeps_scale, "auto", sign_method)

    if resolved is None:
        if method is None:
            raise ValueError(
                f"{param}=None runs no method, and removing {needs_method} "
                f"needs one. Pass {param}='auto' or name a method."
            )
        raise ValueError(
            f"Removing {needs_method} needs a registration method, and "
            f"{param}='auto' resolves to none for these data "
            f"(n_dim={n_dim}). Name a method that applies to them."
        )
    if resolved in _RESERVED_REGISTRATIONS:
        raise NotImplementedError(
            f"{param}='{resolved}' is reserved and not implemented yet."
        )
    if "translation" not in requested:
        raise NotImplementedError(
            f"Removing {needs_method} while keeping 'translation' is not "
            "implemented. Add 'translation' to invariant_to."
        )
    if keeps_scale and resolved == "first_order" and not first_order_keeps_scale:
        raise NotImplementedError(
            f"Keeping the size with {param}='first_order' is not "
            "implemented for this estimator. Add 'scale' to invariant_to, or "
            f"use {param}='moment'."
        )
    parameter_groups = [g for g in requested if g in PARAMETER_GROUPS]
    if parameter_groups and resolved == "moment":
        raise ValueError(
            f"{param}='moment' keeps the parameterization of the input and "
            f"removes no parameter group. Use {param}='first_order', or "
            f"leave {parameter_groups} out of invariant_to."
        )
    if parameter_groups and not align_parameter:
        raise ValueError(
            "align_parameter=False keeps the parameterization of the input and "
            f"removes no parameter group. Leave {parameter_groups} out of "
            "invariant_to, or pass align_parameter=True."
        )

    all_rules = ("auto", "shape", "codomain", "parameter")
    rules = all_rules if sign_method == "auto" else (sign_method,)
    reversals = (
        ("auto", "align", "never")
        if resolved == "first_order" and align_parameter and domain != "sphere"
        else ("auto",)
    )

    def removes(rule, direction):
        return removed_groups(
            domain,
            n_dim,
            resolved,
            scale=not keeps_scale,
            align_parameter=align_parameter,
            reversal=direction,
            sign_method=rule,
        )

    for rule in rules:
        for direction in reversals:
            if removes(rule, direction) == requested:
                return Invariance(requested, resolved, not keeps_scale, direction, rule)
    if sign_method != "auto" and any(
        removes(rule, d) == requested for rule in all_rules for d in reversals
    ):
        raise ValueError(
            f"With sign_method={sign_method!r}, registration='{resolved}' does "
            f"not remove exactly {list(requested)}. Leave sign_method='auto', "
            "and invariant_to chooses the rule."
        )
    options = sorted(
        {removes(rule, d) for rule in all_rules for d in reversals},
        key=lambda groups: (len(groups), groups),
    )
    raise ValueError(
        f"registration='{resolved}' cannot remove exactly {list(requested)} "
        f"here. With these settings it removes one of: "
        f"{[list(groups) for groups in options]}."
    )


@dataclass(frozen=True)
class SignChoice:
    """The residual-group element a route chose, and how surely.

    Attributes
    ----------
    index : int
        Position of the chosen candidate.
    stage : str
        What left one candidate: ``"parameter"`` or ``"codomain"`` (the
        anchor of that name), ``"skewness"`` or ``"hierarchy"`` (the
        statistics of ``sign_method="shape"``), or ``"tie"`` (stage 3: the
        candidates still tied after the route, of which the first is kept).
    order : int
        Order of the last moment of the hierarchy that decided (``0``
        otherwise).
    margin : float
        Largest change of each quantity the deciding stage compares (the
        anchor's scores, or the statistics of the shape) under which the
        choice cannot change: the L-infinity distance to the nearest change.
        ``0`` at a tie.
    floor : float
        Numerical floor of the statistics of the shape (``0`` for the other
        stages, which do not integrate numerically).
    fell_back : bool
        Whether the first anchor of the route left the candidates tied, so
        that a later anchor or stage 3 chose.
    certified : bool
        ``False`` when the statistics of the shape, as far as they decided,
        are within ``_SHAPE_FLOOR_MULTIPLE`` floors of changing the choice
        (or of reaching ``sign_tol`` where read as zero) even on the refined
        grid.
    """

    index: int
    stage: str
    order: int = 0
    margin: float = 0.0
    floor: float = 0.0
    fell_back: bool = False
    certified: bool = True


def choose_candidate(scores, route):
    """The residual-group candidate a route chooses, with its margin.

    Each anchor of ``route`` keeps the candidates whose score is within
    ``_TIE_TOL`` of the best among those still left. An anchor thus only
    decides what the previous ones left open. Candidates still tied after the
    route go to stage 3, which takes the first of them: candidates are listed
    with stage 3's choice first.

    The margin of an anchor that scores is half the gap between the best
    score and the best of those it rejected: the largest change of each score
    under which the choice cannot change. The ``"shape"`` anchor brings its
    own margin and floor (:func:`shape_choice`).

    Parameters
    ----------
    scores : dict of str to array-like of shape (n_candidates,) or ShapeChoice
        For each anchor, a score per candidate (higher is better), or for
        ``"shape"`` the :class:`ShapeChoice` that holds them.
    route : sequence of str
        Anchors in order (:func:`sign_route`).

    Returns
    -------
    SignChoice
    """
    remaining = np.arange(len(_score_values(scores[route[0]])))
    certified = True
    for anchor in route:
        entry = scores[anchor]
        values = _score_values(entry)[remaining]
        kept = values >= values.max() - _TIE_TOL
        fell_back = anchor != route[0]
        if isinstance(entry, ShapeChoice):
            certified = entry.certified
            if kept.sum() == 1:
                return SignChoice(
                    int(remaining[kept][0]),
                    entry.stage,
                    entry.order,
                    entry.margin,
                    entry.floor,
                    fell_back,
                    certified,
                )
        elif kept.sum() == 1:
            margin = (values.max() - values[~kept].max()) / 2.0
            return SignChoice(
                int(remaining[kept][0]),
                anchor,
                margin=float(margin),
                fell_back=fell_back,
                certified=certified,
            )
        remaining = remaining[kept]
    return SignChoice(int(remaining[0]), "tie", fell_back=True, certified=certified)


def _score_values(entry):
    if isinstance(entry, ShapeChoice):
        return entry.scores
    return np.asarray(entry, dtype=float)


def dominant_signs(axes):
    """Sign of the largest-magnitude component of each column of ``axes``.

    Stage 3 of the SPHARM ``first_order`` and the ``moment`` routes lists
    its candidates from the axes times these signs: each registered axis,
    seen in the input's frame, has its largest-magnitude component
    positive. Components within ``_TIE_TOL`` of the largest magnitude count
    as tied, and the first of them decides in place of rounding.

    Parameters
    ----------
    axes : ndarray of shape (n_dim, k)
        Axes as columns.

    Returns
    -------
    ndarray of shape (k,)
        ``+1`` or ``-1`` per column (``+1`` for a zero column).
    """
    axes = np.asarray(axes, dtype=float)
    magnitudes = np.abs(axes)
    near_largest = magnitudes >= magnitudes.max(axis=0) - _TIE_TOL
    lead = axes[np.argmax(near_largest, axis=0), np.arange(axes.shape[1])]
    return np.where(lead < 0, -1.0, 1.0)


def shift_score(angle):
    """The ``"parameter"`` score: ``-|angle|``, the angle wrapped to ``(-pi, pi]``."""
    return -abs(math.remainder(float(angle), 2.0 * math.pi))


def proper_sign_patterns(n_dim):
    """Sign diagonals with determinant +1, the identity first."""
    if n_dim == 2:
        return [np.array([1.0, 1.0]), np.array([-1.0, -1.0])]
    return [
        np.array([1.0, 1.0, 1.0]),
        np.array([1.0, -1.0, -1.0]),
        np.array([-1.0, 1.0, -1.0]),
        np.array([-1.0, -1.0, 1.0]),
    ]


@dataclass(frozen=True, eq=False)
class ShapeChoice:
    """What ``sign_method="shape"`` read from a shape (:func:`shape_choice`).

    Attributes
    ----------
    scores : ndarray of shape (n_candidates,)
        ``1.0`` for the candidates the rule keeps, ``0.0`` for the others.
        Several are kept when the shape does not tell them apart.
    stage : str
        ``"skewness"`` or ``"hierarchy"``, whichever narrowed the candidates
        last; ``""`` when neither did.
    order : int
        Order of the last moment of the hierarchy that narrowed them (``0``
        otherwise).
    margin : float
        Largest change of each statistic under which the kept candidates
        cannot change, the statistics read as zero held at zero: the
        L-infinity distance to the nearest change. ``inf`` when nothing was
        decided.
    floor : float
        Largest change, from the coarser grid to the grid that decided, of
        the statistics the margin depends on and of those read as zero; at
        least ``_SHAPE_FLOOR_MIN``.
    certified : bool
        Whether the margin is at least ``_SHAPE_FLOOR_MULTIPLE`` floors and
        each statistic read as zero stays at or below the tolerance when moved
        by ``_SHAPE_FLOOR_MULTIPLE`` times its own change.
    """

    scores: np.ndarray
    stage: str
    order: int
    margin: float
    floor: float
    certified: bool


def shape_choice(sample, signs, *, tol, axes=None, max_order=_SHAPE_MAX_ORDER):
    """Choose among residual-group candidates by the shape, with margin and floor.

    The statistics are moments of the registered shape over its own measure
    (arc length or surface area). They depend on neither the
    parameterization nor the pose. A candidate with codomain signs ``s``
    relative to the first one changes the skewness ``gamma_i = m3_i /
    m2_i**1.5`` of axis ``i`` to ``s_i gamma_i``, and a normalized central
    moment ``mu_alpha = E[prod u_i**alpha_i]`` (``u_i`` the axis coordinate
    divided by its standard deviation) to ``prod s_i**alpha_i mu_alpha``.

    1. Skewness: the axes are taken in descending ``|gamma|``, or in the order
       of ``axes``; each axis whose sign still differs among the kept
       candidates keeps those that make its ``gamma`` positive. An axis with
       ``|gamma| <= tol`` decides nothing.
    2. Moment hierarchy, for the candidates still kept: for each order
       ``k = 2..max_order``, the moments of order ``k`` in descending ``|mu|``
       whose sign differs among the kept candidates keep those that make them
       positive, while ``|mu|`` exceeds ``tol``. A centrally symmetric shape
       has every odd moment zero, and its candidates are told apart by cross
       moments of even order. The moments of order 3 include the skewness of
       the axes that ``axes`` leaves out.

    The rule decides on the grid of ``2 * _SHAPE_REFINE`` times the smallest
    node counts, and the change of the statistics from the grid of
    ``_SHAPE_REFINE`` times is their floor. A choice whose margin is below
    ``_SHAPE_FLOOR_MULTIPLE`` floors is decided again on a grid twice as fine
    (``_SHAPE_REFINE_STEPS`` times at most).

    Margin: for each step that narrowed the candidates, the size ``|y|`` of
    the statistic that decided it, or, when other statistics could have
    decided the same step in its place, ``(|y| + v) / 2`` with ``v`` the
    smallest of their values as signed under the chosen candidate (negative
    for one that favours another candidate); the margin is the smallest over
    the steps. This is the L-infinity distance from the statistics to the
    nearest values that change the kept candidates.

    Parameters
    ----------
    sample : callable
        ``sample(refine)`` returns an iterable of ``(points, weights)``
        chunks: the registered shape of the first candidate at the nodes of
        the grid of ``refine`` times the smallest node counts, and the
        quadrature weights times the density of the shape's own measure. It
        is called once per pass over a grid.
    signs : array-like of shape (n_candidates, n_dim)
        Codomain signs of each candidate relative to the first.
    tol : float
        Size at or below which a skewness or a moment counts as zero.
    axes : sequence of int, optional
        The axes the skewness decides, in order. ``None`` takes every axis in
        descending ``|gamma|``.
    max_order : int, default=4
        Highest order of the hierarchy.

    Returns
    -------
    ShapeChoice
    """
    signs = np.asarray(signs, dtype=float)
    grids = {}

    def grid(refine):
        if refine not in grids:
            grids[refine] = _ShapeGrid(lambda: sample(refine))
        return grids[refine]

    refine = _SHAPE_REFINE
    for _ in range(_SHAPE_REFINE_STEPS + 1):
        choice = _shape_rule(
            grid(2 * refine),
            grid(refine),
            signs,
            tol=tol,
            axes=axes,
            max_order=max_order,
        )
        if choice.certified:
            break
        refine *= 2
    return choice


class _ShapeGrid:
    """Moments of a shape over its own measure on one quadrature grid.

    ``chunks()`` returns an iterable of ``(points, weights)`` over the nodes
    of the grid; each pass over the nodes calls it again, and the nodes are
    never held at once. The skewness takes one pass, of raw sums moved to the
    mean (exact up to rounding while the mean is within a few standard
    deviations of the origin, as it is once the constant mode is dropped).
    The moments of the hierarchy take one more pass per order, made only when
    the rule reaches that order.
    """

    def __init__(self, chunks):
        self._chunks = chunks
        total, s1, s2, s3 = 0.0, 0.0, 0.0, 0.0
        for points, weights in chunks():
            total = total + weights.sum()
            s1 = s1 + weights @ points
            power = points * points
            s2 = s2 + weights @ power
            power *= points
            s3 = s3 + weights @ power
        if not total > 0:
            # A shape of zero measure (or non-finite points) has no moments:
            # every statistic reads zero, and the rule decides nothing.
            mean = m2 = m3 = np.zeros(np.shape(s1)[-1] if np.ndim(s1) else 0)
            total = 0.0
        else:
            mean = s1 / total
            e2 = s2 / total
            m2 = e2 - mean**2
            m3 = s3 / total - 3.0 * mean * e2 + 2.0 * mean**3
        self.extent = m2 > _NO_EXTENT * m2.max() if m2.size else np.zeros(0, bool)
        self.mean = mean
        self.sd = np.sqrt(np.where(self.extent, m2, 1.0))
        self.gamma = np.where(self.extent, m3 / self.sd**3, 0.0)
        self._total = total
        self._moments = {}

    def moments(self, order):
        """Exponents and normalized central moments of the monomials of ``order``."""
        if order not in self._moments:
            alphas = _monomial_exponents(self.mean.shape[0], order)
            sums = np.zeros(len(alphas))
            for points, weights in self._chunks():
                unit = np.where(self.extent, (points - self.mean) / self.sd, 0.0)
                # powers[i][k] = unit[:, i] ** k, built by products
                powers = []
                for column in unit.T:
                    row = [np.ones_like(column)]
                    for _ in range(order):
                        row.append(row[-1] * column)
                    powers.append(row)
                for j, alpha in enumerate(alphas):
                    monomial = weights.copy()
                    for i, a in enumerate(alpha):
                        if a:
                            monomial *= powers[i][a]
                    sums[j] += monomial.sum()
            self._moments[order] = (
                alphas,
                sums / self._total if self._total > 0 else np.zeros_like(sums),
            )
        return self._moments[order]

    def value(self, key):
        """The statistic ``key``.

        ``(0, i)`` is the skewness of axis ``i``, ``(k, j)`` moment ``j`` of
        order ``k``.
        """
        order, j = key
        return self.gamma[j] if order == 0 else self.moments(order)[1][j]


def _shape_rule(grid, reference, signs, *, tol, axes, max_order):
    """The rule of :func:`shape_choice` on ``grid``, its floor against ``reference``."""
    keep = np.arange(len(signs))
    steps, gated = [], []
    parities = {0: signs}
    order = axes if axes is not None else np.argsort(-np.abs(grid.gamma), kind="stable")
    keep = _ordered_pass(
        grid.gamma, signs, keep, tol, order, axes is None, 0, steps, gated
    )
    stage, last = ("skewness", 0) if steps else ("", 0)
    for k in range(2, max_order + 1):
        if keep.size == 1:
            break
        alphas, mu = grid.moments(k)
        negated = (signs < 0).astype(int) @ alphas.T
        parities[k] = np.where(negated % 2 == 1, -1.0, 1.0)  # (candidates, moments)
        n_steps = len(steps)
        keep = _ordered_pass(
            mu,
            parities[k],
            keep,
            tol,
            np.argsort(-np.abs(mu), kind="stable"),
            True,
            k,
            steps,
            gated,
        )
        if len(steps) > n_steps:
            stage, last = "hierarchy", k

    chosen = keep[0]
    margin = math.inf
    for key, rivals in steps:
        size = abs(grid.value(key))
        if rivals:
            nearest = min(parities[t[0]][chosen, t[1]] * grid.value(t) for t in rivals)
            size = (size + nearest) / 2.0
        # A deciding statistic that falls to tol stops deciding.
        margin = min(margin, float(size), abs(grid.value(key)) - tol)

    def change(key):
        return abs(grid.value(key) - reference.value(key))

    involved = [key for key, _ in steps] + [t for _, rivals in steps for t in rivals]
    floor = max([change(key) for key in involved + gated] + [_SHAPE_FLOOR_MIN])
    zeros_hold = all(
        abs(grid.value(key))
        + _SHAPE_FLOOR_MULTIPLE * max(change(key), _SHAPE_FLOOR_MIN)
        <= tol
        for key in gated
    )
    scores = np.zeros(len(signs))
    scores[keep] = 1.0
    return ShapeChoice(
        scores,
        stage,
        last,
        margin,
        float(floor),
        bool(margin >= _SHAPE_FLOOR_MULTIPLE * floor and zeros_hold),
    )


def _ordered_pass(values, parity, keep, tol, order, rivals, kind, steps, gated):
    """One pass of the sign rule over the statistics ``values`` in ``order``.

    Each statistic whose ``parity`` (sign under each candidate) still differs
    among the kept candidates keeps those under which it is positive; one
    with ``|value| <= tol`` decides nothing and is recorded in ``gated``.
    Each deciding statistic is appended to ``steps`` with, when ``rivals``,
    the later statistics above ``tol`` that also tell its kept candidates
    apart. Statistics are keyed ``(kind, index)``.

    Returns
    -------
    ndarray
        The kept candidates.
    """
    order = [int(j) for j in order]
    for position, j in enumerate(order):
        if keep.size == 1:
            break
        p = parity[keep, j]
        if np.all(p == p[0]):
            continue
        if abs(values[j]) <= tol:
            gated.append((kind, j))
            continue
        later = []
        if rivals:
            later = [
                (kind, t)
                for t in order[position + 1 :]
                if abs(values[t]) > tol
                and np.any(parity[keep, t] != parity[keep, t][0])
            ]
        steps.append(((kind, j), later))
        keep = keep[p * values[j] > 0]
    return keep


def _monomial_exponents(n_dim, order):
    """Exponent vectors of the monomials of degree ``order`` in ``n_dim`` variables.

    Ordered lexicographically, highest power of the first axis first.
    """
    out = [alpha for alpha in np.ndindex(*(order + 1,) * n_dim) if sum(alpha) == order]
    return np.array(sorted(out, reverse=True), dtype=int)


def even_node_count(n):
    """The smallest even integer at least ``n``.

    An even number of uniform nodes on a circle is mapped onto itself by a
    half turn and by a reversal, the parameter actions of the residual group.
    """
    return n + (n % 2)


@dataclass(frozen=True)
class SampleRecord:
    """What registration records about one sample besides its coefficients.

    The per-sample kernels run in parallel and return this record next to the
    coefficients. ``transform`` reads the records to report on the whole call.

    Attributes
    ----------
    direction : int
        Running direction of a 2D input, read from the sign of the
        determinant of its first-order block (:func:`running_direction`):
        ``1`` counter-clockwise, ``-1`` clockwise. ``0`` where the
        registration does not read it (3D, ``moment``, ``None``) or the
        determinant is zero.
    sign : SignChoice or None
        How ``sign_method`` chose the residual-group element, where a route
        of :func:`sign_route` chose it; ``None`` elsewhere (no registration,
        ``align_parameter=False``, and ``moment`` outside 2D and 3D).
    """

    direction: int = 0
    sign: SignChoice | None = None


def node_chunks(n_rows, n_columns):
    """Slices of rows of an ``n_rows`` by ``n_columns`` grid of nodes.

    Each slice covers at most ``_SHAPE_CHUNK_NODES`` nodes (at least one row),
    so that a sampler of ``sign_method="shape"`` evaluates the shape a block
    of rows at a time.
    """
    step = max(1, _SHAPE_CHUNK_NODES // n_columns)
    for start in range(0, n_rows, step):
        yield slice(start, min(start + step, n_rows))


class SignAmbiguityWarning(UserWarning):
    """Warning that ``sign_method`` chose the signs of some samples uncertainly.

    Registration fixes the axes of a shape only as lines, and ``sign_method``
    chooses their signs. ``transform`` issues this warning once per call when
    the rule left samples tied and a later rule chose, or when it decided them
    by statistics of the shape within a few times their numerical floor. The
    signs of those samples' coefficients can then change under a small change
    of the sample. A filter can target this subclass of :class:`UserWarning`,
    for example on exactly symmetric shapes made for a test.
    """


def warn_sign_choices(records, *, sign_method):
    """Warn once when ``sign_method`` was unsure of samples of one call.

    Counts the samples whose first anchor left the candidates tied, leaving
    the choice to a later anchor or stage 3 (:attr:`SignChoice.fell_back`),
    and those whose statistics of the shape stay within
    ``_SHAPE_FLOOR_MULTIPLE`` numerical floors of changing the choice on the
    refined grid
    (:attr:`SignChoice.certified`). Either way the element chosen, and with
    it the signs of the coefficients, can change under a small change of the
    sample.

    Parameters
    ----------
    records : iterable of SampleRecord
        Records of the samples of one call.
    sign_method : str
        The rule as resolved (:func:`resolve_sign_method`).
    """
    choices = [r.sign for r in records if r.sign is not None]
    n_fell = sum(c.fell_back for c in choices)
    n_unsure = sum(not c.certified for c in choices)
    if not (n_fell or n_unsure):
        return
    parts = []
    if n_fell:
        later = (
            "the tie-break that sign_method describes chose them"
            if sign_method == "codomain"
            else "sign_method='codomain' chose them, or where that tied too the "
            "tie-break that sign_method describes"
        )
        parts.append(
            f"{n_fell} of {len(choices)} samples were not decided by "
            f"sign_method={sign_method!r}, which tied; {later}"
        )
    if n_unsure:
        parts.append(
            f"{n_unsure} of {len(choices)} samples were chosen by statistics "
            "of the shape within "
            f"{_SHAPE_FLOOR_MULTIPLE:g} times their numerical floor of "
            "changing the choice, even on the refined grid"
        )
    warnings.warn(
        "; ".join(parts) + ". The element of the residual group chosen for "
        "these samples, and with it the signs of their coefficients, can "
        "change under a small change of the sample.",
        SignAmbiguityWarning,
        stacklevel=user_stacklevel(),
    )


def running_direction(m1):
    """Running direction of a 2D sample from its first-order block.

    Parameters
    ----------
    m1 : ndarray of shape (2, 2)
        First-order block: the cosine and the sine coefficient vectors as
        columns.

    Returns
    -------
    int
        ``1`` if ``det m1 > 0`` (counter-clockwise), ``-1`` if negative
        (clockwise), ``0`` if zero.
    """
    return int(np.sign(np.linalg.det(np.asarray(m1, dtype=float))))


def first_order_polar_frame(m1, *, size_tol, user=None, remedy=None):
    """Codomain rotation of ``align_parameter=False`` from the first-order block.

    ``align_parameter=False`` keeps the parameterization of the input and
    rotates the codomain by the rotation nearest to the unnormalized
    first-order block ``M1`` (its polar factor). The images of the parameter
    axes then go to the codomain axes of the same name as nearly as a
    rotation allows:

    - 2D (``M1`` is 2 x 2): ``R = polar(M1 diag(1, s))^T`` with ``s`` the sign
      of ``det M1``. ``R M1`` is symmetric positive definite times
      ``diag(1, s)``: a clockwise input keeps its running direction.
    - 3D curve or disk (``M1`` is 3 x 2): with ``Q = polar(M1)``
      (orthonormal columns ``q1, q2``), ``R = [q1, q2, q1 x q2]^T``. The two
      columns go to the xy plane, and the first two rows of ``R M1`` are
      symmetric positive definite.
    - Sphere (``M1`` is 3 x 3, columns for the parameter axes x, y, z):
      ``R = polar(M1)^T``, and ``R M1`` is symmetric positive definite. A
      left-handed ``M1`` (``det M1 < 0``) has no proper ``R`` with that
      property: a proper codomain rotation cannot map the images of the
      parameter axes to the codomain axes without also reversing the
      parameter sphere.

    Parameters
    ----------
    m1 : ndarray of shape (n_dim, 2) or (3, 3)
        First-order block: for a curve or a disk (``n_dim`` in ``(2, 3)``)
        the cosine and the sine coefficient vectors as columns; for a sphere
        the images of the parameter axes x, y and z as columns.
    size_tol : float
        Size at or below which the semi-major axis (largest singular value)
        is read as zero (:func:`negligible_size`).
    user, remedy : str, optional
        For the messages of the errors: what takes this frame, and what to
        do instead. ``None`` names ``align_parameter=False`` and its
        alternatives.

    Returns
    -------
    rotation : ndarray of shape (n_dim, n_dim)
        Proper rotation (``det = +1``), left-applied to every coefficient
        vector.
    sigma : ndarray of shape (n_columns,)
        Singular values of ``M1`` in descending order: the semi-axes of the
        first-order ellipse or ellipsoid.

    Raises
    ------
    ValueError
        If the semi-major axis is at or below ``size_tol``; if
        ``sigma_min / sigma_max`` is at most ``_DEGREE1_RATIO_TOL`` (the
        ellipse is a segment, or the ellipsoid is flat, and the frame is not
        determined); or if the 3 x 3 block is left-handed.
    """
    m1 = np.asarray(m1, dtype=float)
    sphere = m1.shape[1] == 3
    ellipse = "ellipsoid" if sphere else "ellipse"
    u, sigma, vt = np.linalg.svd(m1, full_matrices=False)
    if user is None:
        user = "align_parameter=False"
    if not sigma[0] > size_tol:
        raise ValueError(
            f"Degenerate first-order {ellipse} (near-zero semi-major axis): "
            f"{user} takes its frame from it. "
            + (remedy or "Use registration='moment' or None.")
        )
    if sigma[-1] <= _DEGREE1_RATIO_TOL * sigma[0]:
        raise ValueError(
            f"Degenerate first-order {ellipse} (semi-axis ratio "
            f"{sigma[-1] / sigma[0]:.2e} <= {_DEGREE1_RATIO_TOL:.0e}): "
            f"{user} takes its frame from the first-order {ellipse}, which is "
            f"{'flat' if sphere else 'a segment'} here. "
            + (remedy or "Use align_parameter=True or registration='moment'.")
        )
    q = u @ vt
    if sphere:
        if np.linalg.det(q) < 0:
            raise ValueError(
                f"{user}: the degree-1 columns form a left-handed frame, and a "
                "proper codomain rotation cannot map them to the codomain axes "
                "without also flipping the parameter sphere. "
                + (remedy or "Use align_parameter=True, or mirror the input first.")
            )
        return q.T, sigma
    if m1.shape[0] == 2:
        q = q @ np.diag([1.0, float(running_direction(m1))])
        return q.T, sigma
    return np.vstack([q[:, 0], q[:, 1], np.cross(q[:, 0], q[:, 1])]), sigma


def warn_mixed_directions(records, *, setting, remedy):
    """Warn once when the 2D samples of one call run in both directions.

    A setting that keeps the running direction of the input relies on the
    samples being traced in one direction: a homologous parameterization does
    not change direction between two shapes that are not mirror images. Both
    directions in one call come from inconsistent digitization or from mirror
    images that were not mirrored. All clockwise is consistent and quiet.

    Parameters
    ----------
    records : iterable of SampleRecord
        Records of the samples of one call.
    setting : str
        The setting that keeps the running direction, as the warning names
        it (``"align_parameter=False"`` or ``"reversal='never'"``).
    remedy : str
        Sentence that says how to orient the inputs of this estimator.
    """
    directions = [r.direction for r in records]
    n_ccw = sum(d > 0 for d in directions)
    n_cw = sum(d < 0 for d in directions)
    if n_ccw and n_cw:
        warnings.warn(
            f"The samples run in both directions ({n_ccw} counter-clockwise, "
            f"{n_cw} clockwise), and {setting} keeps the "
            "running direction of each input: the same shape traced the "
            "other way round has the signs of its sine coefficients "
            "reversed. Mixed directions come from inconsistent digitization "
            f"or from mirror images that were not mirrored. {remedy}",
            UserWarning,
            stacklevel=user_stacklevel(),
        )


def moment_frame(
    vectors: npt.NDArray[np.float64],
    sign_method: str = "codomain",
    *,
    reference=None,
    shape=None,
    sign_axes=None,
    sign_tol: float = _SIGN_TOL,
) -> tuple[npt.NDArray[np.float64], float, npt.NDArray[np.float64], SignChoice | None]:
    """Principal-axis frame from the second moment of coefficient vectors.

    For an orthonormal basis, ``M = sum_k a_k a_k^T`` equals the shape second
    moment (covariance up to the measure). Its eigenvectors are the principal
    axes, which fix the codomain rotation only; the parameter domain is left
    untouched.

    Parameters
    ----------
    vectors : ndarray of shape (n_modes, n_dim)
        Coefficient vectors of all non-constant modes (one row per mode).
    sign_method : {"parameter", "codomain", "shape"}, default="codomain"
        How the signs of the axes are chosen (:func:`moment_register`
        resolves ``"auto"``). ``"parameter"``: the proper sign pattern whose
        rotation ``Q.T`` is nearest ``reference`` (largest trace of
        ``Q.T reference.T``), then ``"codomain"``. ``"codomain"``: the proper
        sign pattern whose rotation ``Q.T`` is nearest the identity (largest
        trace). ``"shape"``: the proper sign pattern that :func:`shape_choice`
        keeps for the shape seen along the principal axes, then
        ``"codomain"``. At an exact tie (stage 3), each axis with its
        largest-magnitude component positive (:func:`dominant_signs`), the
        last giving way to a proper rotation.
    reference : ndarray of shape (n_dim, n_dim), optional
        The rotation ``sign_method="parameter"`` keeps nearest: the codomain
        rotation of ``align_parameter=False``. Required for that rule.
    shape : callable, optional
        ``shape(refine)`` returns the chunks of ``(points, weights)`` of the
        input's shape in the input's codomain frame (see
        :func:`shape_choice`). Required for ``sign_method="shape"``.
    sign_axes : tuple of int, optional
        The principal axes (in descending variance) ``sign_method="shape"``
        decides, in order; ``None`` takes them in descending ``|gamma|``.
    sign_tol : float, default=1e-9
        Zero tolerance of ``sign_method="shape"``.

    Returns
    -------
    Q : ndarray of shape (n_dim, n_dim)
        Rotation whose columns are the principal axes ordered by descending
        eigenvalue, with the signs chosen by ``sign_method``. Express
        coordinates in the principal frame with ``Q.T @ v``.
    size : float
        ``sqrt(trace(M))``, the RMS (centroid) size.
    eigenvalues : ndarray of shape (n_dim,)
        Variances along the principal axes (descending).
    choice : SignChoice or None
        How the route chose the signs (``None`` outside 2D and 3D, where only
        stage 3 applies).
    """
    vectors = np.asarray(vectors, dtype=float)
    n_dim = vectors.shape[1]

    M = vectors.T @ vectors
    w, V = np.linalg.eigh(M)  # ascending eigenvalues, orthonormal columns

    order = np.argsort(w)[::-1]
    w = w[order]
    Q = V[:, order]

    # Stage 3 first, as the candidates are listed from it: each axis with
    # its largest-magnitude component positive.
    Q = Q * dominant_signs(Q)

    # A proper rotation: flip the least-significant axis when needed.
    if n_dim > 0 and np.linalg.det(Q) < 0:
        Q[:, -1] = -Q[:, -1]

    choice = None
    if n_dim in (2, 3):
        patterns = proper_sign_patterns(n_dim)
        diag = np.diag(Q)
        scores = {"codomain": [float(g @ diag) for g in patterns]}
        if sign_method == "parameter":
            # trace of (Q g)^T reference^T, a sign per entry of diag(reference Q)
            nearest = np.diag(reference @ Q)
            scores["parameter"] = [float(g @ nearest) for g in patterns]
        if sign_method == "shape":
            frame = Q.copy()
            scores["shape"] = shape_choice(
                lambda refine: ((pts @ frame, wts) for pts, wts in shape(refine)),
                patterns,
                tol=sign_tol,
                axes=sign_axes,
            )
        choice = choose_candidate(scores, sign_route(sign_method))
        Q = Q * patterns[choice.index]

    size = float(np.sqrt(np.sum(np.clip(w, 0.0, None))))
    return Q, size, w, choice


def moment_register(
    coef_flat: npt.NDArray[np.float64],
    n_dim: int,
    *,
    scale: bool = True,
    sign_method: str = "auto",
    first_order_block=None,
    flip=None,
    sign_axes=None,
    sign_tol: float = _SIGN_TOL,
    sample_shape=None,
) -> tuple[npt.NDArray[np.float64], SampleRecord]:
    """Apply moment-based codomain registration to a flat coefficient vector.

    Removes translation (constant mode -> 0), rotates the codomain to the
    principal-axis frame, and optionally divides by the centroid size. Does
    not touch the parameter domain, which ``moment`` does not resolve.
    ``sign_method="shape"`` reads the shape in the input's parameterization,
    so its choice is independent of that parameterization to the accuracy of
    the quadrature, not exactly as it is for ``first_order``.

    Parameters
    ----------
    coef_flat : ndarray of shape (n_dim * n_modes,)
        Axis-major flat coefficients; constant mode at column 0 of the
        ``reshape(n_dim, n_modes)`` view.
    n_dim : int
        Codomain dimension.
    scale : bool, default=True
        Divide by ``centroid_size`` (shape space) when ``True``; keep size
        (form space) when ``False``.
    sign_method : {"auto", "parameter", "codomain", "shape"}, default="auto"
        How the signs of the principal axes are chosen; ``"auto"`` is
        ``"shape"``. ``"parameter"`` keeps the registration nearest the
        frame of ``align_parameter=False``, the codomain rotation that
        :func:`first_order_polar_frame` takes from ``first_order_block``.
        See :func:`moment_frame`.
    first_order_block : ndarray of shape (n_dim, 2) or (3, 3), optional
        The input's first-order block, as :func:`first_order_polar_frame`
        reads it. Required for ``sign_method="parameter"``.
    flip : ndarray of shape (n_dim,) or None, default=None
        Signs applied to the principal axes after ``sign_method``
        (validated by :func:`validate_flip`).
    sign_axes : tuple of int, optional
        The principal axes ``sign_method="shape"`` decides, in order; see
        :func:`moment_frame`.
    sign_tol : float, default=1e-9
        Zero tolerance of ``sign_method="shape"``.
    sample_shape : callable, optional
        The estimator's sampler of its shape: ``sample_shape(mat, refine)``
        maps the coefficient matrix of shape ``(n_dim, n_modes)`` to the
        chunks of ``(points, weights)`` at the nodes of the grid of ``refine``
        times the smallest node counts. Required for ``sign_method="shape"``.

    Returns
    -------
    coef : ndarray of shape (n_dim * n_modes,)
        Registered flat coefficients in the same layout as the input.
    record : SampleRecord
        What the registration read from the sample.

    Raises
    ------
    ValueError
        If ``scale`` is requested but the shape size is near zero, or if
        ``sign_method="parameter"`` and the first-order block determines no
        frame (:func:`first_order_polar_frame`).
    """
    sign_method = resolve_sign_method("moment", sign_method)
    coef_flat = np.asarray(coef_flat, dtype=float)
    n_modes = coef_flat.shape[0] // n_dim
    mat = coef_flat.reshape(n_dim, n_modes).copy()

    reference = None
    if sign_method == "parameter":
        if first_order_block is None:
            raise ValueError(
                "sign_method='parameter' with registration='moment' takes its "
                "frame from the first-order block, which needs the first-order "
                "modes (n_harmonics >= 1). Use sign_method='shape' or 'codomain'."
            )
        reference, _ = first_order_polar_frame(
            first_order_block,
            size_tol=_SIZE_TOL,
            user="sign_method='parameter' with registration='moment'",
            remedy="Use sign_method='shape' or 'codomain'.",
        )

    vectors = mat[:, 1:].T  # exclude the constant (translation) mode
    shape = None
    if sign_method == "shape":
        shape = lambda refine: sample_shape(mat, refine)  # noqa: E731
    Q, size, _, choice = moment_frame(
        vectors,
        sign_method=sign_method,
        reference=reference,
        shape=shape,
        sign_axes=sign_axes,
        sign_tol=sign_tol,
    )
    if flip is not None:
        Q = Q * np.asarray(flip, dtype=float)

    mat[:, 0] = 0.0  # remove translation
    rotated = Q.T @ mat

    if scale:
        if size < _SIZE_TOL:
            raise ValueError(
                "Degenerate shape: near-zero centroid size; cannot scale. "
                "Use scale=False."
            )
        rotated = rotated / size

    return rotated.ravel(), SampleRecord(sign=choice)


###########################################################
#
#   registration transformers
#
###########################################################


class _BaseRegistration(TransformerMixin, BaseEstimator):
    """Base for registration transformers.

    Representation-neutral: it holds the shared parameter vocabulary and the
    scikit-learn ``fit``/``transform`` skeleton that batches a per-sample
    ``_register_single`` hook. Subclasses supply how the input is interpreted
    (``_setup``), how settings are validated (``_validate``), how ``method`` is
    resolved (``_resolve_method``), and the per-sample kernel
    (``_register_single``); ``_warn_records`` adds warnings over the batch.

    Registration is a per-sample canonicalization: it removes nuisance
    similarity transforms of the codomain (translation, rotation, scale) and
    the symmetry of the parameter domain. It preserves the number of samples
    and their order, so it fits the ``transform`` contract. ``fit`` is a no-op
    for the stateless methods.

    Parameters
    ----------
    n_dim : int, default=3
        Codomain dimension of the shape data.
    method : {"auto", None, "first_order", "moment"}, default="auto"
        Registration method. ``None`` passes the input through unchanged.
    scale : bool, default=True
        Whether registration removes size (shape space) or keeps it (form
        space). Only used when the resolved method is not ``None``.
    scale_method : str or None, default=None
        Size measure when ``scale=True``; ``None`` resolves to the method
        default. Valid values depend on the concrete registration.
    align_parameter : bool, default=True
        Whether ``first_order`` aligns the parameter domain as well as the
        codomain. ``False`` aligns the codomain only and keeps the
        parameterization as given.
    reversal : str, default="auto"
        Whether ``first_order`` may reverse the parameterization; concrete
        registrations state the values they accept.
    sign_method : str, default="auto"
        How the element of the residual group is chosen; concrete
        registrations state the values they accept.
    sign_axes : sequence of int or None, default=None
        The axes whose skewness ``sign_method="shape"`` makes positive, in
        the order it tries them; ``None`` takes them in descending
        ``|gamma|``.
    flip : None, sequence of int or int, default=None
        An element of the residual group applied after ``sign_method``;
        concrete registrations state the values they accept.
    reflect : bool, default=False
        Reserved. Registration keeps the orientation (a proper codomain
        rotation) in every method; ``True`` raises ``NotImplementedError``.
        To compare mirror images, mirror one side before registration.
    return_transform : bool, default=False
        Append the estimated transform as extra output columns. Reserved for a
        future release; ``True`` raises ``NotImplementedError``.
    n_jobs : int, default=None
        Number of parallel jobs over samples.
    verbose : int, default=0
        Verbosity level.
    invariant_to : "auto" or tuple of str, default="auto"
        The groups that registration removes; concrete registrations state
        the names they accept and what ``"auto"`` resolves to.
    """

    # The name of the method argument, which messages use.
    _method_param = "method"

    def __init__(
        self,
        n_dim=3,
        method="auto",
        scale=True,
        scale_method=None,
        align_parameter=True,
        reflect=False,
        return_transform=False,
        n_jobs=None,
        verbose=0,
        *,
        invariant_to="auto",
        reversal="auto",
        sign_method="auto",
        sign_axes=None,
        flip=None,
    ):
        self.n_dim = n_dim
        self.invariant_to = invariant_to
        self.method = method
        self.scale = scale
        self.scale_method = scale_method
        self.align_parameter = align_parameter
        self.reversal = reversal
        self.sign_method = sign_method
        self.sign_axes = sign_axes
        self.flip = flip
        self.reflect = reflect
        self.return_transform = return_transform
        self.n_jobs = n_jobs
        self.verbose = verbose

    # -- subclass hooks ---------------------------------------------------
    def _setup(self, X):
        """Derive fitted state from validated input (subclass hook)."""

    def _validate(self):
        """Validate registration settings; raise on invalid combinations."""

    def _invariance(self, l_max=None):
        """Resolve ``invariant_to`` with the other settings (subclass hook).

        Returns an :class:`Invariance`; ``l_max`` defaults to the degree
        inferred in ``fit``.
        """
        raise NotImplementedError

    def _resolve_method(self, l_max=None):
        """The method the kernel runs, ``"auto"`` and ``invariant_to`` resolved."""
        return self._invariance(l_max).method

    @property
    def _resolved_method(self):
        """The method resolved in ``fit``."""
        return self._resolved.method

    def _register_single(self, coef_flat):
        """Register one flat sample vector (subclass kernel).

        Returns the registered vector and the sample's :class:`SampleRecord`.
        """
        raise NotImplementedError

    def _warn_records(self, records):
        """Warn once per batch from the samples' records (subclass hook)."""
        warn_sign_choices(
            records,
            sign_method=resolve_sign_method(
                self._resolved.method, self._resolved.sign_method
            ),
        )

    # -- scikit-learn API -------------------------------------------------
    def fit(self, X, y=None):
        """Validate settings and record the input shape.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Flat shape descriptors to register.
        y : ignored

        Returns
        -------
        self : object
        """
        X = validate_data(self, X, dtype="float64")
        self._setup(X)
        self._validate()
        return self

    def transform(self, X):
        """Register each sample.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Flat shape descriptors, same width as seen in ``fit``.

        Returns
        -------
        X_registered : ndarray of shape (n_samples, n_features)
            Registered descriptors in the same layout as the input.
        """
        check_is_fitted(self)
        X = validate_data(self, X, dtype="float64", reset=False)
        results = Parallel(n_jobs=self.n_jobs, verbose=self.verbose)(
            delayed(call_for_sample)(i, self._register_single, row)
            for i, row in enumerate(X)
        )
        self._warn_records([record for _, record in results])
        return np.stack([coef for coef, _ in results])

    def inverse_transform(self, X):
        """Return registered descriptors unchanged.

        Registered descriptors are descriptors in the input's layout: the
        representatives that registration chose. Without a record of what it
        removed they map to themselves, and a
        :class:`~sklearn.pipeline.Pipeline` runs ``inverse_transform``
        through this step.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Registered descriptors, same width as seen in ``fit``.

        Returns
        -------
        X_original : ndarray of shape (n_samples, n_features)
            ``X`` as an array.
        """
        check_is_fitted(self)
        return validate_data(self, X, dtype="float64", reset=False)


class _BaseHarmonicRegistration(OneToOneFeatureMixin, _BaseRegistration):
    """Base for harmonic-coefficient registration (coef -> coef).

    Interprets the flat input as axis-major real harmonic coefficients and
    infers ``l_max`` from the input width. The output preserves the coefficient
    layout, so feature names pass through one-to-one
    (:class:`~sklearn.base.OneToOneFeatureMixin`) even though values mix across
    columns.
    """

    def _setup(self, X):
        self._l_max = infer_l_max(self.n_features_in_, self.n_dim)
        self._resolved = self._invariance()
