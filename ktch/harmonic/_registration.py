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

import warnings
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.utils.parallel import Parallel, delayed
from sklearn.utils.validation import check_is_fitted, validate_data

from .._warnings import user_stacklevel

# Tolerance for detecting a near-zero shape size.
_SIZE_TOL = 1e-12

# Tolerance below which a principal-axis skewness is treated as zero (the
# shape is symmetric along that axis, so its sign is intrinsically ambiguous).
_SKEW_TOL = 1e-9

# Largest ratio sigma_min / sigma_max of the first-order singular values at
# which the first-order block is read as degenerate (its ellipse a segment):
# its second axis, and with it a frame built from that axis (the polar factor
# of align_parameter=False, the EFA-3D frame), is then not determined.
_DEGREE1_RATIO_TOL = 1e-12

# Registration methods reserved (contract only) but not implemented yet.
_RESERVED_REGISTRATIONS = {"landmark", "rotational_match"}
_VALID_REGISTRATIONS = {None, "first_order", "moment"} | _RESERVED_REGISTRATIONS


def call_for_sample(index, func, *args):
    """Call ``func(*args)`` for the sample at ``index``.

    A ``ValueError`` is raised again with the index in front, so that a call
    over many samples says which one it stopped on.
    """
    try:
        return func(*args)
    except ValueError as err:
        raise ValueError(f"Sample {index}: {err}") from err


def negligible_size(nonconstant):
    """The size at or below which a first-order block is read as zero.

    It is ``_DEGREE1_RATIO_TOL`` times the Frobenius norm of the shape's
    non-constant coefficients: relative to the shape, so that the reading
    does not depend on the units, and zero, so that nothing is negligible,
    only for a shape whose coefficients are all zero.

    Parameters
    ----------
    nonconstant : array-like
        The non-constant coefficients of one shape, in any layout.

    Returns
    -------
    float
    """
    return _DEGREE1_RATIO_TOL * float(np.linalg.norm(nonconstant))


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

    Raises
    ------
    ValueError
        For unknown methods, registration on non-2D/3D data, incompatible
        ``scale_method``, or ``return_transform`` with ``method=None``.
    NotImplementedError
        For reserved methods, unimplemented ``first_order``,
        ``return_transform``, or ``reflect=True``.
    """
    if method not in _VALID_REGISTRATIONS:
        raise ValueError(
            f"registration must be one of "
            f"{sorted(str(m) for m in _VALID_REGISTRATIONS)}, got '{method}'"
        )
    if method in _RESERVED_REGISTRATIONS:
        raise NotImplementedError(
            f"registration='{method}' is reserved and not implemented yet."
        )
    if method is None:
        if return_transform:
            raise ValueError("return_transform requires registration != None.")
        return
    if reflect:
        raise NotImplementedError(REFLECT_NOT_IMPLEMENTED)
    if method == "first_order" and not allow_first_order:
        raise NotImplementedError(
            "registration='first_order' is not yet implemented for this "
            "estimator; use registration='moment' or registration=None."
        )
    if n_dim not in (2, 3):
        raise ValueError(
            f"registration='{method}' applies to 2D/3D shape data only; got "
            f"n_dim={n_dim}. Use registration=None for non-shape data "
            "(normalization of n-D fields belongs to a separate interface)."
        )
    allowed = scale_methods_by_registration[method]
    if scale_method not in allowed:
        raise ValueError(
            f"scale_method='{scale_method}' is not valid for "
            f"registration='{method}'; valid options: "
            f"{sorted(str(m) for m in allowed)}."
        )
    if return_transform:
        raise NotImplementedError(
            "return_transform is not yet implemented for this estimator."
        )


@dataclass(frozen=True)
class SampleRecord:
    """What registration records about one sample besides its coefficients.

    The per-sample kernels run in parallel and return this record next to the
    coefficients, so that ``transform`` can report on the whole call.

    Attributes
    ----------
    direction : int
        Running direction of a 2D input, read from the sign of the
        determinant of its first-order block (:func:`running_direction`):
        ``1`` counter-clockwise, ``-1`` clockwise. ``0`` where the
        registration does not read it (3D, ``moment``, ``None``) or the
        determinant is zero.
    """

    direction: int = 0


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


def first_order_polar_frame(m1, *, size_tol):
    """Codomain rotation of ``align_parameter=False`` from the first-order block.

    ``align_parameter=False`` keeps the parameterization of the input and
    rotates the codomain by the rotation nearest to the unnormalized
    first-order block ``M1`` (its polar factor), so that the images of the
    parameter axes go to the codomain axes of the same name as nearly as a
    rotation allows:

    - 2D (``M1`` is 2 x 2): ``R = polar(M1 diag(1, s))^T`` with ``s`` the sign
      of ``det M1``. ``R M1`` is symmetric positive definite times
      ``diag(1, s)``, so a clockwise input keeps its running direction.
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
    if not sigma[0] > size_tol:
        raise ValueError(
            f"Degenerate first-order {ellipse} (near-zero semi-major axis); "
            "cannot register. Use registration='moment' or None."
        )
    if sigma[-1] <= _DEGREE1_RATIO_TOL * sigma[0]:
        raise ValueError(
            f"Degenerate first-order {ellipse} (semi-axis ratio "
            f"{sigma[-1] / sigma[0]:.2e} <= {_DEGREE1_RATIO_TOL:.0e}): "
            "align_parameter=False takes its frame from the first-order "
            f"{ellipse}, which is {'flat' if sphere else 'a segment'} here. "
            "Use align_parameter=True or registration='moment'."
        )
    q = u @ vt
    if sphere:
        if np.linalg.det(q) < 0:
            raise ValueError(
                "align_parameter=False: the degree-1 columns form a left-handed "
                "frame, and a proper codomain rotation cannot map them to the "
                "codomain axes without also flipping the parameter sphere. Use "
                "align_parameter=True, or mirror the input first."
            )
        return q.T, sigma
    if m1.shape[0] == 2:
        q = q @ np.diag([1.0, float(running_direction(m1))])
        return q.T, sigma
    return np.vstack([q[:, 0], q[:, 1], np.cross(q[:, 0], q[:, 1])]), sigma


def warn_mixed_directions(records, *, remedy):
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
    remedy : str
        Sentence that says how to orient the inputs of this estimator.
    """
    directions = [r.direction for r in records]
    n_ccw = sum(d > 0 for d in directions)
    n_cw = sum(d < 0 for d in directions)
    if n_ccw and n_cw:
        warnings.warn(
            f"The samples run in both directions ({n_ccw} counter-clockwise, "
            f"{n_cw} clockwise), and align_parameter=False keeps the "
            "running direction of each input: the same shape traced the "
            "other way round has the signs of its sine coefficients "
            "reversed. Mixed directions come from inconsistent digitization "
            f"or from mirror images that were not mirrored. {remedy}",
            UserWarning,
            stacklevel=user_stacklevel(),
        )


def moment_frame(
    vectors: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], float, npt.NDArray[np.float64]]:
    """Principal-axis frame from the second moment of coefficient vectors.

    For an orthonormal basis, ``M = sum_k a_k a_k^T`` equals the shape second
    moment (covariance up to the measure). Its eigenvectors are the principal
    axes, which fix the codomain rotation only; the parameter domain is left
    untouched.

    Parameters
    ----------
    vectors : ndarray of shape (n_modes, n_dim)
        Coefficient vectors of all non-constant modes (one row per mode).

    Returns
    -------
    Q : ndarray of shape (n_dim, n_dim)
        Rotation whose columns are the principal axes ordered by descending
        eigenvalue. The per-axis sign is fixed by the skewness of the mode
        projections (rotation-invariant; positive skew), falling back to the
        largest-magnitude component for (near-)symmetric axes. Express
        coordinates in the principal frame with ``Q.T @ v``.
    size : float
        ``sqrt(trace(M))``, the RMS (centroid) size.
    eigenvalues : ndarray of shape (n_dim,)
        Variances along the principal axes (descending).
    """
    vectors = np.asarray(vectors, dtype=float)
    n_dim = vectors.shape[1]

    M = vectors.T @ vectors
    w, V = np.linalg.eigh(M)  # ascending eigenvalues, orthonormal columns

    order = np.argsort(w)[::-1]
    w = w[order]
    Q = V[:, order]

    # Sign convention: positive skewness of the projections along each axis
    # (rotation-invariant). For symmetric axes (near-zero skew) fall back to a
    # deterministic largest-magnitude rule.
    proj = vectors @ Q  # (n_modes, n_dim)
    skew = np.sum(proj**3, axis=0)
    for j in range(n_dim):
        if abs(skew[j]) > _SKEW_TOL:
            if skew[j] < 0:
                Q[:, j] = -Q[:, j]
        else:
            col = Q[:, j]
            k = int(np.argmax(np.abs(col)))
            if col[k] < 0:
                Q[:, j] = -col

    # A proper rotation: flip the least-significant axis when needed.
    if n_dim > 0 and np.linalg.det(Q) < 0:
        Q[:, -1] = -Q[:, -1]

    size = float(np.sqrt(np.sum(np.clip(w, 0.0, None))))
    return Q, size, w


def moment_register(
    coef_flat: npt.NDArray[np.float64],
    n_dim: int,
    *,
    scale: bool = True,
) -> tuple[npt.NDArray[np.float64], SampleRecord]:
    """Apply moment-based codomain registration to a flat coefficient vector.

    Removes translation (constant mode -> 0), rotates the codomain to the
    principal-axis frame, and optionally divides by the centroid size. Does
    not touch the parameter domain, which ``moment`` does not resolve.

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

    Returns
    -------
    coef : ndarray of shape (n_dim * n_modes,)
        Registered flat coefficients in the same layout as the input.
    record : SampleRecord
        What the registration read from the sample.

    Raises
    ------
    ValueError
        If ``scale`` is requested but the shape size is near zero.
    """
    coef_flat = np.asarray(coef_flat, dtype=float)
    n_modes = coef_flat.shape[0] // n_dim
    mat = coef_flat.reshape(n_dim, n_modes).copy()

    vectors = mat[:, 1:].T  # exclude the constant (translation) mode
    Q, size, _ = moment_frame(vectors)

    mat[:, 0] = 0.0  # remove translation
    rotated = Q.T @ mat

    if scale:
        if size < _SIZE_TOL:
            raise ValueError(
                "Degenerate shape: near-zero centroid size; cannot scale. "
                "Use scale=False."
            )
        rotated = rotated / size

    return rotated.ravel(), SampleRecord()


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
    (``_register_single``).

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
    """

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
    ):
        self.n_dim = n_dim
        self.method = method
        self.scale = scale
        self.scale_method = scale_method
        self.align_parameter = align_parameter
        self.reflect = reflect
        self.return_transform = return_transform
        self.n_jobs = n_jobs
        self.verbose = verbose

    # -- subclass hooks ---------------------------------------------------
    def _setup(self, X):
        """Derive fitted state from validated input (subclass hook)."""

    def _validate(self):
        """Validate registration settings; raise on invalid combinations."""

    def _resolve_method(self):
        """Resolve ``method`` to a concrete registration method."""
        return self.method

    def _register_single(self, coef_flat):
        """Register one flat sample vector (subclass kernel).

        Returns the registered vector and the sample's :class:`SampleRecord`.
        """
        raise NotImplementedError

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
        return np.stack([coef for coef, _ in results])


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
        self._resolved_method = self._resolve_method()
