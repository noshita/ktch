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

import numpy as np
import numpy.typing as npt
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.utils.parallel import Parallel, delayed
from sklearn.utils.validation import check_is_fitted, validate_data

# Tolerance for detecting a near-zero shape size.
_SIZE_TOL = 1e-12

# Largest ratio sigma_min / sigma_max of the first-order singular values at
# which the first-order ellipse is read as a segment: its second axis, and
# with it the frame registration builds from that axis, is then not
# determined.
_DEGREE1_RATIO_TOL = 1e-12

# Tolerance below which a principal-axis skewness is treated as zero (the
# shape is symmetric along that axis, so its sign is intrinsically ambiguous).
_SKEW_TOL = 1e-9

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
    align_parameter=True,
    allow_align_parameter_false=False,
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
    align_parameter : bool, default=True
        Whether ``first_order`` aligns the parameter domain as well as the
        codomain.
    allow_align_parameter_false : bool, default=False
        Whether ``align_parameter=False`` is implemented for this estimator.
        Where it is not, ``False`` raises rather than silently aligning.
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
        ``return_transform``, ``align_parameter=False`` where it is not
        implemented, or ``reflect=True``.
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
    if (
        method == "first_order"
        and not align_parameter
        and not allow_align_parameter_false
    ):
        raise NotImplementedError(
            "align_parameter=False is not yet implemented; 'first_order' "
            "always aligns the parameter domain. Use align_parameter=True."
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
) -> npt.NDArray[np.float64]:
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
    ndarray of shape (n_dim * n_modes,)
        Registered flat coefficients in the same layout as the input.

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

    return rotated.ravel()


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
        parameterization as given; concrete registrations state whether they
        implement it.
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
        """Register one flat sample vector (subclass kernel)."""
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
        registered = Parallel(n_jobs=self.n_jobs, verbose=self.verbose)(
            delayed(call_for_sample)(i, self._register_single, row)
            for i, row in enumerate(X)
        )
        return np.stack(registered)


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
