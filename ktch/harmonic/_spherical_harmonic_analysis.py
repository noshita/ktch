"""Spherical Harmonic (SPHARM) Analysis"""

# Copyright 2020 Koji Noshita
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
from functools import lru_cache

import numpy as np
import numpy.typing as npt
import pandas as pd
import scipy as sp
from scipy.spatial.transform import Rotation
from sklearn.base import (
    BaseEstimator,
    ClassNamePrefixFeaturesOutMixin,
    TransformerMixin,
)
from sklearn.utils.parallel import Parallel, delayed

from ._registration import (
    _DEGREE1_RATIO_TOL,
    _BaseHarmonicRegistration,
    call_for_sample,
    infer_l_max,
    moment_register,
    negligible_size,
    validate_registration,
)

# Tolerance for detecting pole singularity in xyz2spherical.
_POLE_TOL = 1e-12

# Tolerance below which a principal-axis skewness is treated as zero.
_SKEW_TOL = 1e-9

# Largest cosine between two degree-1 columns for the parameter sphere to
# count as already aligned (align_parameter=False). SPHARM-PDM writes six
# decimals, and an aligned .coef file shows cosines of order 1e-5.
_DEGREE1_COSINE_TOL = 1e-3

# Domains a rotation can act on; see rotate_spharm_coeffs.
_ROTATION_DOMAINS = ("parameter", "codomain", "coupled")

# Tolerance for accepting a supplied matrix as orthogonal.
_ORTHOGONAL_TOL = 1e-8

# Tolerance for reading a specimen as sitting in the first_order frame (the
# polar factor of its degree-1 block is the identity), and two per-sample
# rotations as equal, when rotate_spharm_coeffs checks per-sample rotations.
_CANONICAL_FRAME_TOL = 1e-10

# Highest degree for which the closed-form Wigner small-d is float64-safe.
# The factorial series overflows at l = 50 (verified), producing NaN; guard
# against silent corruption above this.
_WIGNER_D_LMAX = 49

# Precomputed factorials (float64) for the Wigner small-d series.
# Used indices reach 2 * l (<= 2 * _WIGNER_D_LMAX).
_WIGNER_FACT = np.array(
    [math.factorial(k) for k in range(2 * _WIGNER_D_LMAX + 1)], dtype=np.float64
)


class SphericalHarmonicAnalysis(
    ClassNamePrefixFeaturesOutMixin, TransformerMixin, BaseEstimator
):
    r"""Spherical Harmonic (SPHARM) Analysis

    Parameters
    ----------
    n_harmonics: int, default=10
        Number of harmonics to use ($l_\mathrm{max}$).
    n_dim: int, default=3
        Dimension of the codomain, i.e. the number of components
        of the :math:`\mathbb{R}^D`-valued function expanded on the sphere.
        Any positive integer is supported; ``3`` is the common surface
        mapping and ``1`` corresponds to a scalar field on the sphere.
    registration : {"auto", None, "first_order", "moment"}, default="auto"
        Shape-registration method (2D/3D shape data only). ``"auto"`` (default)
        registers the 3D surface case (``n_dim=3``) with ``"first_order"`` and
        leaves other dimensions unregistered (``None``). ``None`` returns raw
        coefficients. ``"first_order"`` uses the l=1 ellipsoid (first-order
        ellipsoid canonicalization, Brechbühler et al. 1995) to align both the
        codomain orientation and the parameter sphere (SO(3)).
        ``"moment"`` aligns the codomain to the inertia-tensor principal axes
        and scales by centroid size.
    scale : bool, default=True
        Whether registration removes size or keeps it.
        Only used when ``registration != None``.
    scale_method : str or None, default=None
        Size measure when ``scale=True``; one of ``"semi_major_axis"``,
        ``"ellipsoid_volume"``, ``"centroid_size"``, or ``None``. ``None``
        resolves to the method default (``"first_order"``:
        ``"semi_major_axis"``; ``"moment"``: ``"centroid_size"``).
        ``"ellipsoid_volume"`` raises ``ValueError`` for a sample whose
        first-order ellipsoid is flat, which has no volume.
    align_parameter : bool, default=True
        Whether ``"first_order"`` rotates the parameter sphere (SO(3)) as well
        as the codomain. ``False`` rotates the codomain only and keeps the
        parameterization as given; see
        :class:`SphericalHarmonicRegistration` for when that is appropriate.
    reflect : bool, default=False
        Whether to also remove reflection (chirality). ``False`` enforces a
        proper codomain rotation (``det=+1``); ``True`` allows an improper
        rotation, canonicalizing chirality. Used with ``"moment"`` and
        ``"first_order"``.
    return_transform : bool, default=False
        Append the registration parameters as extra output columns. Reserved
        for a future release (planned: the first-order ellipsoid orientation
        angles and scale); setting ``True`` raises ``NotImplementedError``.
    n_jobs: int, default=None
        The number of jobs to run in parallel. None means 1 unless in a
        joblib.parallel_backend context. -1 means using all processors.
    verbose: int, default=0
        The verbosity level.


    Notes
    -----
    [Ritche_Kemp_1999]_, [Shen_etal_2009]_

    A surface point :math:`\mathbf{p}(\theta, \phi)` is expanded as

    .. math::
        \mathbf{p}(\theta, \phi) = \sum_{l=0}^{L} \sum_{m=-l}^l
            a_l^m \, S_l^m(\theta, \phi)

    where :math:`S_l^m` are real orthonormal spherical harmonics defined
    in terms of the complex harmonics :math:`Y_l^m`:

    * :math:`S_l^0 = Y_l^0`
    * :math:`S_l^m = \sqrt{2}\,(-1)^m\,\mathrm{Re}(Y_l^m)` for :math:`m > 0`
    * :math:`S_l^m = \sqrt{2}\,(-1)^{|m|}\,\mathrm{Im}(Y_l^{|m|})` for :math:`m < 0`

    The coefficients :math:`a_l^m` are real-valued, so ``transform``
    returns a ``float64`` array.  Conversion utilities
    ``_complex_to_real_sph_coef`` and ``_real_to_complex_sph_coef`` are
    available for interoperability with complex-basis representations.

    References
    ----------

    .. [Ritche_Kemp_1999] Ritchie, D.W., Kemp, G.J.L. (1999) Fast computation, r
       otation, and comparison of low resolution spherical harmonic molecular surfaces.
       J. Comput. Chem. 20: 383–395.
    .. [Shen_etal_2009] Shen, L., Farid, H., McPeek, M.A. (2009)
       Modeling three-dimensional morphological structures using spherical harmonics.
       Evolution (N. Y). 63: 1003–1016.



    """

    # Size measures permitted per registration method (SPHARM = ellipsoid-based).
    _SCALE_METHODS_BY_REGISTRATION = {
        "first_order": {None, "semi_major_axis", "ellipsoid_volume"},
        "moment": {None, "centroid_size"},
    }

    def __init__(
        self,
        n_harmonics=10,
        n_dim=3,
        registration="auto",
        scale=True,
        scale_method=None,
        align_parameter=True,
        reflect=False,
        return_transform=False,
        n_jobs=None,
        verbose=0,
    ):
        self.n_harmonics = n_harmonics
        self.n_dim = n_dim
        self.registration = registration
        self.scale = scale
        self.scale_method = scale_method
        self.align_parameter = align_parameter
        self.reflect = reflect
        self.return_transform = return_transform
        self.n_jobs = n_jobs
        self.verbose = verbose

    def _resolve_method(self):
        """Resolve ``"auto"`` to a concrete method: ``"first_order"`` for the
        3D surface case (``n_dim=3``) with at least the l=1 modes, ``None``
        otherwise.
        """
        if self.registration == "auto":
            if self.n_dim == 3 and self.n_harmonics >= 1:
                return "first_order"
            return None
        return self.registration

    def _validate_registration(self):
        """Validate registration settings (raises on invalid combinations)."""
        method = self._resolve_method()
        validate_registration(
            method,
            self.scale_method,
            self._SCALE_METHODS_BY_REGISTRATION,
            n_dim=self.n_dim,
            return_transform=self.return_transform,
            allow_first_order=True,
            align_parameter=self.align_parameter,
            allow_align_parameter_false=True,
        )
        if method == "first_order" and self.n_dim != 3:
            raise ValueError(
                "registration='first_order' for SPHARM requires n_dim=3 (the "
                "l=1 ellipsoid spans a full 3D frame). Use registration="
                "'moment' or None for n_dim=2."
            )

    def _register(self, coef_flat):
        """Apply the configured registration to one flat coefficient vector."""
        return _register_spharm_coef(
            coef_flat,
            self.n_dim,
            self._resolve_method(),
            scale=self.scale,
            scale_method=self.scale_method,
            reflect=self.reflect,
            align_parameter=self.align_parameter,
        )

    def _first_order_register(self, coef_flat):
        """first_order registration for SPHARM (n_dim=3), coefficient-only.

        See :class:`SphericalHarmonicRegistration` for the algorithm.
        """
        return _first_order_register_coef(
            coef_flat,
            self.n_dim,
            scale=self.scale,
            scale_method=self.scale_method,
            reflect=self.reflect,
            align_parameter=self.align_parameter,
        )

    def fit(self, X, y=None):
        """Fit the model (no-op for stateless transformer).

        Parameters
        ----------
        X : ignored
        y : ignored

        Returns
        -------
        self
        """
        return self

    def __sklearn_is_fitted__(self):
        """Return True since this is a stateless transformer."""
        return True

    def fit_transform(self, X, y=None, theta_phi=None):
        """Fit and transform in a single step.

        Overridden to support metadata routing of ``theta_phi``.

        Parameters
        ----------
        X : list of array-like of shape (n_coords_i, 3)
            Coordinate values of n_samples.
        y : ignored
        theta_phi : list of array-like of shape (n_coords_i, 2)
            Surface parameterization of n_samples.

        Returns
        -------
        X_transformed : ndarray of shape (n_samples, n_coefficients)
        """
        return self.fit(X, y).transform(X, theta_phi=theta_phi)

    def _transform_single(self, X, theta_phi):
        """Compute real SPHARM coefficients for a single sample.

        Parameters
        ----------
        X : array-like of shape (n_coords, 3)
            Coordinate values of a surface.
        theta_phi : array-like of shape (n_coords, 2)
            Parameters indicating the position on the surface.

        Returns
        -------
        X_transformed : ndarray of shape (3 * (l_max + 1)**2,), float64
            Flat real-valued SPHARM coefficient vector.
            Layout: ``[cx_0_0, ..., cy_0_0, ..., cz_0_0, ...]``.
        """
        l_max = self.n_harmonics
        theta = theta_phi[:, 0]
        phi = theta_phi[:, 1]

        n_coords = len(theta)
        n_coeffs = (l_max + 1) ** 2
        if n_coords < n_coeffs:
            warnings.warn(
                f"Underdetermined system: n_coords ({n_coords}) < "
                f"(n_harmonics+1)**2 ({n_coeffs}). "
                f"lstsq will return a least-norm solution, not a least-squares fit. "
                f"Consider reducing n_harmonics or providing more sample points.",
                UserWarning,
                stacklevel=2,
            )

        B = _real_sph_harm_basis_matrix(l_max, theta, phi)

        sol = sp.linalg.lstsq(B, X)
        X_transformed = sol[0].T.ravel()

        return self._register(X_transformed)

    def transform(self, X, theta_phi=None):
        """Compute SPHARM coefficients.

        Parameters
        ----------
        X: list of array-like
            Coordinate values of n_samples.
            The i-th array-like whose shape (n_coords_i, 3) represents
            3D coordinate values of the i-th sample .

        theta_phi: list of array-like of shape (n_coords, 2)
            Surface parameter of n_samples.
            The i-th array-like of theta and phi values whose shape is (n_coords_i, 2).

        Returns
        -------
        X_transformed: array-like of shape (n_samples, n_coefficients)
            Returns the array-like of SPHARM coefficients.
        """
        if theta_phi is None:
            raise ValueError(
                "theta_phi is required for SphericalHarmonicAnalysis.transform(). "
                "Provide surface parameterization for each sample."
            )

        if self.n_dim < 1:
            raise ValueError(f"n_dim must be a positive integer, got {self.n_dim}")

        self._validate_registration()

        n_dim = self.n_dim
        if isinstance(X, pd.DataFrame):
            X_ = [
                row.dropna().to_numpy().reshape(n_dim, -1).T
                for idx, row in X.iterrows()
            ]
        else:
            X_ = X

        if len(theta_phi) != len(X_):
            raise ValueError(
                f"theta_phi ({len(theta_phi)}) must have the same length "
                f"as X ({len(X_)})"
            )

        if len(X_) > 0:
            d_data = np.asarray(X_[0]).shape[1]
            if d_data != n_dim:
                raise ValueError(
                    f"Each sample must have n_dim={n_dim} columns; got {d_data}."
                )

        X_transformed = np.stack(
            Parallel(n_jobs=self.n_jobs, verbose=self.verbose)(
                delayed(call_for_sample)(i, self._transform_single, X_[i], theta_phi[i])
                for i in range(len(X_))
            )
        )

        return X_transformed

    def get_feature_names_out(
        self, input_features: None | npt.ArrayLike = None
    ) -> np.ndarray:
        """Get output feature names.

        Parameters
        ----------
        input_features : ignored

        Returns
        -------
        feature_names_out : ndarray of str objects
            Transformed feature names.
        """
        return np.asarray(self._build_feature_names(), dtype=str)

    @property
    def _n_features_out(self):
        """Number of transformed output features."""
        return self.n_dim * (self.n_harmonics + 1) ** 2

    def _build_feature_names(self) -> list[str]:
        l_max = self.n_harmonics
        names = []
        for axis in _axis_prefixes(self.n_dim):
            for l in range(l_max + 1):
                for m in range(-l, l + 1):
                    names.append(f"{axis}_{l}_{m}")
        return names

    def inverse_transform(
        self,
        X_transformed,
        theta_range=None,
        phi_range=None,
        l_max=None,
    ):
        """Reconstruct surfaces from SPHARM coefficients.

        Parameters
        ----------
        X_transformed : array-like of shape (n_samples, 3 * (l_max + 1)**2)
            Flat SPHARM coefficient vectors as returned by
            :meth:`transform`.  Layout is axis-major:
            ``[cx_0_0, cx_1_-1, ..., cy_0_0, ..., cz_0_0, ...]``.
        theta_range : array-like of shape (n_theta,), optional
            Polar angle values (colatitude). Defaults to
            ``np.linspace(0, pi, 90)``.
        phi_range : array-like of shape (n_phi,), optional
            Azimuthal angle values. Defaults to
            ``np.linspace(0, 2*pi, 180)``.
        l_max : int, optional
            Maximum degree of harmonics to use. Defaults to
            ``self.n_harmonics``. When smaller, the input coefficient
            vector is truncated to the leading ``(l_max + 1) ** 2``
            terms per axis. Values greater than ``self.n_harmonics``
            raise ``ValueError``.

        Returns
        -------
        X_coords : ndarray of shape (n_samples, n_theta, n_phi, 3)
            Reconstructed surface coordinates.

        Raises
        ------
        ValueError
            If ``l_max`` is negative or greater than ``self.n_harmonics``.
        """
        if theta_range is None:
            theta_range = np.linspace(0, np.pi, 90)
        if phi_range is None:
            phi_range = np.linspace(0, 2 * np.pi, 180)
        if l_max is None:
            l_max = self.n_harmonics
        if l_max < 0:
            raise ValueError(f"l_max must be >= 0, got {l_max}")
        if l_max > self.n_harmonics:
            raise ValueError(
                f"l_max ({l_max}) cannot exceed n_harmonics ({self.n_harmonics})"
            )

        n_per_lm_full = (self.n_harmonics + 1) ** 2
        n_per_lm = (l_max + 1) ** 2
        n_samples = len(X_transformed)
        n_theta = len(theta_range)
        n_phi = len(phi_range)

        # The design matrix depends only on (l_max, theta_range, phi_range).
        # It is built once and shared by the whole batch.
        theta_grid, phi_grid = np.meshgrid(theta_range, phi_range, indexing="ij")
        basis = _real_sph_harm_basis_matrix(l_max, theta_grid.ravel(), phi_grid.ravel())

        # Axis-major layout: (n_samples, n_dim, n_per_lm_full)
        # -> take the leading n_per_lm columns of each axis block.
        coef = np.asarray(X_transformed, dtype=float).reshape(
            n_samples, self.n_dim, n_per_lm_full
        )[:, :, :n_per_lm]
        coords = coef.reshape(n_samples * self.n_dim, n_per_lm) @ basis.T
        X_coords = coords.reshape(n_samples, self.n_dim, n_theta, n_phi)

        return np.moveaxis(X_coords, 1, -1)


class SphericalHarmonicRegistration(_BaseHarmonicRegistration):
    r"""Registration of precomputed real SPHARM coefficient vectors.

    Registers coefficient arrays produced elsewhere (e.g. by
    :meth:`SphericalHarmonicAnalysis.transform`, or by external tools such as
    SlicerSALT / SPHARM-PDM) without recomputing. Input and output share the
    axis-major flat layout of :meth:`SphericalHarmonicAnalysis.transform`
    (``[cx_0_0, cx_1_-1, ..., cy_..., cz_...]``); ``l_max`` is inferred from the
    input width.

    Registration removes the codomain nuisances (translation, rotation, scale)
    and, for ``first_order``, the orientation of the parameter sphere, which
    fixes the correspondence between parameter values and surface points. It is
    a per-sample canonicalization, so ``fit`` is a no-op for the implemented
    methods and :meth:`transform` maps each coefficient vector independently.

    Parameters
    ----------
    n_dim : int, default=3
        Codomain dimension. ``first_order`` requires ``3`` (the l=1 ellipsoid
        spans a full 3D frame).
    method : {"auto", None, "first_order", "moment"}, default="auto"
        Registration method. ``"auto"`` resolves to ``"first_order"`` for
        ``n_dim=3`` and inferred ``l_max >= 1``, and ``None`` otherwise.
        ``None`` passes coefficients through unchanged. ``"first_order"`` uses
        the l=1 ellipsoid (first-order ellipsoid canonicalization,
        Brechbühler et al. 1995) to align both the codomain orientation and the
        parameter sphere (SO(3)). ``"moment"`` aligns the codomain to the
        second-moment principal axes and scales by centroid size. ``"landmark"``
        and ``"rotational_match"`` are reserved (raise ``NotImplementedError``).
    scale : bool, default=True
        Whether registration removes size (shape space) or keeps it (form
        space). Ignored when the resolved method is ``None``.
    scale_method : {None, "semi_major_axis", "ellipsoid_volume"}, default=None
        Size measure when ``scale=True``. ``None`` resolves to the method
        default (``"first_order"``: ``"semi_major_axis"``).
        ``"ellipsoid_volume"`` raises ``ValueError`` for a sample whose
        first-order ellipsoid is flat, which has no volume.
    align_parameter : bool, default=True
        Whether ``"first_order"`` rotates the parameter sphere as well as the
        codomain. ``False`` rotates the codomain only and keeps the
        parameterization as given, for input whose parameter sphere is
        already aligned or already carries a correspondence, such as
        SPHARM-PDM ``.coef`` files (with ``scale=False`` this reproduces
        their ``_ellalign`` output up to a half turn about z, see Notes). It
        warns when the degree-1 columns are not orthogonal. Ignored by
        ``"moment"``.
    reflect : bool, default=False
        Whether to also remove reflection (chirality). ``False`` enforces a
        proper codomain rotation (``det=+1``).
    return_transform : bool, default=False
        Append the estimated transform (planned: first-order ellipsoid
        orientation angles and scale) as extra output columns. Reserved;
        ``True`` raises ``NotImplementedError``.
    n_jobs : int, default=None
        Number of parallel jobs over samples.
    verbose : int, default=0
        Verbosity level.

    Notes
    -----
    ``first_order`` writes the l=1 ellipsoid as ``M1 = U Σ Vᵀ``, applies ``Uᵀ``
    to the codomain, rotates the parameter sphere by ``V`` via Wigner-D, drops
    the l=0 mode (translation), and divides by a length derived from the
    ellipsoid: the semi-major axis, or the cube root of the ellipsoid volume.
    The ellipsoid's Klein-four sign ambiguity is broken by a rotation- and
    reparameterization-invariant third moment, which is ill-conditioned for
    near-symmetric shapes.

    With ``align_parameter=False`` the codomain is rotated so that the images
    of the parameter axes fall on x, y, and z (the nearest rotation to the
    normalized degree-1 columns) and the parameter sphere is left as it is.
    The input's frame is kept; the registered degree-1 block is diagonal in
    the input's axis order. SPHARM-PDM's ``_ellalign`` frame is this output
    turned by a half turn about z, ``diag(-1, -1, 1)`` on the codomain,
    because its degree-1 basis functions follow the Condon-Shortley sign. The
    turn is the same for every specimen.

    Examples
    --------
    >>> import numpy as np
    >>> from ktch.harmonic import (
    ...     SphericalHarmonicAnalysis,
    ...     SphericalHarmonicRegistration,
    ... )
    >>> coeffs = np.random.default_rng(0).standard_normal((4, 3 * (3 + 1) ** 2))
    >>> reg = SphericalHarmonicRegistration(method="first_order", scale=False)
    >>> registered = reg.fit_transform(coeffs)
    >>> registered.shape
    (4, 48)
    """

    # Size measures permitted per registration method.
    _SCALE_METHODS_BY_REGISTRATION = {
        "first_order": {None, "semi_major_axis", "ellipsoid_volume"},
        "moment": {None, "centroid_size"},
    }

    def _resolve_method(self, l_max=None):
        """Resolve ``"auto"`` to ``"first_order"`` (3D surface with l>=1) or
        ``None``. ``l_max`` defaults to the one inferred in ``fit``.
        """
        if l_max is None:
            l_max = self._l_max
        if self.method == "auto":
            if self.n_dim == 3 and l_max >= 1:
                return "first_order"
            return None
        return self.method

    def _validate(self):
        method = self._resolved_method
        validate_registration(
            method,
            self.scale_method,
            self._SCALE_METHODS_BY_REGISTRATION,
            n_dim=self.n_dim,
            return_transform=self.return_transform,
            allow_first_order=True,
            align_parameter=self.align_parameter,
            allow_align_parameter_false=True,
        )
        if method == "first_order" and self.n_dim != 3:
            raise ValueError(
                "registration='first_order' for SPHARM requires n_dim=3 (the "
                "l=1 ellipsoid spans a full 3D frame). Use registration="
                "'moment' or None for n_dim=2."
            )

    def _register_single(self, coef_flat):
        return _register_spharm_coef(
            coef_flat,
            self.n_dim,
            self._resolved_method,
            scale=self.scale,
            scale_method=self.scale_method,
            reflect=self.reflect,
            align_parameter=self.align_parameter,
        )


###########################################################
#
#   utility functions
#
###########################################################


def _first_order_register_coef(
    coef_flat, n_dim, *, scale, scale_method, reflect, align_parameter=True
):
    """first_order registration of one flat real SPHARM coefficient vector."""
    coef_flat = np.asarray(coef_flat, dtype=float)
    n_coeffs = coef_flat.size // n_dim
    l_max = int(round(n_coeffs**0.5)) - 1
    if l_max < 1:
        raise ValueError("registration='first_order' requires n_harmonics >= 1.")
    mat = coef_flat.reshape(n_dim, n_coeffs)

    # l=1 ellipsoid: columns m=-1,0,1 -> permute to (x, y, z).
    # Real l=1 SH: S_1^{-1} ~ y, S_1^0 ~ z, S_1^1 ~ x.
    m1_xyz = mat[:, [1, 2, 3]][:, [2, 0, 1]]  # columns x, y, z

    u_mat, sig, wt = np.linalg.svd(m1_xyz)  # m1_xyz = u_mat @ diag(sig) @ wt
    if sig[0] <= negligible_size(mat[:, 1:]):
        raise ValueError(
            "Degenerate first-order ellipsoid (negligible against the higher "
            "degrees); cannot register. Use registration='moment' or None."
        )

    if align_parameter:
        w_mat = wt.T

        # Break the ellipsoid's Klein-four sign ambiguity (degree 1 fixes axes
        # only up to 180-deg flips) with the higher-order third moment. Flip
        # the coupled (U, V) columns.
        signs = _axis_third_moment_signs(mat, u_mat, l_max)
        for i in range(3):
            if signs[i] < 0:
                u_mat[:, i] = -u_mat[:, i]
                w_mat[:, i] = -w_mat[:, i]
        # Proper codomain rotation unless reflection is allowed.
        if not reflect and np.linalg.det(u_mat) < 0:
            u_mat[:, -1] = -u_mat[:, -1]
            w_mat[:, -1] = -w_mat[:, -1]

        # Parameter SO(3) alignment in the coefficient domain: rotate the
        # sphere by R = w_mat^T via Wigner-D (per axis).
        rotated = rotate_parameter_sphere(mat.T, w_mat.T)  # (n_coeffs, 3)
        rot = u_mat.T
    else:
        # Codomain only: the parameterization is kept as given and each
        # parameter axis is sent to the codomain axis of the same name.
        rotated = mat.T
        rot = _codomain_frame_from_degree1(
            m1_xyz, reflect=reflect, size_tol=negligible_size(mat[:, 1:])
        )

    # Codomain rotation + scale + translation removal.
    if scale:
        sm = scale_method or "semi_major_axis"
        if sm == "ellipsoid_volume":
            if sig[2] <= _DEGREE1_RATIO_TOL * sig[0]:
                raise ValueError(
                    f"Degenerate first-order ellipsoid (semi-axis ratio "
                    f"{sig[2] / sig[0]:.2e} <= {_DEGREE1_RATIO_TOL:.0e}): its "
                    "volume is zero, so scale_method='ellipsoid_volume' cannot "
                    "scale it. Use scale_method='semi_major_axis'."
                )
            # The divisor must be a length, as semi_major_axis is; dividing by
            # a volume would leave a residual size dependence.
            s = ((4.0 / 3.0) * np.pi * sig[0] * sig[1] * sig[2]) ** (1.0 / 3.0)
        else:  # "semi_major_axis"
            s = sig[0]
    else:
        s = 1.0

    out = (rot @ rotated.T) / s
    out[:, 0] = 0.0  # drop the constant (l=0) mode
    return out.ravel()


def _codomain_frame_from_degree1(m1_xyz, *, reflect, size_tol=0.0):
    """Codomain rotation sending the degree-1 columns to the codomain axes.

    The rows of the result are, as nearly as a rotation allows, the
    normalized columns of ``m1_xyz`` (the images of the parameter axes), in
    the input's order and with the input's signs. When the columns are
    orthogonal this is that matrix itself, as in SPHARM-PDM's coordinate
    alignment; otherwise it is the nearest orthogonal matrix (polar factor),
    and beyond ``_DEGREE1_COSINE_TOL`` a warning says so.

    Parameters
    ----------
    m1_xyz : ndarray of shape (3, 3)
        Degree-1 block with columns for the parameter axes x, y, z.
    reflect : bool
        Whether an improper frame (left-handed degree-1 columns) may be
        applied as-is, removing chirality. If ``False`` such input raises,
        because a proper rotation cannot be reached without touching the
        parameter sphere.
    size_tol : float, default=0.0
        Length at or below which a column is read as zero
        (:func:`~ktch.harmonic._registration.negligible_size`).

    Returns
    -------
    rot : ndarray of shape (3, 3)
        Orthogonal matrix to apply to the codomain.
    """
    norms = np.linalg.norm(m1_xyz, axis=0)
    if np.any(norms <= size_tol):
        raise ValueError(
            "Degenerate first-order ellipsoid (a parameter axis maps to a "
            "near-zero vector); cannot register with align_parameter=False."
        )
    unit_cols = m1_xyz / norms
    cosines = unit_cols.T @ unit_cols
    max_cos = np.max(np.abs(cosines - np.eye(3)))
    if max_cos > _DEGREE1_COSINE_TOL:
        warnings.warn(
            "align_parameter=False: the degree-1 columns are not orthogonal "
            f"(max |cos| = {max_cos:.2e}): the parameter sphere of this "
            "specimen is not aligned to its first-order ellipsoid, and the "
            "result does not reproduce SPHARM-PDM's ellipsoid alignment. The "
            "codomain is rotated by the nearest rotation and the "
            "parameterization is kept; the registered specimens are then only "
            "as consistent as their parameterizations are (for example, by a "
            "shared template). Use align_parameter=True to align the "
            "parameter sphere from the ellipsoid instead.",
            UserWarning,
            stacklevel=3,
        )
    # Nearest rotation: polar factor of the normalized columns as rows. On
    # orthogonal columns this is that matrix itself; on a six-decimal .coef
    # file the two differ by the file's own rounding (~1e-6), which is also
    # how far either is from what SPHARM-PDM computed in memory.
    u_n, _, vt_n = np.linalg.svd(unit_cols.T)
    rot = u_n @ vt_n
    if np.linalg.det(rot) < 0 and not reflect:
        raise ValueError(
            "align_parameter=False: the degree-1 columns form a left-handed "
            "frame, and a proper codomain rotation cannot map them to the "
            "codomain axes without also flipping the parameter sphere. Use "
            "align_parameter=True, or reflect=True to allow an improper "
            "rotation (which removes chirality)."
        )
    return rot


def _register_spharm_coef(
    coef_flat,
    n_dim,
    method,
    *,
    scale,
    scale_method,
    reflect,
    align_parameter=True,
):
    """Register one flat real SPHARM coefficient vector."""
    if method is None:
        return np.asarray(coef_flat, dtype=float)
    if method == "moment":
        return moment_register(coef_flat, n_dim, scale=scale, reflect=reflect)
    if method == "first_order":
        return _first_order_register_coef(
            coef_flat,
            n_dim,
            scale=scale,
            scale_method=scale_method,
            reflect=reflect,
            align_parameter=align_parameter,
        )
    raise NotImplementedError(f"registration='{method}' is not implemented yet.")


def _axis_prefixes(n_dim: int) -> list[str]:
    """Return per-axis feature-name prefixes for a ``n_dim``-valued field.

    Uses the legacy ``cx``/``cy``/``cz`` names for ``n_dim <= 3`` (so that
    ``1`` -> ``["cx"]``) and systematic ``c0``, ``c1``, ... names otherwise.
    """
    base = ["cx", "cy", "cz"]
    if n_dim <= len(base):
        return base[:n_dim]
    return [f"c{d}" for d in range(n_dim)]


@lru_cache(maxsize=None)
def _third_moment_grid_basis(l_max, n_theta, n_phi):
    """Cached real-SH design matrix and ``sin(theta)`` weights on the moment grid.

    The grid, basis, and weights depend only on ``(l_max, n_theta, n_phi)``,
    never on a specimen, so :func:`_axis_third_moment_signs` shares one build
    across all samples. Returned arrays are read-only to protect the shared cache.
    """
    theta_g = np.linspace(0.0, np.pi, n_theta)
    phi_g = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)
    tg, pg = np.meshgrid(theta_g, phi_g, indexing="ij")
    basis = _real_sph_harm_basis_matrix(l_max, tg.ravel(), pg.ravel())
    weights = np.sin(tg).ravel()
    basis.flags.writeable = False
    weights.flags.writeable = False
    return basis, weights


def _axis_third_moment_signs(mat, axes, l_max, n_theta=30, n_phi=60):
    """Canonical sign (+1 keep / -1 flip) for each codomain axis.

    Breaks the first-order ellipsoid's Klein-four sign ambiguity via the third
    moment of the reconstructed surface along each axis (``(p · axis)**3``
    integrated on a sphere grid with the ``sin(theta)`` weight; invariant to
    codomain rotation and reparameterization). The sign making the moment
    positive canonicalizes the axis; below ``_SKEW_TOL`` it falls back to the
    axis's largest component. Ill-conditioned for near-symmetric shapes.

    Parameters
    ----------
    mat : ndarray of shape (n_dim, (l_max+1)**2)
        Flat SPHARM coefficients reshaped per axis.
    axes : ndarray of shape (n_dim, k)
        Codomain axes (columns) to canonicalize.
    l_max : int
        Maximum degree.

    Returns
    -------
    ndarray of shape (k,)
        Per-axis sign in {+1, -1}; ``-1`` means flip the axis to canonicalize.
    """
    # Center the shape (drop the l=0 constant mode) so the moment is
    # translation-invariant.
    mat_centered = np.asarray(mat, dtype=float).copy()
    mat_centered[:, 0] = 0.0

    basis, weights = _third_moment_grid_basis(l_max, n_theta, n_phi)
    p = basis @ mat_centered.T  # (n_grid, n_dim)
    proj = p @ axes  # (n_grid, k)
    m3 = np.sum(weights[:, None] * proj**3, axis=0)

    axes = np.asarray(axes, dtype=float)
    signs = np.ones(axes.shape[1])
    for i in range(axes.shape[1]):
        if abs(m3[i]) > _SKEW_TOL:
            signs[i] = 1.0 if m3[i] > 0 else -1.0
        else:
            col = axes[:, i]
            k = int(np.argmax(np.abs(col)))
            signs[i] = 1.0 if col[k] >= 0 else -1.0
    return signs


def _wigner_d_small(l: int, beta: float) -> npt.NDArray[np.float64]:
    """Wigner small-d matrix ``d^l_{m'm}(beta)`` (rows m', cols m, -l..l).

    Standard real Wigner small-d (closed-form factorial series)
    (Ritchie & Kemp 1999, Shen et al. 2009). Numerically stable for
    ``l <= ~30`` (unitarity error < 1e-12); the factorial series overflows
    float64 at ``l = 50`` (NaN), so ``l > 49`` raises ``NotImplementedError``.
    Rows/columns are ordered ``m = -l, ..., l``.
    """
    if l > _WIGNER_D_LMAX:
        raise NotImplementedError(
            f"_wigner_d_small: l={l} exceeds the float64-safe range "
            f"(l <= {_WIGNER_D_LMAX}); the closed-form factorial series "
            "overflows. A recurrence/log-domain implementation is needed for "
            "higher degrees."
        )
    fact = _WIGNER_FACT
    dim = 2 * l + 1
    d = np.zeros((dim, dim))
    cb, sb = math.cos(beta / 2.0), math.sin(beta / 2.0)
    orders = range(-l, l + 1)
    for i, mp in enumerate(orders):
        for j, m in enumerate(orders):
            pref = math.sqrt(fact[l + mp] * fact[l - mp] * fact[l + m] * fact[l - m])
            s_min, s_max = max(0, m - mp), min(l + m, l - mp)
            total = 0.0
            for s in range(s_min, s_max + 1):
                den = fact[l + m - s] * fact[s] * fact[mp - m + s] * fact[l - mp - s]
                total += (
                    (-1.0) ** (mp - m + s)
                    / den
                    * cb ** (2 * l - mp + m - 2 * s)
                    * sb ** (mp - m + 2 * s)
                )
            d[i, j] = pref * total
    return d


def _wigner_D(
    l: int, alpha: float, beta: float, gamma: float
) -> npt.NDArray[np.complexfloating]:
    """Complex Wigner-D matrix ``D^l_{m'm} = e^{-i m' a} d^l_{m'm}(b) e^{-i m g}``.

    ZYZ Euler convention (alpha, gamma about z; beta about y), matching
    Ritchie & Kemp (1999) Eq. (9) and Shen et al. (2009) Eq. (14).
    """
    d = _wigner_d_small(l, beta)
    m = np.arange(-l, l + 1)
    return np.exp(-1j * m * alpha)[:, None] * d * np.exp(-1j * m * gamma)[None, :]


def rotate_spharm_coeffs(coeffs, rotation, *, domain, n_dim=3):
    """Rotate flat SPHARM coefficients in a specific domain.

    Coefficients carry two independent rotations.

    - ``"codomain"`` re-poses the shape, ``x'(p) = R x(p)``, leaving the
      correspondence untouched. Use it for a convention change applied to every
      specimen.
    - ``"parameter"`` re-indexes the parameter sphere, ``x'(R p) = x(p)``. The
      point set does not move. Use it to bring an associated field along with
      its geometry.
    - ``"coupled"`` applies both, ``x'(R p) = R x(p)``. This is the residual
      freedom of ``first_order`` registration (``M1 = U S Vᵀ`` is unchanged by
      ``(U, V) -> (UG, VG)``), so it moves a specimen to a different
      representative.

    A specimen on a different representative looks like one rotated by 180
    degrees about a principal axis. Correcting that with ``"codomain"`` fixes
    the pose and leaves the correspondence inconsistent with the remaining sample.

    Parameters
    ----------
    coeffs : array-like of shape (n_features,) or (n_samples, n_features)
        Real SPHARM coefficients in the axis-major flat layout produced by
        :meth:`SphericalHarmonicAnalysis.transform`
        (``[cx_0_0, cx_1_-1, ..., cy_..., cz_...]``). The output has the same
        shape.
    rotation : array-like of shape (k, k) or (n_samples, k, k)
        Orthogonal matrix, or one per sample. ``k`` is ``n_dim`` for
        ``domain="codomain"`` and ``3`` otherwise. Improper matrices
        (``det=-1``) are accepted, and the two domains differ: in the parameter
        domain one reverses the parameterization without moving the shape, in
        the codomain it mirrors the shape.
    domain : {"parameter", "codomain", "coupled"}
        Which domain the rotation applies to.
    n_dim : int, default=3
        Codomain dimension, needed to split the flat width
        (``n_dim * (l_max + 1) ** 2``), which does not decompose on its own.
        ``domain="coupled"`` requires ``3``.

    Returns
    -------
    ndarray
        Rotated coefficients, same shape and layout as ``coeffs``.

    Raises
    ------
    ValueError
        For an unknown ``domain``, a width that cannot be split with the given
        ``n_dim``, a rotation of the wrong shape or count, a non-orthogonal
        rotation, or ``domain="coupled"`` with ``n_dim != 3``.

    Warns
    -----
    UserWarning
        When per-sample rotations with ``domain="codomain"`` or
        ``domain="parameter"`` (``n_dim=3``) would send two or more specimens
        that share the ``first_order`` frame (the polar factor of the
        degree-1 block is the identity) to different frames. Their
        correspondence is then inconsistent across the sample. A single
        rotation, or the same rotation for every specimen, never warns.

    See Also
    --------
    rotate_parameter_sphere : the same parameter-domain rotation on the
        ``((l_max+1)**2, D)`` layout, when that is the shape already held.

    Examples
    --------
    >>> import numpy as np
    >>> from ktch.harmonic import SphericalHarmonicRegistration, rotate_spharm_coeffs
    >>> coeffs = np.random.default_rng(0).standard_normal((4, 3 * (3 + 1) ** 2))
    >>> registered = SphericalHarmonicRegistration(scale=False).fit_transform(coeffs)
    >>> flip = np.diag([1.0, -1.0, -1.0])  # a 180-degree turn about x
    >>> corrected = rotate_spharm_coeffs(registered, flip, domain="coupled")
    >>> corrected.shape
    (4, 48)
    """
    if domain not in _ROTATION_DOMAINS:
        raise ValueError(f"domain must be one of {_ROTATION_DOMAINS}; got {domain!r}.")
    if domain == "coupled" and n_dim != 3:
        raise ValueError(
            "domain='coupled' requires n_dim=3; the codomain and parameter "
            f"rotations coincide as one 3x3 matrix only there, but got "
            f"n_dim={n_dim}. Apply domain='codomain' and domain='parameter' "
            "separately instead."
        )

    coeffs = np.asarray(coeffs, dtype=float)
    if coeffs.ndim not in (1, 2):
        raise ValueError(
            "coeffs must be 1-D (a single sample) or 2-D "
            f"(n_samples, n_features); got {coeffs.ndim} dimensions."
        )
    single = coeffs.ndim == 1
    x_mat = coeffs[None, :] if single else coeffs
    n_samples, n_features = x_mat.shape
    n_coeffs = (infer_l_max(n_features, n_dim) + 1) ** 2

    k = n_dim if domain == "codomain" else 3
    rot = _check_rotation(rotation, n_samples, k)

    if rot.ndim == 2:
        out = _rotate_shared(x_mat, rot, domain, n_dim, n_coeffs)
    else:
        if domain != "coupled" and n_dim == 3:
            n_split = _n_canonical_split(x_mat, rot, n_coeffs)
            if n_split:
                warnings.warn(
                    f"Per-sample rotations with domain={domain!r} send {n_split} "
                    "specimens that share the first_order frame to different "
                    "frames, so their correspondence is no longer consistent "
                    "across the sample. To move a specimen to another "
                    "first_order representative, use domain='coupled'; for a "
                    "convention applied to every specimen, pass one rotation.",
                    UserWarning,
                    stacklevel=2,
                )
        out = np.stack(
            [
                _rotate_one(row.reshape(n_dim, n_coeffs), r, domain).ravel()
                for row, r in zip(x_mat, rot)
            ]
        )
    return out[0] if single else out


def _n_canonical_split(x_mat, rot, n_coeffs):
    """Count the specimens in the first_order frame that ``rot`` would split.

    A specimen is in the frame when the polar factor of its degree-1 block
    (columns x, y, z) is the identity and the block has full rank: canonical,
    or one coupled rotation away from it. Returns their number when there are
    two or more and their rotations are not all the same, and 0 otherwise.
    """
    if n_coeffs < 4:
        return 0
    n_samples = x_mat.shape[0]
    mats = x_mat.reshape(n_samples, 3, n_coeffs)
    m1_xyz = mats[:, :, [1, 2, 3]][:, :, [2, 0, 1]]  # columns x, y, z
    u_mat, sig, wt = np.linalg.svd(m1_xyz)
    full_rank = sig[:, -1] > _CANONICAL_FRAME_TOL * sig[:, 0]
    polar = u_mat @ wt
    at_frame = full_rank & (
        np.linalg.norm(polar - np.eye(3), axis=(1, 2)) <= _CANONICAL_FRAME_TOL
    )
    idx = np.flatnonzero(at_frame)
    if idx.size < 2:
        return 0
    spread = np.linalg.norm(rot[idx] - rot[idx[0]], axis=(1, 2))
    return int(idx.size) if spread.max() > _CANONICAL_FRAME_TOL else 0


def _check_rotation(rotation, n_samples, k):
    """Validate a rotation (or a per-sample stack) of ``k`` x ``k`` matrices."""
    rot = np.asarray(rotation, dtype=float)
    if rot.ndim == 2:
        stack = rot[None]
    elif rot.ndim == 3:
        if rot.shape[0] != n_samples:
            raise ValueError(
                f"rotation holds {rot.shape[0]} matrices but coeffs has "
                f"{n_samples} samples."
            )
        stack = rot
    else:
        raise ValueError(
            f"rotation must be ({k}, {k}) or (n_samples, {k}, {k}); got shape "
            f"{rot.shape}."
        )
    if stack.shape[1:] != (k, k):
        raise ValueError(
            f"rotation must be ({k}, {k}) for this domain and n_dim; got shape "
            f"{rot.shape}."
        )
    gram = stack @ np.transpose(stack, (0, 2, 1))
    if not np.allclose(gram, np.eye(k), atol=_ORTHOGONAL_TOL):
        raise ValueError(
            "rotation must be orthogonal (R @ R.T == I); improper matrices "
            "(det = -1) are allowed, arbitrary ones are not."
        )
    return rot


def _rotate_one(mat, rot, domain):
    """Rotate one ``(n_dim, n_coeffs)`` coefficient matrix."""
    if domain == "codomain":
        return rot @ mat
    rotated = rotate_parameter_sphere(mat.T, rot).T
    if domain == "parameter":
        return rotated
    return rot @ rotated  # "coupled"


def _rotate_shared(x_mat, rot, domain, n_dim, n_coeffs):
    """Apply one rotation to every sample.

    Wigner-D depends only on ``rot``. The batch uses
    :func:`rotate_parameter_sphere` once, stacked along its codomain axis.
    """
    n_samples = x_mat.shape[0]
    per_sample = x_mat.reshape(n_samples, n_dim, n_coeffs)
    if domain != "codomain":
        stacked = per_sample.transpose(2, 0, 1).reshape(n_coeffs, n_samples * n_dim)
        rotated = rotate_parameter_sphere(stacked, rot)
        per_sample = rotated.reshape(n_coeffs, n_samples, n_dim).transpose(1, 2, 0)
    if domain in ("codomain", "coupled"):
        per_sample = np.einsum("ij,sjk->sik", rot, per_sample)
    return per_sample.reshape(n_samples, n_dim * n_coeffs)


def rotate_parameter_sphere(
    coef_per_lm: npt.NDArray[np.float64], rotation: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Rotate the parameter sphere of real SPHARM coefficients.

    Applies the Wigner-D rotational property of spherical harmonics (Ritchie &
    Kemp 1999, Shen et al. 2009): per degree ``l`` the coefficients transform
    as ``c'_m = sum_n D^l_{m n}(R) c_n``. This is the
    method the literature uses for SPHARM rotation/registration (rotating
    coefficients, NOT re-fitting a re-parameterized surface). It is reusable
    for rotation optimization (e.g. axis-constrained rotational matching,
    Ritchie & Kemp 1999). As a property, the result equals re-expanding after
    rotating the sphere parameterization by ``rotation`` (``p -> rotation @ p``).

    Parameters
    ----------
    coef_per_lm : ndarray of shape ((l_max+1)**2,) or ((l_max+1)**2, D)
        Real SPHARM coefficients in flat ``(l, m)`` ordering. The codomain
        dimension ``D`` is arbitrary. Scalar fields and n-D fields rotate the
        same way as a 3-D surface.
    rotation : ndarray of shape (3, 3)
        Orthogonal matrix applied to the parameter sphere. Proper rotations
        (``det=+1``) and improper ones (``det=-1``, i.e. with a reflection)
        are both accepted; an improper map is handled as inversion composed
        with a proper rotation (parity ``(-1)**l`` per degree).

    Returns
    -------
    ndarray of same shape as ``coef_per_lm``
        Rotated real coefficients.

    See Also
    --------
    rotate_spharm_coeffs : the same rotation on the flat axis-major layout,
        plus the codomain and coupled domains.
    """
    coef = np.asarray(coef_per_lm)
    squeeze = coef.ndim == 1
    if squeeze:
        coef = coef[:, None]
    l_max = int(round(np.sqrt(coef.shape[0]))) - 1

    rot = np.asarray(rotation, dtype=float)
    parity = np.linalg.det(rot) < 0
    if parity:
        rot = -rot  # -R is proper for 3x3; the inversion adds (-1)**l per degree

    alpha, beta, gamma = _zyz_euler_angles(rot)
    cc = _real_to_complex_sph_coef(coef.astype(np.complex128))
    out = np.empty_like(cc)
    for l in range(l_max + 1):
        block = _wigner_D(l, alpha, beta, gamma) @ cc[l * l : (l + 1) ** 2]
        if parity:
            block = block * ((-1) ** l)
        out[l * l : (l + 1) ** 2] = block
    rotated = _complex_to_real_sph_coef(out)
    return rotated[:, 0] if squeeze else rotated


def _zyz_euler_angles(rot):
    """ZYZ Euler angles ``(alpha, beta, gamma)`` of a proper rotation.

    ``rot == Rz(alpha) @ Ry(beta) @ Rz(gamma)`` to round-off for every
    ``beta``. The angles come from the quaternion ``(x, y, z, w)`` by the
    half-angle formulas ``(alpha + gamma) / 2 = arctan2(z, w)`` and
    ``(alpha - gamma) / 2 = arctan2(-x, y)`` (Bernardes and Viollet 2022), with
    no gimbal-lock branch. scipy's ``Rotation.as_euler`` uses the same formulas
    but treats ``beta`` within 1e-7 of 0 or pi as gimbal lock and sets the third
    angle to 0; the angles it returns then rebuild a rotation that is off by up
    to ``2 sqrt(2) |sin(gamma / 2)| min(beta, pi - beta)``. Splitting the
    angles from matrix entries instead is off by ``eps / min(beta, pi - beta)``.
    """
    x, y, z, w = Rotation.from_matrix(rot).as_quat()
    half_sum = np.arctan2(z, w)
    half_diff = np.arctan2(-x, y)
    beta = 2.0 * np.arctan2(np.hypot(x, y), np.hypot(z, w))
    return float(half_sum + half_diff), float(beta), float(half_sum - half_diff)


def _real_sph_harm_y(
    l: int,
    m: int,
    theta: npt.NDArray[np.float64],
    phi: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    r"""Evaluate a real spherical harmonic :math:`S_l^m`.

    Defined via :func:`scipy.special.sph_harm_y`:

    * :math:`m = 0`:  :math:`S_l^0 = Y_l^0`
    * :math:`m > 0`:  :math:`S_l^m = \sqrt{2}\,(-1)^m\,\mathrm{Re}(Y_l^m)`
    * :math:`m < 0`:  :math:`S_l^m = \sqrt{2}\,(-1)^{|m|}\,\mathrm{Im}(Y_l^{|m|})`

    This evaluates to:

    * :math:`S_l^m = \sqrt{2}\,N_l^m\,P_l^m(\cos\theta)\,\cos(m\varphi)`
      for :math:`m > 0`
    * :math:`S_l^{-|m|} = \sqrt{2}\,N_l^{|m|}\,P_l^{|m|}(\cos\theta)\,
      \sin(|m|\varphi)` for :math:`m < 0`

    The :math:`(-1)^m` factor cancels the Condon-Shortley phase
    included in ``sph_harm_y``, yielding positive cosine/sine.
    """
    if m == 0:
        return sp.special.sph_harm_y(l, 0, theta, phi).real
    elif m > 0:
        return np.sqrt(2) * (-1) ** m * np.real(sp.special.sph_harm_y(l, m, theta, phi))
    else:
        return (
            np.sqrt(2)
            * (-1) ** abs(m)
            * np.imag(sp.special.sph_harm_y(l, abs(m), theta, phi))
        )


def _real_sph_harm_basis_matrix(
    l_max: int,
    theta: npt.NDArray[np.float64],
    phi: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    r"""Build real-valued spherical harmonic design matrix.

    Columns correspond to ``(l, m)`` pairs in the ordering
    ``(0,0), (1,-1), (1,0), (1,1), (2,-2), ...``.

    Parameters
    ----------
    l_max : int
        Maximum degree.
    theta : ndarray of shape (N,)
        Polar angle (colatitude) values.
    phi : ndarray of shape (N,)
        Azimuthal angle values.

    Returns
    -------
    ndarray of shape (N, (l_max+1)**2), float64
        Real-valued design matrix.
    """
    n_pts = len(theta)
    n_coeffs = (l_max + 1) ** 2
    B = np.empty((n_pts, n_coeffs))

    for l in range(l_max + 1):
        for m in range(-l, l + 1):
            idx = l**2 + l + m
            B[:, idx] = _real_sph_harm_y(l, m, theta, phi)

    return B


def _complex_to_real_sph_coef(
    coef_complex: npt.NDArray[np.complexfloating],
) -> npt.NDArray[np.float64]:
    r"""Convert complex SH coefficients to real SH coefficients.

    Includes the :math:`(-1)^m` Condon-Shortley phase factor,
    which makes this different from DHA's ``_complex_to_real_coef``.

    The mapping for degree ``l``, order ``m`` is:

    * ``m = 0``:  ``a_{l,0} = Re(c_{l,0})``
    * ``m > 0``:  ``a_{l,m} = \sqrt{2}\,(-1)^m\,Re(c_{l,m})``
    * ``m < 0``:  ``a_{l,m} = -\sqrt{2}\,(-1)^{|m|}\,Im(c_{l,|m|})``

    Parameters
    ----------
    coef_complex : ndarray of shape ((l_max+1)**2,) or ((l_max+1)**2, D)
        Complex coefficients in flat ordering.

    Returns
    -------
    ndarray of same shape, float64
        Real-valued coefficients.
    """
    coef_real = np.empty_like(coef_complex, dtype=np.float64)
    n_coef = coef_complex.shape[0]
    l_max = int(np.sqrt(n_coef)) - 1

    for l in range(l_max + 1):
        for m in range(-l, l + 1):
            idx = l**2 + l + m
            if m == 0:
                coef_real[idx] = np.real(coef_complex[idx])
            elif m > 0:
                coef_real[idx] = np.sqrt(2) * (-1) ** m * np.real(coef_complex[idx])
            else:
                idx_pos = l**2 + l + (-m)
                coef_real[idx] = (
                    -np.sqrt(2) * (-1) ** abs(m) * np.imag(coef_complex[idx_pos])
                )

    return coef_real


def _real_to_complex_sph_coef(
    coef_real: npt.NDArray[np.float64],
) -> npt.NDArray[np.complexfloating]:
    r"""Convert real SH coefficients to complex SH coefficients.

    Inverse of :func:`_complex_to_real_sph_coef`.  The output satisfies
    conjugate symmetry: ``c_{l,-m} = (-1)^m \overline{c_{l,m}}``.

    Parameters
    ----------
    coef_real : ndarray of shape ((l_max+1)**2,) or ((l_max+1)**2, D)
        Real-valued coefficients in flat ordering.

    Returns
    -------
    ndarray of same shape, complex128
        Complex coefficients.
    """
    coef_complex = np.empty_like(coef_real, dtype=np.complex128)
    n_coef = coef_real.shape[0]
    l_max = int(np.sqrt(n_coef)) - 1

    for l in range(l_max + 1):
        # m = 0
        idx_0 = l**2 + l
        coef_complex[idx_0] = coef_real[idx_0] + 0j

        # m > 0 and corresponding m < 0
        for m in range(1, l + 1):
            idx_pos = l**2 + l + m
            idx_neg = l**2 + l - m
            c_pos = (
                (-1) ** m * (coef_real[idx_pos] - 1j * coef_real[idx_neg]) / np.sqrt(2)
            )
            coef_complex[idx_pos] = c_pos
            coef_complex[idx_neg] = (-1) ** m * np.conj(c_pos)

    return coef_complex


def xyz2spherical(xyz: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Convert Cartesian coordinates to spherical coordinates.

    Parameters
    ----------
    xyz : ndarray of shape (n, 3)
        Cartesian coordinates (x, y, z). Points are assumed to lie on or
        near the unit sphere.

    Returns
    -------
    theta_phi : ndarray of shape (n, 2)
        Spherical coordinates ``[theta, phi]`` where ``theta`` is the
        polar angle (colatitude, 0 to pi) and ``phi`` is the azimuthal
        angle (-pi to pi).
    """
    theta = np.arccos(xyz[:, 2])
    xy_norm = np.linalg.norm(xyz[:, 0:2], axis=1)
    is_pole = xy_norm < _POLE_TOL
    phi = np.where(
        is_pole,
        0.0,
        np.sign(xyz[:, 1]) * np.arccos(xyz[:, 0] / np.where(is_pole, 1.0, xy_norm)),
    )
    return np.array([theta, phi]).T


def spharm(
    l_max: int,
    coef: list[npt.ArrayLike],
    theta_range=None,
    phi_range=None,
):
    """Reconstruct surface coordinates from SPHARM coefficients.

    Parameters
    ----------
    l_max : int
        Maximum degree of spherical harmonics.
    coef : list of array-like
        Real SPHARM coefficients. ``coef[l]`` has shape ``(2*l+1, D)``
        and ``coef[l][l+m]`` holds the ``D`` components for
        degree ``l`` and order ``m`` (``D=3`` for 3D Cartesian surfaces).
    theta_range : array-like of shape (n_theta,), optional
        Polar angle values (colatitude, 0 to pi). Defaults to
        ``np.linspace(0, pi, 90)``.
    phi_range : array-like of shape (n_phi,), optional
        Azimuthal angle values (0 to 2*pi). Defaults to
        ``np.linspace(0, 2*pi, 180)``.

    Returns
    -------
    tuple of ndarray of shape (n_theta, n_phi)
        Reconstructed coordinates. The tuple length equals the codomain
        dimension ``D`` (e.g. ``(x, y, z)`` for ``D=3``).
    """
    if theta_range is None:
        theta_range = np.linspace(0, np.pi, 90)
    if phi_range is None:
        phi_range = np.linspace(0, 2 * np.pi, 180)

    theta_grid, phi_grid = np.meshgrid(theta_range, phi_range, indexing="ij")
    B = _real_sph_harm_basis_matrix(l_max, theta_grid.ravel(), phi_grid.ravel())

    coef_matrix = np.vstack([coef[l] for l in range(l_max + 1)])  # ((l_max+1)^2, D)

    coords = B @ coef_matrix  # (N, D)
    n_theta = len(theta_range)
    n_phi = len(phi_range)

    return tuple(
        coords[:, d].reshape(n_theta, n_phi) for d in range(coef_matrix.shape[1])
    )


def cvt_spharm_coef_to_list(
    coef: npt.NDArray[np.float64],
) -> list[npt.NDArray[np.float64]]:
    """Convert SPHARM coefficient matrix to a nested list by degree.

    Parameters
    ----------
    coef : ndarray of shape ((l_max+1)**2, D) or (D, (l_max+1)**2)
        SPHARM coefficient matrix. ``D`` is the number of components of
        the field expanded on the sphere (``D=3`` for 3D Cartesian
        coordinates).  Both orientations are accepted; if the second
        axis matches ``(l_max+1)**2``, the matrix is transposed.

    Returns
    -------
    coef_list : list of ndarray
        ``coef_list[l]`` has shape ``(2*l+1, D)`` for degree ``l``.

    Raises
    ------
    ValueError
        If ``coef`` is not 2-D, or neither axis is a perfect square
        (``(l_max+1)**2``).
    """
    coef_arr = np.asarray(coef)
    if coef_arr.ndim != 2:
        raise ValueError(
            f"coef must be 2-D ((n_lm, D) or (D, n_lm)); got shape {coef_arr.shape}."
        )

    n_rows, n_cols = coef_arr.shape
    rows_sqrt = np.sqrt(n_rows)
    cols_sqrt = np.sqrt(n_cols)
    if rows_sqrt.is_integer():
        coef_per_lm = coef_arr
        lmax = int(rows_sqrt) - 1
    elif cols_sqrt.is_integer():
        coef_per_lm = coef_arr.T
        lmax = int(cols_sqrt) - 1
    else:
        raise ValueError(
            f"Invalid coefficient shape {coef_arr.shape}: neither axis is a "
            f"perfect square ((l_max+1)**2)."
        )

    coef_list = [
        np.array([coef_per_lm[l**2 + l + m] for m in range(-l, l + 1, 1)])
        for l in range(0, lmax + 1, 1)
    ]
    return coef_list
