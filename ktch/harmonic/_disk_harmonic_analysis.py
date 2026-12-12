"""Disk Harmonic Analysis"""

# Copyright 2025 Koji Noshita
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
from scipy.special import jnp_zeros, jv
from sklearn.base import (
    BaseEstimator,
    ClassNamePrefixFeaturesOutMixin,
    TransformerMixin,
)
from sklearn.utils.parallel import Parallel, delayed

from ._elliptic_fourier_analysis import _zero_area_message, rotation_matrix_2d
from ._parameterization import check_parameterization
from ._registration import (
    _DEGREE1_RATIO_TOL,
    _SIGN_TOL,
    SampleRecord,
    _BaseHarmonicRegistration,
    call_for_sample,
    check_coefficients,
    choose_candidate,
    even_node_count,
    first_order_polar_frame,
    flip_parts,
    moment_register,
    negligible_size,
    node_chunks,
    parameter_scores,
    remove_without_method,
    residual_patterns,
    resolve_invariance,
    resolve_sign_method,
    running_direction,
    shape_choice,
    sign_route,
    size_measure,
    validate_flip,
    validate_method_name,
    validate_registration,
    validate_sign_axes,
    validate_values,
    warn_mixed_directions,
    warn_sign_choices,
)


class DiskHarmonicAnalysis(
    ClassNamePrefixFeaturesOutMixin, TransformerMixin, BaseEstimator
):
    r"""Disk Harmonic Analysis

    Parameters
    ----------
    n_harmonics : int, default=10
        Maximum radial degree (:math:`n_\mathrm{max}`).
    n_dim : int, default=3
        Dimension of the codomain, i.e. the number of components
        of the :math:`\mathbb{R}^D`-valued function expanded on the unit disk.
        Any positive integer is supported; ``2``/``3`` are the common
        planar/surface mappings and ``1`` corresponds to a scalar field on
        the disk.
    parameterization : {"auto", "precomputed"}, default="auto"
        How the disk parameterization ``r_theta`` of each sample is obtained.
        DHA computes none, so both values require ``r_theta``, passed to
        ``transform`` or routed to this step. Other values raise
        ``ValueError``.
    invariant_to : "auto" or tuple of str, default="auto"
        The groups that registration removes: moving the input by any element
        of a listed group leaves the output unchanged. ``"translation"``,
        ``"rotation"`` and ``"scale"`` move the surface in space;
        ``"parameter_rotation"`` (a rotation of the disk, ``theta -> theta +
        alpha``) and ``"parameter_reflection"`` (``theta -> -theta``) change
        its parameterization and leave it in place. ``"reflection"`` is
        reserved and raises ``NotImplementedError``.

        ``"auto"`` lets the other arguments decide, as before
        ``invariant_to`` existed. With their defaults, 2D data lose
        translation, rotation, scale and ``"parameter_reflection"``, and 3D
        surfaces translation, rotation and scale. In 3D,
        ``"parameter_reflection"`` is removed only with
        ``"parameter_rotation"``.

        A tuple is removed exactly. ``registration`` runs only where a listed group
        needs a method (``"rotation"`` and the parameter groups) and is
        ignored otherwise. ``sign_method="auto"`` and the direction of the disk are
        chosen to match the tuple: listing ``"parameter_rotation"`` with
        ``"rotation"`` chooses ``sign_method="shape"``, and an explicit
        ``sign_method`` must agree with the tuple. ``scale`` and ``reversal`` must keep
        their defaults. ``()`` returns the raw coefficients,
        ``("translation",)`` sets the constant term to 0, and
        ``("translation", "scale")``, the pre-shape, which keeps the
        orientation, also divides by the size that ``scale_method`` names
        (``"centroid_size"`` by default); these three need no shape data and
        apply to any ``n_dim``. Removing another group while keeping
        ``"translation"`` raises ``NotImplementedError``. A tuple
        that these settings cannot remove exactly raises ``ValueError``,
        naming the sets they can remove.
    registration : {"auto", None, "first_order", "moment"}, default="auto"
        Shape-registration method (2D/3D shape data only; requires ``n_dim``
        in ``(2, 3)``). ``"auto"`` (default) registers 2D/3D shape data with
        ``"first_order"`` and leaves other dimensions unregistered (``None``).
        ``None`` returns raw coefficients. ``"first_order"`` uses the
        first-order disk in-plane ellipse (the ``n=1, m=±1`` modes) to align
        orientation, disk phase, and scale. ``"moment"`` aligns the codomain to
        the inertia-tensor principal axes and scales by centroid size.
    scale : bool, default=True
        Whether registration removes size or keeps it.
        Only used when ``registration != None``.
    scale_method : str or None, default=None
        Size measure when the size is removed; one of ``"semi_major_axis"``,
        ``"ellipse_area"``, ``"centroid_size"``, or ``None``, with any method
        or without one. ``None`` resolves to the method default:
        ``"ellipse_area"`` for ``"first_order"`` (all dimensions),
        ``"centroid_size"`` for ``"moment"`` and without a method. The
        first-order measures read the semi-axes of the first-order ellipse,
        the area as its square root; ``"centroid_size"`` is the norm of the
        non-constant coefficients. ``"ellipse_area"`` raises ``ValueError``
        for a sample whose first-order ellipse is a segment, which has no
        area.
    align_parameter : bool, default=True
        Whether ``"first_order"`` aligns the parameter domain (the disk phase
        and, in 2D, the direction of the disk) as well as the codomain.
        ``True`` rotates the disk to the first-order ellipse's major axis and,
        in 2D, reverses a clockwise disk (``theta -> -theta``; not with
        ``reversal="never"``). ``False`` keeps the disk parameterization of
        the input, its direction included, and rotates the codomain by the
        polar factor of the unnormalized first-order block ``M1 = [a_1^1 |
        a_1^{-1}]``, the rotation nearest to it (of ``M1 diag(1, -1)`` for a
        clockwise 2D disk): the registered ``M1`` is symmetric positive
        definite (times ``diag(1, -1)`` for a clockwise 2D disk), and in 3D
        its two columns lie in the xy plane. A first-order ellipse that is a
        segment (semi-axis ratio at most 1e-12) raises ``ValueError``. A 2D
        call whose disks run in both directions warns once.
    reversal : {"auto", "never", "align"}, default="auto"
        Whether ``"first_order"`` may reverse the disk parameterization
        (``theta -> -theta``), which turns the surface over: the disk's
        orientation decides which side of the surface faces the viewer. The
        value constrains the candidates that ``sign_method`` chooses from.

        - ``"auto"``: in 2D, ``align_parameter=True`` reverses a clockwise
          disk (the plane of the coordinates decides the side) and
          ``align_parameter=False`` keeps it. In 3D the orientation of the
          input's disk is kept.
        - ``"never"``: the rule never reverses. A clockwise 2D disk keeps its
          first-order block ``diag(a, -b)``, which
          :func:`canonical_form_report` reads as canonical with
          ``direction`` -1, and a 2D call whose disks run in both directions
          warns once. An explicit ``flip`` is applied as given.
        - ``"align"``: in 2D, a clockwise disk is reversed. In 3D the
          candidates include the two that turn the surface over, and
          ``sign_method`` decides the side: ``"shape"`` by the skewness of
          the surface, the normal axis included, ``"codomain"`` by the pose,
          and ``"parameter"`` keeps the orientation of the input's disk.

        In 3D the default keeps the side that the input's disk gives; where
        that orientation is arbitrary, orient the disks alike or pass
        ``"align"``. ``"align"`` with ``align_parameter=False``, and a value
        other than ``"auto"`` with ``"moment"``, raise ``ValueError``.
    sign_method : {"auto", "parameter", "codomain", "shape"}, default="auto"
        How ``"first_order"`` (and ``"moment"``) chooses among the
        registrations that the first-order modes cannot tell apart (the
        residual group: in 2D the half turn, codomain ``-I`` with the disk
        turned by pi; in 3D the half turn about the normal, which keeps the
        disk's orientation, and with ``reversal="align"`` the two elements
        that turn the surface over). ``"parameter"``: the candidate that turns
        the disk least, then ``"codomain"``. ``"codomain"``: the candidate
        whose codomain rotation is nearest the identity (nearest the input's
        pose). ``"shape"``: the candidate that makes the surface's skewness
        ``gamma_i = m3_i / m2_i**1.5`` positive along a registered axis, with
        the moments taken over the area of the smooth surface of the fitted
        modes; the axis is the one of largest ``|gamma|`` among those the
        candidates change (in 3D, x or y: the side of the surface that faces
        +z follows the disk's orientation and is kept, unless
        ``reversal="align"``). An axis whose ``|gamma|`` is at most 1e-9
        decides nothing; cross moments of order 2 to 4 decide what the skewness
        leaves open, then ``"codomain"``. It depends on neither the disk origin nor
        the pose, and suits surfaces whose disk origins are arbitrary. In 3D,
        where the disk orientation is arbitrary too, also pass
        ``reversal="align"``. ``"auto"``: ``"parameter"`` for ``"first_order"``,
        ``"shape"`` for ``"moment"``. Candidates still tied keep the current
        choice (for ``"moment"``, each axis with its largest-magnitude
        component positive). With ``"moment"``, ``"shape"`` reads the surface
        along the principal axes and, in 3D, decides the two axes of largest
        ``|gamma|``, and ``"parameter"`` takes the signs whose codomain
        rotation is nearest the one ``align_parameter=False`` applies (the
        rotation nearest the first-order modes). The output is then as near
        as ``"moment"`` allows to the frame the input's parameterization
        carries. A clockwise 2D disk is decided too, and keeps its
        orientation. With ``align_parameter=False`` nothing is chosen, and
        values other than ``"auto"`` raise ``ValueError``.
        ``"shape"`` integrates on a grid of 16 times the smallest node
        counts and takes the change of its statistics from the grid of 8
        times as their numerical floor. A surface whose statistics are within
        3 floors of changing the choice is decided again on a grid twice as
        fine. ``transform`` warns once per call, with counts, for the samples
        the rule left tied to a later rule, and for those still
        within 3 floors.
    sign_axes : sequence of int or None, default=None
        The axes whose skewness ``sign_method="shape"`` makes positive, in the
        order it tries them, for when there is a biological reason to decide
        by a given axis (the direction of the major axis: ``(0,)``). An axis
        whose ``|gamma|`` is at most 1e-9 decides nothing and the next is tried;
        what the named axes leave open goes to the cross moments, whose third
        order includes the skewness of the axes not named, then to
        ``"codomain"``. ``None`` takes the axes in descending ``|gamma|``. The
        axes are the registered ones (x along the major axis of the
        first-order ellipse) for ``"first_order"``, and the principal axes in
        descending variance for ``"moment"``. For ``"first_order"`` in 3D,
        axis 2 (the normal of the ellipse's plane) raises ``ValueError``
        unless ``reversal="align"``: the side that faces +z otherwise follows
        the disk's orientation. With the other values of ``sign_method`` it
        has no effect (its value is still checked).
    flip : sequence of int or None, default=None
        An element of the residual group applied to the registration that
        ``sign_method`` chose, named by the signs it puts on the codomain axes
        (``n_dim`` values, each -1 or 1). In 2D ``(-1, -1)`` is the half turn.
        In 3D ``(-1, -1, 1)`` is the half turn about the normal, and ``(1, -1,
        -1)`` and ``(-1, 1, -1)`` turn the surface over (they reverse the
        disk, ``theta -> -theta``). With ``sign_method="codomain"``, and with
        ``"parameter"`` for ``"first_order"``, applying the same ``flip``
        twice gives back the registration without it. With ``"shape"``, which
        reads the shape and so chooses the same for every candidate, and with
        ``"parameter"`` for ``"moment"``, whose anchor the codomain signs do
        not move, it gives the result of applying it once. An odd number of -1
        has no element when ``reflect=False`` and raises ``ValueError``, as
        does any value with ``align_parameter=False``.
    reflect : bool, default=False
        Reserved. Registration keeps the orientation (a proper codomain
        rotation) in every method; ``True`` raises ``NotImplementedError``.
        To compare mirror images, mirror one side before registration.
    return_transform : bool, default=False
        Append the registration parameters as extra output columns. Reserved
        for a future release (planned: the in-plane ellipse angle ``theta_0``
        and scale); setting ``True`` raises ``NotImplementedError``.
    n_jobs : int, default=None
        The number of jobs to run in parallel. None means 1 unless in a
        joblib.parallel_backend context. -1 means using all processors.
    verbose : int, default=0
        The verbosity level.

    Notes
    -----
    [Wolf_1979]_, [Verrall_Kakarala_1998]_, [Boyd_etal_2011]_, [Shaqfa_etal_2025]_

    The surface is expanded as:

    .. math::
        \mathbf{p}(r, \theta) = \sum_{n=0}^{N} \sum_{m=-n}^{n}
            a_n^m\, \tilde{D}_n^m(r, \theta)

    where :math:`\tilde{D}_n^m` are real-valued disk harmonic basis
    functions constructed from Bessel functions of the first kind
    :math:`J_m` and their derivative zeros :math:`\lambda_{n,m}`:

    .. math::
        \tilde{D}_n^0(r, \theta) &= N_{n,0}\, J_0(\lambda_{n,0}\, r)
        \\
        \tilde{D}_n^m(r, \theta) &= \sqrt{2}\, N_{n,m}\,
        J_m(\lambda_{n,m}\, r)\, \cos(m\,\theta)
        \quad (m > 0)
        \\
        \tilde{D}_n^m(r, \theta) &= \sqrt{2}\, N_{n,|m|}\,
        J_{|m|}(\lambda_{n,|m|}\, r)\, \sin(|m|\,\theta)
        \quad (m < 0)

    with normalization constants of Fourier–Bessel basis functions:

    .. math::
        N_{n,m} = \frac{1}{\sqrt{\pi\,(1 - m^2/\lambda_{n,m}^2)\, J_m(\lambda_{n,m})^2}}

    References
    ----------
    .. [Wolf_1979] Wolf, K.B., 1979. Normal Mode Expansion and Bessel Series 221–251.
    .. [Verrall_Kakarala_1998] Verrall, S.C., Kakarala, R., 1998. Disk-harmonic
       coefficients for invariant pattern recognition. J. Opt. Soc. Am. A 15,
       389.
    .. [Boyd_etal_2011] Boyd, J.P., Yu, F., 2011. Comparing seven spectral methods
       for interpolation and for solving the Poisson equation in a disk: Zernike
       polynomials, Logan–Shepp ridge polynomials, Chebyshev–Fourier Series,
       cylindrical Robert functions, Bessel–Fourier expansions, square-to-disk
       conformal mapping and radial basis functions. J. Comput. Phys. 230,
       1408–1438.
    .. [Shaqfa_etal_2025] Shaqfa, M., Choi, G.P.T., Anciaux, G., Beyer, K., 2025.
       Disk harmonics for analysing curved and flat self-affine rough surfaces
       and the topological reconstruction of open surfaces. J. Comput. Phys.
       522, 113578.

    """

    # The name of the method argument, which messages use.
    _method_param = "registration"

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
        *,
        invariant_to="auto",
        parameterization="auto",
        reversal="auto",
        sign_method="auto",
        sign_axes=None,
        flip=None,
    ):
        self.n_harmonics = n_harmonics
        self.n_dim = n_dim
        self.invariant_to = invariant_to
        self.parameterization = parameterization
        self.registration = registration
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

    def _invariance(self):
        """Resolve the settings with ``invariant_to`` (:func:`_dha_invariance`)."""
        return _dha_invariance(self, self.registration, self.n_harmonics)

    def _resolve_method(self):
        """The method the kernel runs, ``"auto"`` and ``invariant_to`` resolved."""
        return self._invariance().method

    def _validate_registration(self):
        """Validate registration settings (raises on invalid combinations)."""
        _validate_dha_registration(self, self._invariance())

    def _register(self, coef_flat):
        """Apply the configured registration to one flat coefficient vector.

        Returns the registered vector and the sample's :class:`SampleRecord`
        (:func:`_register_dha`).
        """
        return _register_dha(coef_flat, self._invariance(), self)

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

    def fit_transform(self, X, y=None, r_theta=None):
        """Fit and transform in a single step.

        Overridden to support metadata routing of ``r_theta``.

        Parameters
        ----------
        X : list of array-like of shape (n_coords_i, n_dim)
            Coordinate values of n_samples.
        y : ignored
        r_theta : list of array-like of shape (n_coords_i, 2)
            Disk parameterization of n_samples.

        Returns
        -------
        X_transformed : ndarray of shape (n_samples, n_features)
        """
        return self.fit(X, y).transform(X, r_theta=r_theta)

    def _transform_single(self, X, r_theta):
        """Compute DHA coefficients for a single sample.

        Parameters
        ----------
        X : array-like of shape (n_coords, n_dim)
            Vertex coordinates.
        r_theta : array-like of shape (n_coords, 2)
            Polar coordinates ``(r, theta)`` on the unit disk.

        Returns
        -------
        coef : ndarray of shape (n_dim * (n_harmonics+1)**2,)
            Flat real-valued coefficient vector.
        record : SampleRecord
            What the registration read from the sample.
        """
        n_max = self.n_harmonics
        r = r_theta[:, 0]
        theta = r_theta[:, 1]

        n_coords = len(r)
        n_coeffs = (n_max + 1) ** 2
        if n_coords < n_coeffs:
            warnings.warn(
                f"Underdetermined system: n_coords ({n_coords}) < "
                f"(n_harmonics+1)**2 ({n_coeffs}). "
                f"lstsq will return a least-norm solution, not a "
                f"least-squares fit. "
                f"Consider reducing n_harmonics or providing more "
                f"sample points.",
                UserWarning,
                stacklevel=2,
            )

        B = _disk_harm_basis_matrix(n_max, r, theta)
        sol = sp.linalg.lstsq(B, X)

        return self._register(sol[0].T.ravel())

    def transform(self, X, r_theta=None):
        """Compute disk harmonic coefficients.

        Parameters
        ----------
        X : list of array-like
            Coordinate values of n_samples.
            The i-th element has shape ``(n_coords_i, n_dim)``
            representing vertex coordinates.
        r_theta : list of array-like of shape (n_coords_i, 2)
            Disk parameterization of n_samples.
            The i-th element holds ``(r, theta)`` polar coordinates.

        Returns
        -------
        X_transformed : ndarray of shape (n_samples, n_features)
            Disk harmonic coefficients.
        """
        if self.n_dim < 1:
            raise ValueError(f"n_dim must be a positive integer, got {self.n_dim}")

        check_parameterization(
            self.parameterization,
            methods=(),
            routed=r_theta,
            name="r_theta",
        )
        if r_theta is None:
            raise ValueError(
                "r_theta is required for DiskHarmonicAnalysis.transform(). "
                "Provide disk parameterization for each sample."
            )

        self._validate_registration()

        n_dim = self.n_dim
        if isinstance(X, pd.DataFrame):
            X_ = [
                row.dropna().to_numpy().reshape(n_dim, -1).T for _, row in X.iterrows()
            ]
        else:
            X_ = X

        if len(r_theta) != len(X_):
            raise ValueError(
                f"r_theta ({len(r_theta)}) must have the same length as X ({len(X_)})"
            )

        if len(X_) > 0:
            d_data = np.asarray(X_[0]).shape[1]
            if d_data != n_dim:
                raise ValueError(
                    f"Each sample must have n_dim={n_dim} columns; got {d_data}."
                )

        results = Parallel(n_jobs=self.n_jobs, verbose=self.verbose)(
            delayed(call_for_sample)(i, self._transform_single, X_[i], r_theta[i])
            for i in range(len(X_))
        )
        X_transformed = np.stack([coef for coef, _ in results])
        _warn_dha_records([record for _, record in results], self, self._invariance())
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
        n_max = self.n_harmonics
        axes = _axis_prefixes(self.n_dim)
        names = []
        for axis in axes:
            for n in range(n_max + 1):
                for m in range(-n, n + 1):
                    names.append(f"{axis}_{n}_{m}")
        return names

    def inverse_transform(
        self,
        X_transformed,
        r_range=None,
        theta_range=None,
        n_max=None,
    ):
        """Reconstruct surfaces from disk harmonic coefficients.

        Parameters
        ----------
        X_transformed : array-like of shape (n_samples, n_features)
            Disk harmonic coefficients.
        r_range : array-like of shape (n_r,), optional
            Radial coordinates.  Defaults to
            ``np.linspace(0, 1, 100)``.
        theta_range : array-like of shape (n_theta,), optional
            Angular coordinates.  Defaults to
            ``np.linspace(0, 2*pi, 180)``.
        n_max : int, optional
            Maximum degree of harmonics to use.  Defaults to
            ``self.n_harmonics``.  When smaller, the input coefficient
            vector is truncated to the leading ``(n_max + 1) ** 2`` terms
            per axis.  Values greater than ``self.n_harmonics`` raise
            ``ValueError``.

        Returns
        -------
        X_coords : ndarray of shape (n_samples, n_theta, n_r, n_dim)
            Reconstructed surface coordinates.

        Raises
        ------
        ValueError
            If ``n_max`` is negative or greater than ``self.n_harmonics``, or
            if ``X_transformed`` is not 2-D, does not have
            ``n_dim * (n_harmonics + 1) ** 2`` columns, or has coefficients
            that are not all finite.
        """
        if r_range is None:
            r_range = np.linspace(0, 1, 100)
        if theta_range is None:
            theta_range = np.linspace(0, 2 * np.pi, 180)
        if n_max is None:
            n_max = self.n_harmonics
        if n_max < 0:
            raise ValueError(f"n_max must be >= 0, got {n_max}")
        if n_max > self.n_harmonics:
            raise ValueError(
                f"n_max ({n_max}) cannot exceed n_harmonics ({self.n_harmonics})"
            )

        n_full = (self.n_harmonics + 1) ** 2
        n_coeffs = (n_max + 1) ** 2
        coef = check_coefficients(
            X_transformed, n_coef=self.n_dim * n_full, flatten_3d=True
        )
        n_samples = len(coef)
        n_r = len(r_range)
        n_theta = len(theta_range)

        # The design matrix depends only on (n_max, r_range, theta_range).
        # It is built once and shared by the whole batch.
        r_grid, theta_grid = np.meshgrid(r_range, theta_range)
        basis = _disk_harm_basis_matrix(n_max, r_grid.ravel(), theta_grid.ravel())

        coef = coef.reshape(n_samples, self.n_dim, n_full)[:, :, :n_coeffs]
        coords = coef.reshape(n_samples * self.n_dim, n_coeffs) @ basis.T
        X_coords = coords.reshape(n_samples, self.n_dim, n_theta, n_r)

        return np.moveaxis(X_coords, 1, -1)


class DiskHarmonicRegistration(_BaseHarmonicRegistration):
    """Registration of disk harmonic coefficients.

    The registration that :class:`DiskHarmonicAnalysis` applies, as a step of
    its own: ``DiskHarmonicAnalysis(registration=m, **kw)`` gives the output of
    ``DiskHarmonicAnalysis(registration=None)`` followed by this class with
    ``method=m`` and the same ``kw``. It maps flat coefficient vectors to
    registered ones in the same layout. ``n_harmonics`` is inferred from the
    input width, ``n_dim * (n_harmonics + 1) ** 2``.

    Parameters
    ----------
    n_dim : int, default=3
        Codomain dimension of the surfaces.
    method : {"auto", None, "first_order", "moment"}, default="auto"
        Registration method: ``registration`` of :class:`DiskHarmonicAnalysis`.
    scale : bool, default=True
        Whether registration removes the size.
    scale_method : str or None, default=None
        Size measure; see :class:`DiskHarmonicAnalysis`.
    align_parameter : bool, default=True
        Whether ``"first_order"`` aligns the parameter domain as well as the
        codomain; see :class:`DiskHarmonicAnalysis`.
    reflect : bool, default=False
        Reserved; ``True`` raises ``NotImplementedError``.
    return_transform : bool, default=False
        Reserved; ``True`` raises ``NotImplementedError``.
    n_jobs : int, default=None
        Number of parallel jobs over samples.
    verbose : int, default=0
        Verbosity level.
    invariant_to : "auto" or tuple of str, default="auto"
        The groups that registration removes; see :class:`DiskHarmonicAnalysis`.
    reversal : {"auto", "never", "align"}, default="auto"
        Whether ``"first_order"`` may reverse the parameterization; see
        :class:`DiskHarmonicAnalysis`.
    sign_method : {"auto", "parameter", "codomain", "shape"}, default="auto"
        How the element of the residual group is chosen; see
        :class:`DiskHarmonicAnalysis`.
    sign_axes : sequence of int or None, default=None
        The axes whose skewness ``sign_method="shape"`` makes positive, in
        the order it tries them.
    flip : None or sequence of int, default=None
        An element of the residual group applied after ``sign_method``.

    Attributes
    ----------
    n_features_in_ : int
        Number of features seen during ``fit``.

    See Also
    --------
    DiskHarmonicAnalysis : The descriptor whose registration this is.

    Examples
    --------
    >>> import numpy as np
    >>> from ktch.harmonic import DiskHarmonicRegistration
    >>> coeffs = np.random.default_rng(0).standard_normal((4, 3 * (3 + 1) ** 2))
    >>> registered = DiskHarmonicRegistration().fit_transform(coeffs)
    >>> registered.shape
    (4, 48)
    """

    def _invariance(self, l_max=None):
        """Resolve the settings; ``l_max`` defaults to the one inferred in ``fit``."""
        if l_max is None:
            l_max = self._l_max
        return _dha_invariance(self, self.method, l_max)

    def _validate(self):
        _validate_dha_registration(self, self._resolved)

    def _register_single(self, coef_flat):
        """Register one flat vector; return it with its :class:`SampleRecord`."""
        return _register_dha(coef_flat, self._resolved, self)

    def _warn_records(self, records):
        _warn_dha_records(records, self, self._resolved)


###########################################################
#
#   Public utility functions
#
###########################################################


def xy2polar(
    xy: npt.NDArray[np.float64], *, centered: bool = True
) -> npt.NDArray[np.float64]:
    """Convert Cartesian coordinates to polar coordinates on the unit disk.

    Parameters
    ----------
    xy : ndarray of shape (N, 2)
        Cartesian coordinates.  If ``centered=True`` (default),
        assumed in ``[-1, 1] x [-1, 1]``.  If ``centered=False``,
        assumed in ``[0, 1] x [0, 1]``.
    centered : bool, default=True
        Whether the input is already centered at the origin.

    Returns
    -------
    ndarray of shape (N, 2)
        Polar coordinates ``[r, theta]`` where ``r`` is in ``[0, 1]``
        and ``theta`` is in ``[0, 2*pi)``.
    """
    if xy.ndim != 2 or xy.shape[1] != 2:
        raise ValueError(f"xy must have shape (N, 2), got {xy.shape}")

    xy_c = xy if centered else 2.0 * (xy - 0.5)
    r = np.linalg.norm(xy_c, axis=1)
    theta = np.arctan2(xy_c[:, 1], xy_c[:, 0]) + np.pi

    return np.column_stack([r, theta])


def disk_harm(
    n_max: int,
    coef: list[npt.ArrayLike],
    r_range: npt.NDArray[np.float64] | None = None,
    theta_range: npt.NDArray[np.float64] | None = None,
) -> tuple[npt.NDArray[np.float64], ...]:
    """Reconstruct coordinates from disk harmonic coefficients.

    The number of output arrays is determined by the trailing dimension
    of the coefficient arrays (2 for planar, 3 for surface mappings).

    Parameters
    ----------
    n_max : int
        Maximum degree of disk harmonics to use.  Can be less than
        the degree used for estimation (truncated reconstruction).
    coef : list of array-like
        Disk harmonic coefficients.  ``coef[n]`` has shape
        ``(2*n+1, n_dim)`` and ``coef[n][n+m]`` holds the
        coefficients for degree ``n`` and order ``m``.
    r_range : array-like of shape (n_r,), optional
        Radial coordinates for the reconstruction grid.
        Defaults to ``np.linspace(0, 1, 100)``.
    theta_range : array-like of shape (n_theta,), optional
        Angular coordinates for the reconstruction grid.
        Defaults to ``np.linspace(0, 2*pi, 180)``.

    Returns
    -------
    tuple of ndarray of shape (n_theta, n_r)
        Reconstructed coordinates.  Length equals ``n_dim``
        (e.g., ``(x, y)`` for 2D or ``(x, y, z)`` for 3D).
    """
    if r_range is None:
        r_range = np.linspace(0, 1, 100)
    if theta_range is None:
        theta_range = np.linspace(0, 2 * np.pi, 180)

    r_grid, theta_grid = np.meshgrid(r_range, theta_range)
    B = _disk_harm_basis_matrix(n_max, r_grid.ravel(), theta_grid.ravel())

    coef_matrix = np.vstack(coef[: n_max + 1])
    coords = B @ coef_matrix

    n_theta, n_r = len(theta_range), len(r_range)
    return tuple(
        coords[:, d].reshape(n_theta, n_r) for d in range(coef_matrix.shape[1])
    )


###########################################################
#
#   Private helpers
#
###########################################################


def _axis_prefixes(n_dim: int) -> list[str]:
    """Return per-axis feature-name prefixes for a ``n_dim``-valued field.

    Uses the legacy ``cx``/``cy``/``cz`` names for ``n_dim <= 3`` (so that
    ``1`` -> ``["cx"]``) and systematic ``c0``, ``c1``, ... names otherwise.
    """
    base = ["cx", "cy", "cz"]
    if n_dim <= len(base):
        return base[:n_dim]
    return [f"c{d}" for d in range(n_dim)]


# Size measures of DHA (ellipse-based: the first-order disk patch is an
# in-plane ellipse, like EFA). Each method divides by its own measures in its
# kernel; any other measure is applied after it (_register_dha).
_SCALE_METHODS = {None, "semi_major_axis", "ellipse_area", "centroid_size"}
_SCALE_METHODS_BY_REGISTRATION = {
    "first_order": {None, "semi_major_axis", "ellipse_area"},
    "moment": {None, "centroid_size"},
}


def _resolve_dha_method(method, n_dim, n_max):
    """Resolve ``"auto"`` to a concrete method: ``"first_order"`` for 2D/3D
    shape data with at least the n=1 modes, ``None`` otherwise.
    """
    if method == "auto":
        if n_dim in (2, 3) and n_max >= 1:
            return "first_order"
        return None
    return method


def _dha_invariance(est, method, n_max):
    """Resolve ``est.invariant_to`` with its other settings.

    ``method`` is the requested method (``registration`` or ``method``) and
    ``n_max`` the degree ``"auto"`` reads. The values are checked first, in
    the order :func:`validate_registration` checks them.
    """
    validate_method_name(method, allow_auto=True, param=est._method_param)
    validate_values(
        sign_method=est.sign_method,
        sign_axes=est.sign_axes,
        flip=est.flip,
        reversal=est.reversal,
        n_dim=est.n_dim,
    )
    return resolve_invariance(
        est.invariant_to,
        param=est._method_param,
        domain="disk",
        n_dim=est.n_dim,
        method=method,
        auto_method=_resolve_dha_method("auto", est.n_dim, n_max),
        scale=est.scale,
        align_parameter=est.align_parameter,
        reversal=est.reversal,
        sign_method=est.sign_method,
        first_order_keeps_scale=True,
    )


def _validate_dha_registration(est, invariance):
    """Validate the registration settings of ``est`` as ``invariance`` resolved them."""
    validate_registration(
        invariance.method,
        est.scale_method,
        {"first_order": _SCALE_METHODS, "moment": _SCALE_METHODS},
        n_dim=est.n_dim,
        return_transform=est.return_transform,
        allow_first_order=True,
        reflect=est.reflect,
        sign_method=invariance.sign_method,
        sign_axes=est.sign_axes,
        align_parameter=est.align_parameter,
        flip=est.flip,
        normal_axis_kept=est.n_dim == 3 and invariance.reversal != "align",
        reversal=invariance.reversal,
        allow_reversal=True,
        param=est._method_param,
    )
    if "scale" in invariance.removed and est.scale_method not in _SCALE_METHODS:
        raise ValueError(
            f"scale_method must be one of {sorted(map(str, _SCALE_METHODS))}, "
            f"got {est.scale_method!r}."
        )


def _register_dha(coef_flat, invariance, est):
    """Register one flat DHA coefficient vector as ``invariance`` resolved it.

    Without a method, translation and scale are removed by centring and
    dividing by the size. A method divides by the size measures of its own
    in its kernel (:func:`_register_dha_coef`); for any other measure it
    keeps the size, and the result is divided by the measure of the input.
    """
    n_dim = est.n_dim
    mat = np.asarray(coef_flat, dtype=float).reshape(n_dim, -1)
    method = invariance.method
    if method is None:
        if not invariance.removed:
            return coef_flat, SampleRecord()
        size = (
            _dha_size(mat, est.scale_method or "centroid_size")
            if invariance.scale
            else 1.0
        )
        return remove_without_method(mat, invariance.removed, size), SampleRecord()
    own = est.scale_method in _SCALE_METHODS_BY_REGISTRATION[method]
    out, record = _register_dha_coef(
        coef_flat,
        method,
        n_dim=n_dim,
        scale=invariance.scale and own,
        scale_method=est.scale_method if own else None,
        align_parameter=est.align_parameter,
        reversal=invariance.reversal,
        sign_method=invariance.sign_method,
        sign_axes=est.sign_axes,
        flip=est.flip,
    )
    if invariance.scale and not own:
        out = out / _dha_size(mat, est.scale_method)
    return out, record


def _dha_size(mat, scale_method):
    """The size that ``scale_method`` names, of DHA coefficients."""
    block = _first_order_block(mat) if mat.shape[1] > 3 else np.zeros((mat.shape[0], 2))
    return size_measure(mat, block, scale_method)


def _warn_dha_records(records, est, invariance):
    """Warn once per batch about what registration read from the samples."""
    if (
        est.n_dim == 2
        and invariance.method == "first_order"
        and (not est.align_parameter or invariance.reversal == "never")
    ):
        if not est.align_parameter:
            setting = "align_parameter=False"
        elif est.reversal == "never":
            setting = "reversal='never'"
        else:
            setting = "invariant_to without 'parameter_reflection'"
        warn_mixed_directions(
            records,
            setting=setting,
            remedy=(
                "Mirror the specimens that are mirror images, then reverse "
                "the clockwise disk parameterizations (theta -> -theta)."
            ),
        )
    warn_sign_choices(
        records,
        sign_method=resolve_sign_method(invariance.method, invariance.sign_method),
    )


def _register_dha_coef(
    coef_flat,
    method,
    *,
    n_dim,
    scale,
    scale_method,
    align_parameter,
    reversal,
    sign_method,
    sign_axes,
    flip,
):
    """Register one flat DHA coefficient vector with the resolved ``method``.

    The kernel of :class:`DiskHarmonicAnalysis` and
    :class:`DiskHarmonicRegistration`.

    Returns
    -------
    coef : ndarray of shape (n_dim * (n_max + 1)**2,)
        Registered flat coefficients.
    record : SampleRecord
        What the registration read from the sample.
    """
    if method is None:
        return coef_flat, SampleRecord()
    mat = np.asarray(coef_flat, dtype=float).reshape(n_dim, -1)
    n_max = math.isqrt(mat.shape[1]) - 1
    if method == "moment":
        return moment_register(
            coef_flat,
            n_dim,
            scale=scale,
            sign_method=sign_method,
            first_order_block=_first_order_block(mat) if n_max >= 1 else None,
            flip=validate_flip(flip, method, n_dim=n_dim),
            sign_axes=validate_sign_axes(sign_axes, method, n_dim=n_dim),
            sample_shape=_dha_shape_chunks,
        )
    if method == "first_order":
        return _first_order_register_dha(
            mat,
            n_max,
            n_dim=n_dim,
            scale=scale,
            scale_method=scale_method,
            align_parameter=align_parameter,
            reversal=reversal,
            sign_method=sign_method,
            sign_axes=sign_axes,
            flip=flip,
        )
    # reserved methods are rejected by _validate_dha_registration.
    raise NotImplementedError(f"registration='{method}' is not implemented yet.")


def _first_order_register_dha(
    mat,
    n_max,
    *,
    n_dim,
    scale,
    scale_method,
    align_parameter,
    reversal,
    sign_method,
    sign_axes,
    flip,
):
    """first_order registration of a flat DHA coefficient vector (2D/3D).

    The first-order disk patch is an in-plane ellipse carried by the
    ``(n=1, m=±1)`` angular modes (``m=+1`` cosine, ``m=-1`` sine).
    With ``align_parameter=True`` its ellipse geometry gives the codomain
    rotation ``Omega`` (A) and disk phase ``phi`` (B); the same transform
    is applied to every mode. With ``align_parameter=False`` the disk is
    kept and the codomain is rotated by the polar factor of the
    first-order block (:func:`first_order_polar_frame`). ``mat`` holds the
    coefficients as (n_dim, (n_max + 1)**2).

    Returns
    -------
    coef : ndarray of shape (n_dim * (n_max + 1)**2,)
        Registered flat coefficients.
    record : SampleRecord
        The running direction of a 2D input, and how ``sign_method``
        chose the end of the major axis.
    """
    if n_max < 1:
        raise ValueError(
            "registration='first_order' requires n_harmonics >= 1 "
            "(needs the n=1 modes)."
        )

    def _idx(n, m):
        return n * n + n + m

    m1 = _first_order_block(mat)
    direction = running_direction(m1) if n_dim == 2 else 0

    if not align_parameter:
        rotation, sigma = first_order_polar_frame(
            m1, size_tol=negligible_size(np.delete(mat, _idx(0, 0), axis=1))
        )
        s = _dha_first_order_scale(sigma[0], sigma[1], scale, scale_method)
        out = (rotation @ mat) / s
        out[:, _idx(0, 0)] = 0.0  # translation
        return out.ravel(), SampleRecord(direction=direction)

    omega_inv, theta0, a, b = _first_order_frame(
        mat[:, _idx(1, 1)],
        mat[:, _idx(1, -1)],
        size_tol=negligible_size(np.delete(mat, _idx(0, 0), axis=1)),
    )
    if omega_inv is None:
        raise ValueError(
            "Degenerate first-order ellipse (negligible against the "
            "higher-order modes); cannot register. Use "
            "registration='moment' or None."
        )

    s = _dha_first_order_scale(a, b, scale, scale_method)

    def _apply(omega_inv, theta0):
        out = np.zeros_like(mat)
        for n in range(n_max + 1):
            out[:, _idx(n, 0)] = (omega_inv @ mat[:, _idx(n, 0)]) / s
            for mm in range(1, n + 1):
                c_nm = np.column_stack([mat[:, _idx(n, mm)], mat[:, _idx(n, -mm)]])
                r_phase = rotation_matrix_2d(mm * theta0)
                c_norm = (omega_inv @ c_nm @ r_phase) / s
                out[:, _idx(n, mm)] = c_norm[:, 0]
                out[:, _idx(n, -mm)] = c_norm[:, 1]
        return out

    # The residual group of the first-order modes: the identity and the
    # half turn (codomain -I in 2D, the half turn about the normal in 3D,
    # with the disk turned by pi), which takes the other end of the major
    # axis, and in 3D with reversal="align" the two that turn the surface
    # over (the disk reversed).
    patterns = residual_patterns(n_dim, reversal=reversal == "align")
    scores = {
        "parameter": parameter_scores(theta0, patterns),
        "codomain": [np.trace(np.diag(g) @ omega_inv) for g in patterns],
    }
    sign_method = resolve_sign_method("first_order", sign_method)
    if sign_method == "shape":
        first = _apply(omega_inv, theta0)
        scores["shape"] = shape_choice(
            lambda refine: _dha_shape_chunks(first, refine),
            patterns,
            tol=_SIGN_TOL,
            axes=validate_sign_axes(
                sign_axes,
                "first_order",
                n_dim=n_dim,
                normal_axis_kept=reversal != "align",
            ),
        )
    choice = choose_candidate(scores, sign_route(sign_method))
    # The element, the choice's and then the explicit one's: codomain
    # signs, the disk turned by pi, and the disk reversed (theta ->
    # -theta).
    element = patterns[choice.index]
    flip = validate_flip(flip, "first_order", n_dim=n_dim)
    if flip is not None:
        element = element * np.asarray(flip, dtype=float)
    shift, reverse = flip_parts(element)
    if choice.index or flip is not None:
        omega_inv = np.diag(element) @ omega_inv
        if shift:
            theta0 = theta0 + np.pi

    out = _apply(omega_inv, theta0)

    if reverse:
        for n in range(1, n_max + 1):
            for mm in range(1, n + 1):
                out[:, _idx(n, -mm)] *= -1

    # Translation: drop the constant mode.
    out[:, _idx(0, 0)] = 0.0

    # Direction correction (2D only): canonicalize the disk traversal
    # direction by the sign of the registered first-order sine
    # (y-component), unless reversal="never". In 3D that sign is never
    # negative when the frame's second axis is the semi-minor axis vector,
    # and only rounding when a segment-like first order completes that
    # axis from a coordinate axis; the disk orientation is kept.
    if n_dim == 2 and out[1, _idx(1, -1)] < 0 and reversal != "never":
        for n in range(1, n_max + 1):
            for mm in range(1, n + 1):
                out[:, _idx(n, -mm)] *= -1

    return out.ravel(), SampleRecord(direction=direction, sign=choice)


def _dha_first_order_scale(a, b, scale, scale_method):
    """The first_order size divisor from the semi-axes ``a >= b``."""
    if not scale:
        return 1.0
    scale_method = scale_method or "ellipse_area"
    if scale_method == "semi_major_axis":
        return a
    if b <= _DEGREE1_RATIO_TOL * a:
        raise ValueError(_zero_area_message(b / a))
    return np.sqrt(np.pi * a * b)  # "ellipse_area"


def _first_order_block(mat):
    """The first-order block of coefficients ``mat`` of shape (n_dim, n_coeffs).

    Its columns are the ``(n=1, m=+1)`` (``cos(theta)``) and ``(n=1, m=-1)``
    (``sin(theta)``) modes, at columns ``n**2 + n + m``.
    """
    return mat[:, [3, 1]]


def _first_order_frame(cos_col, sin_col, size_tol=0.0):
    """Codomain rotation, raw phase, and semi-axes of the first-order ellipse.

    The first-order ellipse is ``C [cos θ; sin θ]`` with ``C = [cos_col |
    sin_col]`` (``cos_col`` = ``m=+1`` cosine mode, ``sin_col`` = ``m=-1`` sine
    mode; ``n_dim`` = 2 or 3). The raw phase ``theta0`` (un-wrapped, so that
    ``m·theta0`` is correct for every order) orthogonalizes the columns; the
    major/minor axis vectors then give the codomain frame. A semi-major axis
    at or below ``size_tol`` (:func:`~ktch.harmonic._registration.negligible_size`)
    gives no frame; a semi-minor axis at or below ``_DEGREE1_RATIO_TOL`` times
    the semi-major one (a segment) is completed from the major axis.

    Returns
    -------
    omega_inv : ndarray of shape (n_dim, n_dim) or None
        Inverse codomain rotation (proper, ``det=+1``), left-applied to each
        coefficient vector. ``None`` if the ellipse is degenerate.
    theta0 : float
        Raw first-order phase. The per-order phase matrix is
        ``rotation_matrix_2d(m * theta0)``.
    a, b : float
        Semi-major and semi-minor axis lengths.
    """
    cos_col = np.asarray(cos_col, dtype=float)
    sin_col = np.asarray(sin_col, dtype=float)
    n_dim = cos_col.shape[0]

    num = 2.0 * cos_col.dot(sin_col)
    den = cos_col.dot(cos_col) - sin_col.dot(sin_col)
    theta0 = 0.5 * np.arctan2(num, den)

    def _axes(theta):
        ct, st = np.cos(theta), np.sin(theta)
        m1 = cos_col * ct + sin_col * st  # major-axis vector
        m2 = -cos_col * st + sin_col * ct  # minor-axis vector
        return m1, m2

    m1, m2 = _axes(theta0)
    if np.dot(m1, m1) < np.dot(m2, m2):  # ensure a >= b
        theta0 += np.pi / 2
        m1, m2 = _axes(theta0)

    a = float(np.linalg.norm(m1))
    b = float(np.linalg.norm(m2))
    if a <= size_tol:
        return None, theta0, a, b

    e0 = m1 / a
    if n_dim == 2:
        e1 = np.array([-e0[1], e0[0]])  # proper-rotation perpendicular
        omega = np.column_stack([e0, e1])
    elif n_dim == 3:
        if b > _DEGREE1_RATIO_TOL * a:
            e1 = m2 / b
        else:
            ref = (
                np.array([1.0, 0.0, 0.0])
                if abs(e0[0]) < 0.9
                else np.array([0.0, 1.0, 0.0])
            )
            e1 = ref - ref.dot(e0) * e0
            e1 /= np.linalg.norm(e1)
        e2 = np.cross(e0, e1)
        omega = np.column_stack([e0, e1, e2])
    else:
        raise ValueError(f"first_order applies to n_dim in (2, 3); got {n_dim}.")

    return omega.T, theta0, a, b


def _calc_eigenvalues(n_max: int) -> np.ndarray:
    """Compute eigenvalue table for disk harmonics.

    The eigenvalues are the zeros of the derivative of the Bessel
    function of the first kind (Neumann boundary condition on the
    unit disk).

    Parameters
    ----------
    n_max : int
        Maximum radial degree.

    Returns
    -------
    ndarray of shape (n_max+1, n_max+1)
        Lower-triangular eigenvalue table where entry ``[n, m]``
        contains ``lambda_{n,m}``.  Entries with ``m > n`` are zero.
    """
    if n_max == 0:
        return np.array([[0.0]])

    # m=0 column: prepend 0 for the n=0 constant mode
    col_0 = np.concatenate([np.zeros(1), jnp_zeros(0, n_max)]).reshape(-1, 1)

    # m=1..n_max columns: zero-pad the first m entries (invalid pairs)
    cols = np.array(
        [
            np.concatenate([np.zeros(m), jnp_zeros(m, n_max + 1)])[:-m]
            for m in range(1, n_max + 1)
        ]
    ).T

    return np.hstack([col_0, cols])


def _disk_harm_basis_matrix(
    n_max: int,
    r: npt.NDArray[np.float64],
    theta: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    r"""Build real-valued disk harmonic design matrix.

    Columns correspond to ``(n, m)`` pairs in the ordering
    ``(0,0), (1,-1), (1,0), (1,1), (2,-2), ...``.

    The real-valued basis functions are:

    * ``n=0, m=0``: :math:`1/\sqrt{\pi}`
    * ``n>0, m=0``: :math:`N_{n,0}\, J_0(\lambda_{n,0}\, r)`
    * ``m>0``: :math:`\sqrt{2}\, N_{n,m}\, J_m(\lambda_{n,m}\, r)\, \cos(m\,\theta)`
    * ``m<0``:
      :math:`\sqrt{2}\, N_{n,|m|}\, J_{|m|}(\lambda_{n,|m|}\, r)\, \sin(|m|\,\theta)`

    Parameters
    ----------
    n_max : int
        Maximum degree.
    r : ndarray of shape (N,)
        Radial coordinates in [0, 1].
    theta : ndarray of shape (N,)
        Angular coordinates.

    Returns
    -------
    ndarray of shape (N, (n_max+1)**2)
        Real-valued design matrix.
    """
    n_arr, m_arr, lam, norm = _disk_harm_modes(n_max)
    m_abs_arr = np.abs(m_arr)

    # Radial part: J_{|m|}(lambda * r_i) — shape (K, N)
    radial = np.where(
        (n_arr == 0)[:, None],
        1.0,
        jv(m_abs_arr[:, None], lam[:, None] * r[None, :]),
    )

    # Angular part — shape (K, N)
    angular = np.where(
        (m_arr == 0)[:, None],
        1.0,
        np.where(
            (m_arr > 0)[:, None],
            np.sqrt(2) * np.cos(m_arr[:, None] * theta[None, :]),
            np.sqrt(2) * np.sin(m_abs_arr[:, None] * theta[None, :]),
        ),
    )

    # Combine: (K, N) -> transpose to (N, K)
    return (norm[:, None] * radial * angular).T


def _disk_harm_modes(n_max):
    """Degree, order, eigenvalue and normalization of each basis function.

    In the column order of :func:`_disk_harm_basis_matrix`.

    Returns
    -------
    n_arr, m_arr : ndarray of shape ((n_max+1)**2,)
        Radial degree ``n`` and angular order ``m`` of each column.
    lam : ndarray of shape ((n_max+1)**2,)
        Eigenvalue ``lambda_{n,|m|}`` (0 for the constant mode).
    norm : ndarray of shape ((n_max+1)**2,)
        Normalization ``N_{n,|m|}`` (``1 / sqrt(pi)`` for the constant mode).
    """
    l_nm_table = _calc_eigenvalues(n_max)
    n_arr = np.array([n for n in range(n_max + 1) for m in range(-n, n + 1)])
    m_arr = np.array([m for n in range(n_max + 1) for m in range(-n, n + 1)])
    m_abs_arr = np.abs(m_arr)
    lam = l_nm_table[n_arr, m_abs_arr]
    with np.errstate(divide="ignore", invalid="ignore"):
        norm = np.where(
            n_arr == 0,
            1.0 / np.sqrt(np.pi),
            1.0
            / np.sqrt(np.pi * (1 - m_abs_arr**2 / lam**2) * jv(m_abs_arr, lam) ** 2),
        )
    return n_arr, m_arr, lam, norm


@lru_cache(maxsize=None)
def _dha_shape_tables(n_max, n_r, n_theta):
    """Separable tables of the disk-harmonic basis for ``sign_method="shape"``.

    A basis function is ``N J_|m|(lambda r) A_m(theta)``, and ``A_m`` depends
    on the order ``m`` only. A surface is therefore evaluated as
    ``((radial * c) @ select) @ angular.T`` without the full design matrix.
    The nodes are Gauss-Legendre in ``r`` on ``[0, 1]`` times uniform
    ``theta``. Read-only arrays shared by all samples.

    Returns
    -------
    radial, d_radial : ndarray of shape (n_r, (n_max+1)**2)
        ``N J_|m|(lambda r)`` and its ``r`` derivative at the radial nodes.
    select : ndarray of shape ((n_max+1)**2, 2 * n_max + 1)
        ``select[k, m + n_max] = 1`` for the order ``m`` of column ``k``.
    angular, d_angular : ndarray of shape (n_theta, 2 * n_max + 1)
        ``A_m(theta)`` and its derivative at the angular nodes.
    weights : ndarray of shape (n_r * n_theta,)
        Quadrature weights of ``dr dtheta``, ``r`` varying slowest.
    """
    n_arr, m_arr, lam, norm = _disk_harm_modes(n_max)
    m_abs = np.abs(m_arr)
    x, w = np.polynomial.legendre.leggauss(n_r)
    r = (x + 1.0) / 2.0
    arg = r[:, None] * lam[None, :]
    constant = n_arr == 0
    radial = np.where(constant, 1.0, jv(m_abs, arg)) * norm
    # J_m' = (J_{m-1} - J_{m+1}) / 2, with J_{-1} = -J_1.
    d_radial = (
        np.where(constant, 0.0, 0.5 * lam * (jv(m_abs - 1, arg) - jv(m_abs + 1, arg)))
        * norm
    )
    select = np.zeros((len(m_arr), 2 * n_max + 1))
    select[np.arange(len(m_arr)), m_arr + n_max] = 1.0

    theta = 2.0 * np.pi * np.arange(n_theta) / n_theta
    orders = np.arange(-n_max, n_max + 1)
    mt = theta[:, None] * np.abs(orders)[None, :]
    root2 = np.sqrt(2.0)
    angular = np.where(
        orders == 0, 1.0, np.where(orders > 0, root2 * np.cos(mt), root2 * np.sin(mt))
    )
    d_angular = np.where(
        orders == 0,
        0.0,
        np.where(
            orders > 0,
            -root2 * np.abs(orders) * np.sin(mt),
            root2 * np.abs(orders) * np.cos(mt),
        ),
    )
    weights = ((w / 2.0)[:, None] * np.full(n_theta, 2.0 * np.pi / n_theta)).ravel()
    tables = (radial, d_radial, select, angular, d_angular, weights)
    for table in tables:
        table.flags.writeable = False
    return tables


def _dha_shape_chunks(mat, refine):
    """Points and area weights of a DHA surface for ``sign_method="shape"``.

    The nodes are Gauss-Legendre in ``r`` (``max(3 n_max, 8)`` points) times
    an even number, at least ``3 n_max + 1``, of uniform ``theta``, both
    times ``refine``. Turning the disk by pi and reversing it
    (``theta -> -theta``) map them onto themselves: the candidates of the
    residual group are read at the same points of the surface. The surface
    is evaluated a block of ``r`` nodes at a time (:func:`node_chunks`).

    Parameters
    ----------
    mat : ndarray of shape (n_dim, (n_max+1)**2)
        Coefficients per axis, in the column order of
        :func:`_disk_harm_basis_matrix`. The constant mode, a translation, is
        not read.
    refine : int
        Multiple of the smallest node counts.

    Yields
    ------
    points : ndarray of shape (n_chunk, n_dim)
    weights : ndarray of shape (n_chunk,)
        Quadrature weights times the area element ``|x_r x x_theta|``
        (``|det|`` for a 2D codomain).
    """
    mat = np.array(mat, dtype=float)
    mat[:, 0] = 0.0
    n_dim = mat.shape[0]
    n_max = int(round(mat.shape[1] ** 0.5)) - 1
    n_r = max(3 * n_max, 8) * refine
    n_theta = even_node_count(3 * n_max + 1) * refine
    radial, d_radial, select, angular, d_angular, weights = _dha_shape_tables(
        n_max, n_r, n_theta
    )
    for rows in node_chunks(n_r, n_theta):
        # (n_dim, rows, orders)
        by_order = (radial[rows][None] * mat[:, None, :]) @ select
        d_by_order = (d_radial[rows][None] * mat[:, None, :]) @ select
        points = (by_order @ angular.T).reshape(n_dim, -1).T
        x_r = (d_by_order @ angular.T).reshape(n_dim, -1).T
        x_theta = (by_order @ d_angular.T).reshape(n_dim, -1).T
        if n_dim == 2:
            density = np.abs(x_r[:, 0] * x_theta[:, 1] - x_r[:, 1] * x_theta[:, 0])
        else:
            density = np.linalg.norm(np.cross(x_r, x_theta), axis=1)
        yield points, weights[rows.start * n_theta : rows.stop * n_theta] * density


def _cvt_dha_coef_to_list(
    coef: npt.NDArray[np.float64],
) -> list[npt.NDArray[np.float64]]:
    """Convert flat DHA coefficient array to a nested list by degree.

    Parameters
    ----------
    coef : ndarray of shape ((n_max+1)**2,) or ((n_max+1)**2, D)
        Flat coefficient array.

    Returns
    -------
    list of ndarray
        ``coef_list[n]`` has shape ``(2*n+1,)`` or ``(2*n+1, D)``.

    Raises
    ------
    ValueError
        If the number of coefficients is not a perfect square.
    """
    n_coef = coef.shape[0]
    n_max_plus_one = np.sqrt(n_coef)
    if not n_max_plus_one.is_integer():
        raise ValueError(
            f"Invalid coefficient count: {n_coef} is not a perfect square "
            f"((n_max+1)^2)."
        )
    n_max = int(n_max_plus_one) - 1

    coef_list = []
    for n in range(n_max + 1):
        start = n**2
        end = (n + 1) ** 2
        coef_list.append(coef[start:end])

    return coef_list


###########################################################
#
#   Complex <-> Real coefficient conversion
#
###########################################################


def _complex_to_real_coef(
    coef_complex: npt.NDArray[np.complexfloating],
) -> npt.NDArray[np.float64]:
    r"""Convert complex disk harmonic coefficients to real coefficients.

    Given complex coefficients from a complex-basis expansion,
    return the equivalent real-basis coefficients.

    The mapping for degree ``n``, order ``m`` is:

    * ``m = 0``:  ``a_{n,0} = Re(c_{n,0})``
    * ``m > 0``:  ``a_{n,m} = \sqrt{2}\, Re(c_{n,m})``
    * ``m < 0``:  ``a_{n,m} = -\sqrt{2}\, Im(c_{n,|m|})``

    Parameters
    ----------
    coef_complex : ndarray of shape ((n_max+1)**2,) or ((n_max+1)**2, D)
        Complex coefficients in flat ordering.

    Returns
    -------
    ndarray of same shape, float64
        Real-valued coefficients.
    """
    coef_real = np.empty_like(coef_complex, dtype=np.float64)
    n_coef = coef_complex.shape[0]
    n_max = int(np.sqrt(n_coef)) - 1

    for n in range(n_max + 1):
        for m in range(-n, n + 1):
            idx = n**2 + n + m
            if m == 0:
                coef_real[idx] = np.real(coef_complex[idx])
            elif m > 0:
                coef_real[idx] = np.sqrt(2) * np.real(coef_complex[idx])
            else:
                idx_pos = n**2 + n + (-m)
                coef_real[idx] = -np.sqrt(2) * np.imag(coef_complex[idx_pos])

    return coef_real


def _real_to_complex_coef(
    coef_real: npt.NDArray[np.float64],
) -> npt.NDArray[np.complexfloating]:
    r"""Convert real disk harmonic coefficients to complex coefficients.

    Inverse of :func:`_complex_to_real_coef`.  The output satisfies
    conjugate symmetry: ``c_{n,-m} = (-1)^m \overline{c_{n,m}}``.

    Parameters
    ----------
    coef_real : ndarray of shape ((n_max+1)**2,) or ((n_max+1)**2, D)
        Real-valued coefficients in flat ordering.

    Returns
    -------
    ndarray of same shape, complex128
        Complex coefficients.
    """
    coef_complex = np.empty_like(coef_real, dtype=np.complex128)
    n_coef = coef_real.shape[0]
    n_max = int(np.sqrt(n_coef)) - 1

    for n in range(n_max + 1):
        # m = 0
        idx_0 = n**2 + n
        coef_complex[idx_0] = coef_real[idx_0] + 0j

        # m > 0 and corresponding m < 0
        for m in range(1, n + 1):
            idx_pos = n**2 + n + m
            idx_neg = n**2 + n - m
            c_pos = (coef_real[idx_pos] - 1j * coef_real[idx_neg]) / np.sqrt(2)
            coef_complex[idx_pos] = c_pos
            coef_complex[idx_neg] = ((-1) ** m) * np.conj(c_pos)

    return coef_complex
