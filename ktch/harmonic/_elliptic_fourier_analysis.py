"""Elliptic Fourier Analysis"""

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
from sklearn.base import (
    BaseEstimator,
    ClassNamePrefixFeaturesOutMixin,
    OneToOneFeatureMixin,
    TransformerMixin,
)
from sklearn.utils.parallel import Parallel, delayed

from .._warnings import user_stacklevel
from ._parameterization import check_parameterization
from ._registration import (
    _DEGREE1_RATIO_TOL,
    _SIGN_TOL,
    REFLECT_NOT_IMPLEMENTED,
    SampleRecord,
    _BaseRegistration,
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
    shift_score,
    sign_route,
    size_measure,
    validate_flip,
    validate_method_name,
    validate_reversal,
    validate_sign_axes,
    validate_sign_method,
    validate_values,
    warn_mixed_directions,
    warn_sign_choices,
)

# Tolerance for detecting degenerate (near-zero) geometric quantities
# (arc length, semi-axes, phase-angle denominator).
_DEGENERACY_TOL = 1e-15

# Floor value for near-zero arc-length segments when
# duplicated_points="infinitesimal".
_INFINITESIMAL_DT = 1e-10

# Tolerance for gimbal-lock detection in ZXZ Euler angle extraction.
_GIMBAL_TOL = 1e-10


class EllipticFourierAnalysis(
    ClassNamePrefixFeaturesOutMixin, TransformerMixin, BaseEstimator
):
    r"""
    Elliptic Fourier Analysis (EFA)

    Parameters
    ----------
    n_harmonics: int, default=20
        Number of harmonics
    n_dim: int, default=2
        Dimension of the codomain (number of components on the
        curve). Any positive integer is supported for the raw expansion
        (``registration=None``).
        Arc-length parameterization is computed automatically only for
        ``n_dim`` in ``(2, 3)`` (spatial shape coordinates). For ``n_dim=1``
        or ``n_dim>3`` the codomain is treated as non-shape data, so the
        parameter ``t`` is required and must be supplied explicitly (e.g.
        derived from the corresponding shape); it is not inferred from the
        codomain values.
    parameterization : {"auto", "precomputed", "arc_length"}, default="auto"
        How the parameter ``t`` of each outline is obtained. ``"auto"`` uses
        ``t`` where it is passed to ``transform`` and computes the arc length
        otherwise, for ``n_dim`` in ``(2, 3)`` only. ``"precomputed"``
        requires ``t``. ``"arc_length"`` computes the arc length in any
        ``n_dim``, and raises ``ValueError`` when ``t`` is passed as well.
    invariant_to : "auto" or tuple of str, default="auto"
        The groups that registration removes: moving the input by any element
        of a listed group leaves the output unchanged. ``"translation"``,
        ``"rotation"`` and ``"scale"`` move the outline in space;
        ``"parameter_rotation"`` (another start point) and
        ``"parameter_reflection"`` (the outline traced the other way,
        ``t -> -t``) change its parameterization and leave it in place.
        ``"reflection"`` is reserved and raises ``NotImplementedError``.

        ``"auto"`` lets the other arguments decide, as before
        ``invariant_to`` existed. With their defaults, 2D outlines lose
        translation, rotation, scale and ``"parameter_reflection"``, and 3D
        curves translation, rotation and scale. In 3D,
        ``"parameter_reflection"`` is removed only with
        ``"parameter_rotation"``.

        A tuple is removed exactly. ``registration`` runs only where a listed group
        needs a method (``"rotation"`` and the parameter groups) and is
        ignored otherwise. ``sign_method="auto"`` and the running direction are
        chosen to match the tuple: listing ``"parameter_rotation"`` with
        ``"rotation"`` chooses ``sign_method="shape"``, and an explicit
        ``sign_method`` must agree with the tuple. ``scale``, ``reversal`` and
        ``norm`` must keep their defaults. ``()`` returns the raw
        coefficients, ``("translation",)`` sets the constant term to 0, and
        ``("translation", "scale")``, the pre-shape, which keeps the
        orientation, also divides by the size that ``scale_method`` names
        (``"centroid_size"`` by default); these three need no shape data and
        apply to any ``n_dim``. Removing another group while keeping
        ``"translation"``, or keeping ``"scale"`` with ``"first_order"``,
        raises ``NotImplementedError``. A tuple that these settings cannot
        remove exactly raises ``ValueError``, naming the sets they can remove.
    registration : {"auto", None, "first_order", "moment"}, default="auto"
        Shape-registration method. ``"auto"`` (default) registers 2D/3D shape
        data with ``"first_order"`` and leaves other dimensions unregistered
        (``None``). ``None`` returns raw coefficients. ``"first_order"`` uses
        the 1st-harmonic ellipse; ``"moment"`` uses the inertia tensor of all
        coefficients. Both remove translation: the offsets (index 0 of each
        axis) hold 0. Registration applies to 2D/3D shape data only.
        `registration` must be ``None`` for ``n_dim`` not in ``(2, 3)``.
    scale : bool, default=True
        Whether registration removes size. ``False`` keeps size.
        Only used when ``registration != None``. (``scale=False``
        is currently implemented for ``"moment"`` only.)
    scale_method : str or None, default=None
        Size measure when the size is removed; one of ``"semi_major_axis"``,
        ``"ellipse_area"``, ``"centroid_size"``, or ``None``, with any method
        or without one. ``None`` resolves to the method's default
        (``"first_order"``: 2D ``"semi_major_axis"``, 3D ``"ellipse_area"``;
        ``"moment"`` and no method: ``"centroid_size"``). The first-order
        measures read the semi-axes of the 1st-harmonic ellipse, the area as
        its square root; ``"centroid_size"`` is the norm of the coefficients
        other than the offsets. ``"ellipse_area"`` raises ``ValueError`` for a
        sample whose first-order ellipse is a segment, which has no area. With
        ``return_transform=True``, only the measures of ``"first_order"`` are
        accepted.
    align_parameter : bool, default=True
        Whether ``"first_order"`` aligns the parameter domain (the start point
        and, in 2D, the running direction) as well as the codomain.

        - ``True`` moves the start point (phase) to an end of the 1st-harmonic
          ellipse's major axis. A 2D outline whose 1st-harmonic ellipse runs
          clockwise is reversed (``t -> -t``) so that the same shape digitized
          in either direction gives the same coefficients (unless
          ``reversal="never"``; see :func:`orient_counterclockwise` for how
          this compares with the outline's signed area). The running
          direction of a 3D curve is kept unless ``reversal="align"``.
        - ``False`` keeps the parameterization of the input, its start point
          and running direction included, and rotates the codomain by the
          polar factor of the unnormalized 1st-harmonic block
          ``M1 = [[a_1, b_1], [c_1, d_1]]`` (in 3D with the row ``[e_1, f_1]``),
          the rotation nearest to it; for a clockwise 2D outline, of
          ``M1 diag(1, -1)``. The registered ``M1`` is symmetric positive
          definite (times ``diag(1, -1)`` for a clockwise 2D outline), and in
          3D its two columns lie in the xy plane. A 1st-harmonic ellipse that
          is a segment (semi-axis ratio at most 1e-12) raises ``ValueError``.
          A 2D call whose outlines run in both directions warns once; orient
          them with :func:`orient_counterclockwise`. ``return_transform`` is
          not yet implemented with ``False``.
    reversal : {"auto", "never", "align"}, default="auto"
        Whether ``"first_order"`` may reverse the parameterization
        (``t -> -t``), which turns the curve over: the running direction
        decides which side of the curve faces the viewer. The value
        constrains the candidates that ``sign_method`` chooses from.

        - ``"auto"``: in 2D, ``align_parameter=True`` reverses a clockwise
          outline (the plane of the coordinates decides the side) and
          ``align_parameter=False`` keeps it. In 3D the running direction of
          the input is kept.
        - ``"never"``: the rule never reverses. A clockwise 2D outline keeps
          its 1st-harmonic block ``diag(a, -b)``, which
          :func:`canonical_form_report` reads as canonical with
          ``direction`` -1, and a 2D call whose outlines run in both
          directions warns once. An explicit ``flip`` is applied as given.
        - ``"align"``: in 2D, a clockwise outline is reversed. In 3D the
          candidates include the two that turn the curve over, and
          ``sign_method`` decides the side: ``"shape"`` by the skewness of
          the curve, the normal axis included, ``"codomain"`` by the pose,
          and ``"parameter"`` keeps the input's running direction.

        In 3D the default keeps the side that the input's running direction
        gives; where that direction is arbitrary, trace the curves alike or
        pass ``"align"``. ``"align"`` with ``align_parameter=False``, and a
        value other than ``"auto"`` with ``"moment"``, raise ``ValueError``.
    sign_method : {"auto", "parameter", "codomain", "shape"}, default="auto"
        How ``"first_order"`` (and ``"moment"``) chooses among the
        registrations that the 1st harmonic cannot tell apart (the residual
        group: in 2D the half turn, codomain ``-I`` with the start point
        moved by half a period; in 3D the half turn about the normal, which
        keeps the running direction, and with ``reversal="align"`` the two
        elements that turn the curve over).

        - ``"parameter"``: the candidate that moves the start point least,
          then ``"codomain"``. With ``"moment"``, the signs whose codomain
          rotation is nearest the one ``align_parameter=False`` applies (the
          rotation nearest the 1st harmonic). The output is then as near as
          ``"moment"`` allows to the frame the input's parameterization
          carries. A clockwise 2D outline is decided too, and keeps its
          running direction.
        - ``"codomain"``: the candidate whose codomain rotation is nearest
          the identity (nearest the input's pose).
        - ``"shape"``: the candidate that makes the curve's skewness
          ``gamma_i = m3_i / m2_i**1.5`` positive along a registered axis,
          with the moments taken over the arc length of the smooth curve of
          the fitted harmonics. The axis is the one of largest ``|gamma|``
          among those the candidates change: in 3D, x or y (the side of the
          curve's plane that faces +z follows the running direction and is
          kept, unless ``reversal="align"``). An axis whose ``|gamma|`` is at
          most 1e-9 decides nothing; cross moments of order 2 to 4 decide what
          the skewness leaves open, then ``"codomain"``. The choice depends on
          neither the start point nor the pose, and suits outlines whose start
          points are not homologous. In 3D, where the running direction is
          arbitrary too, also pass ``reversal="align"``.
        - ``"auto"``: ``"parameter"`` for ``"first_order"``, ``"shape"``
          for ``"moment"``.

        Candidates still tied at the end keep the current choice (for
        ``"moment"``, each axis with its largest-magnitude component
        positive). With ``"moment"``, ``"shape"`` reads the curve along the
        principal axes and, in 3D, decides the two axes of largest
        ``|gamma|``. With ``align_parameter=False`` nothing is chosen, and
        values other than ``"auto"`` raise ``ValueError``.
        ``"shape"`` integrates on a grid of 16 times the smallest node count
        and takes the change of its statistics from the grid of 8 times as
        their numerical floor. A curve whose statistics are within 3 floors
        of changing the choice is decided again on a grid twice as fine.
        ``transform`` warns once per call, with counts, for the samples the
        rule left tied to a later rule, and for those still
        within 3 floors.
    sign_axes : sequence of int or None, default=None
        The axes whose skewness ``sign_method="shape"`` makes positive, in the
        order it tries them, for when there is a biological reason to decide
        by a given axis (the direction of the major axis: ``(0,)``). An axis
        whose ``|gamma|`` is at most 1e-9 decides nothing and the next is tried;
        what the named axes leave open goes to the cross moments, whose third
        order includes the skewness of the axes not named, then to
        ``"codomain"``. ``None`` takes the axes in descending ``|gamma|``. The
        axes are the registered ones (x along the major axis of the 1st
        harmonic ellipse) for ``"first_order"``, and the principal axes in
        descending variance for ``"moment"``. For ``"first_order"`` in 3D,
        axis 2 (the normal of the ellipse's plane) raises ``ValueError``
        unless ``reversal="align"``: the side that faces +z otherwise follows
        the running direction. With the other values of ``sign_method`` it
        has no effect (its value is still checked).
    flip : sequence of int or None, default=None
        An element of the residual group applied to the registration that
        ``sign_method`` chose, named by the signs it puts on the codomain axes
        (``n_dim`` values, each -1 or 1). In 2D ``(-1, -1)`` is the half turn.
        In 3D ``(-1, -1, 1)`` is the half turn about the normal, and ``(1, -1,
        -1)`` and ``(-1, 1, -1)`` turn the curve over (they reverse the
        running direction). With ``sign_method="codomain"``, and with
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
        Append the registration parameters as extra output columns.
        Currently only for ``"first_order"`` with ``align_parameter=True`` and
        ``n_dim`` in ``(2, 3)``; other settings raise ``NotImplementedError``.

        - 2D: Appends ``[psi, scale]`` to the end of the coefficient vector.
        - 3D: Appends ``[alpha, beta, gamma, phi, scale]`` to the end.

        The columns do not hold the position: the offsets of
        ``registration=None`` give it.
    n_jobs: int, default=None
        The number of jobs to run in parallel. None means 1 unless in a
        joblib.parallel_backend context. -1 means using all processors.
    verbose: int, default=0
        The verbosity level.
    norm : bool, default=True
        Deprecated alias. ``True`` maps to ``registration="first_order"``,
        ``False`` to ``registration=None``. Use ``registration`` instead.
    norm_method : {None, "area", "semi_major_axis"}, default=None
        Deprecated alias for ``scale_method`` (``"area"`` ->
        ``"ellipse_area"``). When ``None`` the dimension-appropriate
        convention is used: ``"semi_major_axis"`` for 2D and ``"area"`` for 3D.

        - ``"area"``: Scale by ``sqrt(pi * a1 * b1)`` where ``a1`` and ``b1``
          are the semi-major and semi-minor axis lengths of the 1st harmonic
          ellipse (Godefroy et al. 2012).
        - ``"semi_major_axis"``: Scale by the semi-major axis length ``a1``
          of the 1st harmonic ellipse (Kuhl & Giardina 1982).
    return_orientation_scale : bool, default=False
        Deprecated alias for ``return_transform`` producing identical output
        (requires ``registration != None``).

    Notes
    -----
    EFA is widely applied for outline shape analysis
    in two-dimensional space [Kuhl_Giardina_1982]_.

    .. math::
        \begin{align}
            x(l) &=
            \frac{a_0}{2} + \sum_{i=1}^{n}
            \left[ a_i \cos\left(\frac{2\pi i t}{T}\right)
            + b_i \sin\left(\frac{2\pi i t}{T}\right) \right]\\
            y(l) &=
            \frac{c_0}{2} + \sum_{i=1}^{n}
            \left[ c_i \cos\left(\frac{2\pi i t}{T}\right)
            + d_i \sin\left(\frac{2\pi i t}{T}\right) \right]\\
        \end{align}


    EFA is also applied for a closed curve in the three-dimensional space
    (e.g., [Lestrel_1997]_, [Lestrel_et_al_1997]_, and [Godefroy_et_al_2012]_).

    For 3D data (``n_dim=3``), ``"first_order"`` registration follows
    Godefroy et al. (2012): rescaling by the 1st harmonic ellipse area,
    reorientation by the 1st harmonic frame, and phase shift. Their direction
    correction (the sign of the y-sine component) is not applied: with the
    frame's second axis taken from the semi-minor axis vector, that sign is
    never negative. The running direction of a 3D curve is kept, and it decides
    which side of the curve's plane faces +z.

    When ``return_transform=True`` with registered data, extra values
    are appended to the output:

    - 2D: ``[psi, scale]`` where ``psi`` is the orientation angle and
      ``scale`` is the normalization factor.
    - 3D: ``[alpha, beta, gamma, phi, scale]`` where ``(alpha, beta, gamma)``
      are ZXZ Euler angles (in radians) of the 1st harmonic ellipse
      orientation, ``phi`` is the phase angle, and ``scale`` is the
      normalization factor.

    The ``scale`` value depends on ``scale_method``: ``sqrt(pi * a1 * b1)``
    for ``"ellipse_area"``, or ``a1`` for ``"semi_major_axis"``.

    The legacy parameters ``norm`` / ``norm_method`` /
    ``return_orientation_scale`` remain as deprecated aliases of
    ``registration`` / ``scale_method`` / ``return_transform``.

    References
    ----------
    .. [Kuhl_Giardina_1982] Kuhl, F.P., Giardina, C.R. (1982) Elliptic Fourier
       features of a closed contour. Comput. Graph. Image Process. 18: 236–258.
       https://doi.org/10.1016/0146-664X(82)90034-X
    .. [Lestrel_1997] Lestrel, P.E., 1997. Introduction and overview of Fourier
       descriptors, in: Fourier Descriptors and Their Applications in Biology.
       Cambridge University Press, pp. 22–44.
       https://doi.org/10.1017/cbo9780511529870.003
    .. [Lestrel_et_al_1997] Lestrel, P.E., Read, D.W., Wolfe, C., 1997. Size and
       shape of the rabbit orbit: 3-D Fourier descriptors, in: Lestrel, P.E.
       (Ed.), Fourier Descriptors and Their Applications in Biology. Cambridge
       University Press, pp. 359–378. https://doi.org/10.1017/cbo9780511529870.017
    .. [Godefroy_et_al_2012] Godefroy, J.E., Bornert, F., Gros, C.I.,
       Constantinesco, A., 2012. Elliptical Fourier descriptors for contours in
       three dimensions: A new tool for morphometrical analysis in biology.
       C. R. Biol. 335, 205–213. https://doi.org/10.1016/j.crvi.2011.12.004

    """

    _VALID_NORM_METHODS = {None, "area", "semi_major_axis"}
    # Deprecated norm_method -> new scale_method names.
    _LEGACY_SCALE_METHOD_MAP = {
        "area": "ellipse_area",
        "semi_major_axis": "semi_major_axis",
    }

    # The name of the method argument, which messages use.
    _method_param = "registration"

    def __init__(
        self,
        n_harmonics: int = 20,
        n_dim: int = 2,
        registration: str | None = "auto",
        scale: bool = True,
        scale_method: str | None = None,
        align_parameter: bool = True,
        reflect: bool = False,
        return_transform: bool = False,
        n_jobs: int | None = None,
        verbose: int = 0,
        norm: bool = True,
        norm_method: str | None = None,
        return_orientation_scale: bool = False,
        *,
        invariant_to="auto",
        parameterization="auto",
        reversal: str = "auto",
        sign_method: str = "auto",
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
        # Deprecated aliases (kept for backward compatibility).
        self.norm = norm
        self.norm_method = norm_method
        self.return_orientation_scale = return_orientation_scale

    def _resolve_registration(self):
        """Resolve effective registration settings from new + legacy params.

        Legacy params (``norm`` / ``norm_method`` /
        ``return_orientation_scale``) map onto the new API. Setting a legacy
        param to a non-default value together with its new counterpart raises
        ``ValueError``.

        Returns
        -------
        tuple
            ``(invariance, scale_method, return_extras)``, with the
            :class:`Invariance` that ``invariant_to`` and the other settings
            resolve to.
        """
        # registration <- norm (norm=False is the only active legacy signal;
        # norm=True equals the default and does not override).
        if self.norm is False:
            if self.registration != "auto":
                raise ValueError(
                    "Cannot set both `norm` (deprecated) and `registration`. "
                    "Use `registration` only."
                )
            if self.invariant_to != "auto":
                raise ValueError(
                    "norm=False (deprecated) and invariant_to both say what "
                    "registration removes. Use invariant_to only."
                )
            method = None
            scale = True
        else:
            method = self.registration
            scale = self.scale

        # scale_method <- norm_method
        if self.norm_method is not None:
            if self.norm_method not in self._VALID_NORM_METHODS:
                raise ValueError(
                    f"norm_method must be None, 'area', or 'semi_major_axis', "
                    f"got '{self.norm_method}'"
                )
            if self.scale_method is not None:
                raise ValueError(
                    "Cannot set both `norm_method` (deprecated) and "
                    "`scale_method`. Use `scale_method` only."
                )
            scale_method = self._LEGACY_SCALE_METHOD_MAP[self.norm_method]
        else:
            scale_method = self.scale_method

        # return columns <- return_transform / return_orientation_scale.
        # Both flags request the same method-specific appended layout
        # (2D `[psi, scale]`; 3D `[alpha, beta, gamma, phi, scale]`);
        # `return_orientation_scale` is a deprecated alias of `return_transform`
        # producing identical output. The registration transform is 2D/3D only,
        # so there is no separate n-D / matrix "general" layout.
        if self.return_orientation_scale and self.return_transform:
            raise ValueError(
                "Cannot set both `return_orientation_scale` (deprecated) "
                "and `return_transform`. Use `return_transform` only."
            )
        return_extras = self.return_transform or self.return_orientation_scale

        invariance = _efa_invariance(self, method, scale, scale_method)
        return invariance, scale_method, return_extras

    def _resolve_method(self):
        """The method the kernel runs, ``"auto"`` and ``invariant_to`` resolved."""
        return self._resolve_registration()[0].method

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

    def fit_transform(self, X, y=None, t=None):
        """Fit and transform in a single step.

        Overridden to support metadata routing of ``t``.

        Parameters
        ----------
        X : list of array-like of shape (n_coords_i, n_dim)
            Coordinate values of n_samples.
        y : ignored
        t : list of array-like, optional
            Per-sample parameterization. Passed to ``transform``.

        Returns
        -------
        X_transformed : ndarray of shape (n_samples, n_features_out)
        """
        return self.fit(X, y).transform(X, t=t)

    def transform(
        self,
        X: list[npt.ArrayLike] | npt.ArrayLike,
        t: npt.ArrayLike = None,
    ) -> npt.ArrayLike:
        """Elliptic Fourier Analysis.

        Parameters
        ----------
        X : {list of array-like, array-like} of shape (n_samples, n_coords, n_dim)
            Coordinate values of n_samples.
            The i-th array-like of shape (n_coords_i, n_dim) represents
            coordinate values of the i-th sample.

            Each outline is treated as closed. When the last point does not
            repeat the first, the closing segment from ``X[-1]`` to ``X[0]``
            is added and ``t = 0`` falls on ``X[-1]`` (as in Momocs'
            ``efourier``); ``X[0]`` is then one segment after the start. When
            ``X[-1]`` repeats ``X[0]``, ``t = 0`` falls on ``X[0]``.
            :meth:`inverse_transform` numbers its points the same way.

        t : list of array-like of shape (n_coords_i,), optional
            Parameters indicating the position on the outline of n_samples.
            The i-th element corresponds to each coordinate value in the
            i-th element of X: ``t[k]`` is the position of ``X[k]``, and
            ``t[-1]`` is the period. Pass values in ``(0, T]`` for an outline
            whose last point does not repeat the first, and in ``[0, T]``
            for one that does. A decreasing ``t`` raises ``ValueError``;
            ``t[0] <= 0`` on an outline that is not closed warns, once per
            call. If ``None``, the arc length is computed (see
            ``parameterization``).

        Returns
        -------
        X_transformed : ndarray of shape (n_samples, n_features_out)
            Elliptic Fourier coefficients.

            For a general codomain dimension ``n_dim=D`` with
            ``registration=None`` the layout is, per axis, ``[cos_0..cos_n,
            sin_0..sin_n]`` concatenated over the ``D`` axes, giving length
            ``2 * D * (n_harmonics + 1)``.  The 2D/3D cases below are special
            cases of this layout (with letter names ``a, b, c, d, ...``).

            - 2D (return_orientation_scale=False):
              ``[a_0..a_n, b_0..b_n, c_0..c_n, d_0..d_n]``
              length = ``4 * (n_harmonics + 1)``.
            - 2D (return_orientation_scale=True):
              Same as above with ``[psi, scale]`` appended (length +2).
            - 3D (return_orientation_scale=False):
              ``[a_0..a_n, b_0..b_n, c_0..c_n, d_0..d_n, e_0..e_n, f_0..f_n]``
              length = ``6 * (n_harmonics + 1)``.
            - 3D (return_orientation_scale=True):
              Same as above with ``[alpha, beta, gamma, phi, scale]`` appended
              (length +5).
        """
        n_dim = self.n_dim

        if n_dim < 1:
            raise ValueError(f"n_dim must be a positive integer, got {n_dim}")

        # Resolve + validate registration early.
        invariance, scale_method, return_extras = self._resolve_registration()
        _validate_efa_registration(self, invariance, scale_method, return_extras)

        check_parameterization(
            self.parameterization,
            methods=("arc_length",),
            routed=t,
            name="t",
        )
        if t is None:
            t_ = [None] * len(X)
        else:
            t_ = t

        if len(t_) != len(X):
            raise ValueError(f"t ({len(t_)}) must have the same length as X ({len(X)})")

        if isinstance(X, pd.DataFrame):
            X_ = [
                row.dropna().to_numpy().reshape(n_dim, -1).T
                for idx, row in X.iterrows()
            ]
        else:
            X_ = X

        _check_t(X_, t_)

        results = Parallel(n_jobs=self.n_jobs, verbose=self.verbose)(
            delayed(call_for_sample)(i, self._transform_single_record, X_[i], t_[i])
            for i in range(len(X_))
        )
        X_transformed = np.stack([coef for coef, _ in results])
        _warn_efa_records([record for _, record in results], self, invariance)
        return X_transformed

    def inverse_transform(self, X_transformed, t_num=100, as_frame=False):
        """Inverse analysis of elliptic Fourier analysis.

        Parameters
        ----------
        X_transformed : array-like of shape (n_samples, n_features)
            Elliptic Fourier coefficients. Accepted lengths per sample:

              - 2D: ``4*(n_harmonics+1)`` or ``4*(n_harmonics+1)+2`` (psi, scale).
              - 3D: ``6*(n_harmonics+1)`` or ``6*(n_harmonics+1)+5``
                (alpha, beta, gamma, phi, scale).
              - Other ``n_dim``: ``2*n_dim*(n_harmonics+1)``.

            The orientation and scale columns, if present, are ignored.
            A DataFrame is read by position, whatever its index.
        t_num : int, default = 100
            Number of coordinate values.
        as_frame : bool, default = False
            If True, return pd.DataFrame. It sets the type of the output only.

        Returns
        -------
        X_coords : array-like of shape (n_samples, t_num, n_dim) or pd.DataFrame
            Coordinate values reconstructed from the elliptic Fourier coefficients.

        Raises
        ------
        ValueError
            If ``X_transformed`` is not 2-D, if its width is not one of those
            above, or if its coefficients are not all finite.
        """
        n_coef = 2 * self.n_dim * (self.n_harmonics + 1)
        coefs = check_coefficients(
            X_transformed, n_coef=n_coef, n_extras={2: 2, 3: 5}.get(self.n_dim, 0)
        )
        X_list = [self._inverse_transform_single(coef, t_num=t_num) for coef in coefs]

        if not as_frame:
            return np.stack(X_list)

        col_names = _coord_names(self.n_dim)
        df_list = []
        for i, X in enumerate(X_list):
            df_X = pd.DataFrame(X, columns=col_names)
            df_X["coord_id"] = list(range(len(X)))
            df_X["specimen_id"] = i
            df_list.append(df_X)

        return pd.concat(df_list).set_index(["specimen_id", "coord_id"])

    ###########################################################
    #
    #   2D
    #
    ###########################################################

    def _transform_single(
        self,
        X: np.ndarray,
        t: np.ndarray | None = None,
        duplicated_points: str = "infinitesimal",
    ):
        """Fit the model with a single outline.

        Computes the raw Fourier coefficients for an ``n_dim``-valued closed
        curve and, when ``self.norm`` is set, applies the dimension-specific
        normalization.

        Parameters
        ----------
        X : ndarray of shape (n_coords, n_dim)
            Coordinate values of the outline.
        t : ndarray of shape (n_coords,), optional
            A parameter indicating the position on the outline. For
            ``n_dim`` in ``(2, 3)`` (spatial shape coordinates), ``None``
            triggers automatic arc-length parameterization. For ``n_dim=1``
            or ``n_dim>3`` the codomain is treated as non-shape data, so
            ``t`` is required and is not inferred from the codomain values.
        duplicated_points : str, default="infinitesimal"
            Strategy for zero-length segments
            (``"infinitesimal"`` or ``"deletion"``).

        Returns
        -------
        X_transformed : ndarray
            Flat Fourier coefficient vector. Per axis the layout is
            ``[cos_0..cos_n, sin_0..sin_n]``, concatenated over the axes.
        """
        return self._transform_single_record(X, t, duplicated_points)[0]

    def _transform_single_record(
        self,
        X: np.ndarray,
        t: np.ndarray | None = None,
        duplicated_points: str = "infinitesimal",
    ):
        """:meth:`_transform_single` with the sample's :class:`SampleRecord`.

        Returns
        -------
        X_transformed : ndarray
            Flat Fourier coefficient vector (see :meth:`_transform_single`).
        record : SampleRecord
            What the registration read from the sample: the running direction
            of a 2D outline under ``"first_order"``, and how ``sign_method``
            chose the residual-group element.
        """
        n_harmonics = self.n_harmonics

        if (
            t is None
            and self.n_dim not in (2, 3)
            and self.parameterization != "arc_length"
        ):
            raise ValueError(
                "Automatic arc-length parameterization is only available for "
                f"n_dim in (2, 3); got n_dim={self.n_dim}. For n_dim=1 or "
                "n_dim>3 the codomain is treated as non-shape data, so `t` "
                "must be supplied explicitly (e.g. a parameterization derived "
                "from the corresponding shape)."
            )

        X_arr, diffs, dt = _preprocess_outline(X, t, duplicated_points)
        n_dim = X_arr.shape[1]
        if n_dim != self.n_dim:
            raise ValueError(
                f"Each sample must have n_dim={self.n_dim} columns; got {n_dim}."
            )

        # Fourier series expansion
        T = np.sum(dt)
        # DC offset per axis (weighted mean over the contour)
        offsets = 2.0 * (dt @ X_arr[1:]) / T
        raw_rows = []
        for d in range(n_dim):
            raw_rows.append(np.append(offsets[d], _cse(diffs[:, d], dt, n_harmonics)))
            raw_rows.append(np.append(0.0, _sse(diffs[:, d], dt, n_harmonics)))

        invariance, scale_method, return_extras = self._resolve_registration()
        _validate_efa_registration(self, invariance, scale_method, return_extras)
        return _register_efa(
            np.hstack(raw_rows), invariance, self, scale_method, return_extras
        )

    def _transform_single_2d(
        self,
        X: np.ndarray,
        t: np.ndarray | None = None,
        duplicated_points: str = "infinitesimal",
    ):
        """Backward-compatible 2D entry point.

        Thin wrapper over :meth:`_transform_single`; retained for callers
        that target the 2D path explicitly.
        """
        return self._transform_single(X, t=t, duplicated_points=duplicated_points)

    def _inverse_transform_single(self, coef, t_num=100):
        n_axes = 2 * self.n_dim

        # Reshape to (n_axes, n_harmonics+1).
        # Axes are ordered [cos0, sin0, cos1, sin1, ...] per coordinate.
        axes = coef.reshape([n_axes, -1])

        # Offsets sit at index 0 of the cos rows.
        offsets = axes[::2, 0]

        # (n_dim, n_harmonics)
        cos_coefs = axes[::2, 1:]
        sin_coefs = axes[1::2, 1:]

        n_max = cos_coefs.shape[1]
        theta = np.linspace(2 * np.pi / t_num, 2 * np.pi, t_num)
        ns = np.arange(1, n_max + 1)
        # (n_max, t_num)
        cos_basis = np.cos(np.outer(ns, theta))
        sin_basis = np.sin(np.outer(ns, theta))

        # Reconstruct coordinates: (n_dim, t_num)
        coords = offsets[:, None] / 2 + cos_coefs @ cos_basis + sin_coefs @ sin_basis

        return coords.T

    ###########################################################
    #
    #   3D
    #
    ###########################################################

    def _transform_single_3d(
        self,
        X: np.ndarray,
        t: np.ndarray | None = None,
        duplicated_points: str = "infinitesimal",
    ):
        """Backward-compatible 3D entry point.

        Thin wrapper over :meth:`_transform_single`; retained for callers
        that target the 3D path explicitly.
        """
        return self._transform_single(X, t=t, duplicated_points=duplicated_points)

    ###########################################################
    #
    #   set_output API
    #
    ###########################################################

    def __sklearn_is_fitted__(self):
        """Return True since this is a stateless transformer."""
        return True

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
        invariance, _, return_extras = self._resolve_registration()
        method = invariance.method
        include_orientation = (
            return_extras and method == "first_order" and self.n_dim in (2, 3)
        )
        return np.asarray(self._build_feature_names(include_orientation), dtype=str)

    @property
    def _n_features_out(self):
        """Number of transformed output features."""
        invariance, _, return_extras = self._resolve_registration()
        method = invariance.method
        base = (self.n_harmonics + 1) * (2 * self.n_dim)
        if return_extras and method == "first_order" and self.n_dim in (2, 3):
            if self.n_dim == 3:
                return base + 5
            if self.n_dim == 2:
                return base + 2
        return base

    def _build_feature_names(self, include_orientation: bool) -> list[str]:
        n = self.n_harmonics + 1
        # Legacy letter names for the common 1D/2D/3D cases; systematic
        # ``x{d}_cos_i`` / ``x{d}_sin_i`` names for higher dimensions.
        legacy_letters = ["a", "b", "c", "d", "e", "f"]
        feature_names: list[str] = []
        if self.n_dim <= 3:
            for letter in legacy_letters[: 2 * self.n_dim]:
                feature_names += [f"{letter}_{i}" for i in range(n)]
        else:
            for d in range(self.n_dim):
                feature_names += [f"x{d}_cos_{i}" for i in range(n)]
                feature_names += [f"x{d}_sin_{i}" for i in range(n)]
        if include_orientation:
            if self.n_dim == 3:
                feature_names += ["alpha", "beta", "gamma", "phi", "scale"]
            elif self.n_dim == 2:
                feature_names += ["psi", "scale"]
        return feature_names


class EllipticFourierRegistration(OneToOneFeatureMixin, _BaseRegistration):
    """Registration of elliptic Fourier coefficients.

    The registration that :class:`EllipticFourierAnalysis` applies, as a step
    of its own: ``EllipticFourierAnalysis(registration=m, **kw)`` gives the
    output of ``EllipticFourierAnalysis(registration=None)`` followed by this
    class with ``method=m`` and the same ``kw``. It maps flat coefficient
    vectors to registered ones in the same layout. ``n_harmonics`` is
    inferred from the input width, ``2 * n_dim * (n_harmonics + 1)``.

    Parameters
    ----------
    n_dim : int, default=2
        Codomain dimension of the outlines.
    method : {"auto", None, "first_order", "moment"}, default="auto"
        Registration method: ``registration`` of :class:`EllipticFourierAnalysis`.
    scale : bool, default=True
        Whether registration removes the size.
    scale_method : str or None, default=None
        Size measure; see :class:`EllipticFourierAnalysis`.
    align_parameter : bool, default=True
        Whether ``"first_order"`` aligns the parameter domain as well as the
        codomain; see :class:`EllipticFourierAnalysis`.
    reflect : bool, default=False
        Reserved; ``True`` raises ``NotImplementedError``.
    return_transform : bool, default=False
        Reserved; ``True`` raises ``NotImplementedError``.
    n_jobs : int, default=None
        Number of parallel jobs over samples.
    verbose : int, default=0
        Verbosity level.
    invariant_to : "auto" or tuple of str, default="auto"
        The groups that registration removes; see :class:`EllipticFourierAnalysis`.
    reversal : {"auto", "never", "align"}, default="auto"
        Whether ``"first_order"`` may reverse the parameterization; see
        :class:`EllipticFourierAnalysis`.
    sign_method : {"auto", "parameter", "codomain", "shape"}, default="auto"
        How the element of the residual group is chosen; see
        :class:`EllipticFourierAnalysis`.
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
    EllipticFourierAnalysis : The descriptor whose registration this is.

    Examples
    --------
    >>> from ktch.datasets import load_outline_mosquito_wings
    >>> from ktch.harmonic import (
    ...     EllipticFourierAnalysis,
    ...     EllipticFourierRegistration,
    ... )
    >>> coords = load_outline_mosquito_wings().coords[:4]
    >>> efa = EllipticFourierAnalysis(n_harmonics=10, registration=None)
    >>> raw = efa.fit_transform(coords)
    >>> registered = EllipticFourierRegistration().fit_transform(raw)
    >>> registered.shape
    (4, 44)
    """

    def __init__(
        self,
        n_dim=2,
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
        super().__init__(
            n_dim=n_dim,
            invariant_to=invariant_to,
            method=method,
            scale=scale,
            scale_method=scale_method,
            align_parameter=align_parameter,
            reflect=reflect,
            return_transform=return_transform,
            n_jobs=n_jobs,
            verbose=verbose,
            reversal=reversal,
            sign_method=sign_method,
            sign_axes=sign_axes,
            flip=flip,
        )

    def _setup(self, X):
        if self.n_dim < 1:
            raise ValueError(f"n_dim must be a positive integer, got {self.n_dim}")
        width = 2 * self.n_dim
        if self.n_features_in_ % width:
            raise ValueError(
                f"Input width {self.n_features_in_} is not "
                f"2 * n_dim * (n_harmonics + 1) for n_dim={self.n_dim}."
            )
        self._n_harmonics = int(self.n_features_in_ // width) - 1
        self._resolved = self._invariance()

    def _invariance(self, l_max=None):
        return _efa_invariance(self, self.method, self.scale, self.scale_method)

    def _validate(self):
        if self.return_transform:
            raise NotImplementedError(
                "return_transform is not yet implemented for this estimator."
            )
        _validate_efa_registration(
            self, self._resolved, self.scale_method, return_extras=False
        )

    def _register_single(self, coef_flat):
        """Register one flat vector; return it with its :class:`SampleRecord`."""
        return _register_efa(coef_flat, self._resolved, self, self.scale_method)

    def _warn_records(self, records):
        _warn_efa_records(records, self, self._resolved)


###########################################################
#
#   registration kernel
#
###########################################################

_SCALE_METHODS = {None, "semi_major_axis", "ellipse_area", "centroid_size"}
# Size measures permitted per registration method.
_SCALE_METHODS_BY_REGISTRATION = {
    "first_order": {None, "semi_major_axis", "ellipse_area"},
    "moment": {None, "centroid_size"},
}
# New scale_method -> legacy values understood by the normalizers
# (_normalize_efa_2d, _normalize_efa_3d).
_SCALE_METHOD_TO_LEGACY = {
    "ellipse_area": "area",
    "semi_major_axis": "semi_major_axis",
}


def _resolve_efa_method(method, n_dim):
    """Resolve ``"auto"``: register 2D/3D shape data, leave others unregistered."""
    if method == "auto":
        return "first_order" if n_dim in (2, 3) else None
    return method


def _efa_invariance(est, method, scale, scale_method):
    """Resolve ``est.invariant_to`` with its other settings.

    ``method``, ``scale`` and ``scale_method`` are the requested values, with
    the deprecated aliases of the descriptor already read. The values are
    checked first, in the order :func:`_validate_efa_registration` checks
    them.
    """
    validate_method_name(method, allow_auto=True, param=est._method_param)
    if scale_method not in _SCALE_METHODS:
        raise ValueError(
            f"scale_method must be one of "
            f"{sorted(str(m) for m in _SCALE_METHODS)}, "
            f"got '{scale_method}'"
        )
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
        domain="circle",
        n_dim=est.n_dim,
        method=method,
        auto_method=_resolve_efa_method("auto", est.n_dim),
        scale=scale,
        align_parameter=est.align_parameter,
        reversal=est.reversal,
        sign_method=est.sign_method,
        first_order_keeps_scale=False,
    )


def _validate_efa_registration(est, invariance, scale_method, return_extras):
    """Validate the registration settings of ``est`` as ``invariance`` resolved them.

    The values on their own are checked in :func:`_efa_invariance`.
    """
    method = invariance.method
    if method is None:
        if return_extras:
            raise ValueError(
                "return_transform/return_orientation_scale requires "
                "registration != None."
            )
        return
    if est.reflect:
        raise NotImplementedError(REFLECT_NOT_IMPLEMENTED)
    validate_sign_method(
        invariance.sign_method, method, align_parameter=est.align_parameter
    )
    param = est._method_param
    if est.n_dim not in (2, 3):
        raise ValueError(
            f"{param}='{method}' applies to 2D/3D shape data only; "
            f"got n_dim={est.n_dim}. Use {param}=None for non-shape "
            "data (normalization of n-D fields belongs to a separate "
            "interface)."
        )
    validate_sign_axes(
        est.sign_axes,
        method,
        n_dim=est.n_dim,
        normal_axis_kept=est.n_dim == 3 and invariance.reversal != "align",
    )
    validate_flip(
        est.flip, method, n_dim=est.n_dim, align_parameter=est.align_parameter
    )
    validate_reversal(
        invariance.reversal, method, align_parameter=est.align_parameter, param=param
    )
    # A method divides by any size measure (_register_efa); the columns of
    # return_transform report the measures of first_order only.
    allowed = _SCALE_METHODS_BY_REGISTRATION[method]
    if return_extras and scale_method not in allowed:
        raise ValueError(
            f"scale_method='{scale_method}' is not valid for "
            f"registration='{method}'; valid options: "
            f"{sorted(str(m) for m in allowed)}."
        )
    if return_extras and not (method == "first_order" and est.n_dim in (2, 3)):
        raise NotImplementedError(
            "return_transform/return_orientation_scale is currently "
            "implemented only for registration='first_order' with "
            "n_dim in (2, 3)."
        )
    if return_extras and not est.align_parameter:
        raise NotImplementedError(
            "return_transform/return_orientation_scale is not yet "
            "implemented for align_parameter=False."
        )


def _warn_efa_records(records, est, invariance):
    """Warn once per batch about what registration read from the samples."""
    if (
        invariance.method == "first_order"
        and est.n_dim == 2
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
                "Mirror the specimens that are mirror images, then orient "
                "the outlines with orient_counterclockwise, which agrees "
                "with the direction counted here unless an outline's "
                "first-harmonic ellipse is very thin."
            ),
        )
    warn_sign_choices(
        records,
        sign_method=resolve_sign_method(invariance.method, invariance.sign_method),
    )


def _register_efa(coef_flat, invariance, est, scale_method, return_extras=False):
    """Register one flat EFA coefficient vector as ``invariance`` resolved it.

    Without a method, translation and scale are removed by centring and
    dividing by the size. A method divides by the size measures of its own
    in its kernel (:func:`_register_efa_coef`). For any other measure,
    ``moment`` keeps the size and the result is divided by the measure of
    the input; ``first_order``, which cannot keep the size, divides by its
    default measure, which is then exchanged for the requested one.
    """
    n_dim = int(est.n_dim)
    mat = np.asarray(coef_flat, dtype=float).reshape(n_dim, -1)
    method = invariance.method
    if method is None:
        if not invariance.removed:
            return coef_flat, SampleRecord()
        size = (
            _efa_size(mat, scale_method or "centroid_size") if invariance.scale else 1.0
        )
        return remove_without_method(mat, invariance.removed, size), SampleRecord()
    own = scale_method in _SCALE_METHODS_BY_REGISTRATION[method]
    untied = invariance.scale and not own
    kernel_scale = invariance.scale and (own or method == "first_order")
    out, record = _register_efa_coef(
        coef_flat,
        method,
        n_dim=est.n_dim,
        scale=kernel_scale,
        scale_method=scale_method if own else None,
        align_parameter=est.align_parameter,
        reversal=invariance.reversal,
        sign_method=invariance.sign_method,
        sign_axes=est.sign_axes,
        flip=est.flip,
        return_extras=return_extras,
    )
    if untied:
        divisor = _efa_size(mat, scale_method)
        if method == "first_order":
            default = "semi_major_axis" if n_dim == 2 else "ellipse_area"
            divisor /= _efa_size(mat, default)
        out = out / divisor
    return out, record


def _efa_size(mat, scale_method):
    """The size that ``scale_method`` names, of EFA coefficients.

    Each row of ``mat`` holds an axis's cosine coefficients, then its sine
    coefficients; the first-order block is the pair of harmonic 1.
    """
    n_harmonics = mat.shape[1] // 2 - 1
    block = (
        mat[:, [1, n_harmonics + 2]]
        if n_harmonics >= 1
        else np.zeros((mat.shape[0], 2))
    )
    return size_measure(mat, block, scale_method)


def _register_efa_coef(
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
    return_extras=False,
):
    """Register one flat EFA coefficient vector with the resolved ``method``.

    The kernel of :class:`EllipticFourierAnalysis` and
    :class:`EllipticFourierRegistration`. ``coef_flat`` holds, per axis,
    ``[cos_0..cos_n, sin_0..sin_n]``, with the offsets at the cosine index 0.

    Returns
    -------
    coef : ndarray
        Registered flat coefficients, with the orientation and scale columns
        appended when ``return_extras``.
    record : SampleRecord
        What the registration read from the sample: the running direction
        of a 2D outline under ``"first_order"``, and how ``sign_method``
        chose the residual-group element.
    """
    if method is None:
        return coef_flat, SampleRecord()

    # Validation has limited n_dim to 2 or 3, and accepts an integral float.
    n_dim = int(n_dim)
    rows = np.asarray(coef_flat, dtype=float).reshape(n_dim, 2, -1)
    cos_rows = [rows[d, 0] for d in range(n_dim)]
    sin_rows = [rows[d, 1] for d in range(n_dim)]
    n_harmonics = rows.shape[2] - 1

    flip = validate_flip(flip, method, n_dim=n_dim, align_parameter=align_parameter)
    sign_axes = validate_sign_axes(
        sign_axes,
        method,
        n_dim=n_dim,
        normal_axis_kept=n_dim == 3 and reversal != "align",
    )

    if method == "moment":
        if return_extras:
            raise NotImplementedError(
                "return_transform is not yet implemented for registration='moment'."
            )
        # The first-order block: the cosine and sine vectors of harmonic 1.
        m1 = (
            np.array([[cos_rows[d][1], sin_rows[d][1]] for d in range(n_dim)])
            if n_harmonics >= 1
            else None
        )
        return moment_register(
            coef_flat,
            n_dim,
            scale=scale,
            sign_method=sign_method,
            first_order_block=m1,
            flip=flip,
            sign_axes=sign_axes,
            sample_shape=_efa_shape_chunks,
        )

    # method == "first_order"
    if not scale:
        raise NotImplementedError(
            "scale=False (form space) is not yet implemented for "
            "registration='first_order'."
        )
    m1 = np.array([[cos_rows[d][1], sin_rows[d][1]] for d in range(n_dim)])
    direction = running_direction(m1) if n_dim == 2 else 0
    if not align_parameter:
        registered = _efa_polar_frame_register(cos_rows, sin_rows, m1, scale_method)
        return registered, SampleRecord(direction=direction)

    # New scale_method names map onto the legacy values understood by
    # the normalizers ("ellipse_area" -> "area").
    legacy_sm = None if scale_method is None else _SCALE_METHOD_TO_LEGACY[scale_method]
    sign_method = resolve_sign_method("first_order", sign_method)
    if n_dim == 2:
        an, bn, cn, dn, psi, s, choice = _normalize_efa_2d(
            cos_rows[0],
            sin_rows[0],
            cos_rows[1],
            sin_rows[1],
            scale_method=legacy_sm,
            sign_method=sign_method,
            flip=flip,
            sign_axes=sign_axes,
        )
        # A clockwise outline (negative registered first-order y-sine) is
        # reversed, t -> -t, by negating the sine columns, as DHA-2D does:
        # the same shape traced the other way round gives the same
        # coefficients. reversal="never" keeps it.
        if dn[1] < 0 and reversal != "never":
            bn = -bn
            dn = -dn
        out_rows = [an, bn, cn, dn]
        extras = [psi, s]
    elif n_dim == 3:
        (
            an,
            bn,
            cn,
            dn,
            en,
            fn,
            alpha,
            beta,
            gamma,
            phi,
            s,
            choice,
        ) = _normalize_efa_3d(
            cos_rows[0],
            sin_rows[0],
            cos_rows[1],
            sin_rows[1],
            cos_rows[2],
            sin_rows[2],
            scale_method=legacy_sm,
            sign_method=sign_method,
            flip=flip,
            sign_axes=sign_axes,
            reversal=reversal == "align",
        )
        out_rows = [an, bn, cn, dn, en, fn]
        extras = [alpha, beta, gamma, phi, s]
    else:  # unreachable: _validate_efa_registration rejects non-2D/3D first.
        raise ValueError(
            f"registration applies to 2D/3D shape data only; got n_dim={n_dim}."
        )

    record = SampleRecord(direction=direction, sign=choice)
    if return_extras:
        return np.hstack(out_rows + extras), record
    return np.hstack(out_rows), record


def _efa_polar_frame_register(cos_rows, sin_rows, m1, scale_method):
    """``align_parameter=False``: rotate the codomain by the polar factor of ``M1``.

    The parameterization is kept; every harmonic ``k >= 1`` becomes
    ``R C_k / scale`` with ``R`` from :func:`first_order_polar_frame`, and
    the offsets (index 0) hold 0.
    """
    n_dim = len(cos_rows)
    rotation, sigma = first_order_polar_frame(
        m1,
        size_tol=negligible_size(
            [row[1:] for row in cos_rows] + [row[1:] for row in sin_rows]
        ),
    )
    if scale_method is None:
        scale_method = "semi_major_axis" if n_dim == 2 else "ellipse_area"
    if scale_method == "semi_major_axis":
        s = sigma[0]
    else:  # "ellipse_area"
        s = np.sqrt(np.pi * sigma[0] * sigma[1])
    cos = rotation @ np.array([row[1:] for row in cos_rows]) / s
    sin = rotation @ np.array([row[1:] for row in sin_rows]) / s
    rows = []
    for d in range(n_dim):
        rows.append(np.append(0.0, cos[d]))
        rows.append(np.append(0.0, sin[d]))
    return np.hstack(rows)


def _normalize_efa_2d(
    an,
    bn,
    cn,
    dn,
    scale_method=None,
    sign_method="parameter",
    flip=None,
    sign_axes=None,
    sign_tol=_SIGN_TOL,
):
    """Normalize Fourier coefficients.

    ``scale_method`` accepts the legacy values ``"area"`` /
    ``"semi_major_axis"``; ``None`` resolves to ``"semi_major_axis"``.
    ``sign_method`` (``"parameter"``, ``"codomain"`` or ``"shape"``, with
    ``sign_axes`` and ``sign_tol``) chooses between the two ends of the
    major axis, and
    ``flip`` (validated signs or ``None``) applies the half turn after it
    (see :class:`EllipticFourierAnalysis`).

    Todo:
        - [ ] Procrustes alignment -> in coordinate values?

    Returns
    -------
    An, Bn, Cn, Dn : np.ndarray
        Normalized coefficient arrays (the offset, which holds 0, then the
        harmonics).
    psi : float
        Orientation (phase) of the 1st ellipse in radians.
    scale : float
        Scaling factor. semi-major axis length, or area of the 1st ellipse.
    choice : SignChoice
        How ``sign_method`` chose the end of the major axis.
    """
    a1 = an[1]
    b1 = bn[1]
    c1 = cn[1]
    d1 = dn[1]

    theta = 0.5 * np.arctan2(2 * (a1 * b1 + c1 * d1), a1**2 + c1**2 - b1**2 - d1**2)

    [[a_s, b_s], [c_s, d_s]] = np.array([[a1, b1], [c1, d1]]).dot(
        rotation_matrix_2d(theta)
    )
    s1 = a_s**2 + c_s**2
    s2 = b_s**2 + d_s**2

    if s1 < s2:
        if theta < 0:
            theta = theta + np.pi / 2
        else:
            theta = theta - np.pi / 2

    cos_th = np.cos(theta)
    sin_th = np.sin(theta)
    a_s = a1 * cos_th + b1 * sin_th
    c_s = c1 * cos_th + d1 * sin_th
    semi_major = np.sqrt(a_s**2 + c_s**2)
    if semi_major <= negligible_size([an[1:], bn[1:], cn[1:], dn[1:]]):
        raise ValueError(
            "Degenerate first harmonic (negligible against the higher "
            "harmonics); cannot register. Use registration='moment' or None."
        )

    norm_method = scale_method
    if norm_method is None:
        norm_method = "semi_major_axis"

    if norm_method == "semi_major_axis":
        scale = semi_major
    else:  # "area"
        b_s = -a1 * sin_th + b1 * cos_th
        d_s = -c1 * sin_th + d1 * cos_th
        semi_minor = np.sqrt(b_s**2 + d_s**2)
        if _is_segment(semi_major, semi_minor):
            raise ValueError(_zero_area_message(semi_minor / semi_major))
        scale = np.sqrt(np.pi * semi_major * semi_minor)

    psi = np.arctan2(c_s, a_s)

    def _register(theta, psi):
        coef_norm_list = []
        r_psi = rotation_matrix_2d(-psi)
        for n in range(1, len(an)):
            r_ntheta = rotation_matrix_2d(n * theta)
            coef_orig = np.array([[an[n], bn[n]], [cn[n], dn[n]]])
            coef_norm_tmp = (1 / scale) * np.dot(np.dot(r_psi, coef_orig), r_ntheta)
            coef_norm_list.append(coef_norm_tmp.reshape(-1))

        coef_norm = np.stack(coef_norm_list)
        # Index 0, the offsets, holds 0: registration removes translation.
        return tuple(np.append(0.0, coef_norm[:, j]) for j in range(4))

    # The residual group of degree 1: the identity and the half turn
    # (codomain -I, start point moved by pi), which takes the other end
    # of the major axis.
    scores = {
        "parameter": [shift_score(theta), shift_score(theta + np.pi)],
        "codomain": [2.0 * np.cos(psi), -2.0 * np.cos(psi)],
    }
    if sign_method == "shape":
        An, Bn, Cn, Dn = _register(theta, psi)
        mat = np.array([np.append(An, Bn), np.append(Cn, Dn)])
        scores["shape"] = shape_choice(
            lambda refine: _efa_shape_chunks(mat, refine),
            [[1.0, 1.0], [-1.0, -1.0]],
            tol=sign_tol,
            axes=sign_axes,
        )
    choice = choose_candidate(scores, sign_route(sign_method))
    half_turns = int(choice.index == 1)
    if flip is not None and flip[0] < 0:
        half_turns += 1
    if half_turns % 2:
        theta = theta + np.pi
        psi = math.remainder(psi + np.pi, 2.0 * np.pi)

    An, Bn, Cn, Dn = _register(theta, psi)
    return An, Bn, Cn, Dn, psi, scale, choice


def _normalize_efa_3d(
    an,
    bn,
    cn,
    dn,
    en,
    fn,
    scale_method=None,
    sign_method="parameter",
    flip=None,
    sign_axes=None,
    sign_tol=_SIGN_TOL,
    reversal=False,
):
    """Normalize 3D EFA coefficients.

    ``scale_method`` accepts the legacy values ``"area"`` /
    ``"semi_major_axis"``; ``None`` resolves to ``"area"``.
    ``sign_method`` (``"parameter"``, ``"codomain"`` or ``"shape"``, with
    ``sign_axes`` and ``sign_tol``) chooses between the two ends of the
    major axis, keeping the running direction unless ``reversal`` also
    offers the two elements that turn the curve over, and ``flip``
    (validated signs or ``None``) applies its element after it (see
    :class:`EllipticFourierAnalysis`).

    Applies the 3-step normalization algorithm:
    1. Rescaling by a scale factor determined by ``scale_method``
       (``None`` resolves to ``"area"`` for 3D):

       - ``"area"``: ``scale = sqrt(pi * a1 * b1)``
       - ``"semi_major_axis"``: ``scale = a1``

    2. Reorientation by the 1st harmonic's frame
    3. Phase shift using the 1st harmonic's phase angle

    Parameters
    ----------
    an, bn, cn, dn, en, fn : np.ndarray of shape (n_harmonics+1,)
        Raw Fourier coefficient arrays. Index 0 is the offset.

    Returns
    -------
    An, Bn, Cn, Dn, En, Fn : np.ndarray of shape (n_harmonics+1,)
        Normalized coefficient arrays.
    alpha, beta, gamma : float
        ZXZ Euler angles of the 1st harmonic ellipse.
    phi : float
        Phase angle of the 1st harmonic ellipse.
    scale : float
        Scaling factor. ``sqrt(pi * a1 * b1)`` when ``scale_method="area"``,
        or ``a1`` when ``scale_method="semi_major_axis"``.
    choice : SignChoice
        How ``sign_method`` chose the end of the major axis.

    Notes
    -----
    :class:`EllipticFourierAnalysis` with ``return_transform=True`` in 3D
    appends these five values to its output in the order
    ``[alpha, beta, gamma, phi, scale]``.
    """
    # Extract geometric parameters of the 1st harmonic
    phi1, a1, b1, frame1 = _ellipse_frame_3d(an[1], bn[1], cn[1], dn[1], en[1], fn[1])
    alpha1, beta1, gamma1 = _ellipse_euler_zxz(frame1)

    # Handle degenerate 1st harmonic
    if a1 <= negligible_size([an[1:], bn[1:], cn[1:], dn[1:], en[1:], fn[1:]]):
        raise ValueError(
            "Degenerate first harmonic (negligible against the higher "
            "harmonics); cannot register. Use registration='moment' or None."
        )

    # 1. Rescaling
    norm_method = scale_method
    if norm_method is None:
        norm_method = "area"

    if norm_method == "semi_major_axis":
        scale = a1
    else:
        # Area-based (Godefroy et al. 2012)
        if _is_segment(a1, b1):
            raise ValueError(_zero_area_message(b1 / a1))
        area1 = np.pi * a1 * b1
        scale = np.sqrt(area1)

    # 2. Reorientation matrix (Omega1_inv = Omega1^T). The frame built from
    # the coefficients is applied as it is; rebuilding it from the Euler
    # angles loses precision near beta = 0 or pi.
    Omega1 = frame1

    def _register(Omega1, phi1):
        Omega1_inv = Omega1.T
        n_harmonics = len(an) - 1
        An = np.empty_like(an)
        Bn = np.empty_like(bn)
        Cn = np.empty_like(cn)
        Dn = np.empty_like(dn)
        En = np.empty_like(en)
        Fn = np.empty_like(fn)

        # Index 0, the offsets, holds 0: registration removes translation.
        for coef in (An, Bn, Cn, Dn, En, Fn):
            coef[0] = 0.0

        for k in range(1, n_harmonics + 1):
            # Build 3x2 coefficient matrix
            # C_k = [[an_k, bn_k], [cn_k, dn_k], [en_k, fn_k]]
            C_k = np.array(
                [
                    [an[k], bn[k]],
                    [cn[k], dn[k]],
                    [en[k], fn[k]],
                ]
            )

            # 3. Phase rotation uses k*phi1 for harmonic k
            # Removing phase phi1 means substituting t -> t + phi1:
            #   new_xc = xc*cos(k*phi1) + xs*sin(k*phi1)
            #   new_xs = -xc*sin(k*phi1) + xs*cos(k*phi1)
            # In matrix form: C_k @ R(-k*phi1) where R is the standard
            # rotation matrix
            angle_k = k * phi1
            cos_k = np.cos(angle_k)
            sin_k = np.sin(angle_k)
            R_phase_k = np.array(
                [
                    [cos_k, sin_k],
                    [-sin_k, cos_k],
                ]
            )

            # Apply: C'_k = (1/scale) * Omega1_inv @ C_k @ R_phase_k
            C_norm = (1.0 / scale) * Omega1_inv @ C_k @ R_phase_k

            An[k] = C_norm[0, 0]
            Bn[k] = C_norm[0, 1]
            Cn[k] = C_norm[1, 0]
            Dn[k] = C_norm[1, 1]
            En[k] = C_norm[2, 0]
            Fn[k] = C_norm[2, 1]
        return An, Bn, Cn, Dn, En, Fn

    # The residual group of degree 1: the identity and the half turn about
    # the normal (start point moved by pi), which takes the other end of
    # the major axis, and with ``reversal`` the two that turn the curve
    # over (the parameter reversed).
    patterns = residual_patterns(3, reversal=reversal)
    scores = {
        "parameter": parameter_scores(phi1, patterns),
        "codomain": [np.trace(Omega1 @ np.diag(g)) for g in patterns],
    }
    if sign_method == "shape":
        An, Bn, Cn, Dn, En, Fn = _register(Omega1, phi1)
        mat = np.array([np.append(An, Bn), np.append(Cn, Dn), np.append(En, Fn)])
        scores["shape"] = shape_choice(
            lambda refine: _efa_shape_chunks(mat, refine),
            patterns,
            tol=sign_tol,
            axes=sign_axes,
        )
    choice = choose_candidate(scores, sign_route(sign_method))
    # The element with codomain signs S, the choice's and then ``flip``'s:
    # Omega1 -> Omega1 S, the start point moved by pi, and the parameter
    # reversed.
    element = patterns[choice.index]
    if flip is not None:
        element = element * np.asarray(flip, dtype=float)
    shift, reverse = flip_parts(element)
    if choice.index or flip is not None:
        Omega1 = Omega1 @ np.diag(element)
        if shift:
            phi1 = math.remainder(phi1 + np.pi, 2.0 * np.pi)
        alpha1, beta1, gamma1 = _ellipse_euler_zxz(Omega1)

    An, Bn, Cn, Dn, En, Fn = _register(Omega1, phi1)

    if reverse:  # t -> -t: the sine coefficients change sign
        Bn[1:], Dn[1:], Fn[1:] = -Bn[1:], -Dn[1:], -Fn[1:]

    return An, Bn, Cn, Dn, En, Fn, alpha1, beta1, gamma1, phi1, scale, choice


###########################################################
#
#   utility functions
#
###########################################################


def _coord_names(n_dim: int) -> list[str]:
    """Return coordinate column names for ``n_dim``-valued reconstructions.

    Uses ``x``/``y``/``z`` for ``n_dim <= 3`` and systematic ``x0``,
    ``x1``, ... names otherwise.
    """
    base = ["x", "y", "z"]
    if n_dim <= len(base):
        return base[:n_dim]
    return [f"x{d}" for d in range(n_dim)]


def _check_t(X_list, t_list):
    """Validate per-sample ``t`` before the samples are dispatched.

    ``t[k]`` is the position of ``X[k]`` and ``t[-1]`` the period: ``t``
    must be finite and non-decreasing. On an outline whose last point does not
    repeat the first, ``t = 0`` falls on the last point and ``t`` takes values
    in ``(0, T]``; on one whose last point repeats the first, ``t = 0`` falls
    on the first point and ``t`` takes values in ``[0, T]``. A ``t`` that does
    not start accordingly (``t[0] <= 0`` in the first case, ``t[0] != 0`` in
    the second) is off by one segment; such samples are counted in one
    warning.
    """
    suspect = []
    for i, (X, t) in enumerate(zip(X_list, t_list)):
        if t is None:
            continue
        t_arr = np.asarray(t, dtype=float)
        if not np.all(np.isfinite(t_arr)):
            raise ValueError(f"Sample {i}: t must be finite.")
        if t_arr.size and np.any(np.diff(t_arr) < 0):
            raise ValueError(
                f"Sample {i}: t must be non-decreasing along the outline. "
                "t[k] is the position of X[k], and t[-1] is the period."
            )
        X_arr = np.asarray(X)
        closed = np.array_equal(X_arr[0], X_arr[-1])
        if t_arr.size and (t_arr[0] != 0 if closed else t_arr[0] <= 0):
            suspect.append(i)
    if suspect:
        warnings.warn(
            f"t does not start where EFA puts t = 0 in {len(suspect)} "
            f"sample(s) (first: sample {suspect[0]}): their "
            "parameterization is off by one segment. Pass t in (0, T] for an "
            "outline whose last point does not repeat the first (t = 0 falls "
            "on that last point), and in [0, T] for one whose last point "
            "repeats the first.",
            UserWarning,
            stacklevel=user_stacklevel(),
        )


def _preprocess_outline(X, t, duplicated_points="infinitesimal"):
    """Prepare an outline for EFA.

    Wraps the contour (prepends last point), computes coordinate differences
    and arc-length parameterization, validates inputs, and handles duplicated
    (zero-length) segments.

    Parameters
    ----------
    X : ndarray of shape (n_coords, n_dim)
        Coordinate values of an outline.
    t : ndarray of shape (n_coords,) or None
        Positional parameter.
        If None, arc-length parameterization is used.
    duplicated_points : str
        Strategy for zero-length segments:
        ``"infinitesimal"`` (default) or ``"deletion"``.

    Returns
    -------
    X_arr : ndarray of shape (n_coords + 1, n_dim)
        Wrapped coordinate array (last point prepended).
    diffs : ndarray of shape (m, n_dim)
        Per-axis coordinate differences (m <= n_coords after deletion).
    dt : ndarray of shape (m,)
        Parameter increments.
    """
    X_arr = np.vstack([X[-1:], np.asarray(X)])

    if not np.all(np.isfinite(X_arr)):
        raise ValueError("Input coordinates must not contain NaN or Inf values.")

    diffs = X_arr[1:] - X_arr[:-1]

    if t is None:
        dt = np.linalg.norm(diffs, axis=1)
    else:
        t_ = np.append(0, t)
        dt = t_[1:] - t_[:-1]

    tp = np.cumsum(dt)

    if len(tp) != len(X):
        raise ValueError(
            "len(t) must have a same len(X), len(t): "
            + str(len(tp))
            + ", len(X): "
            + str(len(X))
        )

    if tp[-1] < _DEGENERACY_TOL:
        raise ValueError(
            "Degenerate outline: total arc length is near zero. "
            "All points may be identical."
        )

    if duplicated_points == "infinitesimal":
        dt[dt < _INFINITESIMAL_DT] = _INFINITESIMAL_DT
    elif duplicated_points == "deletion":
        idx_duplicated_points = np.where(dt == 0)[0]
        if len(idx_duplicated_points) > 0:
            diffs = np.delete(diffs, idx_duplicated_points, axis=0)
            dt = np.delete(dt, idx_duplicated_points)
            X_arr = np.delete(X_arr, idx_duplicated_points, 0)
    else:
        raise ValueError("'duplicated_points' must be 'infinitesimal' or 'deletion'")

    return X_arr, diffs, dt


def rotation_matrix_2d(theta):
    rot_mat = np.array(
        [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]
    )
    return rot_mat


def orient_counterclockwise(X):
    """Return a 2D outline traced counterclockwise, keeping its first point.

    The direction is read from the signed area of the point list (the shoelace
    sum over the closed polygon). A clockwise outline is reversed with its first
    point kept first; ``np.flip`` would move that point to the end and shift a
    homologous start point. A counterclockwise outline, or one with zero signed
    area, is returned unchanged. An outline whose last point repeats the first
    is reversed as a whole and stays closed.

    The signed area is the sum over the harmonics of
    ``pi * n * (a_n d_n - b_n c_n)``; the direction EFA's registration reads
    is the sign of the first term alone, the determinant of the
    first-harmonic block. The two agree when the first-harmonic ellipse
    carries the sign of the area, as it does for most outlines. They can
    disagree when that ellipse is very thin and higher harmonics carry the
    area, as for a strip coiled into a spiral, and for a self-intersecting
    outline, which has no single direction.

    Parameters
    ----------
    X : array-like of shape (n_coords, 2)
        Coordinate values of one outline.

    Returns
    -------
    ndarray of shape (n_coords, 2)
        The outline, traced counterclockwise.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[1] != 2:
        raise ValueError(
            f"orient_counterclockwise takes one 2D outline of shape (n_coords, 2); "
            f"got shape {X.shape}."
        )
    x, y = X[:, 0], X[:, 1]
    signed_area = 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
    if signed_area >= 0:
        return X.copy()
    if len(X) > 1 and np.array_equal(X[0], X[-1]):
        return X[::-1].copy()
    return np.concatenate([X[:1], X[:0:-1]])


def rotation_matrix_3d_euler_zxz(alpha: float, beta: float, gamma: float) -> np.ndarray:
    """Construct 3x3 rotation matrix from ZXZ Euler angles.

    The rotation is composed as Omega = R_gamma @ R_beta @ R_alpha,
    following the convention in Godefroy et al. (2012) Fig. 1.

    Parameters
    ----------
    alpha, beta, gamma : float
        ZXZ Euler angles in radians.

    Returns
    -------
    rotation_matrix : np.ndarray of shape (3, 3)
        Orthogonal rotation matrix with determinant +1.
    """
    ca, sa = np.cos(alpha), np.sin(alpha)
    cb, sb = np.cos(beta), np.sin(beta)
    cg, sg = np.cos(gamma), np.sin(gamma)

    return np.array(
        [
            [ca * cg - sa * cb * sg, -ca * sg - sa * cb * cg, sa * sb],
            [sa * cg + ca * cb * sg, -sa * sg + ca * cb * cg, -ca * sb],
            [sb * sg, sb * cg, cb],
        ]
    )


def _compute_ellipse_geometry_3d(
    xc: float,
    xs: float,
    yc: float,
    ys: float,
    zc: float,
    zs: float,
) -> tuple[float, float, float, float, float, float]:
    """Compute geometric parameters of a 3D ellipse from Fourier coefficients.

    Returns the canonical solution with the geometric major axis as the
    reference: a >= b > 0 (``a`` is the semi-major axis), beta in [0, pi].
    The phase ``phi`` is the major-axis phase and is not constrained to
    ]-pi/4, pi/4[ (constraining it would re-swap a/b).

    Parameters
    ----------
    xc, xs, yc, ys, zc, zs : float
        Cosine and sine Fourier coefficients for x, y, z coordinates.

    Returns
    -------
    phi : float
        Phase angle of the major axis.
    a : float
        Semi-major axis length (a > 0).
    b : float
        Semi-minor axis length (b > 0).
    alpha : float
        First Euler angle (ZXZ convention).
    beta : float
        Second Euler angle, beta in [0, pi].
    gamma : float
        Third Euler angle (ZXZ convention).
    """
    phi, a, b, frame = _ellipse_frame_3d(xc, xs, yc, ys, zc, zs)
    if a < _DEGENERACY_TOL:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    alpha, beta, gamma = _ellipse_euler_zxz(frame)
    return phi, a, b, alpha, beta, gamma


def _zero_area_message(ratio):
    return (
        f"Degenerate first-order ellipse (semi-axis ratio {ratio:.2e} <= "
        f"{_DEGREE1_RATIO_TOL:.0e}): its area is zero. "
        "scale_method='ellipse_area' cannot scale it; use "
        "scale_method='semi_major_axis'."
    )


def _is_segment(a, b):
    """Whether a first-order ellipse with semi-axes ``a >= b`` is a segment.

    Relative to the ellipse's size: the reading does not depend on the units
    of the coordinates.
    """
    return b <= _DEGREE1_RATIO_TOL * a


def _ellipse_frame_3d(
    xc: float,
    xs: float,
    yc: float,
    ys: float,
    zc: float,
    zs: float,
) -> tuple[float, float, float, np.ndarray]:
    """Phase, semi-axes and orientation matrix of a 3D ellipse.

    Returns ``(phi, a, b, Omega)`` with ``[xc, yc, zc]^T = Omega @ [a cos(phi),
    b sin(phi), 0]^T`` and ``[xs, ys, zs]^T = Omega @ [-a sin(phi), b cos(phi),
    0]^T``. ``Omega`` is built from the coefficients directly, its second
    column made orthogonal to the first: both are differences of vectors of
    length ``a``. For a thin ellipse the second therefore carries a rounding
    error of about ``eps * a / b``, which would otherwise leave ``Omega``
    short of a rotation. A segment (:func:`_is_segment`) has no second axis: its frame
    completes the major axis with the coordinate axis least aligned with it,
    a convention, since the first harmonic does not determine the turn about
    the major axis. For a degenerate ellipse (``a < _DEGENERACY_TOL``)
    everything is zero.
    """
    sum_c2 = xc**2 + yc**2 + zc**2
    sum_s2 = xs**2 + ys**2 + zs**2
    dot_cs = xc * xs + yc * ys + zc * zs

    # phase angle phi
    # 2*dot_cs / denom = -tan(2*phi)
    # -> phi_0 = -(1/2) * arctan2(2*dot_cs, denom)
    # For a perfect circle both arguments are zero; arctan2(0, 0) = 0.0
    denom = sum_c2 - sum_s2
    phi_0 = -0.5 * np.arctan2(2 * dot_cs, denom)

    cos_phi = np.cos(phi_0)
    sin_phi = np.sin(phi_0)
    sin_2phi = np.sin(2 * phi_0)

    a2 = sum_c2 * cos_phi**2 + sum_s2 * sin_phi**2 - dot_cs * sin_2phi
    b2 = sum_c2 * sin_phi**2 + sum_s2 * cos_phi**2 + dot_cs * sin_2phi

    # Enforce a >= b; if not, shift phi by pi/2
    if a2 < b2:
        a2, b2 = b2, a2
        phi_0 = phi_0 + np.pi / 2 if phi_0 < 0 else phi_0 - np.pi / 2

    # Use the major-axis (a >= b) phase directly. Do NOT renormalize phi into
    # ]-pi/4, pi/4[: that re-swaps a/b and ties the orientation to the phase
    # branch, flipping the registered shape by pi/2 with the start point.
    phi = phi_0

    a = np.sqrt(max(a2, 0.0))

    if a < _DEGENERACY_TOL:
        return 0.0, 0.0, 0.0, np.zeros((3, 3))

    coef_c = np.array([xc, yc, zc])
    coef_s = np.array([xs, ys, zs])

    # The semi-minor axis from |c x s| = a b. The expanded quadratic form b2
    # above is a difference of terms of size a**2: its square root has a
    # relative error eps / (b / a)**2 for a thin ellipse; this one has
    # eps / (b / a). b2 is still used to order the axes.
    b = float(np.linalg.norm(np.cross(coef_c, coef_s))) / a

    cos_phi = np.cos(phi)
    sin_phi = np.sin(phi)

    # Recover rotation matrix Omega columns from coefficient vectors.
    # The parametric equation relates coefficients to Omega and local-frame values:
    #   [xc, yc, zc]^T = Omega @ [a*cos(phi), b*sin(phi), 0]^T
    #   [xs, ys, zs]^T = Omega @ [-a*sin(phi), b*cos(phi), 0]^T
    # Solving for the first two columns of Omega:
    #   col0 = (cos(phi)*[xc,yc,zc] - sin(phi)*[xs,ys,zs]) / a
    #   col1 = (sin(phi)*[xc,yc,zc] + cos(phi)*[xs,ys,zs]) / b

    col0 = (cos_phi * coef_c - sin_phi * coef_s) / a

    if _is_segment(a, b):
        helper = np.eye(3)[int(np.argmin(np.abs(col0)))]
        col1 = helper - (helper @ col0) * col0
    else:
        col1 = sin_phi * coef_c + cos_phi * coef_s
        col1 = col1 - (col0 @ col1) * col0
    col1 = col1 / np.linalg.norm(col1)
    col2 = np.cross(col0, col1)

    return float(phi), float(a), float(b), np.column_stack([col0, col1, col2])


def _ellipse_euler_zxz(frame: np.ndarray) -> tuple[float, float, float]:
    """ZXZ Euler angles ``(alpha, beta, gamma)`` of an ellipse's orientation matrix.

    ``beta = arctan2(hypot(Omega31, Omega32), Omega33)`` keeps full precision
    near 0 and pi, where ``arccos(Omega33)`` loses it. For a curve with exactly
    constant z the four z entries are exactly 0. ``beta`` is then exactly 0 or
    pi, and the gimbal-lock branch recovers the in-plane angle.
    """
    (o11, o12, o13), (o21, o22, o23), (o31, o32, o33) = frame
    beta = float(np.arctan2(np.hypot(o31, o32), o33))

    if abs(np.sin(beta)) < _GIMBAL_TOL:
        # Gimbal lock
        gamma = 0.0
        alpha = float(np.arctan2(o21, o11))
    else:
        sin_beta = np.sin(beta)
        gamma = float(np.arctan2(o31 / sin_beta, o32 / sin_beta))
        alpha = float(np.arctan2(o13 / sin_beta, -o23 / sin_beta))

    return alpha, beta, gamma


@lru_cache(maxsize=None)
def _efa_shape_tables(n_harmonics, n_nodes):
    """``cos(n t)``, ``sin(n t)`` and their ``t`` derivatives, ``n = 1..N``.

    At ``n_nodes`` uniform nodes ``t_k = 2 pi k / n_nodes``, as read-only
    arrays of shape ``(n_nodes, N)`` shared by all samples.
    """
    t = 2.0 * np.pi * np.arange(n_nodes) / n_nodes
    n = np.arange(1, n_harmonics + 1)
    angle = np.outer(t, n)
    cos, sin = np.cos(angle), np.sin(angle)
    tables = (cos, sin, -n * sin, n * cos)
    for table in tables:
        table.flags.writeable = False
    return tables


def _efa_shape_chunks(mat, refine):
    """Points and arc-length weights of an EFA curve for ``sign_method="shape"``.

    The nodes are an even number, at least ``3 N + 1``, of uniform ``t``,
    times ``refine``. A half turn of the start point (``t -> t + pi``) and a
    reversal (``t -> -t``) map them onto themselves: the candidates of the
    residual group are read at the same points of the curve.

    Parameters
    ----------
    mat : ndarray of shape (n_dim, 2 * (n_harmonics + 1))
        Per axis ``[cos_0..cos_N, sin_0..sin_N]``; the offsets are not read.
    refine : int
        Multiple of the smallest node count.

    Yields
    ------
    points : ndarray of shape (n_chunk, n_dim)
    weights : ndarray of shape (n_chunk,)
        The speed ``|x'(t)|``: with the uniform nodes, the arc-length measure.
    """
    mat = np.asarray(mat, dtype=float)
    n_harmonics = mat.shape[1] // 2 - 1
    n_nodes = even_node_count(3 * n_harmonics + 1) * refine
    cos, sin, d_cos, d_sin = _efa_shape_tables(n_harmonics, n_nodes)
    cos_coef = mat[:, 1 : n_harmonics + 1]
    sin_coef = mat[:, n_harmonics + 2 :]
    for rows in node_chunks(n_nodes, 1):
        points = cos[rows] @ cos_coef.T + sin[rows] @ sin_coef.T
        velocity = d_cos[rows] @ cos_coef.T + d_sin[rows] @ sin_coef.T
        yield points, np.linalg.norm(velocity, axis=1)


def _cse(dx: np.ndarray, dt: np.ndarray, n_harmonics: int) -> np.ndarray:
    """Cos series expansion n>=1

    Parameters
    ----------
    dx : np.ndarray
        differences of coordinates
    dt : np.ndarray
        differences of parameter
    n_harmonics : int
        number of harmonics

    Returns
    -------
    coef : np.ndarray
        coefficients of cos series expansion
    """
    t = np.concatenate([[0], np.cumsum(dt)])
    T = t[-1]

    cn = [
        (T / (2 * (np.pi**2) * (n**2)))
        * np.sum(
            (dx / dt)
            * (np.cos(2 * np.pi * n * t[1:] / T) - np.cos(2 * np.pi * n * t[:-1] / T))
        )
        for n in range(1, n_harmonics + 1, 1)
    ]

    coef = np.array(cn)

    return coef


def _sse(dx: np.ndarray, dt: np.ndarray, n_harmonics: int) -> np.ndarray:
    """Sin series expansion n>=1"""
    t = np.concatenate([[0], np.cumsum(dt)])
    T = t[-1]

    cn = [
        (T / (2 * (np.pi**2) * (n**2)))
        * np.sum(
            (dx / dt)
            * (np.sin(2 * np.pi * n * t[1:] / T) - np.sin(2 * np.pi * n * t[:-1] / T))
        )
        for n in range(1, n_harmonics + 1, 1)
    ]

    coef = np.array(cn)

    return coef
