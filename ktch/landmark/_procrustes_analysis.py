"""Procrustes Analysis"""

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

import logging
import warnings

import numpy as np
import numpy.typing as npt
import scipy as sp
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.utils.parallel import Parallel, delayed
from sklearn.utils.validation import check_is_fitted, validate_data

from ._geometry import (
    bootstrap_seed_faces,
    build_face_adjacency,
    build_vertex_faces,
    nearest_points_on_mesh_bfs,
    surface_tangent_planes_mesh_bfs,
    surface_tangent_planes_pointcloud,
)
from ._kernels import tps_bending_energy_matrix

logger = logging.getLogger(__name__)

# Floor value for tangent vector norms to avoid division by zero.
_NORM_FLOOR = 1e-10

# Threshold for squared segment length below which a curve segment
# is considered degenerate (effectively zero-length).
_DEGENERATE_SEGMENT_TOL = 1e-30


class GeneralizedProcrustesAnalysis(
    OneToOneFeatureMixin,
    TransformerMixin,
    BaseEstimator,
):
    r"""
    Generalized Procrustes Analysis (GPA)

    Parameters
    ----------
    tol: float, default=10^-7
        Tolerance for convergence of Procrustes analysis.

    max_iter: int, default=2000
        Maximum number of iterations for convergence.

    scaling: bool, default=True
        If True, scale configurations to unit centroid size (shape analysis).
        If False, only translate and rotate (size-and-shape analysis).

    n_dim: int, default=2
        Dimensions of the configurations (2 or 3).

    curves: array-like, shape (n_sliders, 3), default=None
        Curve semilandmark topology matrix.
        Each row specifies ``[before_index, slider_index, after_index]``
        defining the sliding direction along the curve tangent.

    surfaces: array-like, shape (n_surface,), default=None
        Surface semilandmark indices.  A 1-D array listing which rows of the
        configuration are surface semilandmarks; these slide within a local
        tangent plane (two degrees of freedom).  The tangent plane at each
        surface semilandmark is estimated by local principal component
        analysis: from the surrounding vertices of the specimen mesh when a
        mesh is supplied via the ``meshes`` argument of :meth:`fit` /
        :meth:`fit_transform` (the mesh-based path, faithful to
        [Gunz_2005]_), or from the nearest points of the landmark
        configuration itself when no mesh is supplied (a mesh-free
        fallback).  Surface semilandmark indices must be disjoint from the
        curve slider indices in ``curves``.  Semilandmark sliding is
        supported only in shape mode; using ``curves``/``surfaces`` with
        ``scaling=False`` raises ``NotImplementedError``.

    sliding_criterion: str, default='bending_energy'
        - 'bending_energy': Minimize thin-plate spline bending energy
        - 'procrustes_distance': Minimize Procrustes distance to reference

    n_jobs: int, default=None
        The number of parallel jobs to run for Procrustes analysis.

    Attributes
    ----------
    mu_: ndarray, shape (n_landmarks, n_dim)
        The mean shape of the aligned shapes. Set after fitting.

    surface_tangent_source_ : {'mesh', 'pointcloud'} or None
        Which surface tangent-plane source was used during fitting.
        ``'mesh'`` when surface semilandmarks were slid against supplied
        meshes, ``'pointcloud'`` for the mesh-free fallback, and ``None``
        when no surface semilandmarks were used.  Set after fitting.

    Notes
    -----
    GPA for shape involves translating, rotating, and scaling the configurations
    to each other to minimize the sum of the squared distances with respect to
    positional, rotational, and size parameters, subject to a size constraint
    [Gower_1975]_, [Goodall_1991]_.

    When semilandmarks are specified via the `curves` parameter,
    they are slid along their tangent directions to minimize the chosen
    criterion (bending energy or Procrustes distance) during each GPA iteration
    [Bookstein_1997]_, [Gunz_2013]_.

    Surface semilandmarks (the `surfaces` parameter) slide within a local
    tangent plane (two degrees of freedom); curve and surface semilandmarks
    are combined into a single constraint system and slid together at each
    iteration [Gunz_2005]_.  When per-specimen meshes are supplied, each
    slid surface semilandmark is reprojected onto its mesh surface after
    sliding (the closest point on the triangular mesh), keeping it on the
    measured surface; without a mesh, no reprojection is performed and
    surface semilandmarks may drift slightly off the surface for strongly
    curved regions.

    References
    ----------
    .. [Gower_1975] Gower, J.C., 1975. Generalized procrustes analysis.
       Psychometrika 40, 33-51.
    .. [Goodall_1991] Goodall, C., 1991. Procrustes Methods in the Statistical
       Analysis of Shape. J Royal Stat Soc B 53, 285-321.
    .. [Bookstein_1997] Bookstein, F.L., 1997. Landmark methods for forms
       without landmarks. Medical Image Analysis 1, 225-243.
    .. [Gunz_2005] Gunz, P., Mitteroecker, P., Bookstein, F.L., 2005.
       Semilandmarks in Three Dimensions. In: Slice, D.E. (Ed.), Modern
       Morphometrics in Physical Anthropology. Developments in Primatology:
       Progress and Prospects. Springer, pp. 73-98.
    .. [Gunz_2013] Gunz, P., Mitteroecker, P., 2013. Semilandmarks: a method
       for quantifying curves and surfaces. Hystrix 24, 103-109.

    """

    def __init__(
        self,
        tol=10**-7,
        max_iter=2000,
        scaling=True,
        n_dim=2,
        curves: npt.ArrayLike | None = None,
        surfaces: npt.ArrayLike | None = None,
        sliding_criterion: str = "bending_energy",
        n_jobs: int | None = None,
    ):
        self.tol = tol
        self.max_iter = max_iter
        self.scaling = scaling
        self.n_dim = n_dim
        self.curves = curves
        self.surfaces = surfaces
        self.sliding_criterion = sliding_criterion
        self.n_jobs = n_jobs

    def _validate_semilandmark_params(self, n_landmarks):
        """Validate semilandmark parameters.

        Parameters
        ----------
        n_landmarks : int
            Total number of landmarks in the data.

        Raises
        ------
        ValueError
            If parameters are invalid.
        """
        if self.sliding_criterion not in ["bending_energy", "procrustes_distance"]:
            raise ValueError(
                f"sliding_criterion must be 'bending_energy' or 'procrustes_distance', "
                f"got '{self.sliding_criterion}'."
            )

        has_curves = self.curves is not None and len(np.asarray(self.curves)) > 0
        has_surfaces = self.surfaces is not None and len(np.asarray(self.surfaces)) > 0
        if not self.scaling and (has_curves or has_surfaces):
            raise NotImplementedError(
                "Semilandmark sliding (curves/surfaces) is not implemented for "
                "size-and-shape mode (scaling=False); use scaling=True."
            )

        curve_slider_indices = np.array([], dtype=np.intp)
        if self.curves is not None:
            curves = np.asarray(self.curves)
            if curves.ndim != 2 or curves.shape[1] != 3:
                raise ValueError(
                    f"curves must be a 2D array with shape (n_sliders, 3), "
                    f"got shape {curves.shape}."
                )
            if curves.min() < 0 or curves.max() >= n_landmarks:
                raise ValueError(
                    f"curves indices must be in range [0, {n_landmarks - 1}], "
                    f"got range [{curves.min()}, {curves.max()}]."
                )

            curve_slider_indices = curves[:, 1]
            if len(curve_slider_indices) != len(np.unique(curve_slider_indices)):
                raise ValueError(
                    "Duplicate slider indices found in curves. "
                    "Each semilandmark can only be a slider in one curve segment."
                )

        if self.surfaces is not None:
            surfaces = np.asarray(self.surfaces)
            if surfaces.ndim != 1:
                raise ValueError(
                    f"surfaces must be a 1-D array of landmark indices, "
                    f"got shape {surfaces.shape}."
                )
            # An empty surfaces array is equivalent to "no surfaces"; skip the
            # remaining checks (matching how _fit_shape treats it).
            if len(surfaces) > 0:
                if self.n_dim != 3:
                    raise ValueError(
                        "Surface semilandmarks require n_dim=3; "
                        f"got n_dim={self.n_dim}."
                    )
                if surfaces.min() < 0 or surfaces.max() >= n_landmarks:
                    raise ValueError(
                        f"surfaces indices must be in range [0, {n_landmarks - 1}], "
                        f"got range [{surfaces.min()}, {surfaces.max()}]."
                    )
                if len(surfaces) != len(np.unique(surfaces)):
                    raise ValueError(
                        "Duplicate surface semilandmark indices found in surfaces."
                    )
                overlap = np.intersect1d(curve_slider_indices, surfaces)
                if len(overlap) > 0:
                    raise ValueError(
                        f"Indices {overlap.tolist()} appear as both curve sliders "
                        f"and surface semilandmarks; each semilandmark must have a "
                        f"single role."
                    )

    def _validate_meshes(self, meshes, n_specimen, n_dim):
        """Validate per-specimen surface meshes.

        Parameters
        ----------
        meshes : list of (vertices, faces) or None
            Per-specimen triangular surface meshes.
        n_specimen : int
            Number of specimens.
        n_dim : int
            Spatial dimension.

        Raises
        ------
        ValueError
            If meshes are provided without surfaces, have the wrong length,
            or contain malformed vertices/faces.
        """
        if meshes is None:
            return

        if self.surfaces is None:
            raise ValueError(
                "meshes were provided but no surfaces are defined; meshes are "
                "only used to constrain surface semilandmarks."
            )
        if len(meshes) != n_specimen:
            raise ValueError(
                f"meshes has {len(meshes)} entries but there are {n_specimen} "
                f"specimens."
            )
        for i, mesh in enumerate(meshes):
            try:
                vertices, faces = mesh
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"meshes[{i}] must be a (vertices, faces) pair."
                ) from exc
            vertices = np.asarray(vertices)
            faces = np.asarray(faces)
            if vertices.ndim != 2 or vertices.shape[1] != n_dim:
                raise ValueError(
                    f"meshes[{i}] vertices must have shape (n_vertices, {n_dim}), "
                    f"got {vertices.shape}."
                )
            if faces.ndim != 2 or faces.shape[1] != 3:
                raise ValueError(
                    f"meshes[{i}] faces must have shape (n_faces, 3) (triangular), "
                    f"got {faces.shape}."
                )
            if faces.size == 0:
                raise ValueError(f"meshes[{i}] has no faces.")
            if faces.min() < 0 or faces.max() >= len(vertices):
                raise ValueError(
                    f"meshes[{i}] face indices must be in range "
                    f"[0, {len(vertices) - 1}]."
                )

    def fit(
        self, X: npt.ArrayLike, y=None, meshes=None
    ) -> GeneralizedProcrustesAnalysis:
        """Fit GPA by computing the mean shape from training data.

        Parameters
        ----------
        X : array-like, shape (n_specimens, n_landmarks * n_dim)
            Configurations to be aligned.
        y : ignored
        meshes : list of (vertices, faces), optional
            Per-specimen triangular surface meshes used to constrain surface
            semilandmarks (see the ``surfaces`` parameter).  ``meshes[i]``
            corresponds to specimen ``X[i]``: ``vertices`` has shape
            ``(n_vertices_i, n_dim)`` and ``faces`` has shape
            ``(n_faces_i, 3)``.  When omitted, surface semilandmarks use the
            mesh-free fallback.

        Returns
        -------
        self : object
            Returns the instance itself.
        """
        self._fit_gpa(X, meshes=meshes)
        return self

    def transform(self, X: npt.ArrayLike, y=None) -> npt.ArrayLike:
        """Align configurations to the learned mean shape.

        Parameters
        ----------
        X : array-like, shape (n_specimens, n_landmarks * n_dim)
            Configurations to be aligned.
        y : ignored

        Returns
        -------
        X_aligned : ndarray, shape (n_specimens, n_landmarks * n_dim)
            Aligned configurations.
        """
        check_is_fitted(self)
        X_ = validate_data(self, X, dtype="float64", reset=False)
        n_specimen = len(X_)
        n_dim = self.n_dim
        n_landmarks = self.n_features_in_ // n_dim
        X_ = X_.reshape(n_specimen, n_landmarks, n_dim)

        if self.scaling:
            X_aligned = self._align_to_mean_shape(X_)
        else:
            X_aligned = self._align_to_mean_size_and_shape(X_)

        return X_aligned.reshape(n_specimen, n_landmarks * n_dim)

    def inverse_transform(self, X):
        """Return aligned configurations in the layout ``fit`` took.

        Aligned configurations already have that layout, ``(n_specimens,
        n_landmarks * n_dim)``, and map to themselves: their pose, size and
        sliding are not restored. A :class:`~sklearn.pipeline.Pipeline` runs
        ``inverse_transform`` through this step, for example to turn
        principal component scores back into configurations.

        Parameters
        ----------
        X : array-like, shape (n_specimens, n_landmarks * n_dim)
            Aligned configurations.

        Returns
        -------
        X_original : ndarray, shape (n_specimens, n_landmarks * n_dim)
            ``X`` as an array.
        """
        check_is_fitted(self)
        return validate_data(self, X, dtype="float64", reset=False)

    def _fit_shape(self, X, meshes=None):
        X_orig = np.array(X, dtype=np.float64, copy=True)
        # Per-specimen centering translation and centroid size; meshes must
        # follow the exact same similarity transform as the landmarks so that
        # surface semilandmarks stay aligned with their surface.
        means = np.array([np.mean(x, axis=0) for x in X_orig])
        X_ = X_orig - means[:, None, :]
        sizes = np.array([centroid_size(x) for x in X_])
        X_ = X_ / sizes[:, None, None]
        mu = np.sum(X_, axis=0) / len(X_)
        mu = mu / centroid_size(mu)
        logger.debug("mu: %s, centroid_size(mu): %s", mu, centroid_size(mu))

        curves = None
        if self.curves is not None:
            curves = np.asarray(self.curves, dtype=np.intp)
        surfaces = None
        if self.surfaces is not None and len(np.asarray(self.surfaces)) > 0:
            surfaces = np.asarray(self.surfaces, dtype=np.intp)

        has_semilandmarks = curves is not None or surfaces is not None

        # Store original curve geometry for re-projection.
        X_curve_geom = X_.copy() if curves is not None else None

        # Per-specimen mesh state.  Vertices are carried through the same
        # transforms as X_; faces and vertex-face adjacency are topology and
        # stay constant across iterations.
        use_mesh = surfaces is not None and meshes is not None
        if use_mesh:
            V_current = [
                (np.asarray(V, dtype=np.float64) - means[i]) / sizes[i]
                for i, (V, F) in enumerate(meshes)
            ]
            faces_list = [np.asarray(F, dtype=np.intp) for (V, F) in meshes]
            vertex_faces_list = [
                build_vertex_faces(faces_list[i], len(V_current[i]))
                for i in range(len(meshes))
            ]
            face_adjacency_list = [
                build_face_adjacency(faces_list[i]) for i in range(len(meshes))
            ]
            # Seed the topological engine from each specimen's initial
            # on-surface semilandmark positions; X_ and V_current share the
            # same per-specimen centering/scaling frame.  Later iterations
            # track the seed face by adjacency (see nearest_points_on_mesh_bfs).
            seed_faces_list = [
                bootstrap_seed_faces(
                    X_[i][surfaces],
                    V_current[i],
                    faces_list[i],
                    vertex_faces=vertex_faces_list[i],
                )
                for i in range(len(meshes))
            ]

        diff_disp = np.inf
        total_disp_prev = np.inf
        for n_iter in range(self.max_iter):
            if diff_disp <= self.tol:
                break

            if has_semilandmarks:
                # Bending-energy matrix from the current consensus, built once
                # per iteration and shared across all specimens.
                Lk_inv = None
                if self.sliding_criterion == "bending_energy":
                    Lk_inv = tps_bending_energy_matrix(mu)

                results = Parallel(n_jobs=self.n_jobs)(
                    delayed(self._iterate_single_semilandmark)(
                        X_[i],
                        X_curve_geom[i] if X_curve_geom is not None else None,
                        (
                            V_current[i],
                            faces_list[i],
                            vertex_faces_list[i],
                            face_adjacency_list[i],
                        )
                        if use_mesh
                        else None,
                        seed_faces_list[i] if use_mesh else None,
                        mu,
                        Lk_inv,
                        curves,
                        surfaces,
                    )
                    for i in range(len(X_))
                )
                X_ = np.array([r[0] for r in results])
                if X_curve_geom is not None:
                    X_curve_geom = np.array([r[1] for r in results])
                if use_mesh:
                    V_current = [r[2] for r in results]
                    seed_faces_list = [r[4] for r in results]
                total_disp = sum(r[3] for r in results)
            else:
                # GPA (without semilandmarks)
                results = Parallel(n_jobs=self.n_jobs)(
                    delayed(self._align_single_shape)(mu, x) for x in X_
                )
                X_ = np.array([x_aligned for _, x_aligned, _ in results])
                total_disp = np.sum(np.array([disp for _, _, disp in results]))

            diff_disp = np.abs(total_disp_prev - total_disp)
            total_disp_prev = total_disp

            mu = np.sum(X_, axis=0) / len(X_)
            mu = mu / centroid_size(mu)

            logger.debug("total_disp: %s, diff_disp: %s", total_disp, diff_disp)
        else:
            warnings.warn(
                f"GPA did not converge after {self.max_iter} iterations "
                f"(diff_disp={diff_disp:.2e}, tol={self.tol:.2e}). "
                "Increase max_iter or tol.",
                stacklevel=2,
            )

        self.mu_ = mu

        return X_

    def _fit_size_and_shape(self, X):
        X_ = np.array(X, dtype=np.float64, copy=True)
        X_ = self._center(X_)
        mu = np.sum(X_, axis=0) / len(X_)

        diff_disp = np.inf
        total_disp_prev = np.inf
        for n_iter in range(self.max_iter):
            if diff_disp <= self.tol:
                break

            results = Parallel(n_jobs=self.n_jobs)(
                delayed(self._align_single_size_and_shape)(x, mu) for x in X_
            )
            X_ = np.array([r[0] for r in results])
            total_disp = sum(r[1] for r in results)

            diff_disp = np.abs(total_disp_prev - total_disp)
            total_disp_prev = total_disp
            mu = np.sum(X_, axis=0) / len(X_)

            logger.debug("total_disp: %s, diff_disp: %s", total_disp, diff_disp)
        else:
            warnings.warn(
                f"GPA did not converge after {self.max_iter} iterations "
                f"(diff_disp={diff_disp:.2e}, tol={self.tol:.2e}). "
                "Increase max_iter or tol.",
                stacklevel=2,
            )

        self.mu_ = mu

        return X_

    def fit_transform(self, X, y=None, meshes=None):
        """Run GPA and return the aligned configurations.

        Parameters
        ----------
        X : array-like, shape (n_specimens, n_landmarks * n_dim)
            Configurations to be aligned.
        y : ignored
        meshes : list of (vertices, faces), optional
            Per-specimen triangular surface meshes constraining surface
            semilandmarks.  See :meth:`fit`.

        Returns
        -------
        X_aligned : ndarray, shape (n_specimens, n_landmarks * n_dim)
            Aligned configurations.
        """
        return self._fit_gpa(X, meshes=meshes)

    def _fit_gpa(self, X, meshes=None):
        """Validate input, run GPA convergence, and return aligned data.

        Parameters
        ----------
        X : array-like, shape (n_specimens, n_landmarks * n_dim)
            Configurations to be aligned.
        meshes : list of (vertices, faces), optional
            Per-specimen triangular surface meshes.

        Returns
        -------
        X_aligned : ndarray, shape (n_specimens, n_landmarks * n_dim)
            Aligned configurations.
        """
        n_dim = self.n_dim
        if n_dim not in (2, 3):
            raise ValueError("n_dim must be 2 or 3.")

        X_ = validate_data(self, X, dtype="float64")

        if self.n_features_in_ % n_dim != 0:
            raise ValueError("X must have n_landmarks * n_dim features.")
        n_landmarks = self.n_features_in_ // n_dim
        self._validate_semilandmark_params(n_landmarks)

        n_specimen = len(X_)
        self._validate_meshes(meshes, n_specimen, n_dim)

        X_3d = X_.reshape(n_specimen, n_landmarks, n_dim)

        cs = np.array([centroid_size(x) for x in X_3d])
        if np.any(cs == 0):
            zero_idx = np.where(cs == 0)[0]
            raise ValueError(
                f"Specimen(s) at index {zero_idx.tolist()} have centroid size 0 "
                f"(all landmarks coincide). GPA requires non-degenerate configurations."
            )

        has_surfaces = self.surfaces is not None and len(np.asarray(self.surfaces)) > 0
        use_mesh = has_surfaces and meshes is not None and self.scaling
        if has_surfaces:
            self.surface_tangent_source_ = "mesh" if use_mesh else "pointcloud"
        else:
            self.surface_tangent_source_ = None

        if self.scaling:
            X_aligned = self._fit_shape(X_3d, meshes=meshes if use_mesh else None)
        else:
            X_aligned = self._fit_size_and_shape(X_3d)

        return X_aligned.reshape(n_specimen, n_landmarks * n_dim)

    def _align_to_mean_shape(self, X):
        """Align specimens to the learned mean shape (shape mode).

        Parameters
        ----------
        X : ndarray, shape (n_specimens, n_landmarks, n_dim)

        Returns
        -------
        X_aligned : ndarray, shape (n_specimens, n_landmarks, n_dim)
        """
        results = Parallel(n_jobs=self.n_jobs)(
            delayed(self._align_single_shape)(self.mu_, x) for x in X
        )
        return np.array([x_aligned for _, x_aligned, _ in results])

    def _align_to_mean_size_and_shape(self, X):
        """Align specimens to the learned mean shape (size-and-shape mode).

        Parameters
        ----------
        X : ndarray, shape (n_specimens, n_landmarks, n_dim)

        Returns
        -------
        X_aligned : ndarray, shape (n_specimens, n_landmarks, n_dim)
        """
        X_ = self._center(X)
        results = Parallel(n_jobs=self.n_jobs)(
            delayed(self._align_single_size_and_shape)(x, self.mu_) for x in X_
        )
        return np.array([r[0] for r in results])

    @staticmethod
    def _align_single_shape(mu, x):
        return sp.spatial.procrustes(mu, x)

    @staticmethod
    def _align_single_size_and_shape(x, mu):
        R, _ = sp.linalg.orthogonal_procrustes(x, mu)
        x_rotated = x @ R
        disp = np.sum((x_rotated - mu) ** 2)
        return x_rotated, disp

    def _iterate_single_semilandmark(
        self, x, x_curve_geom, mesh, seed_faces, mu, Lk_inv, curves, surfaces
    ):
        """Rotate, slide, and reproject a single specimen for one iteration.

        Parameters
        ----------
        x : ndarray, shape (n_landmarks, n_dim)
            Current configuration.
        x_curve_geom : ndarray or None
            Original curve geometry (for curve reprojection), or None.
        mesh : tuple or None
            ``(vertices, faces, vertex_faces, face_adjacency)`` for the
            specimen's surface mesh, in the same frame as ``x``, or None for
            the mesh-free path.
        seed_faces : ndarray or None
            Face each surface semilandmark currently sits on (the seed for the
            topological tangent/reprojection engine), or None.
        mu : ndarray, shape (n_landmarks, n_dim)
            Current consensus.
        Lk_inv : ndarray or None
            Bending-energy matrix from ``mu`` (bending-energy criterion), or
            None for the Procrustes-distance criterion.
        curves : ndarray or None
            Curve topology matrix ``[before, slider, after]``.
        surfaces : ndarray or None
            Surface semilandmark indices.

        Returns
        -------
        x_slid : ndarray, shape (n_landmarks, n_dim)
            Slid, reprojected, centered, and scaled configuration.
        x_cg_rot : ndarray or None
            Transformed curve geometry for the next iteration.
        mesh_next : ndarray or None
            Transformed mesh vertices for the next iteration.  Only the
            vertices are carried, since the faces and their adjacency are
            topology and stay constant.
        disp : float
            Procrustes displacement to the consensus before sliding.
        new_seed_faces : ndarray or None
            Updated seed faces after reprojection, for the next iteration.
        """
        # Rotate to the consensus.
        R, _ = sp.linalg.orthogonal_procrustes(x, mu)
        x_rot = x @ R
        disp = np.sum((x_rot - mu) ** 2)

        x_cg_rot = x_curve_geom @ R if x_curve_geom is not None else None

        # Surface tangent planes (from the mesh when available, else from the
        # sparse landmark cloud) and, for the mesh path, a KD-tree reused for
        # both tangent estimation and reprojection.
        surface_planes = None
        V_rot = faces = face_adjacency = None
        new_seed_faces = seed_faces
        if surfaces is not None:
            if mesh is not None:
                V_rot = mesh[0] @ R
                faces = mesh[1]
                face_adjacency = mesh[3]
                # Tangent planes from a local PCA over the connected mesh patch
                # around each point (no cross-sheet Euclidean leakage), computed
                # at the point's current position so the estimate stays a
                # continuous function of position (needed for convergence).
                surface_planes = surface_tangent_planes_mesh_bfs(
                    x_rot[surfaces], seed_faces, V_rot, faces, face_adjacency
                )
            else:
                surface_planes = surface_tangent_planes_pointcloud(x_rot, surfaces)

        # Slide all semilandmarks at once.
        if self.sliding_criterion == "procrustes_distance":
            x_slid = self._slide_procrustes(x_rot, mu, curves, surfaces, surface_planes)
        else:
            x_slid = self._slide_bending_energy(
                x_rot, Lk_inv, curves, surfaces, surface_planes
            )

        # Reproject each slider onto its constraint manifold.
        if curves is not None:
            x_slid = self._reproject_onto_curves(x_slid, x_cg_rot, curves)
        if surfaces is not None and mesh is not None:
            x_slid[surfaces], new_seed_faces = nearest_points_on_mesh_bfs(
                x_slid[surfaces], V_rot, faces, seed_faces, face_adjacency
            )

        # Center and scale; the curve geometry and mesh follow the same
        # similarity transform.
        center = np.mean(x_slid, axis=0)
        cs = centroid_size(x_slid - center)
        x_slid = (x_slid - center) / cs
        if x_cg_rot is not None:
            x_cg_rot = (x_cg_rot - center) / cs
        mesh_next = None
        if V_rot is not None:
            mesh_next = (V_rot - center) / cs
        return x_slid, x_cg_rot, mesh_next, disp, new_seed_faces

    def _center(self, X):
        X_centered = np.array([x - np.mean(x, axis=0) for x in X])
        return X_centered

    def _compute_tangents(self, X, curves):
        """Compute tangent directions for curve semilandmarks.

        Parameters
        ----------
        X : ndarray, shape (n_landmarks, n_dim)
            Single configuration.
        curves : ndarray, shape (n_sliders, 3)
            Topology matrix [before, slider, after].

        Returns
        -------
        tangents : ndarray, shape (n_sliders, n_dim)
            Unit tangent vectors for each slider.
        """
        before_idx = curves[:, 0]
        after_idx = curves[:, 2]

        tangent_vectors = X[after_idx] - X[before_idx]
        norms = np.linalg.norm(tangent_vectors, axis=1, keepdims=True)
        norms = np.maximum(norms, _NORM_FLOOR)
        tangents = tangent_vectors / norms

        return tangents

    def _build_constraint_matrix(self, X, curves, surfaces, surface_planes):
        """Build the combined sliding-constraint matrix U.

        Each curve semilandmark contributes one column (its tangent
        direction); each surface semilandmark contributes two columns (the
        two tangent-plane directions ``v`` and ``w``).  Coordinates are
        stacked as ``[all x, all y, all z]``, matching ``X.T.ravel()``.

        Parameters
        ----------
        X : ndarray, shape (n_landmarks, n_dim)
            Current configuration.
        curves : ndarray or None
            Curve topology matrix ``[before, slider, after]``.
        surfaces : ndarray or None
            Surface semilandmark indices.
        surface_planes : ndarray or None, shape (n_surface, 2, n_dim)
            Tangent-plane bases ``(v, w)`` per surface semilandmark.

        Returns
        -------
        U : ndarray, shape (n_landmarks * n_dim, n_curve + 2 * n_surface)
            Combined constraint matrix.  Columns are ordered
            ``[curve tangents | surface v | surface w]``.
        """
        k = len(X)
        n_dim = X.shape[1]
        n_curve = 0 if curves is None else len(curves)
        n_surf = 0 if surfaces is None else len(surfaces)
        U = np.zeros((k * n_dim, n_curve + 2 * n_surf))

        if curves is not None:
            tangents = self._compute_tangents(X, curves)
            slider_idx = curves[:, 1]
            for j in range(n_curve):
                s = slider_idx[j]
                for d in range(n_dim):
                    U[d * k + s, j] = tangents[j, d]

        if surfaces is not None:
            base = n_curve
            for j in range(n_surf):
                s = surfaces[j]
                v = surface_planes[j, 0]
                w = surface_planes[j, 1]
                for d in range(n_dim):
                    U[d * k + s, base + j] = v[d]
                    U[d * k + s, base + n_surf + j] = w[d]

        return U

    def _slide_procrustes(self, X, reference, curves, surfaces, surface_planes):
        """Slide semilandmarks to minimize Procrustes distance to reference.

        Curve semilandmarks are moved along their tangent line (one degree
        of freedom); surface semilandmarks are moved within their tangent
        plane (two degrees of freedom).  Each slider is projected
        independently.

        Parameters
        ----------
        X : ndarray, shape (n_landmarks, n_dim)
            Single configuration to slide.
        reference : ndarray, shape (n_landmarks, n_dim)
            Reference configuration (usually mean shape).
        curves : ndarray or None, shape (n_sliders, 3)
            Curve topology matrix ``[before, slider, after]``.
        surfaces : ndarray or None, shape (n_surface,)
            Surface semilandmark indices.
        surface_planes : ndarray or None, shape (n_surface, 2, n_dim)
            Tangent-plane bases ``(v, w)`` per surface semilandmark.

        Returns
        -------
        X_slid : ndarray, shape (n_landmarks, n_dim)
            Configuration with sliders moved toward the reference.
        """
        X_slid = X.copy()

        if curves is not None:
            slider_idx = curves[:, 1]
            tangents = self._compute_tangents(X_slid, curves)
            displacements = reference[slider_idx] - X_slid[slider_idx]
            dot_products = np.sum(displacements * tangents, axis=1, keepdims=True)
            X_slid[slider_idx] += dot_products * tangents

        if surfaces is not None:
            v = surface_planes[:, 0]
            w = surface_planes[:, 1]
            displacements = reference[surfaces] - X_slid[surfaces]
            dv = np.sum(displacements * v, axis=1, keepdims=True)
            dw = np.sum(displacements * w, axis=1, keepdims=True)
            X_slid[surfaces] += dv * v + dw * w

        return X_slid

    def _slide_bending_energy(self, X, Lk_inv, curves, surfaces, surface_planes):
        """Slide semilandmarks to minimize TPS bending energy.

        Uses the closed-form weighted least squares solution from
        Bookstein (1997) / Gunz et al. (2005), Eq. 4:

        .. math:: T = -(U^T B_e U)^{-1} U^T B_e Y^0

        where :math:`B_e` is the block-diagonal bending-energy matrix (three
        copies of the ``k x k`` matrix ``Lk_inv`` built from the consensus),
        ``U`` encodes the sliding directions (one column per curve slider,
        two per surface semilandmark), and :math:`Y^0` are the current
        positions.  Curve and surface semilandmarks are solved together in a
        single system.

        Parameters
        ----------
        X : ndarray, shape (n_landmarks, n_dim)
            Single configuration to slide.
        Lk_inv : ndarray, shape (n_landmarks, n_landmarks)
            Bending-energy matrix from the consensus.
        curves : ndarray or None, shape (n_sliders, 3)
            Curve topology matrix ``[before, slider, after]``.
        surfaces : ndarray or None, shape (n_surface,)
            Surface semilandmark indices.
        surface_planes : ndarray or None, shape (n_surface, 2, n_dim)
            Tangent-plane bases ``(v, w)`` per surface semilandmark.

        Returns
        -------
        X_slid : ndarray, shape (n_landmarks, n_dim)
            Configuration with sliders moved to minimize bending energy.
        """
        k = len(X)
        n_dim = X.shape[1]

        Be = sp.linalg.block_diag(*[Lk_inv] * n_dim)
        U = self._build_constraint_matrix(X, curves, surfaces, surface_planes)

        UtBe = U.T @ Be
        A_mat = UtBe @ U
        Y0 = X.T.ravel()  # shape (k * n_dim,), stacked [all x, all y, all z]
        b_vec = UtBe @ Y0
        T, _, rank, _ = np.linalg.lstsq(A_mat, -b_vec, rcond=None)
        if rank < A_mat.shape[1]:
            warnings.warn(
                f"Rank-deficient sliding system: rank {rank} < {A_mat.shape[1]}. "
                f"Tangent directions may be degenerate (zero-length or collinear).",
                UserWarning,
                stacklevel=2,
            )

        Y = Y0 + U @ T
        return Y.reshape(n_dim, k).T

    def _reproject_onto_curves(self, X_slid, X_curve_geom, curves):
        """Re-project slid semilandmarks back onto the original curve geometry.

        After sliding, each semilandmark may have drifted off its original curve.
        For each slider with neighbors B (before) and A (after) and original
        position S_orig, this method projects the slid position onto the two
        piecewise-linear segments B-S_orig and S_orig-A, then selects the
        nearest projection (Gunz et al., 2005).

        Parameters
        ----------
        X_slid : ndarray, shape (n_landmarks, n_dim)
            Configuration after sliding.
        X_curve_geom : ndarray, shape (n_landmarks, n_dim)
            Original curve geometry.
        curves : ndarray, shape (n_sliders, 3)
            Topology matrix [before, slider, after].

        Returns
        -------
        X_out : ndarray, shape (n_landmarks, n_dim)
            Configuration with sliders re-projected onto the original curve.
        """
        X_out = X_slid.copy()
        for s_before, s_idx, s_after in curves:
            P = X_slid[s_idx]
            B = X_curve_geom[s_before]
            S_orig = X_curve_geom[s_idx]
            A = X_curve_geom[s_after]

            # Project P onto B-S_orig
            BS = S_orig - B
            denom_bs = np.dot(BS, BS)
            if denom_bs > _DEGENERATE_SEGMENT_TOL:
                t_bs = np.clip(np.dot(P - B, BS) / denom_bs, 0.0, 1.0)
                proj_bs = B + t_bs * BS
            else:
                proj_bs = B

            # Project P onto S_orig-A
            SA = A - S_orig
            denom_sa = np.dot(SA, SA)
            if denom_sa > _DEGENERATE_SEGMENT_TOL:
                t_sa = np.clip(np.dot(P - S_orig, SA) / denom_sa, 0.0, 1.0)
                proj_sa = S_orig + t_sa * SA
            else:
                proj_sa = S_orig

            # Nearest projection
            dist_bs = np.sum((P - proj_bs) ** 2)
            dist_sa = np.sum((P - proj_sa) ** 2)
            X_out[s_idx] = proj_bs if dist_bs <= dist_sa else proj_sa

        return X_out

    # @property
    # def _n_features_out(self):
    #     """Number of transformed output features."""
    #     return self.n_landmarks_ * self.n_dim_


class LandmarkImputer(TransformerMixin, BaseEstimator):
    """Impute missing landmarks.

    Placeholder; not implemented yet.
    """

    def __init__(self, missing_values=np.nan):
        self.missing_values = missing_values

    def transform(self, X):
        raise NotImplementedError("LandmarkImputer is not implemented yet.")


###########################################################
#
#   utility functions
#
###########################################################


def define_curve_sliders(indices):
    """Generate slider matrix from sequential landmark indices.

    Creates a topology matrix for curve semilandmarks where each row
    specifies [before_index, slider_index, after_index].
    The first and last indices are treated as fixed anchors and do not slide.

    Parameters
    ----------
    indices : array-like
        Sequential landmark indices along the curve.
        The first and last points are fixed anchors and do not slide.
        For closed curves, repeat the anchor index at both ends
        (e.g., ``[0, 1, 2, 3, 0]``).

    Returns
    -------
    slider_matrix : ndarray, shape (n_sliders, 3)
        Topology matrix where each row is [before, slider, after].
        n_sliders = len(indices) - 2.

    See Also
    --------
    GeneralizedProcrustesAnalysis : GPA with semilandmark support.
    combine_landmarks_and_curves : Convert TPS format to GPA format.
    """
    indices = np.asarray(indices)
    n = len(indices)

    if n < 3:
        raise ValueError(f"At least 3 points are required to define a curve, got {n}.")

    sliders = []
    for i in range(1, n - 1):
        before = indices[i - 1]
        slider = indices[i]
        after = indices[i + 1]
        sliders.append([before, slider, after])

    return np.array(sliders, dtype=np.intp)


def combine_landmarks_and_curves(
    landmarks,
    curves,
    curve_landmarks=None,
    anchor_first=False,
    anchor_last=False,
):
    """Combine TPS landmarks and curves into unified GPA format.

    Converts separate landmarks and curves into the combined format
    required by `GeneralizedProcrustesAnalysis`.
    When using `read_tps()`, extract landmarks and curves from the
    returned :class:`~ktch.io.TPSData` objects.  ``read_tps`` returns
    a single :class:`~ktch.io.TPSData` for one specimen or a list for
    multiple specimens::

        tps_data = read_tps(path)
        if not isinstance(tps_data, list):
            tps_data = [tps_data]
        landmarks = np.array([t.to_numpy() for t in tps_data])
        curves = [t.curves for t in tps_data]

    Parameters
    ----------
    landmarks : ndarray, shape (n_specimens, n_landmarks, n_dim)
        Fixed landmarks from TPS file.
    curves : list of list of ndarray
        Curve semilandmarks from TPS file.
        curves[specimen_idx][curve_idx] = ndarray (n_points, n_dim)
    curve_landmarks : list of tuple of (int, int), optional
        Landmark indices that anchor each curve endpoint.
        Each tuple ``(start_lm, end_lm)`` specifies the landmark
        indices (in the landmarks array) that the first and last
        semilandmarks of that curve connect to. When provided, all
        semilandmarks slide and the anchoring landmarks serve as
        the before/after neighbors for the curve endpoints.
    anchor_first : bool, default=False
        If True, first point of each curve is treated as a fixed anchor
        (does not slide). Ignored when ``curve_landmarks`` is provided.
    anchor_last : bool, default=False
        If True, last point of each curve is treated as a fixed anchor
        (does not slide). Ignored when ``curve_landmarks`` is provided.

    Returns
    -------
    combined : ndarray, shape (n_specimens, n_total_points, n_dim)
        All coordinates concatenated: landmarks followed by curve points.
    slider_matrix : ndarray, shape (n_sliders, 3)
        Topology matrix [before, slider, after] for GPA.
    curve_info : dict
        Information about the combined structure:
        - 'n_landmarks': number of original fixed landmarks
        - 'n_curve_points': total number of curve points added
        - 'curve_offsets': starting index of each curve in combined array
        - 'curve_lengths': number of points in each curve

    """
    landmarks = np.asarray(landmarks)
    n_specimens = len(landmarks)
    n_landmarks = landmarks.shape[1]

    # Validate curves structure
    if len(curves) != n_specimens:
        raise ValueError(
            f"Number of specimens in landmarks ({n_specimens}) and curves "
            f"({len(curves)}) must match."
        )

    # Validate number of curves and points
    n_curves = len(curves[0])
    curve_lengths = [len(c) for c in curves[0]]
    for i, specimen_curves in enumerate(curves):
        if len(specimen_curves) != n_curves:
            raise ValueError(
                f"Specimen {i} has {len(specimen_curves)} curves, "
                f"but specimen 0 has {n_curves}."
            )
        for j, curve in enumerate(specimen_curves):
            if len(curve) != curve_lengths[j]:
                raise ValueError(
                    f"Curve {j} in specimen {i} has {len(curve)} points, "
                    f"but specimen 0 has {curve_lengths[j]}."
                )

    if curve_landmarks is not None and len(curve_landmarks) != n_curves:
        raise ValueError(
            f"curve_landmarks has {len(curve_landmarks)} entries, "
            f"but there are {n_curves} curves."
        )

    # Build combined array and slider matrix
    slider_rows = []
    current_offset = n_landmarks

    curve_offsets = []
    for curve_idx, curve_len in enumerate(curve_lengths):
        curve_offsets.append(current_offset)

        if curve_landmarks is not None:
            # All semilandmarks slide; landmarks serve as anchors
            start_lm, end_lm = curve_landmarks[curve_idx]
            for i in range(curve_len):
                slider = current_offset + i
                if i == 0:
                    before = start_lm
                else:
                    before = current_offset + i - 1
                if i == curve_len - 1:
                    after = end_lm
                else:
                    after = current_offset + i + 1
                slider_rows.append([before, slider, after])
        else:
            # Use anchor_first / anchor_last to determine which points slide
            start_idx = 1 if anchor_first else 0
            end_idx = curve_len - 1 if anchor_last else curve_len

            for i in range(start_idx, end_idx):
                before = current_offset + i - 1
                slider = current_offset + i
                after = current_offset + i + 1

                if i == 0:
                    before = (
                        current_offset + curve_len - 1 if not anchor_first else before
                    )
                if i == curve_len - 1:
                    after = current_offset if not anchor_last else after

                slider_rows.append([before, slider, after])

        current_offset += curve_len

    # Combine landmarks and curve points for each specimen
    combined_list = []
    for spec_idx in range(n_specimens):
        spec_points = [landmarks[spec_idx]]
        for curve in curves[spec_idx]:
            spec_points.append(np.asarray(curve))
        combined_list.append(np.vstack(spec_points))

    combined = np.array(combined_list)
    slider_matrix = np.array(slider_rows, dtype=np.intp)

    total_curve_points = sum(curve_lengths)
    curve_info = {
        "n_landmarks": n_landmarks,
        "n_curve_points": total_curve_points,
        "curve_offsets": curve_offsets,
        "curve_lengths": curve_lengths,
    }

    return combined, slider_matrix, curve_info


def centroid_size(x):
    """Calculate the centroid size.

    Parameters
    ----------
    x : array-like, shape (n_landmarks, n_dim)
        Configuration, pre-shape, shape, etc.

    Returns
    -------
    centroid_size : float
        Centroid size of the input.
    """
    x = np.array(x)
    x_c = x - np.mean(x, axis=0)
    centroid_size = np.sqrt(np.trace(np.dot(x_c, x_c.T)))
    return centroid_size
