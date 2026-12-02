"""Tests for shared harmonic registration utilities."""

import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose

from ktch.harmonic._registration import (
    SampleRecord,
    first_order_polar_frame,
    moment_frame,
    moment_register,
    running_direction,
    validate_registration,
    warn_mixed_directions,
)


def _random_rotation(n_dim, rng):
    """Random proper rotation (det = +1)."""
    A = rng.standard_normal((n_dim, n_dim))
    Q, _ = np.linalg.qr(A)
    if np.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    return Q


def _points(mat, refine):
    """The modes as a point cloud: a sampler for ``sign_method="shape"``."""
    mat = np.asarray(mat, dtype=float)
    yield mat[:, 1:].T, np.ones(mat.shape[1] - 1)


def _spread(spread, n=400, seed=3):
    """Vectors whose second moment is exactly diagonal, ``n * spread**2``."""
    vectors = np.random.default_rng(seed).standard_normal((n, len(spread)))
    return np.linalg.qr(vectors)[0] * np.sqrt(n) * np.asarray(spread)


class TestMomentFrame:
    """Tests for the moment_frame principal-axis estimator."""

    def test_orthonormal_and_proper(self):
        rng = np.random.default_rng(1)
        vectors = rng.standard_normal((60, 3))
        Q, size, w, _ = moment_frame(vectors)

        assert_allclose(Q.T @ Q, np.eye(3), atol=1e-10)
        assert np.linalg.det(Q) == pytest.approx(1.0, abs=1e-10)
        # descending eigenvalues
        assert np.all(np.diff(w) <= 1e-9)
        # size = sqrt(trace(M)) = sqrt(sum of squared coefficients)
        assert size == pytest.approx(np.sqrt(np.sum(vectors**2)), rel=1e-10)

    def test_frame_is_proper_when_the_eigenvectors_are_not(self):
        # This seed yields a det=-1 (improper) eigenvector frame; the frame is
        # made proper by flipping the least-significant axis.
        rng = np.random.default_rng(2)
        vectors = rng.standard_normal((60, 3))
        Q, *_ = moment_frame(vectors)
        assert_allclose(Q.T @ Q, np.eye(3), atol=1e-10)
        assert np.linalg.det(Q) == pytest.approx(1.0, abs=1e-10)

    def test_a_mirror_image_stays_a_mirror_image(self):
        # The rotation is proper, so a shape and its mirror image do not
        # register to the same coefficients.
        rng = np.random.default_rng(2)
        mat = rng.standard_normal((3, 8))  # (n_dim=3, n_modes); col 0 = constant
        mirror = np.diag([-1.0, 1.0, 1.0])
        reg, _ = moment_register(mat.ravel(), 3, scale=True, sample_shape=_points)
        reg_m, _ = moment_register(
            (mirror @ mat).ravel(), 3, scale=True, sample_shape=_points
        )
        assert np.max(np.abs(reg - reg_m)) > 1e-3

    @pytest.mark.parametrize(
        "n_dim, expected",
        [(2, [[0.0, -1.0], [1.0, 0.0]]), (3, [[0, 0, 1], [1, 0, 0], [0, 1, 0]])],
    )
    def test_a_tie_makes_the_largest_components_positive(self, n_dim, expected):
        # Variance largest along y, then z, then x: no sign pattern's
        # rotation is nearer the identity, and stage 3 makes each axis's
        # largest component positive, the last giving way to a proper
        # rotation (in 2D, [e_y, e_x] is improper).
        vectors = _spread([2.0, 3.0] if n_dim == 2 else [1.0, 3.0, 2.0])
        Q, *_, choice = moment_frame(vectors, sign_method="codomain")
        assert choice.stage == "tie"
        assert_allclose(Q, np.asarray(expected, dtype=float), atol=1e-12)


class TestMomentRegisterInvariance:
    """Tests that moment_register is invariant to similarity transforms."""

    @pytest.mark.parametrize("n_dim", [2, 3])
    def test_translation_rotation_scale_invariance(self, n_dim):
        # The default ("auto", the shape) reads the shape along the principal
        # axes, which turns with the codomain.
        rng = np.random.default_rng(10 + n_dim)
        n_modes = 16
        mat = rng.standard_normal((n_dim, n_modes))
        flat1 = mat.ravel()

        R = _random_rotation(n_dim, rng)
        s = 2.5
        t = rng.standard_normal(n_dim)
        mat2 = s * (R @ mat)
        mat2[:, 0] = mat2[:, 0] + t  # translation enters the constant mode
        flat2 = mat2.ravel()

        r1, _ = moment_register(flat1, n_dim, scale=True, sample_shape=_points)
        r2, _ = moment_register(flat2, n_dim, scale=True, sample_shape=_points)
        assert_allclose(r1, r2, atol=1e-8)

    def test_translation_removed(self):
        n_dim, n_modes = 3, 9
        rng = np.random.default_rng(7)
        mat = rng.standard_normal((n_dim, n_modes))
        out, _ = moment_register(mat.ravel(), n_dim, scale=True, sample_shape=_points)
        # constant mode (column 0 of the reshaped output) is zeroed
        assert_allclose(out.reshape(n_dim, n_modes)[:, 0], 0.0, atol=1e-12)

    def test_scale_false_keeps_size(self):
        n_dim, n_modes = 3, 9
        rng = np.random.default_rng(8)
        mat = rng.standard_normal((n_dim, n_modes))
        flat = mat.ravel()
        with_scale, _ = moment_register(flat, n_dim, sample_shape=_points)
        without, _ = moment_register(flat, n_dim, scale=False, sample_shape=_points)
        # form space (scale=False) has larger norm than shape space
        assert np.linalg.norm(without) > np.linalg.norm(with_scale)

    def test_degenerate_size_raises_when_scaling(self):
        n_dim, n_modes = 3, 9
        flat = np.zeros(n_dim * n_modes)
        with pytest.raises(ValueError, match="near-zero centroid size"):
            moment_register(flat, n_dim, scale=True, sign_method="codomain")


class TestValidateRegistration:
    """Tests for the validate_registration argument checks."""

    _SMBR = {
        "first_order": {None, "semi_major_axis", "ellipse_area"},
        "moment": {None, "centroid_size"},
    }

    def test_none_ok(self):
        validate_registration(
            None,
            None,
            self._SMBR,
            n_dim=3,
            return_transform=False,
            allow_first_order=False,
        )

    def test_moment_2d_3d_ok(self):
        for n_dim in (2, 3):
            validate_registration(
                "moment",
                None,
                self._SMBR,
                n_dim=n_dim,
                return_transform=False,
                allow_first_order=False,
            )

    def test_unknown_method_raises(self):
        with pytest.raises(ValueError, match="registration must be one of"):
            validate_registration(
                "bogus",
                None,
                self._SMBR,
                n_dim=3,
                return_transform=False,
                allow_first_order=True,
            )

    def test_reserved_raises(self):
        with pytest.raises(NotImplementedError, match="reserved"):
            validate_registration(
                "landmark",
                None,
                self._SMBR,
                n_dim=3,
                return_transform=False,
                allow_first_order=True,
            )

    def test_first_order_not_allowed_raises(self):
        with pytest.raises(NotImplementedError, match="first_order"):
            validate_registration(
                "first_order",
                None,
                self._SMBR,
                n_dim=3,
                return_transform=False,
                allow_first_order=False,
            )

    @pytest.mark.parametrize("n_dim", [1, 4])
    def test_registration_requires_2d_3d(self, n_dim):
        with pytest.raises(ValueError, match="2D/3D"):
            validate_registration(
                "moment",
                None,
                self._SMBR,
                n_dim=n_dim,
                return_transform=False,
                allow_first_order=False,
            )

    def test_invalid_scale_method_raises(self):
        with pytest.raises(ValueError, match="not valid for"):
            validate_registration(
                "moment",
                "semi_major_axis",
                self._SMBR,
                n_dim=3,
                return_transform=False,
                allow_first_order=False,
            )

    def test_return_transform_with_none_raises(self):
        with pytest.raises(ValueError, match="return_transform requires"):
            validate_registration(
                None,
                None,
                self._SMBR,
                n_dim=3,
                return_transform=True,
                allow_first_order=False,
            )

    def test_return_transform_not_implemented(self):
        with pytest.raises(NotImplementedError, match="return_transform"):
            validate_registration(
                "moment",
                None,
                self._SMBR,
                n_dim=3,
                return_transform=True,
                allow_first_order=False,
            )


class TestFirstOrderPolarFrame:
    """The codomain rotation of align_parameter=False (polar factor of M1)."""

    @pytest.mark.parametrize("direction", [1, -1])
    def test_2d_registered_block_is_spd_times_direction(self, direction):
        rng = np.random.default_rng(3)
        m1 = rng.standard_normal((2, 2))
        if running_direction(m1) != direction:
            m1[:, 1] = -m1[:, 1]
        R, sigma = first_order_polar_frame(m1, size_tol=1e-12)
        assert_allclose(R @ R.T, np.eye(2), atol=1e-14)
        assert np.linalg.det(R) == pytest.approx(1.0)
        S = R @ m1 @ np.diag([1.0, direction])
        assert_allclose(S, S.T, atol=1e-14)
        assert np.all(np.linalg.eigvalsh(S) > 0)
        assert_allclose(sigma, np.linalg.svd(m1, compute_uv=False))

    def test_3d_columns_go_to_the_xy_plane(self):
        rng = np.random.default_rng(4)
        m1 = rng.standard_normal((3, 2))
        R, _ = first_order_polar_frame(m1, size_tol=1e-12)
        assert_allclose(R @ R.T, np.eye(3), atol=1e-14)
        assert np.linalg.det(R) == pytest.approx(1.0)
        registered = R @ m1
        assert_allclose(registered[2], 0.0, atol=1e-14)
        S = registered[:2]
        assert_allclose(S, S.T, atol=1e-14)
        assert np.all(np.linalg.eigvalsh(S) > 0)

    def test_sphere_registered_block_is_spd(self):
        rng = np.random.default_rng(5)
        m1 = rng.standard_normal((3, 3))
        if np.linalg.det(m1) < 0:
            m1[:, 0] = -m1[:, 0]
        R, sigma = first_order_polar_frame(m1, size_tol=1e-12)
        assert_allclose(R @ R.T, np.eye(3), atol=1e-14)
        assert np.linalg.det(R) == pytest.approx(1.0)
        S = R @ m1
        assert_allclose(S, S.T, atol=1e-14)
        assert np.all(np.linalg.eigvalsh(S) > 0)
        assert sigma.shape == (3,)

    def test_sphere_left_handed_raises(self):
        with pytest.raises(ValueError, match="left-handed"):
            first_order_polar_frame(np.diag([1.0, 0.8, -0.5]), size_tol=1e-12)

    def test_sphere_flat_raises(self):
        with pytest.raises(ValueError, match="flat"):
            first_order_polar_frame(np.diag([1.0, 0.8, 1e-13]), size_tol=1e-12)

    @pytest.mark.parametrize(
        "m1",
        [
            np.diag([2.0, 0.5]),
            np.diag([2.0, -0.5]),
            np.array([[1.0, 0.3], [0.3, 0.5], [0.0, 0.0]]),
            np.array([[2.0, 0.1, 0.0], [0.1, 1.0, 0.2], [0.0, 0.2, 0.5]]),
        ],
    )
    def test_registered_block_gives_the_identity(self, m1):
        # Idempotence: a block already in the frame is not rotated again.
        R, _ = first_order_polar_frame(m1, size_tol=1e-12)
        assert_allclose(R, np.eye(m1.shape[0]), atol=1e-15)

    @pytest.mark.parametrize("n_dim", [2, 3])
    def test_segment_raises(self, n_dim):
        m1 = np.zeros((n_dim, 2))
        m1[0] = [1.0, 0.5]  # both columns on one line: sigma_2 = 0
        with pytest.raises(ValueError, match="segment"):
            first_order_polar_frame(m1, size_tol=1e-12)

    def test_ratio_at_the_tolerance_raises_and_above_passes(self):
        with pytest.raises(ValueError, match="segment"):
            first_order_polar_frame(np.diag([1.0, 1e-12]), size_tol=1e-12)
        first_order_polar_frame(np.diag([1.0, 1e-11]), size_tol=1e-12)

    def test_near_zero_size_raises(self):
        with pytest.raises(ValueError, match="semi-major"):
            first_order_polar_frame(np.zeros((2, 2)), size_tol=1e-12)


class TestWarnMixedDirections:
    """One warning per call when 2D samples run in both directions."""

    def test_mixed_warns_once_with_counts(self):
        records = [SampleRecord(1), SampleRecord(-1), SampleRecord(1)]
        with pytest.warns(UserWarning, match="2 counter-clockwise, 1 clockwise") as w:
            warn_mixed_directions(
                records, setting="align_parameter=False", remedy="Orient them."
            )
        assert len(w) == 1
        assert "Orient them." in str(w[0].message)
        assert w[0].filename == __file__

    @pytest.mark.parametrize("directions", [[1, 1], [-1, -1], [0, 1], []])
    def test_one_direction_is_quiet(self, directions):
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            warn_mixed_directions(
                [SampleRecord(d) for d in directions],
                setting="align_parameter=False",
                remedy="",
            )
