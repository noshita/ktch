"""Tests for Disk Harmonic Analysis."""

import math
import warnings

import numpy as np
import pytest
from numpy.testing import (
    assert_allclose,
    assert_array_almost_equal,
    assert_array_equal,
)
from sklearn.utils.estimator_checks import parametrize_with_checks

from ktch.harmonic import DiskHarmonicAnalysis, DiskHarmonicRegistration
from ktch.harmonic._disk_harmonic_analysis import (
    _calc_eigenvalues,
    _complex_to_real_coef,
    _cvt_dha_coef_to_list,
    _disk_harm_basis_matrix,
    _first_order_frame,
    _real_to_complex_coef,
    disk_harm,
    xy2polar,
)
from ktch.harmonic._elliptic_fourier_analysis import rotation_matrix_2d
from ktch.harmonic.tests._helpers import as_descriptor_message, outcome

#
#   Eigenvalue table
#


class TestCalcEigenvalues:
    def test_shape(self):
        for n_max in (0, 1, 3, 5):
            table = _calc_eigenvalues(n_max)
            assert table.shape == (n_max + 1, n_max + 1)

    def test_origin_is_zero(self):
        table = _calc_eigenvalues(5)
        assert table[0, 0] == 0.0

    def test_lower_triangular(self):
        """Entries with m > n should be zero."""
        n_max = 5
        table = _calc_eigenvalues(n_max)
        for n in range(n_max + 1):
            for m in range(n + 1, n_max + 1):
                assert table[n, m] == 0.0

    def test_positive_valid_entries(self):
        """Valid entries (m <= n, except [0,0]) should be positive."""
        n_max = 5
        table = _calc_eigenvalues(n_max)
        for n in range(1, n_max + 1):
            for m in range(n + 1):
                assert table[n, m] > 0, f"table[{n},{m}] = {table[n, m]}"

    def test_column_monotonicity(self):
        """Within each column m, valid eigenvalues increase with n."""
        n_max = 5
        table = _calc_eigenvalues(n_max)
        for m in range(n_max + 1):
            valid = [table[n, m] for n in range(m, n_max + 1) if table[n, m] > 0]
            if len(valid) > 1:
                assert all(valid[i] < valid[i + 1] for i in range(len(valid) - 1)), (
                    f"column m={m}: {valid}"
                )


#
#   Coordinate conversion
#


class TestXy2Polar:
    def test_origin(self):
        rtheta = xy2polar(np.array([[0.0, 0.0]]))
        assert rtheta[0, 0] == pytest.approx(0.0)

    def test_unit_circle_boundary(self):
        rtheta = xy2polar(np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]]))
        assert_allclose(rtheta[:, 0], 1.0, atol=1e-14)

    def test_theta_range(self):
        """All theta values should be in [0, 2*pi]."""
        rng = np.random.default_rng(42)
        xy = rng.uniform(-1, 1, size=(100, 2))
        rtheta = xy2polar(xy)
        assert np.all(rtheta[:, 1] >= 0)
        assert np.all(rtheta[:, 1] <= 2 * np.pi + 1e-14)

    def test_centered_false(self):
        """centered=False shifts [0,1] to [-1,1]."""
        rtheta_c = xy2polar(np.array([[0.0, 0.0]]), centered=True)
        rtheta_u = xy2polar(np.array([[0.5, 0.5]]), centered=False)
        assert_allclose(rtheta_c, rtheta_u, atol=1e-14)

    def test_wrong_shape_raises(self):
        with pytest.raises(ValueError, match="must have shape"):
            xy2polar(np.array([1.0, 2.0]))


#
#   Basis orthonormality
#


class TestBasisOrthonormality:
    def _numerical_inner_product(self, B, r, dr, dtheta):
        """Compute Gram matrix via numerical integration on the unit disk.

        inner product: int_0^1 int_0^{2pi} f_i * f_j * r dr dtheta
        """
        # weight = r * dr * dtheta for each sample point
        w = r * dr * dtheta
        return B.T @ np.diag(w) @ B

    def test_orthonormality(self):
        n_max = 3
        n_r, n_theta = 150, 300
        r_1d = np.linspace(0, 1, n_r)
        theta_1d = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
        R, Theta = np.meshgrid(r_1d, theta_1d)
        r = R.ravel()
        theta = Theta.ravel()
        dr = r_1d[1] - r_1d[0]
        dtheta = theta_1d[1] - theta_1d[0]

        B = _disk_harm_basis_matrix(n_max, r, theta)
        gram = self._numerical_inner_product(B, r, dr, dtheta)

        n_coeffs = (n_max + 1) ** 2
        assert_allclose(gram, np.eye(n_coeffs), atol=0.02)


#
#   Coefficient list conversion
#


class TestCvtDhaCoefToList:
    def test_structure(self):
        n_max = 3
        n_coef = (n_max + 1) ** 2
        coef = np.arange(n_coef * 3, dtype=float).reshape(n_coef, 3)
        result = _cvt_dha_coef_to_list(coef)

        assert len(result) == n_max + 1
        for n in range(n_max + 1):
            assert result[n].shape == (2 * n + 1, 3)

    def test_values_preserved(self):
        n_max = 2
        n_coef = (n_max + 1) ** 2
        coef = np.arange(n_coef * 3, dtype=float).reshape(n_coef, 3)
        result = _cvt_dha_coef_to_list(coef)

        # n=0: index 0
        assert_array_almost_equal(result[0][0], coef[0])
        # n=1: indices 1,2,3
        assert_array_almost_equal(result[1], coef[1:4])
        # n=2: indices 4..8
        assert_array_almost_equal(result[2], coef[4:9])

    def test_non_perfect_square_raises(self):
        with pytest.raises(ValueError, match="not a perfect square"):
            _cvt_dha_coef_to_list(np.zeros((10, 3)))

    def test_1d_input(self):
        coef = np.array([1.0, 2.0, 3.0, 4.0])  # n_max=1
        result = _cvt_dha_coef_to_list(coef)
        assert len(result) == 2
        assert result[0].shape == (1,)
        assert result[1].shape == (3,)


#
#   Complex <-> Real conversion
#


class TestComplexRealConversion:
    def test_roundtrip_1d(self):
        """real -> complex -> real is identity."""
        n_max = 3
        n_coef = (n_max + 1) ** 2
        rng = np.random.default_rng(42)
        coef_real = rng.standard_normal(n_coef)

        coef_complex = _real_to_complex_coef(coef_real)
        coef_back = _complex_to_real_coef(coef_complex)
        assert_allclose(coef_back, coef_real, atol=1e-14)

    def test_roundtrip_2d(self):
        """real -> complex -> real is identity for (K, 3) arrays."""
        n_max = 2
        n_coef = (n_max + 1) ** 2
        rng = np.random.default_rng(7)
        coef_real = rng.standard_normal((n_coef, 3))

        coef_complex = _real_to_complex_coef(coef_real)
        coef_back = _complex_to_real_coef(coef_complex)
        assert_allclose(coef_back, coef_real, atol=1e-14)

    def test_conjugate_symmetry(self):
        """Complex coefficients satisfy c_{n,-m} = (-1)^m * conj(c_{n,m})."""
        n_max = 3
        n_coef = (n_max + 1) ** 2
        rng = np.random.default_rng(99)
        coef_real = rng.standard_normal(n_coef)
        coef_complex = _real_to_complex_coef(coef_real)

        for n in range(n_max + 1):
            for m in range(1, n + 1):
                idx_pos = n**2 + n + m
                idx_neg = n**2 + n - m
                expected = ((-1) ** m) * np.conj(coef_complex[idx_pos])
                assert_allclose(coef_complex[idx_neg], expected, atol=1e-14)

    def test_m0_is_real(self):
        """m=0 complex coefficients should be real."""
        n_max = 3
        rng = np.random.default_rng(11)
        coef_real = rng.standard_normal((n_max + 1) ** 2)
        coef_complex = _real_to_complex_coef(coef_real)

        for n in range(n_max + 1):
            idx = n**2 + n
            assert np.imag(coef_complex[idx]) == pytest.approx(0.0, abs=1e-15)

    def test_known_value(self):
        """Manual check: n=1, m=1, c = 2+3j."""
        # n_max=1, 4 coefficients: (0,0),(1,-1),(1,0),(1,1)
        coef_complex = np.array([1 + 0j, 0j, 0.5 + 0j, 2 + 3j])
        # Set (1,-1) via conjugate symmetry: (-1)^1 * conj(2+3j) = -(2-3j) = -2+3j
        coef_complex[1] = -2 + 3j

        coef_real = _complex_to_real_coef(coef_complex)

        # m=0: a = Re(c)
        assert coef_real[0] == pytest.approx(1.0)
        assert coef_real[2] == pytest.approx(0.5)
        # m=1: a = sqrt(2)*Re(c) = sqrt(2)*2
        assert coef_real[3] == pytest.approx(np.sqrt(2) * 2)
        # m=-1: a = -sqrt(2)*Im(c_{1,1}) = -sqrt(2)*3
        assert coef_real[1] == pytest.approx(-np.sqrt(2) * 3)


#
#   DiskHarmonicAnalysis class
#


def _generate_synthetic_surface(n_max, n_points, n_dim=3, seed=42):
    """Generate a synthetic surface with known real coefficients.

    Returns (vertices, r_theta, coef_true) where coef_true is the
    flat real coefficient vector of shape (n_dim*(n_max+1)^2,).
    """
    rng = np.random.default_rng(seed)
    n_coeffs = (n_max + 1) ** 2

    coef_matrix = rng.standard_normal((n_coeffs, n_dim))

    # Random points inside the unit disk
    r = np.sqrt(rng.uniform(0, 1, n_points))  # sqrt for uniform area
    theta = rng.uniform(0, 2 * np.pi, n_points)

    B = _disk_harm_basis_matrix(n_max, r, theta)
    vertices = B @ coef_matrix

    r_theta = np.column_stack([r, theta])
    coef_true = coef_matrix.T.ravel()

    return vertices, r_theta, coef_true


class TestDHAShape:
    def test_transform_shape(self):
        n_max = 3
        vertices, r_theta, _ = _generate_synthetic_surface(n_max, 200)

        dha = DiskHarmonicAnalysis(n_harmonics=n_max, n_jobs=1)
        transformed = dha.fit_transform([vertices], r_theta=[r_theta])

        assert transformed.shape == (1, 3 * (n_max + 1) ** 2)

    def test_multiple_samples(self):
        n_max = 2
        v1, rt1, _ = _generate_synthetic_surface(n_max, 100, seed=1)
        v2, rt2, _ = _generate_synthetic_surface(n_max, 150, seed=2)

        dha = DiskHarmonicAnalysis(n_harmonics=n_max, n_jobs=1)
        transformed = dha.fit_transform([v1, v2], r_theta=[rt1, rt2])

        assert transformed.shape == (2, 3 * (n_max + 1) ** 2)


class TestDHARoundTrip:
    def test_coefficient_recovery(self):
        """Transform synthetic surface and recover exact coefficients."""
        n_max = 3
        n_points = 500

        vertices, r_theta, coef_true = _generate_synthetic_surface(n_max, n_points)

        dha = DiskHarmonicAnalysis(n_harmonics=n_max, registration=None, n_jobs=1)
        transformed = dha.fit_transform([vertices], r_theta=[r_theta])

        assert_allclose(transformed[0], coef_true, atol=1e-8)

    def test_transform_inverse_roundtrip(self):
        """transform -> inverse_transform recovers the surface."""
        n_max = 3
        n_points = 500

        vertices, r_theta, _ = _generate_synthetic_surface(n_max, n_points)
        r_range = np.linspace(0, 1, 30)
        theta_range = np.linspace(0, 2 * np.pi, 60)

        dha = DiskHarmonicAnalysis(n_harmonics=n_max, n_jobs=1)
        transformed = dha.fit_transform([vertices], r_theta=[r_theta])

        reconstructed = dha.inverse_transform(
            transformed, r_range=r_range, theta_range=theta_range
        )

        assert reconstructed.shape == (1, len(theta_range), len(r_range), 3)

        # Verify by evaluating the known coefficients at the same grid
        r_grid, theta_grid = np.meshgrid(r_range, theta_range)
        B = _disk_harm_basis_matrix(n_max, r_grid.ravel(), theta_grid.ravel())
        n_coeffs = (n_max + 1) ** 2
        coef_matrix = transformed[0].reshape(3, n_coeffs).T
        expected_coords = (B @ coef_matrix).reshape(len(theta_range), len(r_range), 3)

        assert_allclose(reconstructed[0], expected_coords, atol=1e-10)


class TestDHAFeatureNames:
    def test_feature_names(self):
        n_max = 2
        dha = DiskHarmonicAnalysis(n_harmonics=n_max)
        names = dha.get_feature_names_out()
        n_terms = (n_max + 1) ** 2

        assert len(names) == 3 * n_terms
        assert names[0] == "cx_0_0"
        assert names[1] == "cx_1_-1"
        assert names[n_terms] == "cy_0_0"
        assert names[2 * n_terms] == "cz_0_0"

    def test_n_features_out(self):
        dha = DiskHarmonicAnalysis(n_harmonics=5)
        assert dha._n_features_out == 3 * 36


class TestDHAValidation:
    def test_r_theta_required(self):
        dha = DiskHarmonicAnalysis(n_harmonics=2)
        with pytest.raises(ValueError, match="r_theta is required"):
            dha.transform([np.zeros((10, 3))])

    def test_length_mismatch_raises(self):
        dha = DiskHarmonicAnalysis(n_harmonics=2, n_jobs=1)
        with pytest.raises(ValueError, match="same length"):
            dha.transform(
                [np.zeros((10, 3))],
                r_theta=[np.zeros((10, 2)), np.zeros((5, 2))],
            )

    def test_n_max_gt_n_harmonics_raises(self):
        dha = DiskHarmonicAnalysis(n_harmonics=3, n_dim=2)
        flat = np.zeros((1, 2 * (3 + 1) ** 2))
        with pytest.raises(ValueError, match="cannot exceed"):
            dha.inverse_transform(flat, n_max=4)

    def test_n_max_negative_raises(self):
        dha = DiskHarmonicAnalysis(n_harmonics=3, n_dim=2)
        flat = np.zeros((1, 2 * (3 + 1) ** 2))
        with pytest.raises(ValueError, match=">= 0"):
            dha.inverse_transform(flat, n_max=-1)

    def test_underdetermined_warns(self):
        n_max = 3
        n_coords = 5  # < (n_max+1)**2 = 16
        rng = np.random.default_rng(0)
        coords = rng.standard_normal((n_coords, 3))
        r_theta = np.column_stack(
            [np.linspace(0.1, 0.9, n_coords), np.linspace(0, 2 * np.pi, n_coords)]
        )

        dha = DiskHarmonicAnalysis(n_harmonics=n_max, n_jobs=1)
        with pytest.warns(UserWarning, match="Underdetermined system"):
            dha.fit_transform([coords], r_theta=[r_theta])


#
#   Edge cases
#


class TestDHANHarmonicsZero:
    """n_harmonics=0: only the constant term, 3 features total."""

    def test_shape(self):
        n_max = 0
        rng = np.random.default_rng(0)
        r = np.sqrt(rng.uniform(0, 1, 50))
        theta = rng.uniform(0, 2 * np.pi, 50)
        r_theta = np.column_stack([r, theta])

        B = _disk_harm_basis_matrix(0, r, theta)
        coef = rng.standard_normal((1, 3))
        vertices = B @ coef

        dha = DiskHarmonicAnalysis(n_harmonics=n_max, n_jobs=1)
        transformed = dha.fit_transform([vertices], r_theta=[r_theta])

        assert transformed.shape == (1, 3)

    def test_coefficient_recovery(self):
        n_max = 0
        rng = np.random.default_rng(0)
        r = np.sqrt(rng.uniform(0, 1, 50))
        theta = rng.uniform(0, 2 * np.pi, 50)
        r_theta = np.column_stack([r, theta])

        B = _disk_harm_basis_matrix(0, r, theta)
        coef = np.array([[1.0, 0.5, -0.2]])
        vertices = B @ coef

        dha = DiskHarmonicAnalysis(n_harmonics=n_max, n_jobs=1)
        transformed = dha.fit_transform([vertices], r_theta=[r_theta])

        assert_allclose(transformed[0], [1.0, 0.5, -0.2], atol=1e-10)

    def test_feature_names(self):
        dha = DiskHarmonicAnalysis(n_harmonics=0)
        names = dha.get_feature_names_out()
        assert list(names) == ["cx_0_0", "cy_0_0", "cz_0_0"]

    def test_inverse_transform(self):
        n_max = 0
        rng = np.random.default_rng(0)
        r = np.sqrt(rng.uniform(0, 1, 50))
        theta = rng.uniform(0, 2 * np.pi, 50)
        r_theta = np.column_stack([r, theta])

        B = _disk_harm_basis_matrix(0, r, theta)
        coef = np.array([[1.0, 0.5, -0.2]])
        vertices = B @ coef

        dha = DiskHarmonicAnalysis(n_harmonics=n_max, n_jobs=1)
        transformed = dha.fit_transform([vertices], r_theta=[r_theta])

        r_range = np.linspace(0, 1, 10)
        theta_range = np.linspace(0, 2 * np.pi, 20)
        recon = dha.inverse_transform(
            transformed, r_range=r_range, theta_range=theta_range
        )

        assert recon.shape == (1, len(theta_range), len(r_range), 3)
        # Constant surface: should be uniform across the grid
        for dim in range(3):
            surface = recon[0, :, :, dim]
            assert np.std(surface) < 1e-10


class TestDHANHarmonicsOne:
    """n_harmonics=1: 4 coefficients per axis, 12 total."""

    def test_shape(self):
        n_max = 1
        vertices, r_theta, _ = _generate_synthetic_surface(n_max, 50)

        dha = DiskHarmonicAnalysis(n_harmonics=n_max, n_jobs=1)
        transformed = dha.fit_transform([vertices], r_theta=[r_theta])

        assert transformed.shape == (1, 12)

    def test_round_trip(self):
        n_max = 1
        vertices, r_theta, coef_true = _generate_synthetic_surface(n_max, 100)

        dha = DiskHarmonicAnalysis(n_harmonics=n_max, registration=None, n_jobs=1)
        transformed = dha.fit_transform([vertices], r_theta=[r_theta])

        assert_allclose(transformed[0], coef_true, atol=1e-8)


#
#   Standalone disk_harm reconstruction
#


class TestDiskHarmReconstruction:
    def test_output_shape(self):
        n_max = 3
        n_coeffs = (n_max + 1) ** 2
        rng = np.random.default_rng(0)
        coef_matrix = rng.standard_normal((n_coeffs, 3))
        coef_list = _cvt_dha_coef_to_list(coef_matrix)

        r_range = np.linspace(0, 1, 50)
        theta_range = np.linspace(0, 2 * np.pi, 100)

        x, y, z = disk_harm(n_max, coef_list, r_range, theta_range)

        assert x.shape == (len(theta_range), len(r_range))
        assert y.shape == (len(theta_range), len(r_range))
        assert z.shape == (len(theta_range), len(r_range))

    def test_truncation(self):
        """Using smaller n_max for reconstruction works."""
        n_max_full = 5
        n_max_trunc = 2
        n_coeffs = (n_max_full + 1) ** 2
        rng = np.random.default_rng(0)
        coef_matrix = rng.standard_normal((n_coeffs, 3))
        coef_list = _cvt_dha_coef_to_list(coef_matrix)

        x, y, z = disk_harm(n_max_trunc, coef_list)

        assert x.shape[0] > 0
        assert np.all(np.isfinite(x))

    def test_default_grid(self):
        n_max = 2
        n_coeffs = (n_max + 1) ** 2
        rng = np.random.default_rng(0)
        coef_matrix = rng.standard_normal((n_coeffs, 3))
        coef_list = _cvt_dha_coef_to_list(coef_matrix)

        x, y, z = disk_harm(n_max, coef_list)

        assert x.shape == (180, 100)


class TestDHAInverseTransformDefaults:
    def test_default_grid(self):
        n_max = 2
        vertices, r_theta, _ = _generate_synthetic_surface(n_max, 100)

        dha = DiskHarmonicAnalysis(n_harmonics=n_max, n_jobs=1)
        transformed = dha.fit_transform([vertices], r_theta=[r_theta])

        result = dha.inverse_transform(transformed)
        assert result.shape == (1, 180, 100, 3)


class TestDHAInverseTransformBatch:
    """Batch reconstruction must agree with sample-by-sample reconstruction.

    ``inverse_transform`` builds one shared design matrix and reconstructs
    the whole batch with a single matrix product. The reshape and axis
    move that make this possible are the part that can silently mix
    samples or codomain axes, so each batched output is compared against
    the same sample reconstructed on its own.
    """

    @staticmethod
    def _coefficients(n_samples, n_harmonics, n_dim, seed=0):
        rng = np.random.default_rng(seed)
        return rng.standard_normal((n_samples, n_dim * (n_harmonics + 1) ** 2))

    def _assert_batch_matches_singles(self, dha, flat, **kwargs):
        batch = dha.inverse_transform(flat, **kwargs)
        singles = np.concatenate(
            [dha.inverse_transform(flat[i : i + 1], **kwargs) for i in range(len(flat))]
        )
        assert batch.shape == singles.shape
        assert_allclose(batch, singles, rtol=0, atol=1e-12)

    @pytest.mark.parametrize("n_dim", [2, 3])
    def test_batch_matches_singles(self, n_dim):
        r = np.linspace(0, 1, 14)
        th = np.linspace(0, 2 * np.pi, 21)
        dha = DiskHarmonicAnalysis(n_harmonics=4, n_dim=n_dim)
        flat = self._coefficients(4, 4, n_dim, seed=n_dim)
        self._assert_batch_matches_singles(dha, flat, r_range=r, theta_range=th)

    def test_batch_matches_singles_truncated(self):
        """Truncation to n_max < n_harmonics survives batching."""
        r = np.linspace(0, 1, 11)
        th = np.linspace(0, 2 * np.pi, 17)
        dha = DiskHarmonicAnalysis(n_harmonics=5, n_dim=3)
        flat = self._coefficients(3, 5, 3, seed=1)
        self._assert_batch_matches_singles(
            dha, flat, r_range=r, theta_range=th, n_max=2
        )

    def test_batch_grid_orientation(self):
        """Rows index theta and columns index r on a non-square grid."""
        r = np.linspace(0, 1, 13)
        th = np.linspace(0, 2 * np.pi, 23)
        dha = DiskHarmonicAnalysis(n_harmonics=3, n_dim=2)
        flat = self._coefficients(2, 3, 2, seed=2)
        recon = dha.inverse_transform(flat, r_range=r, theta_range=th)
        assert recon.shape == (2, len(th), len(r), 2)

        coef_matrix = flat[1].reshape(2, (3 + 1) ** 2).T
        expected = np.stack(
            disk_harm(3, _cvt_dha_coef_to_list(coef_matrix), r, th), axis=-1
        )
        assert_allclose(recon[1], expected, rtol=0, atol=1e-12)


#
#   2D mode (n_dim=2)
#


class TestDHA2DShape:
    def test_transform_shape(self):
        n_max = 3
        vertices, r_theta, _ = _generate_synthetic_surface(n_max, 200, n_dim=2)

        dha = DiskHarmonicAnalysis(n_harmonics=n_max, n_dim=2, n_jobs=1)
        transformed = dha.fit_transform([vertices], r_theta=[r_theta])

        assert transformed.shape == (1, 2 * (n_max + 1) ** 2)

    def test_multiple_samples(self):
        n_max = 2
        v1, rt1, _ = _generate_synthetic_surface(n_max, 100, n_dim=2, seed=1)
        v2, rt2, _ = _generate_synthetic_surface(n_max, 150, n_dim=2, seed=2)

        dha = DiskHarmonicAnalysis(n_harmonics=n_max, n_dim=2, n_jobs=1)
        transformed = dha.fit_transform([v1, v2], r_theta=[rt1, rt2])

        assert transformed.shape == (2, 2 * (n_max + 1) ** 2)


class TestDHA2DRoundTrip:
    def test_coefficient_recovery(self):
        n_max = 3
        vertices, r_theta, coef_true = _generate_synthetic_surface(n_max, 500, n_dim=2)

        dha = DiskHarmonicAnalysis(
            n_harmonics=n_max, n_dim=2, registration=None, n_jobs=1
        )
        transformed = dha.fit_transform([vertices], r_theta=[r_theta])

        assert_allclose(transformed[0], coef_true, atol=1e-8)

    def test_transform_inverse_roundtrip(self):
        n_max = 3
        vertices, r_theta, _ = _generate_synthetic_surface(n_max, 500, n_dim=2)
        r_range = np.linspace(0, 1, 30)
        theta_range = np.linspace(0, 2 * np.pi, 60)

        dha = DiskHarmonicAnalysis(n_harmonics=n_max, n_dim=2, n_jobs=1)
        transformed = dha.fit_transform([vertices], r_theta=[r_theta])

        reconstructed = dha.inverse_transform(
            transformed, r_range=r_range, theta_range=theta_range
        )

        assert reconstructed.shape == (1, len(theta_range), len(r_range), 2)

        # Verify against direct computation
        r_grid, theta_grid = np.meshgrid(r_range, theta_range)
        B = _disk_harm_basis_matrix(n_max, r_grid.ravel(), theta_grid.ravel())
        n_coeffs = (n_max + 1) ** 2
        coef_matrix = transformed[0].reshape(2, n_coeffs).T
        expected = (B @ coef_matrix).reshape(len(theta_range), len(r_range), 2)

        assert_allclose(reconstructed[0], expected, atol=1e-10)


class TestDHA2DFeatureNames:
    def test_feature_names(self):
        dha = DiskHarmonicAnalysis(n_harmonics=2, n_dim=2)
        names = dha.get_feature_names_out()
        n_terms = (2 + 1) ** 2

        assert len(names) == 2 * n_terms
        assert names[0] == "cx_0_0"
        assert names[n_terms] == "cy_0_0"

    def test_n_features_out(self):
        dha = DiskHarmonicAnalysis(n_harmonics=5, n_dim=2)
        assert dha._n_features_out == 2 * 36


class TestDHA2DEdgeCases:
    def test_n_harmonics_zero(self):
        """n_dim=2, n_harmonics=0: 2 features total."""
        rng = np.random.default_rng(0)
        r = np.sqrt(rng.uniform(0, 1, 50))
        theta = rng.uniform(0, 2 * np.pi, 50)
        r_theta = np.column_stack([r, theta])

        B = _disk_harm_basis_matrix(0, r, theta)
        coef = np.array([[1.0, -0.5]])
        vertices = B @ coef

        dha = DiskHarmonicAnalysis(n_harmonics=0, n_dim=2, n_jobs=1)
        transformed = dha.fit_transform([vertices], r_theta=[r_theta])

        assert transformed.shape == (1, 2)
        assert_allclose(transformed[0], [1.0, -0.5], atol=1e-10)

    def test_feature_names_zero(self):
        dha = DiskHarmonicAnalysis(n_harmonics=0, n_dim=2)
        assert list(dha.get_feature_names_out()) == ["cx_0_0", "cy_0_0"]

    def test_invalid_n_dim_raises(self):
        dha = DiskHarmonicAnalysis(n_harmonics=2, n_dim=0, n_jobs=1)
        with pytest.raises(ValueError, match="n_dim must be a positive integer"):
            dha.transform([np.zeros((10, 2))], r_theta=[np.zeros((10, 2))])


class TestDiskHarm2DReconstruction:
    def test_output_shape(self):
        n_max = 3
        n_coeffs = (n_max + 1) ** 2
        rng = np.random.default_rng(0)
        coef_matrix = rng.standard_normal((n_coeffs, 2))
        coef_list = _cvt_dha_coef_to_list(coef_matrix)

        r_range = np.linspace(0, 1, 50)
        theta_range = np.linspace(0, 2 * np.pi, 100)

        result = disk_harm(n_max, coef_list, r_range, theta_range)

        assert len(result) == 2
        assert result[0].shape == (len(theta_range), len(r_range))
        assert result[1].shape == (len(theta_range), len(r_range))

    def test_3d_unpack_still_works(self):
        """Backward compat: x, y, z = disk_harm(...) with 3D coefficients."""
        n_max = 2
        n_coeffs = (n_max + 1) ** 2
        rng = np.random.default_rng(0)
        coef_matrix = rng.standard_normal((n_coeffs, 3))
        coef_list = _cvt_dha_coef_to_list(coef_matrix)

        x, y, z = disk_harm(n_max, coef_list)

        assert x.shape == (180, 100)


class TestDHANDim:
    """Codomain generalization to dims other than 2/3 (incl. scalar field)."""

    def test_scalar_field_round_trip(self):
        """n_dim=1 (scalar field on the disk) recovers exact coefficients."""
        n_max = 4
        vertices, r_theta, coef_true = _generate_synthetic_surface(n_max, 500, n_dim=1)
        dha = DiskHarmonicAnalysis(n_harmonics=n_max, n_dim=1, n_jobs=1)
        transformed = dha.fit_transform([vertices], r_theta=[r_theta])

        assert transformed.shape == (1, (n_max + 1) ** 2)
        assert_allclose(transformed[0], coef_true, atol=1e-8)

    def test_4d_round_trip(self):
        n_max = 3
        vertices, r_theta, coef_true = _generate_synthetic_surface(n_max, 500, n_dim=4)
        dha = DiskHarmonicAnalysis(n_harmonics=n_max, n_dim=4, n_jobs=1)
        transformed = dha.fit_transform([vertices], r_theta=[r_theta])

        assert transformed.shape == (1, 4 * (n_max + 1) ** 2)
        assert_allclose(transformed[0], coef_true, atol=1e-8)

    def test_inverse_scalar_field_shape(self):
        n_max = 2
        vertices, r_theta, _ = _generate_synthetic_surface(n_max, 200, n_dim=1)
        dha = DiskHarmonicAnalysis(n_harmonics=n_max, n_dim=1, n_jobs=1)
        transformed = dha.fit_transform([vertices], r_theta=[r_theta])

        r_range = np.linspace(0, 1, 20)
        theta_range = np.linspace(0, 2 * np.pi, 30)
        rec = dha.inverse_transform(
            transformed, r_range=r_range, theta_range=theta_range
        )
        assert rec.shape == (1, len(theta_range), len(r_range), 1)

    def test_feature_names_scalar(self):
        dha = DiskHarmonicAnalysis(n_harmonics=1, n_dim=1)
        names = list(dha.get_feature_names_out())
        assert names == ["cx_0_0", "cx_1_-1", "cx_1_0", "cx_1_1"]

    def test_feature_names_4d(self):
        dha = DiskHarmonicAnalysis(n_harmonics=1, n_dim=4)
        names = list(dha.get_feature_names_out())
        assert len(names) == 4 * 4
        assert names[0] == "c0_0_0"
        assert names[4] == "c1_0_0"

    def test_n_features_out_4d(self):
        dha = DiskHarmonicAnalysis(n_harmonics=2, n_dim=4)
        assert dha._n_features_out == 4 * 9

    def test_data_dim_mismatch_raises(self):
        dha = DiskHarmonicAnalysis(n_harmonics=2, n_dim=3, n_jobs=1)
        with pytest.raises(ValueError, match="n_dim=3"):
            dha.transform([np.zeros((10, 2))], r_theta=[np.zeros((10, 2))])


class TestDHARegistration:
    """Tests for registration modes of DiskHarmonicAnalysis."""

    def test_default_is_auto(self):
        assert DiskHarmonicAnalysis().registration == "auto"

    def test_moment_shape(self):
        n_max = 3
        vertices, r_theta, _ = _generate_synthetic_surface(n_max, 400, n_dim=3, seed=3)
        dha = DiskHarmonicAnalysis(
            n_harmonics=n_max, n_dim=3, registration="moment", n_jobs=1
        )
        out = dha.fit_transform([vertices], r_theta=[r_theta])
        assert out.shape == (1, 3 * (n_max + 1) ** 2)

    def test_moment_invariance(self):
        n_max = 3
        vertices, r_theta, _ = _generate_synthetic_surface(n_max, 500, n_dim=3, seed=5)
        dha = DiskHarmonicAnalysis(
            n_harmonics=n_max, n_dim=3, registration="moment", n_jobs=1
        )
        c1 = dha.fit_transform([vertices], r_theta=[r_theta])

        rng = np.random.default_rng(6)
        A = rng.standard_normal((3, 3))
        R, _ = np.linalg.qr(A)
        if np.linalg.det(R) < 0:
            R[:, 0] = -R[:, 0]
        v2 = 1.4 * (vertices @ R.T) + np.array([1.0, 2.0, -1.0])
        c2 = dha.fit_transform([v2], r_theta=[r_theta])
        assert_allclose(c1, c2, atol=1e-7)

    def test_first_order_shape(self):
        n_max = 3
        vertices, r_theta, _ = _generate_synthetic_surface(n_max, 400, n_dim=3, seed=2)
        dha = DiskHarmonicAnalysis(
            n_harmonics=n_max, n_dim=3, registration="first_order", n_jobs=1
        )
        out = dha.fit_transform([vertices], r_theta=[r_theta])
        assert out.shape == (1, 3 * (n_max + 1) ** 2)
        # constant (n=0, m=0) mode is removed (translation-free)
        assert_allclose(out.reshape(3, -1)[:, 0], 0.0, atol=1e-10)

    def test_first_order_codomain_scale_translation_invariance(self):
        n_max = 3
        vertices, r_theta, _ = _generate_synthetic_surface(n_max, 600, n_dim=3, seed=4)
        dha = DiskHarmonicAnalysis(
            n_harmonics=n_max, n_dim=3, registration="first_order", n_jobs=1
        )
        c1 = dha.fit_transform([vertices], r_theta=[r_theta])

        rng = np.random.default_rng(11)
        A = rng.standard_normal((3, 3))
        R, _ = np.linalg.qr(A)
        if np.linalg.det(R) < 0:
            R[:, 0] = -R[:, 0]
        v2 = 1.6 * (vertices @ R.T) + np.array([2.0, -1.0, 0.5])
        c2 = dha.fit_transform([v2], r_theta=[r_theta])
        assert_allclose(c1, c2, atol=1e-6)

    def test_first_order_disk_rotation_invariance(self):
        # Rotating the disk parameterization (theta -> theta + alpha) and
        # re-fitting must give the same registered coefficients.
        n_max = 3
        vertices, r_theta, _ = _generate_synthetic_surface(n_max, 600, n_dim=3, seed=7)
        dha = DiskHarmonicAnalysis(
            n_harmonics=n_max, n_dim=3, registration="first_order", n_jobs=1
        )
        c1 = dha.fit_transform([vertices], r_theta=[r_theta])

        alpha = 0.9
        r_theta2 = r_theta.copy()
        r_theta2[:, 1] = r_theta[:, 1] + alpha
        c2 = dha.fit_transform([vertices], r_theta=[r_theta2])
        assert_allclose(c1, c2, atol=1e-6)

    def test_first_order_codomain_scale_translation_invariance_2d(self):
        n_max = 3
        vertices, r_theta, _ = _generate_synthetic_surface(n_max, 600, n_dim=2, seed=14)
        dha = DiskHarmonicAnalysis(
            n_harmonics=n_max, n_dim=2, registration="first_order", n_jobs=1
        )
        c1 = dha.fit_transform([vertices], r_theta=[r_theta])

        ang = 0.7
        R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
        v2 = 1.6 * (vertices @ R.T) + np.array([2.0, -1.0])
        c2 = dha.fit_transform([v2], r_theta=[r_theta])
        assert_allclose(c1, c2, atol=1e-6)

    @staticmethod
    def _h2(n_max, n_dim):
        """Signs of h2 (codomain -I with a half turn of the disk) per flat entry.

        h2 multiplies the mode of angular order m by (-1)**(|m| + 1); the m = 0
        modes change sign too.
        """
        signs = np.array(
            [(-1.0) ** (abs(m) + 1) for n in range(n_max + 1) for m in range(-n, n + 1)]
        )
        return np.tile(signs, n_dim)

    @staticmethod
    def _theta0(vertices, r_theta, n_max):
        """first_order's major-axis phase, from the unregistered first-order modes."""
        raw = DiskHarmonicAnalysis(
            n_harmonics=n_max, n_dim=2, registration=None, n_jobs=1
        ).fit_transform([vertices], r_theta=[r_theta])
        mat = np.asarray(raw)[0].reshape(2, (n_max + 1) ** 2)
        # (n, m) = (1, 1) is the cosine mode, (1, -1) the sine mode.
        return _first_order_frame(mat[:, 3], mat[:, 1])[1]

    @pytest.mark.parametrize("alpha", [0.9, 0.5, -0.4, 1.7, -2.5])
    def test_first_order_disk_rotation_flips_as_theta0_predicts(self, alpha):
        # first_order keeps the end of the major axis at the phase theta0 in
        # (-pi/2, pi/2]. Rotating the disk by alpha moves it to theta0 + alpha;
        # outside (-pi/2, pi/2] the other end is kept, and the result is
        # h2 . R(x) instead of R(x). The direction of the major axis is not
        # fixed by degree 1: this is the exact expectation, not a defect.
        n_max = 3
        vertices, r_theta, _ = _generate_synthetic_surface(n_max, 600, n_dim=2, seed=17)
        dha = DiskHarmonicAnalysis(
            n_harmonics=n_max, n_dim=2, registration="first_order", n_jobs=1
        )
        c1 = np.asarray(dha.fit_transform([vertices], r_theta=[r_theta]))

        theta0 = self._theta0(vertices, r_theta, n_max)
        assert -np.pi / 2 < theta0 <= np.pi / 2
        r_theta2 = r_theta.copy()
        r_theta2[:, 1] = r_theta[:, 1] + alpha
        c2 = np.asarray(dha.fit_transform([vertices], r_theta=[r_theta2]))

        flipped = not (-np.pi / 2 < theta0 + alpha <= np.pi / 2)
        expected = c1 * self._h2(n_max, 2) if flipped else c1
        assert_allclose(c2, expected, atol=1e-6)

    def test_first_order_half_turn_of_the_disk_gives_h2(self):
        # A disk rotation by pi always moves theta0 out of (-pi/2, pi/2].
        n_max = 3
        vertices, r_theta, _ = _generate_synthetic_surface(n_max, 600, n_dim=2, seed=17)
        dha = DiskHarmonicAnalysis(
            n_harmonics=n_max, n_dim=2, registration="first_order", n_jobs=1
        )
        c1 = np.asarray(dha.fit_transform([vertices], r_theta=[r_theta]))
        r_theta2 = r_theta.copy()
        r_theta2[:, 1] = r_theta[:, 1] + np.pi
        c2 = np.asarray(dha.fit_transform([vertices], r_theta=[r_theta2]))
        assert_allclose(c2, c1 * self._h2(n_max, 2), atol=1e-6)

    def test_first_order_requires_2d_3d(self):
        vertices, r_theta, _ = _generate_synthetic_surface(2, 200, n_dim=1, seed=1)
        dha = DiskHarmonicAnalysis(
            n_harmonics=2, n_dim=1, registration="first_order", n_jobs=1
        )
        with pytest.raises(ValueError, match="2D/3D"):
            dha.fit_transform([vertices], r_theta=[r_theta])

    def test_a_measure_of_another_basis_raises(self):
        dha = DiskHarmonicAnalysis(
            n_harmonics=2, registration="moment", scale_method="ellipsoid_volume"
        )
        with pytest.raises(ValueError, match="not valid for"):
            dha.transform([np.zeros((10, 3))], r_theta=[np.zeros((10, 2))])

    def test_return_transform_not_implemented(self):
        dha = DiskHarmonicAnalysis(n_harmonics=2, return_transform=True)
        with pytest.raises(NotImplementedError, match="return_transform"):
            dha.transform([np.zeros((10, 3))], r_theta=[np.zeros((10, 2))])

    @pytest.mark.parametrize("registration", ["first_order", "moment"])
    def test_reflect_not_implemented(self, registration):
        dha = DiskHarmonicAnalysis(
            n_harmonics=2, registration=registration, reflect=True
        )
        with pytest.raises(NotImplementedError, match="reflect"):
            dha.transform([np.zeros((10, 3))], r_theta=[np.zeros((10, 2))])


class TestDHAAlignParameterFalse:
    """first_order with align_parameter=False keeps the disk parameterization.

    The codomain is rotated by the polar factor of the unnormalized
    first-order block M1 = [a_1^1 | a_1^{-1}]; every mode gets the same
    rotation and scale, and the disk phase and direction are those of the
    input.
    """

    N_MAX = 3
    N_COEFFS = (N_MAX + 1) ** 2

    @staticmethod
    def _idx(n, m):
        return n * n + n + m

    @classmethod
    def _dha(cls, n_dim, registration="first_order", **kwargs):
        kwargs.setdefault("align_parameter", False)
        return DiskHarmonicAnalysis(
            n_harmonics=cls.N_MAX, n_dim=n_dim, registration=registration, **kwargs
        )

    @classmethod
    def _coef(cls, X, r_theta, n_dim, **kwargs):
        out = cls._dha(n_dim, **kwargs).fit_transform([X], r_theta=[r_theta])
        return np.asarray(out)[0].reshape(n_dim, cls.N_COEFFS)

    @classmethod
    def _raw(cls, X, r_theta, n_dim):
        return cls._coef(X, r_theta, n_dim, registration=None)

    @classmethod
    def _m1(cls, coef):
        return coef[:, [cls._idx(1, 1), cls._idx(1, -1)]]

    @classmethod
    def _counterclockwise(cls, X, r_theta):
        """``r_theta`` with theta reversed if the 2D disk runs clockwise."""
        if np.linalg.det(cls._m1(cls._raw(X, r_theta, 2))) > 0:
            return r_theta
        flipped = r_theta.copy()
        flipped[:, 1] = -r_theta[:, 1]
        return flipped

    @classmethod
    def _sine_signs(cls):
        """-1 on the sine modes (m < 0), +1 elsewhere: the action of theta -> -theta."""
        return np.array(
            [
                -1.0 if m < 0 else 1.0
                for n in range(cls.N_MAX + 1)
                for m in range(-n, n + 1)
            ]
        )

    @classmethod
    def _rotate_disk(cls, coef, alpha, P):
        """``P`` on the codomain, and the disk turned by ``alpha`` (theta -> theta + alpha).

        A mode of order m > 0 with block B = [cos | sin] becomes
        ``B R(-m alpha)``; the m = 0 modes do not change.
        """
        out = P @ coef
        for n in range(1, cls.N_MAX + 1):
            for m in range(1, n + 1):
                cols = [cls._idx(n, m), cls._idx(n, -m)]
                out[:, cols] = out[:, cols] @ rotation_matrix_2d(-m * alpha)
        return out

    @staticmethod
    def _about_z(alpha):
        P = np.eye(3)
        P[:2, :2] = rotation_matrix_2d(alpha)
        return P

    @pytest.mark.parametrize("n_dim", [2, 3])
    @pytest.mark.parametrize(
        "scale, scale_method", [(True, "semi_major_axis"), (True, None), (False, None)]
    )
    def test_every_mode_gets_one_rotation_and_scale(self, n_dim, scale, scale_method):
        X, r_theta, _ = _generate_synthetic_surface(self.N_MAX, 400, n_dim, seed=21)
        raw = self._raw(X, r_theta, n_dim)
        out = self._coef(X, r_theta, n_dim, scale=scale, scale_method=scale_method)
        sigma = np.linalg.svd(self._m1(raw), compute_uv=False)
        if not scale:
            s = 1.0
        elif scale_method == "semi_major_axis":
            s = sigma[0]
        else:  # the default, "ellipse_area"
            s = np.sqrt(np.pi * sigma[0] * sigma[1])
        A, B = raw[:, 1:], s * out[:, 1:]
        u, _, vt = np.linalg.svd(B @ A.T)
        R = u @ vt  # the rotation that best maps A to B
        assert np.linalg.det(R) == pytest.approx(1.0)
        assert_allclose(B, R @ A, atol=1e-10)
        assert_allclose(out[:, 0], 0.0)

    def test_first_order_block_is_symmetric_positive_definite_2d(self):
        X, r_theta, _ = _generate_synthetic_surface(self.N_MAX, 400, 2, seed=22)
        flipped = r_theta.copy()
        flipped[:, 1] = -r_theta[:, 1]
        for rt in (r_theta, flipped):
            direction = np.sign(np.linalg.det(self._m1(self._raw(X, rt, 2))))
            S = self._m1(self._coef(X, rt, 2)) @ np.diag([1.0, direction])
            assert_allclose(S, S.T, atol=1e-12)
            assert np.all(np.linalg.eigvalsh(S) > 0)

    def test_first_order_columns_go_to_the_xy_plane_3d(self):
        X, r_theta, _ = _generate_synthetic_surface(self.N_MAX, 400, 3, seed=23)
        m1 = self._m1(self._coef(X, r_theta, 3))
        assert_allclose(m1[2], 0.0, atol=1e-12)
        S = m1[:2]
        assert_allclose(S, S.T, atol=1e-12)
        assert np.all(np.linalg.eigvalsh(S) > 0)

    @pytest.mark.parametrize("n_dim", [2, 3])
    def test_invariant_to_rotation_translation_and_scale(self, n_dim):
        X, r_theta, _ = _generate_synthetic_surface(self.N_MAX, 400, n_dim, seed=24)
        rng = np.random.default_rng(25)
        Q, _ = np.linalg.qr(rng.standard_normal((n_dim, n_dim)))
        if np.linalg.det(Q) < 0:
            Q[:, 0] = -Q[:, 0]
        Y = 1.7 * X @ Q.T + rng.standard_normal(n_dim)
        assert_allclose(
            self._coef(Y, r_theta, n_dim), self._coef(X, r_theta, n_dim), atol=1e-10
        )

    @pytest.mark.parametrize("n_dim", [2, 3])
    def test_turning_the_disk_turns_the_output(self, n_dim):
        # The disk phase is kept: theta -> theta + alpha turns every mode of
        # order m by R(-m alpha), and the codomain by alpha (in 3D about z).
        X, r_theta, _ = _generate_synthetic_surface(self.N_MAX, 400, n_dim, seed=26)
        if n_dim == 2:
            r_theta = self._counterclockwise(X, r_theta)
        alpha = 0.7
        turned = r_theta.copy()
        turned[:, 1] = r_theta[:, 1] + alpha
        P = rotation_matrix_2d(alpha) if n_dim == 2 else self._about_z(alpha)
        out = self._coef(X, r_theta, n_dim)
        assert_allclose(
            self._coef(X, turned, n_dim),
            self._rotate_disk(out, alpha, P),
            atol=1e-10,
        )

    def test_reversed_disk_keeps_its_direction_2d(self):
        # theta -> -theta reverses the signs of the sine modes and nothing
        # else: the codomain rotation is the same.
        X, r_theta, _ = _generate_synthetic_surface(self.N_MAX, 400, 2, seed=27)
        flipped = r_theta.copy()
        flipped[:, 1] = -r_theta[:, 1]
        assert_allclose(
            self._coef(X, flipped, 2),
            self._coef(X, r_theta, 2) * self._sine_signs(),
            atol=1e-10,
        )

    def test_reversed_disk_turns_the_surface_over_3d(self):
        # In 3D the same reversal also turns the surface over: the codomain
        # rotation changes by diag(1, -1, -1).
        X, r_theta, _ = _generate_synthetic_surface(self.N_MAX, 400, 3, seed=28)
        flipped = r_theta.copy()
        flipped[:, 1] = -r_theta[:, 1]
        assert_allclose(
            self._coef(X, flipped, 3),
            np.diag([1.0, -1.0, -1.0])
            @ (self._coef(X, r_theta, 3) * self._sine_signs()),
            atol=1e-10,
        )

    @pytest.mark.parametrize("n_dim", [2, 3])
    def test_idempotent(self, n_dim):
        X, r_theta, _ = _generate_synthetic_surface(self.N_MAX, 400, n_dim, seed=29)
        out = self._coef(X, r_theta, n_dim)
        B = _disk_harm_basis_matrix(self.N_MAX, r_theta[:, 0], r_theta[:, 1])
        assert_allclose(self._coef(B @ out.T, r_theta, n_dim), out, atol=1e-12)

    @pytest.mark.parametrize("n_dim", [2, 3])
    def test_segment_raises(self, n_dim):
        coef = np.zeros((n_dim, self.N_COEFFS))
        coef[0, self._idx(1, 1)] = 1.0
        coef[0, self._idx(1, -1)] = 0.5  # both columns on the x axis
        _, r_theta, _ = _generate_synthetic_surface(self.N_MAX, 200, n_dim, seed=30)
        B = _disk_harm_basis_matrix(self.N_MAX, r_theta[:, 0], r_theta[:, 1])
        with pytest.raises(ValueError, match="segment"):
            self._dha(n_dim).fit_transform([B @ coef.T], r_theta=[r_theta])

    def _two_directions(self, n_dim, n_reversed):
        """Three samples of one shape, ``n_reversed`` of them with theta -> -theta.

        In 2D the others are counter-clockwise.
        """
        X, r_theta, _ = _generate_synthetic_surface(self.N_MAX, 300, n_dim, seed=31)
        if n_dim == 2:
            r_theta = self._counterclockwise(X, r_theta)
        flipped = r_theta.copy()
        flipped[:, 1] = -r_theta[:, 1]
        r_thetas = [flipped] * n_reversed + [r_theta] * (3 - n_reversed)
        return [X] * 3, r_thetas

    def test_mixed_directions_warn_once(self):
        X, r_thetas = self._two_directions(2, 1)
        with pytest.warns(
            UserWarning, match="2 counter-clockwise, 1 clockwise"
        ) as record:
            self._dha(2).transform(X, r_theta=r_thetas)
        assert len(record) == 1
        assert "theta -> -theta" in str(record[0].message)
        # The warning points at the caller, through fit_transform too.
        assert record[0].filename == __file__
        with pytest.warns(UserWarning, match="both directions") as record:
            self._dha(2).fit_transform(X, r_theta=r_thetas)
        assert record[0].filename == __file__

    @pytest.mark.parametrize(
        "n_dim, align_parameter, n_reversed",
        [(2, False, 3), (2, True, 1), (3, False, 1)],
    )
    def test_one_direction_aligned_or_3d_is_quiet(
        self, n_dim, align_parameter, n_reversed
    ):
        X, r_thetas = self._two_directions(n_dim, n_reversed)
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            self._dha(n_dim, align_parameter=align_parameter).transform(
                X, r_theta=r_thetas
            )


class TestDHAImageDistance:
    """DHA outputs compared by their images, independently of the parameterization.

    Two outputs that differ by a disk operation have different coefficients
    but the same image. The image of each output is sampled at the vertices
    of a disk mesh, and the distance is the larger of the two largest
    distances from the vertices of one image to the other image, over the size
    of the images. For a disk map that does not fold, the image of the disk
    is the region bounded by the image of the outer ring of the mesh (the
    union of the image triangles), which is what the distance is measured to.

    The distance comes from the chords of the outer ring: it shrinks as
    ``dtheta_n^2 phi_n (1 - phi_n)``, with ``dtheta_n = 2 pi / (6 n + 1)`` the
    spacing of the outer ring of mesh ``n`` and ``phi_n`` the share of that
    spacing by which the disk operation moves its nodes.
    """

    N_MAX = 3
    GOLDEN_ANGLE = math.pi * (3.0 - math.sqrt(5.0))
    LEVELS = (8, 16, 32)

    @classmethod
    def _mesh(cls, n_rings):
        """Rings r = k / n with 6k + 1 nodes, ring k turned by k golden angles.

        Only the identity maps the vertex set to itself: no other disk
        operation gives exactly zero.
        """
        r, theta = [0.0], [0.0]
        for k in range(1, n_rings + 1):
            m = 6 * k + 1
            r += [k / n_rings] * m
            theta += list(2 * np.pi * np.arange(m) / m + k * cls.GOLDEN_ANGLE)
        return np.array(r), np.mod(np.array(theta), 2 * np.pi)

    @classmethod
    def _image(cls, coef, n_rings, P):
        r, theta = cls._mesh(n_rings)
        vertices = _disk_harm_basis_matrix(cls.N_MAX, r, theta) @ coef.T @ P.T
        return vertices, vertices[-(6 * n_rings + 1) :]  # all, and the outer ring

    @staticmethod
    def _distance_to_region(points, polygon):
        """Distance from each point to the region bounded by ``polygon`` (0 inside)."""
        a, b = polygon, np.roll(polygon, -1, axis=0)
        ab = b - a
        ap = points[:, None, :] - a[None]
        t = np.clip(np.einsum("ijk,jk->ij", ap, ab) / np.sum(ab * ab, axis=1), 0, 1)
        to_edges = np.linalg.norm(ap - t[..., None] * ab[None], axis=2).min(axis=1)
        py = points[:, 1][:, None]
        crosses = (a[:, 1] > py) != (b[:, 1] > py)
        with np.errstate(divide="ignore", invalid="ignore"):
            x_cross = a[:, 0] + (py - a[:, 1]) * ab[:, 0] / ab[:, 1]
        inside = np.sum(crosses & (points[:, 0][:, None] < x_cross), axis=1) % 2 == 1
        return np.where(inside, 0.0, to_edges)

    @staticmethod
    def _area(polygon):
        x, y = polygon[:, 0], polygon[:, 1]
        return 0.5 * abs(x @ np.roll(y, -1) - y @ np.roll(x, -1))

    @classmethod
    def _image_distance(cls, coef_a, coef_b, n_rings, P=np.eye(2)):
        """The distance between the images of ``coef_a`` and ``P`` applied to ``coef_b``."""
        va, pa = cls._image(coef_a, n_rings, np.eye(2))
        vb, pb = cls._image(coef_b, n_rings, P)
        d = max(
            cls._distance_to_region(va, pb).max(), cls._distance_to_region(vb, pa).max()
        )
        return d / math.sqrt(0.5 * (cls._area(pa) + cls._area(pb)))

    @classmethod
    def _registered(cls):
        """align_parameter=False outputs of a disk map that does not fold.

        The map is an ellipse in the (1, +-1) modes with the other modes at
        0.005, small enough that det J > 0 on the open disk. Returns the output of the sample,
        of the disk turned by ``alpha`` and of the reversed disk, and
        ``alpha``.
        """
        n_coeffs = (cls.N_MAX + 1) ** 2
        coef = 0.005 * np.random.default_rng(0).standard_normal((2, n_coeffs))
        coef[:, 3] = [1.0, 0.0]  # (n, m) = (1, 1)
        coef[:, 1] = [0.0, 0.6]  # (1, -1)
        rng = np.random.default_rng(1)
        r = np.sqrt(rng.uniform(0, 1, 400))
        theta = rng.uniform(0, 2 * np.pi, 400)
        X = _disk_harm_basis_matrix(cls.N_MAX, r, theta) @ coef.T
        alpha = 0.7
        dha = DiskHarmonicAnalysis(
            n_harmonics=cls.N_MAX, n_dim=2, align_parameter=False
        )

        def out(th):
            rt = np.column_stack([r, th])
            return np.asarray(dha.fit_transform([X], r_theta=[rt]))[0].reshape(2, -1)

        return out(theta), out(theta + alpha), out(-theta), alpha

    @pytest.mark.parametrize("operation", ["rotation", "reversal"])
    def test_same_image_converges_as_h_squared(self, operation):
        out, turned, reversed_, alpha = self._registered()
        if operation == "rotation":
            # The codomain turns with the disk (TestDHAAlignParameterFalse).
            other, P = turned, rotation_matrix_2d(alpha)
        else:
            other, P = reversed_, np.eye(2)

        normalized = []
        for n in self.LEVELS:
            spacing = 2 * np.pi / (6 * n + 1)
            if operation == "rotation":
                phi = (alpha / spacing) % 1.0
            else:  # theta -> -theta moves the outer nodes by -2 n golden angles
                phi = (-2 * n * self.GOLDEN_ANGLE / spacing) % 1.0
            d = self._image_distance(other, out, n, P)
            assert d < 2e-3
            normalized.append(d / (spacing**2 * phi * (1 - phi)))
        assert max(normalized) / min(normalized) - 1 <= 0.01

    def test_different_images_are_far(self):
        # Without the codomain rotation, the turned disk's output is a
        # different image.
        out, turned, _, _ = self._registered()
        assert self._image_distance(turned, out, self.LEVELS[0]) > 0.1


#
#   sklearn Pipeline integration
#


def _surface_batch(n_max, n_samples, n_points=200, seed=0):
    """Batch of synthetic disk surfaces as ragged lists (X, r_theta)."""
    X = []
    r_theta = []
    for s in range(n_samples):
        vertices, rt, _ = _generate_synthetic_surface(n_max, n_points, seed=seed + s)
        X.append(vertices)
        r_theta.append(rt)
    return X, r_theta


def test_dha_pipeline_metadata_routing_r_theta():
    """Metadata routing of r_theta through Pipeline.

    With metadata routing enabled, parameters are passed by name (not
    step__param prefix). The routing system uses set_transform_request
    declarations to dispatch each parameter to the correct step.
    """
    import sklearn
    from sklearn.decomposition import PCA
    from sklearn.pipeline import Pipeline

    n_max = 3
    X, r_theta = _surface_batch(n_max, n_samples=6)

    with sklearn.config_context(enable_metadata_routing=True):
        dha = DiskHarmonicAnalysis(n_harmonics=n_max, n_jobs=1)
        dha.set_transform_request(r_theta=True)
        pipe = Pipeline([("dha", dha), ("pca", PCA(n_components=2))])

        result = pipe.fit_transform(X, r_theta=r_theta)
        assert result.shape == (6, 2)

        # Also test fit + transform separately
        pipe2 = Pipeline(
            [
                (
                    "dha",
                    DiskHarmonicAnalysis(
                        n_harmonics=n_max, n_jobs=1
                    ).set_transform_request(r_theta=True),
                ),
                ("pca", PCA(n_components=2)),
            ]
        )
        pipe2.fit(X, r_theta=r_theta)
        result2 = pipe2.transform(X, r_theta=r_theta)
        assert_array_almost_equal(result, result2)


def test_dha_pipeline_set_output_pandas():
    """Pipeline with set_output propagates DataFrames correctly."""
    import pandas as pd
    import sklearn
    from sklearn.decomposition import PCA
    from sklearn.pipeline import Pipeline

    n_max = 2
    X, r_theta = _surface_batch(n_max, n_samples=4, seed=10)

    with sklearn.config_context(enable_metadata_routing=True):
        pipe = Pipeline(
            [
                (
                    "dha",
                    DiskHarmonicAnalysis(
                        n_harmonics=n_max, n_jobs=1
                    ).set_transform_request(r_theta=True),
                ),
                ("pca", PCA(n_components=2)),
            ]
        )
        pipe.set_output(transform="pandas")
        result = pipe.fit_transform(X, r_theta=r_theta)
        assert isinstance(result, pd.DataFrame)
        assert result.shape == (4, 2)


class TestDHANegligibleFirstOrder:
    """The first-order modes are read as zero relative to the whole shape."""

    @pytest.mark.parametrize("align_parameter", [True, False])
    @pytest.mark.parametrize("n_dim", [2, 3])
    def test_the_reading_does_not_depend_on_the_units(self, n_dim, align_parameter):
        # An absolute 1e-12 rejected a shape of size 1e-13 that is no
        # different from one of size 1.
        rng = np.random.default_rng(1)
        r = np.sqrt(rng.uniform(0, 1, 400))
        theta = rng.uniform(0, 2 * np.pi, 400)
        coef = rng.standard_normal((n_dim, 25)) * 0.1
        coef[:, 0] = 0.0
        coef[0, 3] = 3.0
        coef[1, 1] = 1.7
        X = _disk_harm_basis_matrix(4, r, theta) @ coef.T
        dha = DiskHarmonicAnalysis(
            n_harmonics=4,
            n_dim=n_dim,
            registration="first_order",
            align_parameter=align_parameter,
        )
        ref = dha.fit_transform([X], r_theta=[np.c_[r, theta]])
        for factor in (1e-13, 1e8):
            out = dha.fit_transform([X * factor], r_theta=[np.c_[r, theta]])
            assert_allclose(out, ref, atol=1e-12)

    @pytest.mark.parametrize("align_parameter", [True, False])
    def test_vanishing_first_order_modes_raise(self, align_parameter):
        rng = np.random.default_rng(2)
        r = np.sqrt(rng.uniform(0, 1, 400))
        theta = rng.uniform(0, 2 * np.pi, 400)
        coef = rng.standard_normal((3, 25)) * 0.1
        coef[:, :4] = 0.0  # no constant and no first-order modes
        X = _disk_harm_basis_matrix(4, r, theta) @ coef.T
        dha = DiskHarmonicAnalysis(
            n_harmonics=4,
            n_dim=3,
            registration="first_order",
            align_parameter=align_parameter,
        )
        with pytest.raises(ValueError, match="Degenerate"):
            dha.fit_transform([X], r_theta=[np.c_[r, theta]])

    def test_the_error_names_the_sample(self):
        rng = np.random.default_rng(2)
        r = np.sqrt(rng.uniform(0, 1, 400))
        theta = rng.uniform(0, 2 * np.pi, 400)
        coef = rng.standard_normal((3, 25)) * 0.1
        regular = _disk_harm_basis_matrix(4, r, theta) @ coef.T
        coef[:, :4] = 0.0
        vanishing = _disk_harm_basis_matrix(4, r, theta) @ coef.T
        dha = DiskHarmonicAnalysis(n_harmonics=4, n_dim=3, registration="first_order")
        with pytest.raises(ValueError, match=r"^Sample 1: Degenerate"):
            dha.fit_transform([regular, vanishing], r_theta=[np.c_[r, theta]] * 2)


class TestDHASegmentFirstOrder:
    """A first-order ellipse that is a segment (b <= 1e-12 a)."""

    @staticmethod
    def _segment_surface(n_dim, seed):
        """A disk surface whose first-order ellipse is a segment."""
        rng = np.random.default_rng(seed)
        r = np.sqrt(rng.uniform(0, 1, 400))
        theta = rng.uniform(0, 2 * np.pi, 400)
        coef = rng.standard_normal((n_dim, 25)) * 0.3
        coef[:, 0] = 0.0
        coef[:, 3] = rng.standard_normal(n_dim)  # (1, 1)
        coef[:, 1] = 0.5 * coef[:, 3]  # (1, -1) on the same line
        return _disk_harm_basis_matrix(4, r, theta) @ coef.T, r, theta

    @pytest.mark.parametrize("n_dim", [2, 3])
    def test_a_segment_cannot_be_scaled_by_its_area(self, n_dim):
        X, r, theta = self._segment_surface(n_dim, seed=3)
        dha = DiskHarmonicAnalysis(
            n_harmonics=4, n_dim=n_dim, registration="first_order"
        )
        with pytest.raises(ValueError, match="its area is zero"):
            dha.fit_transform([X], r_theta=[np.c_[r, theta]])
        ok = DiskHarmonicAnalysis(
            n_harmonics=4,
            n_dim=n_dim,
            registration="first_order",
            scale_method="semi_major_axis",
        )
        assert np.all(np.isfinite(ok.fit_transform([X], r_theta=[np.c_[r, theta]])))

    def test_a_segment_keeps_the_disk_direction_in_3d(self):
        X, r, theta = self._segment_surface(3, seed=4)
        dha = DiskHarmonicAnalysis(
            n_harmonics=4, n_dim=3, registration="first_order", scale=False
        )
        out = dha.fit_transform([X], r_theta=[np.c_[r, theta]])[0].reshape(3, 25)
        rev = dha.fit_transform([X], r_theta=[np.c_[r, -theta]])[0].reshape(3, 25)
        negative_m = [n * n + n - m for n in range(1, 5) for m in range(1, n + 1)]
        expected = out.copy()
        expected[:, negative_m] *= -1
        assert_allclose(rev, expected, atol=1e-10)


#
#   Registration as a step of its own
#


class TestDHARegistrationStep:
    """``DiskHarmonicRegistration`` repeats the descriptor's registration."""

    N_MAX = 4

    def _surfaces(self, n_dim):
        samples = [
            _generate_synthetic_surface(self.N_MAX, 300, n_dim, seed=s)
            for s in (41, 42, 43)
        ]
        X = [x for x, _, _ in samples]
        r_theta = [rt for _, rt, _ in samples]
        # One parameterization is reversed: in 2D the samples then run in
        # both directions.
        r_theta[1] = r_theta[1] * np.array([1.0, -1.0])
        return X, r_theta

    def _compare(self, X, r_theta, method, kw):
        """Assert the split path equals the descriptor; return the descriptor's."""
        raw = DiskHarmonicAnalysis(
            n_harmonics=self.N_MAX, n_dim=kw["n_dim"], registration=None
        ).fit_transform(X, r_theta=r_theta)
        fused, fused_warnings = outcome(
            lambda: DiskHarmonicAnalysis(
                n_harmonics=self.N_MAX, registration=method, **kw
            ).fit_transform(X, r_theta=r_theta)
        )
        split, split_warnings = outcome(
            lambda: DiskHarmonicRegistration(method=method, **kw).fit_transform(raw)
        )
        if isinstance(fused, Exception):
            assert type(split) is type(fused)
            assert as_descriptor_message(str(split)) == str(fused)
        else:
            assert_array_equal(split, fused)
        assert split_warnings == fused_warnings
        return fused, fused_warnings

    @pytest.mark.parametrize("n_dim", [2, 3])
    @pytest.mark.parametrize("method", ["auto", None, "first_order", "moment"])
    @pytest.mark.parametrize("align_parameter", [True, False])
    @pytest.mark.parametrize("reversal", ["auto", "never", "align"])
    @pytest.mark.parametrize("sign_method", ["auto", "parameter", "codomain", "shape"])
    @pytest.mark.parametrize("scale_method", [None, "semi_major_axis"])
    def test_descriptor_is_descriptor_then_registration(
        self, n_dim, method, align_parameter, reversal, sign_method, scale_method
    ):
        X, r_theta = self._surfaces(n_dim)
        self._compare(
            X,
            r_theta,
            method,
            dict(
                n_dim=n_dim,
                align_parameter=align_parameter,
                reversal=reversal,
                sign_method=sign_method,
                scale_method=scale_method,
            ),
        )

    @pytest.mark.parametrize("n_dim", [2, 3])
    @pytest.mark.parametrize(
        "method, settings",
        [
            ("first_order", {"scale": False}),
            ("first_order", {"scale_method": "ellipse_area"}),
            ("moment", {"scale": False}),
            ("moment", {"scale_method": "centroid_size"}),
            ("first_order", {"sign_method": "shape", "sign_axes": (1, 0)}),
            ("moment", {"sign_axes": (1, 0)}),
            ("first_order", {"flip": "half turn"}),
            ("first_order", {"flip": "half turn", "reversal": "align"}),
            ("moment", {"flip": "half turn"}),
        ],
    )
    def test_settings_outside_the_grid(self, n_dim, method, settings):
        if settings.get("flip") == "half turn":
            settings = {**settings, "flip": (-1.0, -1.0, 1.0)[:n_dim]}
        X, r_theta = self._surfaces(n_dim)
        fused, _ = self._compare(X, r_theta, method, {"n_dim": n_dim, **settings})
        assert not isinstance(fused, Exception)

    @pytest.mark.parametrize("n_dim", [2, 3])
    @pytest.mark.parametrize("method", ["first_order", "moment"])
    def test_tie_warnings(self, n_dim, method):
        # Only the n <= 1 modes: the half turn maps each surface onto itself,
        # and its skewness cannot choose the end of an axis.
        rng = np.random.default_rng(44)
        X, r_theta = [], []
        for _ in range(3):
            coef = np.zeros(((self.N_MAX + 1) ** 2, n_dim))
            coef[1] = rng.standard_normal(n_dim)
            coef[3] = rng.standard_normal(n_dim)
            r = np.sqrt(rng.uniform(0, 1, 300))
            theta = rng.uniform(0, 2 * np.pi, 300)
            X.append(_disk_harm_basis_matrix(self.N_MAX, r, theta) @ coef)
            r_theta.append(np.column_stack([r, theta]))
        _, fused_warnings = self._compare(
            X, r_theta, method, {"n_dim": n_dim, "sign_method": "shape"}
        )
        assert fused_warnings

    @pytest.mark.parametrize("n_dim", [2, 3])
    def test_a_sample_error_names_the_same_sample(self, n_dim):
        X, r_theta = self._surfaces(n_dim)
        r, theta = r_theta[2].T
        coef = np.random.default_rng(45).standard_normal(((self.N_MAX + 1) ** 2, n_dim))
        coef[:4] = 0.0  # no first-order modes
        X[2] = _disk_harm_basis_matrix(self.N_MAX, r, theta) @ coef
        fused, _ = self._compare(X, r_theta, "first_order", {"n_dim": n_dim})
        assert isinstance(fused, ValueError)
        assert str(fused).startswith("Sample 2: ")

    @pytest.mark.parametrize("n_dim", [2, 3])
    @pytest.mark.parametrize("method", ["first_order", "moment"])
    def test_idempotent(self, n_dim, method):
        X, r_theta = self._surfaces(n_dim)
        raw = DiskHarmonicAnalysis(
            n_harmonics=self.N_MAX, n_dim=n_dim, registration=None
        ).fit_transform(X, r_theta=r_theta)
        reg = DiskHarmonicRegistration(n_dim=n_dim, method=method)
        once = reg.fit_transform(raw)
        assert_allclose(reg.fit_transform(once), once, atol=1e-12)

    def test_infers_n_harmonics_from_the_width(self):
        reg = DiskHarmonicRegistration(n_dim=3).fit(np.ones((2, 3 * 25)))
        assert reg._l_max == 4
        assert reg._resolved_method == "first_order"
        # "auto" leaves the input as it is without the n=1 modes or a 2D/3D
        # codomain.
        assert (
            DiskHarmonicRegistration(n_dim=3).fit(np.ones((2, 3)))._resolved_method
            is None
        )
        assert (
            DiskHarmonicRegistration(n_dim=1).fit(np.ones((2, 25)))._resolved_method
            is None
        )
        with pytest.raises(ValueError, match="perfect square"):
            DiskHarmonicRegistration(n_dim=3).fit(np.ones((2, 3 * 24)))


class TestDHARegistrationInverse:
    """The registration step maps registered coefficients to themselves."""

    @staticmethod
    def _raw():
        return np.random.default_rng(0).standard_normal((6, 3 * (3 + 1) ** 2))

    def test_inverse_transform_returns_the_input(self):
        raw = self._raw()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            reg = DiskHarmonicRegistration().fit(raw)
            registered = reg.transform(raw)
        assert_array_equal(reg.inverse_transform(registered), registered)

    def test_another_width_raises(self):
        reg = DiskHarmonicRegistration(method=None).fit(self._raw())
        with pytest.raises(ValueError, match="features"):
            reg.inverse_transform(np.zeros((2, 27)))


# DiskHarmonicRegistration requires n_features == n_dim * (n_harmonics + 1)**2.
# sklearn checks use test data whose width violates this domain constraint,
# so we xfail those checks.
_WIDTH_REASON = (
    "sklearn test data has n_features not equal to n_dim * (n_harmonics + 1)**2"
)
_EXPECTED_FAILURES = {
    name: _WIDTH_REASON
    for name in (
        "check_dtype_object",
        "check_estimators_dtypes",
        "check_estimators_fit_returns_self",
        "check_estimators_overwrite_params",
        "check_fit2d_1feature",
        "check_fit2d_1sample",
        "check_fit_check_is_fitted",
        "check_fit_idempotent",
        "check_n_features_in",
        "check_n_features_in_after_fitting",
        "check_positive_only_tag_during_fit",
        "check_readonly_memmap_input",
    )
}


@parametrize_with_checks(
    [DiskHarmonicRegistration()],
    expected_failed_checks=lambda estimator: _EXPECTED_FAILURES,
)
def test_sklearn_estimator_checks(estimator, check):
    check(estimator)
