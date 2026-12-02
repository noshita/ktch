"""Tests for ``reversal``: whether first_order may reverse the parameterization."""

import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose

from ktch.datasets import load_outline_mosquito_wings
from ktch.harmonic import (
    DiskHarmonicAnalysis,
    EllipticFourierAnalysis,
    SphericalHarmonicAnalysis,
    SphericalHarmonicRegistration,
    canonical_form_report,
)
from ktch.harmonic._disk_harmonic_analysis import (
    _dha_shape_chunks,
    _disk_harm_basis_matrix,
)
from ktch.harmonic._elliptic_fourier_analysis import _efa_shape_chunks
from ktch.harmonic._spherical_harmonic_analysis import _real_sph_harm_basis_matrix

N_HARMONICS = 6
N_MODES = 3


def _wings(n=6):
    # Closed point lists, every other one traced clockwise.
    coords = load_outline_mosquito_wings().coords
    out = []
    for i in range(n):
        x = np.vstack([coords[i], coords[i][:1]]).astype(float)
        out.append(x[::-1] if i % 2 else x)
    return out


def _curves_3d(n=4, seed=0):
    rng = np.random.default_rng(seed)
    t = np.linspace(2 * np.pi / 240, 2 * np.pi, 240)
    k = np.arange(1, 6)
    curves = []
    for _ in range(n):
        c = rng.standard_normal((3, 2, 5))
        c[:, :, 0] *= 3
        X = (c[:, 0] @ np.cos(np.outer(k, t)) + c[:, 1] @ np.sin(np.outer(k, t))).T
        curves.append(np.vstack([X, X[:1]]))
    return curves


def _disks(n_dim, n=4, seed=0):
    rng = np.random.default_rng(seed)
    n_coeffs = (N_MODES + 1) ** 2
    X, r_theta = [], []
    for _ in range(n):
        r = np.sqrt(rng.uniform(0, 1, 300))
        theta = rng.uniform(0, 2 * np.pi, 300)
        X.append(
            _disk_harm_basis_matrix(N_MODES, r, theta)
            @ rng.standard_normal((n_coeffs, n_dim))
        )
        r_theta.append(np.column_stack([r, theta]))
    return X, r_theta


def _turned_over(family, inputs):
    """The same shapes with the parameterization reversed."""
    if family == "efa":
        return [x[::-1] for x in inputs]
    X, r_theta = inputs
    return X, [np.column_stack([rt[:, 0], -rt[:, 1]]) for rt in r_theta]


def _inputs(family, n_dim):
    if family == "efa":
        return _wings() if n_dim == 2 else _curves_3d()
    return _disks(n_dim)


def _estimator(family, n_dim, **kwargs):
    if family == "efa":
        return EllipticFourierAnalysis(n_harmonics=N_HARMONICS, n_dim=n_dim, **kwargs)
    return DiskHarmonicAnalysis(n_harmonics=N_MODES, n_dim=n_dim, **kwargs)


def _run(family, inputs, est):
    if family == "efa":
        return est.fit_transform(inputs)
    X, r_theta = inputs
    return est.fit_transform(X, r_theta=r_theta)


def _sines(family, n_dim):
    """A boolean mask of the sine coefficients in the flat layout."""
    if family == "efa":
        mask = np.zeros((n_dim, 2, N_HARMONICS + 1), dtype=bool)
        mask[:, 1, 1:] = True
    else:
        mask = np.zeros((n_dim, (N_MODES + 1) ** 2), dtype=bool)
        for n in range(1, N_MODES + 1):
            for m in range(1, n + 1):
                mask[:, n * n + n - m] = True
    return mask.ravel()


def _harmonics(family, n_dim):
    """A boolean mask of the coefficients other than the constant ones.

    EFA keeps its offsets as computed; they are weighted means that depend on
    how the point list is traced, which registration does not touch.
    """
    if family == "efa":
        mask = np.ones((n_dim, 2, N_HARMONICS + 1), dtype=bool)
        mask[:, :, 0] = False
        return mask.ravel()
    return np.ones(n_dim * (N_MODES + 1) ** 2, dtype=bool)


def _gamma(family, row, n_dim):
    """The skewness of a registered shape along each axis, over its measure."""
    chunks = _efa_shape_chunks if family == "efa" else _dha_shape_chunks
    points, weights = zip(*chunks(row.reshape(n_dim, -1), 16))
    points, weights = np.concatenate(points), np.concatenate(weights)
    w = weights / weights.sum()
    centered = points - w @ points
    return (w @ centered**3) / (w @ centered**2) ** 1.5


FAMILIES = ["efa", "dha"]
SIGN_METHODS = ["parameter", "codomain", "shape"]


class TestTwoDimensions:
    @pytest.mark.parametrize("family", FAMILIES)
    def test_auto_and_align_reverse_a_clockwise_input(self, family):
        inputs = _inputs(family, 2)
        auto = _run(family, inputs, _estimator(family, 2))
        align = _run(family, inputs, _estimator(family, 2, reversal="align"))
        np.testing.assert_array_equal(align, auto)
        report = canonical_form_report(_estimator(family, 2), auto)
        assert report.direction.tolist() == [1] * len(auto)

    @pytest.mark.parametrize("family", FAMILIES)
    def test_never_keeps_a_clockwise_input(self, family):
        # Reversal changes the signs of the sine coefficients only; "never"
        # leaves them, and the canonical-form check reads the output as
        # canonical with its direction.
        inputs = _inputs(family, 2)
        auto = _run(family, inputs, _estimator(family, 2))
        est = _estimator(family, 2, reversal="never")
        with pytest.warns(UserWarning, match="both directions"):
            never = _run(family, inputs, est)
        report = canonical_form_report(est, never)
        assert report.label.tolist() == ["canonical"] * len(never)
        clockwise = report.direction < 0
        assert clockwise.any() and not clockwise.all()
        sines = _sines(family, 2)
        expected = auto.copy()
        expected[np.ix_(clockwise, sines)] *= -1
        assert_allclose(never, expected, atol=1e-12)

    @pytest.mark.parametrize("family", FAMILIES)
    def test_auto_does_not_warn_with_align_parameter(self, family):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _run(family, _inputs(family, 2), _estimator(family, 2))

    @pytest.mark.filterwarnings("ignore:The samples run in both directions")
    @pytest.mark.parametrize("family", FAMILIES)
    def test_never_is_auto_with_align_parameter_false(self, family):
        inputs = _inputs(family, 2)
        auto = _run(family, inputs, _estimator(family, 2, align_parameter=False))
        never = _run(
            family,
            inputs,
            _estimator(family, 2, align_parameter=False, reversal="never"),
        )
        np.testing.assert_array_equal(never, auto)


class TestThreeDimensions:
    @pytest.mark.parametrize("family", FAMILIES)
    @pytest.mark.parametrize("sign_method", SIGN_METHODS)
    def test_auto_is_never(self, family, sign_method):
        inputs = _inputs(family, 3)
        auto = _run(family, inputs, _estimator(family, 3, sign_method=sign_method))
        never = _run(
            family,
            inputs,
            _estimator(family, 3, sign_method=sign_method, reversal="never"),
        )
        np.testing.assert_array_equal(never, auto)

    @pytest.mark.parametrize("family", FAMILIES)
    def test_align_with_parameter_keeps_the_input_side(self, family):
        inputs = _inputs(family, 3)
        never = _run(family, inputs, _estimator(family, 3, sign_method="parameter"))
        align = _run(
            family,
            inputs,
            _estimator(family, 3, sign_method="parameter", reversal="align"),
        )
        np.testing.assert_array_equal(align, never)

    @pytest.mark.parametrize("family", FAMILIES)
    @pytest.mark.parametrize("sign_method", ["codomain", "shape"])
    def test_align_turns_the_shape_over_to_decide_the_side(self, family, sign_method):
        # With the two candidates that turn the shape over, the input's side
        # no longer matters; without them, it does.
        inputs = _inputs(family, 3)
        turned = _turned_over(family, inputs)
        align = _estimator(family, 3, sign_method=sign_method, reversal="align")
        never = _estimator(family, 3, sign_method=sign_method)
        harmonics = _harmonics(family, 3)
        out = _run(family, inputs, align)
        assert_allclose(
            _run(family, turned, align)[:, harmonics], out[:, harmonics], atol=1e-9
        )
        kept = _run(family, inputs, never)
        assert np.abs(_run(family, turned, never) - kept)[:, harmonics].max() > 1e-3
        report = canonical_form_report(align, out)
        assert report.label.tolist() == ["canonical"] * len(out)

    @pytest.mark.parametrize("family", FAMILIES)
    def test_align_lets_sign_axes_name_the_normal(self, family):
        # Without reversal no candidate changes the sign of the normal axis.
        inputs = _inputs(family, 3)
        kept = _estimator(family, 3, sign_method="shape", sign_axes=(2,))
        with pytest.raises(ValueError, match="axis 2"):
            _run(family, inputs, kept)
        est = _estimator(
            family, 3, sign_method="shape", sign_axes=(2,), reversal="align"
        )
        out = _run(family, inputs, est)
        for row in out:
            assert _gamma(family, row, 3)[2] > 0
        harmonics = _harmonics(family, 3)
        assert_allclose(
            _run(family, _turned_over(family, inputs), est)[:, harmonics],
            out[:, harmonics],
            atol=1e-9,
        )

    @pytest.mark.parametrize("family", FAMILIES)
    def test_never_applies_a_flip_that_turns_the_shape_over(self, family):
        inputs = _inputs(family, 3)
        flip = (1, -1, -1)
        never = _run(family, inputs, _estimator(family, 3, reversal="never", flip=flip))
        auto = _run(family, inputs, _estimator(family, 3, flip=flip))
        np.testing.assert_array_equal(never, auto)
        unflipped = _run(family, inputs, _estimator(family, 3, reversal="never"))
        assert np.abs(never - unflipped).max() > 1e-3


def _sphere():
    rng = np.random.default_rng(6)
    theta = np.arccos(rng.uniform(-1, 1, 500))
    phi = rng.uniform(0, 2 * np.pi, 500)
    X = _real_sph_harm_basis_matrix(3, theta, phi) @ rng.standard_normal((16, 3))
    return [X], [np.column_stack([theta, phi])]


class TestValidation:
    @pytest.mark.parametrize("family", FAMILIES)
    def test_unknown_values(self, family):
        with pytest.raises(ValueError, match="reversal must be one of"):
            _run(family, _inputs(family, 2), _estimator(family, 2, reversal="keep"))

    @pytest.mark.parametrize("family", FAMILIES)
    def test_align_requires_align_parameter(self, family):
        est = _estimator(family, 2, align_parameter=False, reversal="align")
        with pytest.raises(ValueError, match="requires align_parameter=True"):
            _run(family, _inputs(family, 2), est)

    @pytest.mark.parametrize("family", FAMILIES)
    @pytest.mark.parametrize("reversal", ["never", "align"])
    def test_moment_takes_auto_only(self, family, reversal):
        est = _estimator(family, 2, registration="moment", reversal=reversal)
        with pytest.raises(ValueError, match="registration='moment' keeps"):
            _run(family, _inputs(family, 2), est)

    @pytest.mark.parametrize("family", FAMILIES)
    def test_no_registration_reads_nothing(self, family):
        est = _estimator(family, 2, registration=None, reversal="never")
        _run(family, _inputs(family, 2), est)

    @pytest.mark.parametrize("family", FAMILIES)
    def test_unknown_values_raise_without_registration(self, family):
        est = _estimator(family, 2, registration=None, reversal="keep")
        with pytest.raises(ValueError, match="reversal must be one of"):
            _run(family, _inputs(family, 2), est)

    @pytest.mark.parametrize("reversal", ["never", "align"])
    def test_spharm_takes_auto_only(self, reversal):
        X, theta_phi = _sphere()
        sha = SphericalHarmonicAnalysis(n_harmonics=3, reversal=reversal)
        with pytest.raises(ValueError, match="takes reversal='auto' only"):
            sha.fit_transform(X, theta_phi=theta_phi)
        raw = np.random.default_rng(0).standard_normal((1, 48))
        with pytest.raises(ValueError, match="takes reversal='auto' only"):
            SphericalHarmonicRegistration(reversal=reversal).fit(raw)
        with pytest.raises(ValueError, match="reversal must be one of"):
            SphericalHarmonicRegistration(reversal="keep").fit(raw)
