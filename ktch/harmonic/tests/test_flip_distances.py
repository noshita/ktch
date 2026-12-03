"""Tests for ``flip_distances``."""

import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose

from ktch.datasets import load_outline_mosquito_wings
from ktch.harmonic import (
    DiskHarmonicAnalysis,
    EllipticFourierAnalysis,
    SphericalHarmonicRegistration,
    flip_distances,
)
from ktch.harmonic._disk_harmonic_analysis import _disk_harm_basis_matrix

N_HARMONICS = 6  # EFA
N_MODES = 3  # DHA
L_MAX = 4  # SPHARM


def _wings(n=5, noise=0.0, seed=0):
    # One wing traced again with small noise: specimens of one shape.
    rng = np.random.default_rng(seed)
    x = load_outline_mosquito_wings().coords[0].astype(float)
    return [
        np.vstack([y, y[:1]]) for y in (x + noise * rng.standard_normal((n,) + x.shape))
    ]


def _curves_3d(n=5, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.linspace(2 * np.pi / 240, 2 * np.pi, 240)
    k = np.arange(1, 6)
    c = rng.standard_normal((3, 2, 5))
    c[:, :, 0] *= 3
    curves = []
    for _ in range(n):
        ci = c + noise * rng.standard_normal(c.shape)
        X = (ci[:, 0] @ np.cos(np.outer(k, t)) + ci[:, 1] @ np.sin(np.outer(k, t))).T
        curves.append(np.vstack([X, X[:1]]))
    return curves


def _disks(n_dim, n=5, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    coef = rng.standard_normal(((N_MODES + 1) ** 2, n_dim))
    X, r_theta = [], []
    for _ in range(n):
        r = np.sqrt(rng.uniform(0, 1, 300))
        theta = rng.uniform(0, 2 * np.pi, 300)
        ci = coef + noise * rng.standard_normal(coef.shape)
        X.append(_disk_harm_basis_matrix(N_MODES, r, theta) @ ci)
        r_theta.append(np.column_stack([r, theta]))
    return X, r_theta


def _spharm(n=5, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.standard_normal(3 * (L_MAX + 1) ** 2)
    raw = base + noise * rng.standard_normal((n, base.size))
    for row in raw:
        mat = row.reshape(3, -1)  # a view: the edit reaches raw
        if np.linalg.det(mat[:, [3, 1, 2]]) < 0:
            mat[:, 3] = -mat[:, 3]
    return raw


class _Family:
    def __init__(self, name, n_dim, registration="first_order"):
        self.name, self.n_dim, self.registration = name, n_dim, registration

    def inputs(self, **kwargs):
        if self.name == "efa":
            return _wings(**kwargs) if self.n_dim == 2 else _curves_3d(**kwargs)
        if self.name == "dha":
            return _disks(self.n_dim, **kwargs)
        return _spharm(**kwargs)

    def estimator(self, **kwargs):
        if self.name == "efa":
            return EllipticFourierAnalysis(
                n_harmonics=N_HARMONICS,
                n_dim=self.n_dim,
                registration=self.registration,
                **kwargs,
            )
        if self.name == "dha":
            return DiskHarmonicAnalysis(
                n_harmonics=N_MODES,
                n_dim=self.n_dim,
                registration=self.registration,
                **kwargs,
            )
        return SphericalHarmonicRegistration(method=self.registration, **kwargs)

    def run(self, est, inputs):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            if self.name == "dha":
                X, r_theta = inputs
                return est.fit_transform(X, r_theta=r_theta)
            return est.fit_transform(inputs)

    def __repr__(self):
        return f"{self.name}{self.n_dim}d-{self.registration}"


FAMILIES = [
    _Family("efa", 2),
    _Family("efa", 3),
    _Family("dha", 2),
    _Family("dha", 3),
    _Family("spharm", 3),
    _Family("efa", 2, "moment"),
    _Family("efa", 3, "moment"),
    _Family("spharm", 3, "moment"),
]


class TestCandidates:
    @pytest.mark.parametrize("family", FAMILIES, ids=repr)
    def test_each_candidate_is_what_flip_applies(self, family):
        # Registered with flip=g, a specimen is at distance 0 from the
        # candidate g of the same specimen registered without it.
        inputs = family.inputs()
        est = family.estimator()
        out = family.run(est, inputs)
        candidates = flip_distances(est, out, out[0]).candidates
        assert_allclose(candidates[0], np.ones(family.n_dim))
        for k, g in enumerate(candidates):
            flipped = family.run(family.estimator(flip=tuple(g)), inputs)
            result = flip_distances(est, out, flipped[0])
            assert result.distances[0, k] == pytest.approx(0.0, abs=1e-12)
            assert result.nearest[0] == k

    @pytest.mark.parametrize(
        "family, n_candidates",
        [(FAMILIES[0], 2), (FAMILIES[1], 4), (FAMILIES[2], 2), (FAMILIES[3], 4)]
        + [(FAMILIES[4], 4), (FAMILIES[5], 2), (FAMILIES[6], 4), (FAMILIES[7], 4)],
        ids=repr,
    )
    def test_the_candidates(self, family, n_candidates):
        est = family.estimator()
        out = family.run(est, family.inputs())
        candidates = flip_distances(est, out, out[0]).candidates
        assert candidates.shape == (n_candidates, family.n_dim)
        assert np.all(np.prod(candidates, axis=1) == 1)  # proper

    @pytest.mark.parametrize("family", [FAMILIES[1], FAMILIES[3]], ids=repr)
    def test_3d_curves_and_disks_can_be_turned_over_whatever_reversal_is(self, family):
        inputs = family.inputs()
        for reversal in ("auto", "never", "align"):
            est = family.estimator(reversal=reversal)
            out = family.run(est, inputs)
            reverses = [
                g[0] != g[1] for g in flip_distances(est, out, out[0]).candidates
            ]
            assert reverses == [False, False, True, True]


class TestDistances:
    def test_the_distance_is_relative_and_skips_the_constant(self):
        est = SphericalHarmonicRegistration(scale=False)
        out = est.fit_transform(_spharm(noise=0.3))
        template = out[1].copy()
        template.reshape(3, -1)[:, 0] = 99.0  # the constant mode is not read
        result = flip_distances(est, out, template)
        y, t = out[0].reshape(3, -1)[:, 1:], out[1].reshape(3, -1)[:, 1:]
        assert result.distances[0, 0] == pytest.approx(
            np.linalg.norm(y - t) / np.linalg.norm(t)
        )

    @pytest.mark.parametrize("family", FAMILIES, ids=repr)
    def test_a_flipped_specimen_is_found(self, family):
        # Specimens of one shape with noise, two of them on another
        # representative. Against the shape without noise, those two are
        # nearest the candidate that brings them back.
        est = family.estimator()
        template = family.run(est, family.inputs())[0]
        inputs = family.inputs(noise=0.01)
        out = family.run(est, inputs)
        g = flip_distances(est, out, template).candidates[-1]
        flipped = family.run(family.estimator(flip=tuple(g)), inputs)
        mixed = out.copy()
        mixed[[1, 3]] = flipped[[1, 3]]
        result = flip_distances(est, mixed, template)
        k = len(result.candidates) - 1
        assert result.nearest.tolist() == [0, k, 0, k, 0]

    def test_a_tie_takes_the_identity(self):
        # An ellipse: the half turn maps its coefficients onto themselves.
        t = np.linspace(2 * np.pi / 200, 2 * np.pi, 200)
        X = [np.column_stack([3 * np.cos(t), np.sin(t)])]
        est = EllipticFourierAnalysis(n_harmonics=N_HARMONICS)
        out = est.fit_transform(X)
        result = flip_distances(est, out, out[0])
        assert result.distances[0, 0] == pytest.approx(result.distances[0, 1])
        assert result.nearest[0] == 0

    @pytest.mark.parametrize("family", [FAMILIES[0], FAMILIES[1]], ids=repr)
    def test_return_transform_columns_are_not_read(self, family):
        # EFA's orientation and scale columns (2 in 2D, 5 in 3D).
        inputs = family.inputs()
        est = family.estimator()
        out = family.run(est, inputs)
        plain = flip_distances(est, out, out[0])
        full = family.estimator(return_transform=True)
        out_full = family.run(full, inputs)
        assert out_full.shape[1] > out.shape[1]
        result = flip_distances(full, out_full, out_full[0])
        assert_allclose(result.distances, plain.distances)


class TestErrors:
    def test_settings_without_candidates(self):
        X = _wings()
        for est in (
            EllipticFourierAnalysis(n_harmonics=N_HARMONICS, registration=None),
            EllipticFourierAnalysis(n_harmonics=N_HARMONICS, align_parameter=False),
        ):
            out = est.fit_transform(X)
            with pytest.raises(
                ValueError, match="registration is None|align_parameter"
            ):
                flip_distances(est, out, out[0])

    def test_coeffs_must_be_2d(self):
        est = SphericalHarmonicRegistration()
        out = est.fit_transform(_spharm())
        with pytest.raises(ValueError, match="coeffs must be 2-D"):
            flip_distances(est, out[0], out[0])

    def test_the_template(self):
        est = SphericalHarmonicRegistration()
        out = est.fit_transform(_spharm())
        with pytest.raises(ValueError, match="one row"):
            flip_distances(est, out, out[0][:-1])
        zero = np.zeros_like(out[0])
        with pytest.raises(ValueError, match="no non-constant modes"):
            flip_distances(est, out, zero)

    def test_coefficients_must_be_finite(self):
        est = SphericalHarmonicRegistration()
        out = est.fit_transform(_spharm())
        bad = out.copy()
        bad[1, 5] = np.nan
        with pytest.raises(ValueError, match=r"coeffs has non-finite .* rows \[1\]"):
            flip_distances(est, bad, out[0])
        template = out[0].copy()
        template[5] = np.nan
        with pytest.raises(ValueError, match="template has non-finite"):
            flip_distances(est, out, template)

    def test_return_transform_columns_may_be_non_finite(self):
        family = FAMILIES[1]
        est = family.estimator(return_transform=True)
        out = family.run(est, family.inputs())
        width = 6 * (N_HARMONICS + 1)
        loose = out.copy()
        loose[:, width:] = np.nan
        result = flip_distances(est, loose, out[0])
        assert np.all(np.isfinite(result.distances))
