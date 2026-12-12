"""Tests for the parameterization argument of the harmonic descriptors."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from ktch.datasets import load_outline_mosquito_wings
from ktch.harmonic import (
    DiskHarmonicAnalysis,
    EllipticFourierAnalysis,
    SphericalHarmonicAnalysis,
    xyz2spherical,
)


def _wings(n=3):
    coords = load_outline_mosquito_wings().coords
    return [np.asarray(coords[i], dtype=float) for i in range(n)]


def _arc_length(X):
    """The arc-length parameter of an outline that is not closed, in (0, T]."""
    closed = np.vstack([X, X[:1]])
    return np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))


def _efa(**kwargs):
    return EllipticFourierAnalysis(n_harmonics=6, n_dim=2, n_jobs=1, **kwargs)


class TestEllipticFourier:
    def test_auto_without_t_is_the_arc_length(self):
        X = _wings()
        assert_allclose(
            _efa().fit_transform(X),
            _efa(parameterization="arc_length").fit_transform(X),
            atol=0,
        )

    def test_precomputed_uses_t(self):
        X = _wings()
        t = [_arc_length(x) for x in X]
        assert_allclose(
            _efa(parameterization="precomputed").fit_transform(X, t=t),
            _efa().fit_transform(X, t=t),
            atol=0,
        )

    def test_precomputed_without_t_raises(self):
        with pytest.raises(ValueError, match="needs t for every sample"):
            _efa(parameterization="precomputed").fit_transform(_wings())

    def test_precomputed_with_a_missing_t_raises(self):
        X = _wings()
        t = [None] + [_arc_length(x) for x in X[1:]]
        with pytest.raises(ValueError, match=r"t is None for samples \[0\]"):
            _efa(parameterization="precomputed").fit_transform(X, t=t)

    def test_precomputed_never_computes_the_arc_length_of_other_data(self):
        t = np.linspace(0, 2 * np.pi, 81)[1:]
        X = [np.column_stack([np.sin(k * t) for k in range(1, 5)])] * 2
        est = EllipticFourierAnalysis(
            n_harmonics=3, n_dim=4, registration=None, parameterization="precomputed"
        )
        with pytest.raises(ValueError, match=r"t is None for samples \[1\]"):
            est.fit_transform(X, t=[t, None])

    def test_a_method_with_t_raises(self):
        X = _wings()
        with pytest.raises(ValueError, match="'precomputed' to use the given t"):
            _efa(parameterization="arc_length").fit_transform(
                X, t=[_arc_length(x) for x in X]
            )

    def test_an_unknown_value_raises(self):
        with pytest.raises(ValueError, match="parameterization must be one of"):
            _efa(parameterization="uniform").fit_transform(_wings())

    def test_arc_length_applies_to_any_n_dim(self):
        t = np.linspace(0, 2 * np.pi, 81)[1:]
        X = [np.column_stack([np.sin(k * t) for k in range(1, 5)])]
        kwargs = dict(n_harmonics=3, n_dim=4, registration=None)
        with pytest.raises(ValueError, match="only available for n_dim in"):
            EllipticFourierAnalysis(**kwargs).fit_transform(X)
        out = EllipticFourierAnalysis(
            parameterization="arc_length", **kwargs
        ).fit_transform(X)
        assert out.shape == (1, 2 * 4 * 4)


def _disks(n=2, n_harmonics=2, seed=0):
    rng = np.random.default_rng(seed)
    r_theta = [
        np.column_stack([np.sqrt(rng.uniform(0, 1, 60)), rng.uniform(0, 2 * np.pi, 60)])
        for _ in range(n)
    ]
    X = [rng.standard_normal((60, 3)) for _ in range(n)]
    return X, r_theta


def _spheres(n=2, seed=0):
    rng = np.random.default_rng(seed)
    theta_phi, X = [], []
    for _ in range(n):
        xyz = rng.standard_normal((80, 3))
        xyz /= np.linalg.norm(xyz, axis=1, keepdims=True)
        theta_phi.append(xyz2spherical(xyz))
        X.append(xyz * rng.uniform(1, 2, 3))
    return X, theta_phi


@pytest.mark.parametrize(
    "make, data, name",
    [
        (
            lambda **kw: DiskHarmonicAnalysis(
                n_harmonics=2, registration=None, n_jobs=1, **kw
            ),
            _disks,
            "r_theta",
        ),
        (
            lambda **kw: SphericalHarmonicAnalysis(
                n_harmonics=2, registration=None, n_jobs=1, **kw
            ),
            _spheres,
            "theta_phi",
        ),
    ],
)
class TestRoutedOnly:
    """DHA and SPHARM compute no parameterization of their own."""

    def test_precomputed_is_auto(self, make, data, name):
        X, param = data()
        assert_allclose(
            make(parameterization="precomputed").fit_transform(X, **{name: param}),
            make().fit_transform(X, **{name: param}),
            atol=0,
        )

    def test_precomputed_without_it_raises(self, make, data, name):
        X, _ = data()
        with pytest.raises(ValueError, match=f"needs {name} for every sample"):
            make(parameterization="precomputed").fit_transform(X)

    def test_precomputed_with_a_missing_one_raises(self, make, data, name):
        X, param = data()
        with pytest.raises(ValueError, match=rf"{name} is None for samples \[1\]"):
            make(parameterization="precomputed").fit_transform(
                X, **{name: [param[0], None]}
            )

    def test_a_method_name_raises(self, make, data, name):
        X, param = data()
        with pytest.raises(ValueError, match=r"one of \['auto', 'precomputed'\]"):
            make(parameterization="arc_length").fit_transform(X, **{name: param})
