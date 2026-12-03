"""Tests for the input every harmonic ``inverse_transform`` reads."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from ktch.harmonic import (
    DiskHarmonicAnalysis,
    EllipticFourierAnalysis,
    SphericalHarmonicAnalysis,
)

N_HARMONICS = 3

# Name: (estimator factory, number of coefficient columns, grid arguments).
CASES = {
    "efa_2d": (
        lambda: EllipticFourierAnalysis(n_harmonics=N_HARMONICS, n_dim=2),
        4 * (N_HARMONICS + 1),
        {"t_num": 20},
    ),
    "efa_3d": (
        lambda: EllipticFourierAnalysis(n_harmonics=N_HARMONICS, n_dim=3),
        6 * (N_HARMONICS + 1),
        {"t_num": 20},
    ),
    "dha": (
        lambda: DiskHarmonicAnalysis(n_harmonics=N_HARMONICS),
        3 * (N_HARMONICS + 1) ** 2,
        {"r_range": np.linspace(0, 1, 5), "theta_range": np.linspace(0, 2 * np.pi, 8)},
    ),
    "spharm": (
        lambda: SphericalHarmonicAnalysis(n_harmonics=N_HARMONICS),
        3 * (N_HARMONICS + 1) ** 2,
        {
            "theta_range": np.linspace(0, np.pi, 5),
            "phi_range": np.linspace(0, 2 * np.pi, 8),
        },
    ),
}


@pytest.fixture(params=list(CASES))
def case(request):
    make, n_coef, kwargs = CASES[request.param]
    return make(), n_coef, kwargs


def _coef(n_coef, n_samples=3):
    return np.random.default_rng(0).standard_normal((n_samples, n_coef))


def test_finite_coefficients_are_reconstructed(case):
    estimator, n_coef, kwargs = case
    out = estimator.inverse_transform(_coef(n_coef), **kwargs)
    assert len(out) == 3
    assert np.all(np.isfinite(out))


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("rows", [[1], [0, 2]])
def test_coefficients_that_are_not_finite_are_rejected(case, value, rows):
    estimator, n_coef, kwargs = case
    X = _coef(n_coef)
    X[rows, -1] = value
    with pytest.raises(
        ValueError, match=rf"not finite in samples \[{', '.join(map(str, rows))}\]"
    ):
        estimator.inverse_transform(X, **kwargs)


def test_every_estimator_raises_the_same_message():
    messages = set()
    for make, n_coef, kwargs in CASES.values():
        X = _coef(n_coef)
        X[1, 0] = np.nan
        with pytest.raises(ValueError) as excinfo:
            make().inverse_transform(X, **kwargs)
        messages.add(str(excinfo.value))
    assert len(messages) == 1


@pytest.mark.parametrize("delta", [-1, 1])
def test_the_width_is_checked(case, delta):
    estimator, n_coef, kwargs = case
    with pytest.raises(
        ValueError, match=rf"has {n_coef + delta} columns; expected {n_coef}\b"
    ):
        estimator.inverse_transform(_coef(n_coef + delta), **kwargs)


def test_one_sample_is_passed_as_2d(case):
    estimator, n_coef, kwargs = case
    with pytest.raises(ValueError, match=r"must be 2-D .* pass X\.reshape\(1, -1\)"):
        estimator.inverse_transform(_coef(n_coef)[0], **kwargs)


@pytest.mark.parametrize("n_dim, n_extras", [(2, 2), (3, 5)])
def test_efa_ignores_the_orientation_and_scale_columns(n_dim, n_extras):
    efa = EllipticFourierAnalysis(n_harmonics=N_HARMONICS, n_dim=n_dim)
    X = _coef(2 * n_dim * (N_HARMONICS + 1))
    extras = np.full((len(X), n_extras), np.nan)
    assert_array_equal(
        efa.inverse_transform(np.hstack([X, extras]), t_num=20),
        efa.inverse_transform(X, t_num=20),
    )


@pytest.mark.parametrize("name", ["dha", "spharm"])
def test_a_3d_array_is_read_as_flat(name):
    make, n_coef, kwargs = CASES[name]
    estimator = make()
    X = _coef(n_coef)
    assert_array_equal(
        estimator.inverse_transform(X.reshape(len(X), 3, -1), **kwargs),
        estimator.inverse_transform(X, **kwargs),
    )
