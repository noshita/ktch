"""Tests for invariant_to: which groups registration removes, measured.

A group is removed when no element of it moves the output. The sweeps apply
random elements of each group to the inputs and compare the outputs; the
listed groups must leave them unchanged and every other group must move them.
"""

import itertools
import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.spatial.transform import Rotation

from ktch.datasets import load_outline_mosquito_wings
from ktch.harmonic import (
    DiskHarmonicAnalysis,
    EllipticFourierAnalysis,
    SphericalHarmonicAnalysis,
    SphericalHarmonicRegistration,
    rotation_matrix_2d,
    xyz2spherical,
)
from ktch.harmonic._disk_harmonic_analysis import (
    _disk_harm_basis_matrix,
    _DiskHarmonicRegistration,
)
from ktch.harmonic._elliptic_fourier_analysis import _EllipticFourierRegistration
from ktch.harmonic._registration import removed_groups
from ktch.harmonic._spherical_harmonic_analysis import _real_sph_harm_basis_matrix
from ktch.registration._invariance import GROUPS

# Removed groups move the outputs by at most rounding; kept groups by far
# more (3e-11 against 0.048 over the sweeps when this was written).
_UNCHANGED = 1e-8
_MOVED = 1e-4
_N_TRIALS = 4
_DOMAIN = {"efa": "circle", "dha": "disk", "sph": "sphere"}
_FAMILIES = [("efa", 2), ("efa", 3), ("dha", 2), ("dha", 3), ("sph", 3)]
_REQUESTABLE = tuple(g for g in GROUPS if g != "reflection")


def _wings(n=3):
    coords = load_outline_mosquito_wings().coords
    return [np.vstack([coords[i], coords[i][:1]]).astype(float) for i in range(n)]


def _curves_3d(n=3, n_harmonics=5, seed=0):
    rng = np.random.default_rng(seed)
    t = np.linspace(2 * np.pi / 240, 2 * np.pi, 240)
    k = np.arange(1, n_harmonics + 1)
    curves = []
    for _ in range(n):
        c = rng.standard_normal((3, 2, n_harmonics))
        c[:, :, 0] *= 3
        X = (c[:, 0] @ np.cos(np.outer(k, t)) + c[:, 1] @ np.sin(np.outer(k, t))).T
        curves.append(np.vstack([X, X[:1]]))
    return curves


def _disks(n_dim, n=3, n_harmonics=3, seed=0):
    rng = np.random.default_rng(seed)
    n_coeffs = (n_harmonics + 1) ** 2
    X, r_theta = [], []
    for _ in range(n):
        r = np.sqrt(rng.uniform(0, 1, 300))
        theta = rng.uniform(0, 2 * np.pi, 300)
        X.append(
            _disk_harm_basis_matrix(n_harmonics, r, theta)
            @ rng.standard_normal((n_coeffs, n_dim))
        )
        r_theta.append(np.column_stack([r, theta]))
    return X, r_theta


def _spheres(n=3, l_max=3, seed=0):
    rng = np.random.default_rng(seed)
    X, theta_phi = [], []
    for _ in range(n):
        xyz = rng.standard_normal((400, 3))
        xyz /= np.linalg.norm(xyz, axis=1, keepdims=True)
        tp = xyz2spherical(xyz)
        coef = rng.standard_normal(((l_max + 1) ** 2, 3)) * 0.3
        # A first-order ellipsoid with distinct semi-axes: the degree-1
        # columns m = -1, 0, 1 carry y, z, x.
        coef[1:4] += np.diag([3.0, 2.0, 1.2])[[1, 2, 0]]
        X.append(_real_sph_harm_basis_matrix(l_max, tp[:, 0], tp[:, 1]) @ coef)
        theta_phi.append(tp)
    return X, theta_phi


def _inputs(family, n_dim):
    if family == "efa":
        X = _wings() if n_dim == 2 else _curves_3d()
        return X, [None] * len(X)
    if family == "dha":
        return _disks(n_dim)
    return _spheres()


def _estimator(family, n_dim, **kwargs):
    kwargs.setdefault("n_jobs", 1)
    if family == "efa":
        return EllipticFourierAnalysis(n_harmonics=6, n_dim=n_dim, **kwargs)
    if family == "dha":
        return DiskHarmonicAnalysis(n_harmonics=3, n_dim=n_dim, **kwargs)
    return SphericalHarmonicAnalysis(n_harmonics=3, n_dim=n_dim, **kwargs)


def _run(family, est, X, params):
    if family == "efa":
        return est.fit_transform(X)
    key = "r_theta" if family == "dha" else "theta_phi"
    return est.fit_transform(X, **{key: params})


def _resolved(est):
    """The :class:`Invariance` a descriptor resolves its settings to."""
    if isinstance(est, EllipticFourierAnalysis):
        return est._resolve_registration()[0]
    return est._invariance()


def _rotation(n_dim, rng):
    if n_dim == 2:
        return rotation_matrix_2d(rng.uniform(0.3, 2.8))
    return Rotation.random(random_state=rng).as_matrix()


def _act(family, group, X, param, n_dim, rng):
    """Move one specimen by a random element of ``group``."""
    if group == "translation":
        return X + rng.uniform(-3, 3, n_dim), param
    if group == "rotation":
        return X @ _rotation(n_dim, rng).T, param
    if group == "scale":
        return X * rng.uniform(0.5, 2.0), param
    if family == "efa":
        if group == "parameter_rotation":
            # A closed point list started at another point.
            k = int(rng.integers(5, len(X) - 5))
            return np.vstack([X[k:-1], X[:k], X[k : k + 1]]), param
        # The same list traced the other way from the same start, t -> -t.
        return X[::-1].copy(), param
    if family == "dha":
        r, theta = param[:, 0], param[:, 1]
        if group == "parameter_rotation":
            return X, np.column_stack([r, theta + rng.uniform(0.3, 6.0)])
        return X, np.column_stack([r, -theta])
    th, ph = param[:, 0], param[:, 1]
    xyz = np.column_stack(
        [np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)]
    )
    if group == "parameter_rotation":
        R = Rotation.random(random_state=rng).as_matrix()
    else:
        R = np.diag([1.0, -1.0, 1.0])  # phi -> -phi
    return X, xyz2spherical(xyz @ R.T)


def _measured(family, n_dim, est, X, params):
    """The groups whose random elements leave the output unchanged."""
    rng = np.random.default_rng(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        base = _run(family, est, X, params)
        removed = []
        for group in _REQUESTABLE:
            worst = 0.0
            for _ in range(_N_TRIALS):
                moved = [
                    _act(family, group, x, p, n_dim, rng) for x, p in zip(X, params)
                ]
                out = _run(family, est, [m[0] for m in moved], [m[1] for m in moved])
                worst = max(worst, np.max(np.abs(out - base)) / np.max(np.abs(base)))
            assert not _UNCHANGED <= worst < _MOVED, (group, worst)
            if worst < _UNCHANGED:
                removed.append(group)
    return tuple(removed)


def _settings(family):
    reversals = ("auto", "align", "never") if family != "sph" else ("auto",)
    return itertools.product(
        (None, "moment", "first_order"),
        (True, False),
        (True, False),
        reversals,
        ("auto", "parameter", "codomain", "shape"),
    )


class TestAutoReadsTheSettings:
    """With invariant_to="auto", the other arguments decide, as before."""

    @pytest.mark.parametrize("family, n_dim", _FAMILIES)
    def test_the_resolved_groups_are_the_measured_ones(self, family, n_dim):
        X, params = _inputs(family, n_dim)
        mismatches, n_valid = [], 0
        for method, scale, align, reversal, sign in _settings(family):
            est = _estimator(
                family,
                n_dim,
                registration=method,
                scale=scale,
                align_parameter=align,
                reversal=reversal,
                sign_method=sign,
            )
            try:
                measured = _measured(family, n_dim, est, X, params)
            except (ValueError, NotImplementedError):
                continue
            n_valid += 1
            resolved = _resolved(est)
            expected = removed_groups(
                _DOMAIN[family],
                n_dim,
                method,
                scale=scale,
                align_parameter=align,
                reversal=reversal,
                sign_method=sign,
            )
            if resolved.removed != expected:
                mismatches.append(("resolved", method, scale, align, reversal, sign))
            if measured != expected:
                mismatches.append((method, scale, align, reversal, sign, measured))
        assert n_valid > 20
        assert not mismatches


class TestListedGroupsAreRemovedExactly:
    """A tuple is removed exactly: its groups and no other."""

    @pytest.mark.parametrize("family, n_dim", _FAMILIES)
    def test_every_accepted_tuple(self, family, n_dim):
        X, params = _inputs(family, n_dim)
        mismatches, n_accepted = [], 0
        for size in range(len(_REQUESTABLE) + 1):
            for groups in itertools.combinations(_REQUESTABLE, size):
                for method, align in itertools.product(
                    ("auto", "moment"), (True, False)
                ):
                    est = _estimator(
                        family,
                        n_dim,
                        invariant_to=groups,
                        registration=method,
                        align_parameter=align,
                    )
                    try:
                        measured = _measured(family, n_dim, est, X, params)
                    except (ValueError, NotImplementedError):
                        continue
                    n_accepted += 1
                    if measured != groups:
                        mismatches.append((groups, method, align, measured))
        assert n_accepted > 20
        assert not mismatches

    @pytest.mark.parametrize("family, n_dim", _FAMILIES)
    def test_the_default_sets_give_the_default_output(self, family, n_dim):
        X, params = _inputs(family, n_dim)
        default = _estimator(family, n_dim)
        listed = _estimator(family, n_dim, invariant_to=_resolved(default).removed)
        assert_allclose(
            _run(family, listed, X, params), _run(family, default, X, params), atol=0
        )


def _efa2(**kwargs):
    return EllipticFourierAnalysis(n_harmonics=6, n_dim=2, n_jobs=1, **kwargs)


class TestWithoutAMethod:
    def test_nothing_listed_is_the_raw_coefficients(self):
        X = _wings()
        assert_allclose(
            _efa2(invariant_to=()).fit_transform(X),
            _efa2(registration=None).fit_transform(X),
            atol=0,
        )

    def test_translation_sets_the_constant_term_to_zero(self):
        X = _wings()
        raw = _efa2(registration=None).fit_transform(X).reshape(len(X), 2, -1)
        out = _efa2(invariant_to=("translation",)).fit_transform(X)
        raw[:, :, 0] = 0.0
        assert_allclose(out, raw.reshape(len(X), -1), atol=0)

    @pytest.mark.parametrize(
        "scale_method, unit",
        [
            ("centroid_size", lambda m: np.linalg.norm(m[:, 1:])),
            ("semi_major_axis", lambda m: np.linalg.svd(m[:, [1, 8]])[1][0]),
        ],
    )
    def test_pre_shape_divides_by_the_named_size(self, scale_method, unit):
        out = _efa2(
            invariant_to=("translation", "scale"), scale_method=scale_method
        ).fit_transform(_wings())
        for row in out:
            assert unit(row.reshape(2, -1)) == pytest.approx(1.0)

    def test_pre_shape_keeps_the_orientation(self):
        X = _wings()
        R = rotation_matrix_2d(0.7)
        est = _efa2(invariant_to=("translation", "scale"))
        out = est.fit_transform(X).reshape(len(X), 2, -1)
        turned = est.fit_transform([x @ R.T for x in X]).reshape(len(X), 2, -1)
        assert_allclose(turned, R @ out, atol=1e-12)

    def test_registration_none_is_ignored(self):
        X = _wings()
        assert_allclose(
            _efa2(
                invariant_to=("translation", "scale"), registration=None
            ).fit_transform(X),
            _efa2(invariant_to=("translation", "scale")).fit_transform(X),
            atol=0,
        )

    def test_data_that_are_not_shapes_take_a_pre_shape(self):
        t = [np.linspace(0, 2 * np.pi, 81)[1:]] * 2
        X = [
            np.column_stack([np.sin(k * t[0]) for k in range(1, 5)]) * s for s in (1, 3)
        ]
        est = EllipticFourierAnalysis(
            n_harmonics=4, n_dim=4, invariant_to=("translation", "scale")
        )
        out = est.fit_transform(X, t=t)
        assert_allclose(out[0], out[1], atol=1e-12)


class TestResolution:
    @pytest.mark.parametrize(
        "kwargs, match",
        [
            (dict(scale=False), "scale=False and invariant_to"),
            (dict(reversal="never"), "reversal='never' and invariant_to"),
            (dict(norm=False), "norm=False"),
        ],
    )
    def test_an_old_spelling_with_a_tuple_raises(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            _efa2(
                invariant_to=("translation", "rotation", "scale"), **kwargs
            ).fit_transform(_wings())

    @pytest.mark.parametrize(
        "groups, match",
        [
            (("rotation",), "keeping 'translation'"),
            (("scale",), "keeping 'translation'"),
            (("translation", "rotation"), "Keeping the size"),
            (("translation", "reflection"), "mirror one side"),
        ],
    )
    def test_without_an_implementation_raises(self, groups, match):
        with pytest.raises(NotImplementedError, match=match):
            _efa2(invariant_to=groups).fit_transform(_wings())

    def test_moment_removes_no_parameter_group(self):
        with pytest.raises(ValueError, match="removes no parameter group"):
            _efa2(
                invariant_to=("translation", "rotation", "scale", "parameter_rotation"),
                registration="moment",
            ).fit_transform(_wings())

    def test_align_parameter_false_removes_no_parameter_group(self):
        with pytest.raises(ValueError, match="align_parameter=False"):
            _efa2(
                invariant_to=("translation", "rotation", "scale", "parameter_rotation"),
                align_parameter=False,
            ).fit_transform(_wings())

    def test_registration_none_with_a_group_that_needs_a_method_raises(self):
        with pytest.raises(ValueError, match="registration=None runs no method"):
            _efa2(
                invariant_to=("translation", "rotation", "scale"), registration=None
            ).fit_transform(_wings())

    def test_a_contradicting_sign_method_raises(self):
        with pytest.raises(ValueError, match="Leave sign_method='auto'"):
            _efa2(
                invariant_to=(
                    "translation",
                    "rotation",
                    "scale",
                    "parameter_rotation",
                    "parameter_reflection",
                ),
                sign_method="parameter",
            ).fit_transform(_wings())

    def test_listing_parameter_rotation_chooses_the_shape(self):
        X = _wings()
        listed = _efa2(
            invariant_to=(
                "translation",
                "rotation",
                "scale",
                "parameter_rotation",
                "parameter_reflection",
            )
        )
        assert_allclose(
            listed.fit_transform(X),
            _efa2(sign_method="shape").fit_transform(X),
            atol=0,
        )

    @pytest.mark.parametrize(
        "family, groups",
        [
            ("efa", ("parameter_reflection",)),
            ("sph", ("parameter_rotation",)),
            ("sph", ("parameter_reflection",)),
        ],
    )
    def test_one_parameter_group_where_only_both_go_raises(self, family, groups):
        X, params = _inputs(family, 3)
        est = _estimator(
            family, 3, invariant_to=("translation", "rotation", "scale") + groups
        )
        with pytest.raises(ValueError, match="cannot remove exactly"):
            _run(family, est, X, params)

    def test_a_string_raises(self):
        with pytest.raises(ValueError, match=r"\('scale',\)"):
            _efa2(invariant_to="scale").fit_transform(_wings())


class TestScaleMethodWithAnyMethod:
    """Every size measure works with every method (and without one)."""

    @staticmethod
    def _size(family, mat, scale_method):
        if scale_method == "centroid_size":
            return np.linalg.norm(mat[:, 1:])
        if family == "efa":
            block = mat[:, [1, mat.shape[1] // 2 + 1]]
        elif family == "dha":
            block = mat[:, [3, 1]]
        else:
            block = mat[:, [1, 2, 3]]
        axes = np.linalg.svd(block, compute_uv=False)
        if scale_method == "semi_major_axis":
            return axes[0]
        if scale_method == "ellipse_area":
            return np.sqrt(np.pi * axes[0] * axes[1])
        return (4.0 / 3.0 * np.pi * np.prod(axes)) ** (1.0 / 3.0)

    @pytest.mark.parametrize(
        "family, n_dim, method, scale_method",
        [
            ("efa", 2, "moment", "semi_major_axis"),
            ("efa", 3, "moment", "ellipse_area"),
            ("efa", 2, "first_order", "centroid_size"),
            ("efa", 3, "first_order", "centroid_size"),
            ("dha", 3, "moment", "ellipse_area"),
            ("dha", 2, "first_order", "centroid_size"),
            ("sph", 3, "moment", "ellipsoid_volume"),
            ("sph", 3, "first_order", "centroid_size"),
        ],
    )
    def test_the_output_has_unit_size(self, family, n_dim, method, scale_method):
        X, params = _inputs(family, n_dim)
        est = _estimator(family, n_dim, registration=method, scale_method=scale_method)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = _run(family, est, X, params)
        for row in out:
            size = self._size(family, row.reshape(n_dim, -1), scale_method)
            assert size == pytest.approx(1.0)


class TestRegistrationClasses:
    """A descriptor with invariant_to is the descriptor without registration,
    followed by its registration class with the same invariant_to.
    """

    @pytest.mark.parametrize(
        "family, n_dim, groups",
        [
            ("efa", 2, ("translation", "scale")),
            ("efa", 2, ("translation", "rotation", "scale")),
            ("efa", 3, ("translation", "rotation", "scale", "parameter_rotation")),
            ("dha", 3, ("translation", "rotation")),
            ("dha", 2, ("translation", "scale", "parameter_rotation")),
            ("sph", 3, ("translation",)),
            (
                "sph",
                3,
                (
                    "translation",
                    "rotation",
                    "scale",
                    "parameter_rotation",
                    "parameter_reflection",
                ),
            ),
        ],
    )
    def test_identity(self, family, n_dim, groups):
        X, params = _inputs(family, n_dim)
        cls = {
            "efa": _EllipticFourierRegistration,
            "dha": _DiskHarmonicRegistration,
            "sph": SphericalHarmonicRegistration,
        }[family]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fused = _run(
                family, _estimator(family, n_dim, invariant_to=groups), X, params
            )
            raw = _run(family, _estimator(family, n_dim, registration=None), X, params)
            split = cls(n_dim=n_dim, invariant_to=groups).fit_transform(raw)
        assert_allclose(split, fused, atol=0)
