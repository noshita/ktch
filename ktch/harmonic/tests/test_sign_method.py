"""Tests for sign_method, the choice within the residual group of degree 1."""

import warnings
from itertools import combinations
from pathlib import Path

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
    canonical_form_report,
    rotate_spharm_coeffs,
    rotation_matrix_2d,
)
from ktch.harmonic import _registration as registration
from ktch.harmonic._disk_harmonic_analysis import (
    _dha_shape_chunks,
    _dha_shape_tables,
    _disk_harm_basis_matrix,
)
from ktch.harmonic._elliptic_fourier_analysis import _efa_shape_chunks
from ktch.harmonic._registration import (
    _SHAPE_REFINE,
    SPHARM_PDM_FLIP_SIGNS,
    _ShapeGrid,
    choose_candidate,
    dominant_signs,
    moment_frame,
    moment_register,
    node_chunks,
    proper_sign_patterns,
    shape_choice,
    shift_score,
    sign_route,
)
from ktch.harmonic._spherical_harmonic_analysis import (
    _real_sph_harm_basis_matrix,
    _register_spharm_coef,
    _spharm_shape_chunks,
    _spharm_shape_tables,
    rotate_parameter_sphere,
)

_COEF_PATH = (
    Path(__file__).resolve().parents[2]
    / "io"
    / "tests"
    / "data"
    / "andesred_07_allSegments_SPHARM.coef"
)


def _random_rotation(n_dim, seed):
    if n_dim == 2:
        return rotation_matrix_2d(np.random.default_rng(seed).uniform(0.3, 2.8))
    return Rotation.random(random_state=np.random.default_rng(seed)).as_matrix()


def _wings(n=4):
    # Closed point lists: rolling them traces the same polygon.
    coords = load_outline_mosquito_wings().coords
    return [np.vstack([coords[i], coords[i][:1]]).astype(float) for i in range(n)]


def _curves_3d(n=4, n_harmonics=5, seed=0):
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


def _disks(n_dim, n=4, n_harmonics=3, seed=0):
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


def _roll(X, k):
    """A closed point list started at its k-th point."""
    return np.vstack([X[k:-1], X[:k], X[k : k + 1]])


def _sampled(chunks, mat, refine=2 * _SHAPE_REFINE):
    """All the nodes of a shape sampler, on the grid that decides by default."""
    points, weights = zip(*chunks(mat, refine))
    return np.concatenate(points), np.concatenate(weights)


def _shape_scores(points, weights, patterns, **kwargs):
    """The scores of shape_choice for a point set that is the same on every grid."""
    return shape_choice(lambda refine: [(points, weights)], patterns, **kwargs).scores


class TestChooser:
    def test_each_anchor_decides_what_the_previous_left(self):
        scores = {"parameter": [0.0, 0.0, -1.0], "codomain": [1.0, 2.0, 3.0]}
        choice = choose_candidate(scores, sign_route("parameter"))
        assert (choice.index, choice.stage) == (1, "codomain")
        choice = choose_candidate(scores, sign_route("codomain"))
        assert (choice.index, choice.stage) == (2, "codomain")
        choice = choose_candidate(
            {"parameter": [1.0, 0.0], "codomain": [0.0, 1.0]}, sign_route("parameter")
        )
        assert (choice.index, choice.stage) == (0, "parameter")

    def test_a_tie_after_the_route_takes_the_first_candidate(self):
        scores = {"parameter": [0.0, 0.0], "codomain": [1.0, 1.0 + 1e-12]}
        choice = choose_candidate(scores, sign_route("parameter"))
        assert (choice.index, choice.stage) == (0, "tie")

    def test_dominant_signs_take_the_first_of_near_equal_components(self):
        # Rounding does not decide: components within the tie tolerance of the
        # largest magnitude are tied, and the first of them gives the sign.
        a = np.sqrt(0.5)
        axes = np.array(
            [[a, -a, 0.0, 0.0], [-a * (1 + 1e-14), a, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0]]
        )
        np.testing.assert_array_equal(dominant_signs(axes), [1.0, -1.0, -1.0, 1.0])

    def test_shift_score_wraps(self):
        assert shift_score(np.pi / 2) == pytest.approx(-np.pi / 2)
        assert shift_score(-np.pi / 2 + 2 * np.pi) == pytest.approx(-np.pi / 2)
        assert shift_score(0.3 + np.pi) == pytest.approx(-(np.pi - 0.3))

    @pytest.mark.parametrize("n_dim", [2, 3])
    def test_moment_codomain_takes_the_rotation_nearest_the_identity(self, n_dim):
        vectors = np.random.default_rng(1).standard_normal((40, n_dim))
        vectors = vectors @ _random_rotation(n_dim, 2).T
        Q, *_ = moment_frame(vectors, sign_method="codomain")
        assert np.linalg.det(Q) == pytest.approx(1.0)
        for g in proper_sign_patterns(n_dim):
            assert np.trace(Q) >= np.trace(Q * g) - 1e-12


class TestEllipticFourier:
    @pytest.mark.parametrize("n_dim", [2, 3])
    def test_auto_is_parameter(self, n_dim):
        X = _wings() if n_dim == 2 else _curves_3d()
        auto = EllipticFourierAnalysis(n_harmonics=6, n_dim=n_dim).fit_transform(X)
        parameter = EllipticFourierAnalysis(
            n_harmonics=6, n_dim=n_dim, sign_method="parameter"
        ).fit_transform(X)
        np.testing.assert_array_equal(auto, parameter)

    @pytest.mark.parametrize("n_dim", [2, 3])
    def test_codomain_does_not_depend_on_the_start_point(self, n_dim):
        efa = EllipticFourierAnalysis(
            n_harmonics=6, n_dim=n_dim, sign_method="codomain"
        )
        X = _wings() if n_dim == 2 else _curves_3d()
        rolled = [_roll(x, 17 + 13 * i) for i, x in enumerate(X)]
        assert_allclose(efa.fit_transform(rolled), efa.fit_transform(X), atol=1e-9)

    @pytest.mark.parametrize("n_dim", [2, 3])
    def test_parameter_does_not_depend_on_the_pose(self, n_dim):
        efa = EllipticFourierAnalysis(
            n_harmonics=6, n_dim=n_dim, sign_method="parameter"
        )
        X = _wings() if n_dim == 2 else _curves_3d()
        Q = _random_rotation(n_dim, 3)
        posed = [x @ Q.T for x in X]
        harmonics = np.ones(2 * n_dim * 7, dtype=bool)
        harmonics[::7] = False  # the offsets are kept as they are
        assert_allclose(
            efa.fit_transform(posed)[:, harmonics],
            efa.fit_transform(X)[:, harmonics],
            atol=1e-9,
        )

    def test_codomain_takes_the_end_nearest_the_pose(self):
        # A half turn of the input pose moves "codomain" to the other end of
        # the major axis; "parameter" does not move.
        X = _wings(2)
        turned = [-x for x in X]
        codomain = EllipticFourierAnalysis(n_harmonics=6, sign_method="codomain")
        parameter = EllipticFourierAnalysis(n_harmonics=6, sign_method="parameter")
        harmonics = np.ones(4 * 7, dtype=bool)
        harmonics[::7] = False
        k = np.tile(np.arange(7), 4)
        half_turn = (-1.0) ** (k + 1)  # codomain -I with the start moved by pi
        assert_allclose(
            codomain.fit_transform(turned)[:, harmonics],
            (codomain.fit_transform(X) * half_turn)[:, harmonics],
            atol=1e-9,
        )
        assert_allclose(
            parameter.fit_transform(turned)[:, harmonics],
            parameter.fit_transform(X)[:, harmonics],
            atol=1e-9,
        )

    def test_return_transform_follows_the_choice(self):
        # psi is the angle of the codomain rotation applied. Under a half turn
        # of the input, "codomain" keeps the same rotation and moves the start
        # point by pi instead; "parameter" keeps the start point and turns psi
        # by pi.
        X = _wings(2)
        turned = [-x for x in X]
        for sign_method, expected in (("codomain", 1.0), ("parameter", -1.0)):
            efa = EllipticFourierAnalysis(
                n_harmonics=6, sign_method=sign_method, return_transform=True
            )
            delta = efa.fit_transform(turned)[:, -2] - efa.fit_transform(X)[:, -2]
            assert_allclose(np.cos(delta), expected, atol=1e-9)

    def test_3d_return_transform_rebuilds_the_rotation(self):
        efa = EllipticFourierAnalysis(
            n_harmonics=5, n_dim=3, sign_method="codomain", return_transform=True
        )
        raw = EllipticFourierAnalysis(
            n_harmonics=5, n_dim=3, registration=None
        ).fit_transform(_curves_3d())
        out = efa.fit_transform(_curves_3d())
        from ktch.harmonic._elliptic_fourier_analysis import (
            rotation_matrix_3d_euler_zxz,
        )

        for row_raw, row_out in zip(raw, out):
            omega = rotation_matrix_3d_euler_zxz(*row_out[-5:-2])
            m_raw = row_raw[: 6 * 6].reshape(3, 2, 6)[:, :, 1]
            m_out = row_out[: 6 * 6].reshape(3, 2, 6)[:, :, 1]
            phi = row_out[-2]
            phase = np.array([[np.cos(phi), np.sin(phi)], [-np.sin(phi), np.cos(phi)]])
            assert_allclose(omega.T @ m_raw @ phase / row_out[-1], m_out, atol=1e-9)


class TestDiskHarmonic:
    @pytest.mark.parametrize("n_dim", [2, 3])
    def test_auto_is_parameter(self, n_dim):
        X, r_theta = _disks(n_dim)
        auto = DiskHarmonicAnalysis(n_harmonics=3, n_dim=n_dim).fit_transform(
            X, r_theta=r_theta
        )
        parameter = DiskHarmonicAnalysis(
            n_harmonics=3, n_dim=n_dim, sign_method="parameter"
        ).fit_transform(X, r_theta=r_theta)
        np.testing.assert_array_equal(auto, parameter)

    @pytest.mark.parametrize("n_dim", [2, 3])
    @pytest.mark.parametrize("alpha", [0.9, 2.5, -1.7])
    def test_codomain_does_not_depend_on_the_disk_origin(self, n_dim, alpha):
        dha = DiskHarmonicAnalysis(n_harmonics=3, n_dim=n_dim, sign_method="codomain")
        X, r_theta = _disks(n_dim)
        turned = [np.column_stack([rt[:, 0], rt[:, 1] + alpha]) for rt in r_theta]
        assert_allclose(
            dha.fit_transform(X, r_theta=turned),
            dha.fit_transform(X, r_theta=r_theta),
            atol=1e-9,
        )

    @pytest.mark.parametrize("n_dim", [2, 3])
    def test_parameter_does_not_depend_on_the_pose(self, n_dim):
        dha = DiskHarmonicAnalysis(n_harmonics=3, n_dim=n_dim, sign_method="parameter")
        X, r_theta = _disks(n_dim)
        Q = _random_rotation(n_dim, 4)
        assert_allclose(
            dha.fit_transform([x @ Q.T for x in X], r_theta=r_theta),
            dha.fit_transform(X, r_theta=r_theta),
            atol=1e-9,
        )


class TestSphericalHarmonic:
    @staticmethod
    def _raw(n=4, l_max=4, seed=0):
        return np.random.default_rng(seed).standard_normal((n, 3 * (l_max + 1) ** 2))

    @staticmethod
    def _reg(**kwargs):
        return SphericalHarmonicRegistration(
            method="first_order", scale=False, **kwargs
        )

    def test_the_rules_choose_within_one_residual_group(self):
        raw = self._raw()
        auto = self._reg().fit_transform(raw)
        # Each rule picks an element of the same residual group, whose action
        # on the registered coefficients is a sign per coefficient.
        for sign_method in ("parameter", "codomain", "shape"):
            out = self._reg(sign_method=sign_method).fit_transform(raw)
            assert_allclose(np.abs(out), np.abs(auto), atol=1e-10)

    @staticmethod
    def _tied(seed=0, l_max=4):
        # The ellipsoid's axes lie on the coordinate axes of both domains, in
        # an order of length other than x, y, z: no candidate's parameter or
        # codomain rotation is nearer the identity than another's (stage 3).
        # Registering it warns; tests that check other things ignore that.
        rng = np.random.default_rng(seed)
        mat = np.zeros((3, (l_max + 1) ** 2))
        mat[:, 4:] = 0.05 * rng.standard_normal((3, mat.shape[1] - 4))
        # Rows: codomain x, y, z. Columns: the degree-1 functions x, y, z.
        mat[:, [3, 1, 2]] = [[0.0, 1.0, 0.0], [0.0, 0.0, 3.0], [2.0, 0.0, 0.0]]
        return mat.ravel()[None]

    @pytest.mark.filterwarnings("ignore:.*were not decided by sign_method")
    def test_auto_is_parameter(self):
        raw = np.vstack([self._raw(), self._tied()])
        np.testing.assert_array_equal(
            self._reg().fit_transform(raw),
            self._reg(sign_method="parameter").fit_transform(raw),
        )

    @pytest.mark.parametrize("sign_method", ["parameter", "codomain"])
    def test_stage_3_makes_the_largest_components_positive(self, sign_method):
        # The axes, longest first, lie on the input's y, z and x: with their
        # largest components positive, U = [e_y, e_z, e_x], proper, and
        # W = M1^T U / sigma = [e_z, e_x, e_y].
        raw = self._tied()
        reg = self._reg(sign_method=sign_method).fit(raw)
        out, record = reg._register_single(raw[0])
        assert record.sign.stage == "tie"
        eye = np.eye(3)
        u_mat = eye[:, [1, 2, 0]]
        w_mat = eye[:, [2, 0, 1]]
        mat = raw[0].reshape(3, -1)
        expected = u_mat.T @ rotate_parameter_sphere(mat.T, w_mat.T).T
        assert_allclose(out, expected.ravel(), atol=1e-12)

    def test_stage_3_is_the_lexicographic_maximum_of_the_dominant_signs(self):
        # Listed from a base whose dominant signs are (+, +, +), or (+, +, -)
        # after the fix to a proper rotation, the first candidate of any set
        # left is the one whose dominant signs are lexicographically largest.
        patterns = proper_sign_patterns(3)
        for base in ([1.0, 1.0, 1.0], [1.0, 1.0, -1.0]):
            signs = [tuple(np.multiply(base, g)) for g in patterns]
            for size in range(1, 5):
                for left in combinations(range(4), size):
                    assert left[0] == max(left, key=signs.__getitem__)

    @pytest.mark.filterwarnings("ignore:.*were not decided by sign_method")
    @pytest.mark.parametrize("sign_method", ["parameter", "codomain", "shape"])
    def test_the_choice_does_not_depend_on_the_signs_the_svd_returns(
        self, sign_method, monkeypatch
    ):
        raw = np.vstack([self._raw(), self._tied()])
        expected = self._reg(sign_method=sign_method).fit_transform(raw)
        svd = np.linalg.svd
        rng = np.random.default_rng(3)

        def svd_with_other_signs(a, *args, **kwargs):
            u, s, vt = svd(a, *args, **kwargs)
            if np.shape(a) != (3, 3):
                return u, s, vt
            d = rng.choice([-1.0, 1.0], size=3)
            return u * d, s, d[:, None] * vt

        monkeypatch.setattr(np.linalg, "svd", svd_with_other_signs)
        np.testing.assert_array_equal(
            self._reg(sign_method=sign_method).fit_transform(raw), expected
        )

    @pytest.mark.filterwarnings("ignore:.*were not decided by sign_method")
    def test_codomain_at_a_tie_does_not_depend_on_the_parameterization(self):
        raw = self._tied()
        turned = rotate_spharm_coeffs(raw, _random_rotation(3, 4), domain="parameter")
        reg = self._reg(sign_method="codomain")
        assert_allclose(reg.fit_transform(turned), reg.fit_transform(raw), atol=1e-9)

    def test_auto_warns_at_a_tie(self):
        with pytest.warns(
            UserWarning,
            match="1 of 1 samples were not decided by sign_method='parameter'",
        ):
            self._reg().fit_transform(self._tied())

    def test_codomain_does_not_depend_on_the_parameterization(self):
        raw = self._raw()
        rotations = [_random_rotation(3, 10 + i) for i in range(len(raw))]
        turned = np.stack(
            [
                rotate_spharm_coeffs(c, r, domain="parameter")
                for c, r in zip(raw, rotations)
            ]
        )
        reg = self._reg(sign_method="codomain")
        assert_allclose(reg.fit_transform(turned), reg.fit_transform(raw), atol=1e-9)

    def test_parameter_does_not_depend_on_the_pose(self):
        raw = self._raw()
        posed = rotate_spharm_coeffs(raw, _random_rotation(3, 5), domain="codomain")
        reg = self._reg(sign_method="parameter")
        assert_allclose(reg.fit_transform(posed), reg.fit_transform(raw), atol=1e-9)

    @pytest.mark.parametrize("sign_method", ["parameter", "codomain"])
    def test_a_residual_element_is_kept(self, sign_method):
        # R(h . R(x)) = h . R(x) for each proper element h of the residual
        # group (a sign pattern applied to both domains).
        reg = self._reg(sign_method=sign_method)
        registered = reg.fit_transform(self._raw())
        for g in proper_sign_patterns(3):
            moved = rotate_spharm_coeffs(registered, np.diag(g), domain="coupled")
            assert_allclose(reg.fit_transform(moved), moved, atol=1e-9)

    def test_a_left_handed_population_keeps_one_representative(self):
        # Nearly aligned parameter spheres, then mirrored in the codomain: the
        # degree-1 blocks are left-handed, every candidate reflects the
        # parameter sphere, and "parameter" keeps the reflection through the
        # equator for each. The population stays together.
        rng = np.random.default_rng(1)
        n_coeffs = 25
        base = np.zeros((3, n_coeffs))
        base[:, [3, 1, 2]] = np.diag([3.0, 2.0, 1.0])
        base[:, 4:] = rng.standard_normal((3, n_coeffs - 4)) * 0.15
        X = []
        for _ in range(12):
            c = base + rng.standard_normal((3, n_coeffs)) * 0.01
            turn = Rotation.from_rotvec(rng.standard_normal(3) * 1e-3).as_matrix()
            c = rotate_spharm_coeffs(c.ravel(), turn, domain="parameter").reshape(3, -1)
            pose = _random_rotation(3, int(rng.integers(1000)))
            X.append((pose @ c).ravel())
        X = np.stack(X)
        mirrored = np.stack(
            [(np.diag([-1.0, 1.0, 1.0]) @ x.reshape(3, -1)).ravel() for x in X]
        )
        assert np.all(np.linalg.det(mirrored.reshape(12, 3, -1)[:, :, [3, 1, 2]]) < 0)
        reg = self._reg(sign_method="parameter")
        right = reg.fit_transform(X)
        left = reg.fit_transform(mirrored)
        assert right.std(axis=0).max() < 0.05
        assert left.std(axis=0).max() < 0.05

    def test_parameter_keeps_an_aligned_parameterization(self):
        # SPHARM-PDM's sphere is aligned to the ellipsoid with x the longest
        # axis: "parameter" turns it by nothing, as align_parameter=False does.
        from ktch.io import read_spharmpdm_coef, spharmpdm_to_sha_coeffs

        flat = spharmpdm_to_sha_coeffs(read_spharmpdm_coef(_COEF_PATH))
        kept = self._reg(align_parameter=False).fit_transform(flat)
        out = self._reg(sign_method="parameter").fit_transform(flat)
        assert_allclose(out, kept, atol=1e-5)

    def test_analysis_passes_sign_method(self):
        rng = np.random.default_rng(6)
        theta = np.arccos(rng.uniform(-1, 1, 500))
        phi = rng.uniform(0, 2 * np.pi, 500)
        raw_sha = SphericalHarmonicAnalysis(n_harmonics=3, registration=None)
        from ktch.harmonic._spherical_harmonic_analysis import (
            _real_sph_harm_basis_matrix,
        )

        X = _real_sph_harm_basis_matrix(3, theta, phi) @ rng.standard_normal((16, 3))
        tp = np.column_stack([theta, phi])
        raw = raw_sha.fit_transform([X], theta_phi=[tp])
        from_mesh = SphericalHarmonicAnalysis(
            n_harmonics=3, sign_method="codomain", scale=False
        ).fit_transform([X], theta_phi=[tp])
        assert_allclose(
            from_mesh,
            self._reg(sign_method="codomain").fit_transform(raw),
            atol=1e-10,
        )


class TestMoment:
    @pytest.mark.parametrize("scale", [True, False])
    def test_a_shape_without_extent(self, scale):
        # Its moments are 0/0 and read as zero. The rule decides nothing, and
        # registration behaves as without sign_method="shape": a clear
        # ValueError when scaling, coefficients otherwise.
        X = np.c_[np.ones((2, 1)), np.zeros((2, 11))]
        reg = SphericalHarmonicRegistration(
            method="moment", sign_method="shape", scale=scale
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            warnings.filterwarnings("ignore", "1 of 1 samples|2 of 2 samples")
            if scale:
                with pytest.raises(ValueError, match="near-zero centroid size"):
                    reg.fit_transform(X)
            else:
                assert reg.fit_transform(X).shape == X.shape

    def test_codomain_is_idempotent(self):
        # Coefficients already in the principal frame are not turned again.
        coeffs = EllipticFourierAnalysis(
            n_harmonics=6, registration="moment", sign_method="codomain"
        ).fit_transform(_wings())
        for flat in coeffs:
            again, _ = moment_register(flat, 2, scale=True, sign_method="codomain")
            assert_allclose(again, flat, atol=1e-12)

    @pytest.mark.parametrize("n_dim", [2, 3])
    def test_codomain_takes_the_rotation_nearest_the_identity(self, n_dim):
        X, r_theta = _disks(n_dim)
        raw = DiskHarmonicAnalysis(
            n_harmonics=3, n_dim=n_dim, registration=None
        ).fit_transform(X, r_theta=r_theta)
        out = DiskHarmonicAnalysis(
            n_harmonics=3, n_dim=n_dim, registration="moment", sign_method="codomain"
        ).fit_transform(X, r_theta=r_theta)
        for row_raw, row_out in zip(raw, out):
            a = row_raw.reshape(n_dim, -1)[:, 1:]
            b = row_out.reshape(n_dim, -1)[:, 1:]
            u, _, vt = np.linalg.svd(b @ a.T)
            rotation = u @ vt  # what moment applied, up to the scale
            for g in proper_sign_patterns(n_dim):
                assert np.trace(rotation) >= np.trace(g[:, None] * rotation) - 1e-9


def _right_handed(raw):
    """SPHARM coefficients with each degree-1 block made right-handed."""
    raw = np.array(raw, dtype=float)
    for row in raw:
        mat = row.reshape(3, -1)  # a view: the edit reaches raw
        if np.linalg.det(mat[:, [3, 1, 2]]) < 0:
            mat[:, 3] = -mat[:, 3]
    return raw


def _applied(raw, out, n_dim):
    """The codomain rotation that took each raw row to its output, up to scale."""
    rotations = []
    for row_raw, row_out in zip(raw, out):
        a = row_raw.reshape(n_dim, -1)[:, 1:]
        b = row_out.reshape(n_dim, -1)[:, 1:]
        u, _, vt = np.linalg.svd(b @ a.T)
        rotations.append(u @ vt)
    return rotations


def _moment_runs(family, n_dim, *, reverse=False):
    """Raw coefficients, ``moment`` with ``"parameter"``, and ``align_parameter=False``.

    ``reverse`` traces each outline backwards, or turns each disk over
    (``theta -> -theta``).
    """
    if family == "efa":
        X = _wings() if n_dim == 2 else _curves_3d()
        if reverse:
            X = [x[::-1] for x in X]

        def run(**kwargs):
            return EllipticFourierAnalysis(
                n_harmonics=6, n_dim=n_dim, **kwargs
            ).fit_transform(X)

    elif family == "dha":
        X, r_theta = _disks(n_dim)
        if reverse:
            r_theta = [np.column_stack([rt[:, 0], -rt[:, 1]]) for rt in r_theta]

        def run(**kwargs):
            return DiskHarmonicAnalysis(
                n_harmonics=3, n_dim=n_dim, **kwargs
            ).fit_transform(X, r_theta=r_theta)

    else:
        raw = _right_handed(TestSphericalHarmonic._raw())

        def run(registration, **kwargs):
            if registration is None:
                return raw
            return SphericalHarmonicRegistration(
                method=registration, **kwargs
            ).fit_transform(raw)

    return (
        run(registration=None),
        run(registration="moment", sign_method="parameter"),
        run(registration="first_order", align_parameter=False),
    )


# The reference runs of align_parameter=False on the random disks, whose
# directions are mixed, warn; the warning is not what these tests check.
@pytest.mark.filterwarnings("ignore:The samples run in both directions")
class TestMomentParameter:
    @pytest.mark.parametrize(
        "family, n_dim, reverse",
        [
            ("efa", 2, False),
            ("efa", 2, True),
            ("efa", 3, False),
            ("dha", 2, False),
            ("dha", 2, True),
            ("dha", 3, False),
            ("spharm", 3, False),
        ],
    )
    def test_the_rotation_is_the_one_nearest_align_parameter_false(
        self, family, n_dim, reverse
    ):
        raw, out, kept = _moment_runs(family, n_dim, reverse=reverse)
        for c, t in zip(_applied(raw, out, n_dim), _applied(raw, kept, n_dim)):
            best = np.trace(c @ t.T)
            for g in proper_sign_patterns(n_dim):
                assert best >= np.trace((g[:, None] * c) @ t.T) - 1e-9

    @pytest.mark.parametrize("family", ["efa", "dha"])
    def test_a_clockwise_input_is_decided_with_the_same_rotation(self, family):
        # Traced backwards, the first-order block is M1 diag(1, -1) and the
        # frame of align_parameter=False is the same.
        raw, out, _ = _moment_runs(family, 2)
        raw_r, out_r, _ = _moment_runs(family, 2, reverse=True)
        for c, c_r in zip(_applied(raw, out, 2), _applied(raw_r, out_r, 2)):
            assert_allclose(c_r, c, atol=1e-9)

    def test_it_does_not_depend_on_the_pose(self):
        X = _wings()
        efa = EllipticFourierAnalysis(
            n_harmonics=6, registration="moment", sign_method="parameter"
        )
        out = efa.fit_transform(X)
        Q = _random_rotation(2, 3)
        assert_allclose(efa.fit_transform([x @ Q.T for x in X]), out, atol=1e-10)
        raw = _right_handed(TestSphericalHarmonic._raw())
        reg = SphericalHarmonicRegistration(method="moment", sign_method="parameter")
        out = reg.fit_transform(raw)
        posed = rotate_spharm_coeffs(raw, _random_rotation(3, 5), domain="codomain")
        assert_allclose(reg.fit_transform(posed), out, atol=1e-10)
        assert_allclose(reg.fit_transform(out), out, atol=1e-10)

    def test_a_flip_applied_twice_is_applied_once(self):
        # The anchor is the parameterization, which a flip of the codomain
        # does not move: the second registration undoes the first flip.
        raw = _right_handed(TestSphericalHarmonic._raw())
        reg = SphericalHarmonicRegistration(
            method="moment", sign_method="parameter", flip=(1, -1, -1)
        )
        once = reg.fit_transform(raw)
        assert_allclose(reg.fit_transform(once), once, atol=1e-10)

    def test_no_frame_raises(self):
        def reg(**kwargs):
            return SphericalHarmonicRegistration(
                method="moment", sign_method="parameter", **kwargs
            )

        raw = _right_handed(TestSphericalHarmonic._raw(n=1))
        left = raw.copy()
        left.reshape(3, -1)[:, 3] *= -1
        with pytest.raises(
            ValueError, match="registration='moment': the degree-1 columns form a left"
        ):
            reg().fit_transform(left)
        flat = raw.copy()
        flat.reshape(3, -1)[:, [1, 2]] = 0.0
        with pytest.raises(ValueError, match="which is flat here. Use sign_method"):
            reg().fit_transform(flat)
        with pytest.raises(ValueError, match="n_dim=3 only"):
            reg(n_dim=2).fit(raw.reshape(3, -1)[:2].reshape(1, -1))


def _run(est):
    if isinstance(est, EllipticFourierAnalysis):
        return est.fit_transform(_wings(1))
    if isinstance(est, DiskHarmonicAnalysis):
        X, r_theta = _disks(3, n=1, n_harmonics=2)
        return est.fit_transform(X, r_theta=r_theta)
    return est.fit_transform(np.random.default_rng(0).standard_normal((1, 48)))


_ESTIMATORS = {
    "efa": (lambda **k: EllipticFourierAnalysis(n_harmonics=4, **k), "registration"),
    "dha": (
        lambda **k: DiskHarmonicAnalysis(n_harmonics=2, n_dim=3, **k),
        "registration",
    ),
    "spharm": (lambda **k: SphericalHarmonicRegistration(**k), "method"),
}


class TestValidation:
    @pytest.mark.parametrize("name", list(_ESTIMATORS))
    def test_unknown_values(self, name):
        make, key = _ESTIMATORS[name]
        with pytest.raises(ValueError, match="sign_method must be one of"):
            _run(make(sign_method="pose"))
        # Checked without registration too: a mistake shows before
        # registration is switched on.
        with pytest.raises(ValueError, match="sign_method must be one of"):
            _run(make(sign_method="pose", **{key: None}))

    @pytest.mark.parametrize("name", list(_ESTIMATORS))
    def test_sign_method_is_keyword_only(self, name):
        import inspect

        make, _ = _ESTIMATORS[name]
        parameters = inspect.signature(type(make())).parameters
        for name in ("reversal", "sign_method", "sign_axes", "flip"):
            assert parameters[name].kind is inspect.Parameter.KEYWORD_ONLY

    @pytest.mark.parametrize("name", list(_ESTIMATORS))
    @pytest.mark.parametrize("flip", ["x", (True, True), (1, 1, 1, 1), 9])
    def test_flip_values_are_checked_without_registration(self, name, flip):
        make, key = _ESTIMATORS[name]
        with pytest.raises(ValueError, match="flip"):
            _run(make(flip=flip, **{key: None}))

    @pytest.mark.parametrize("name", list(_ESTIMATORS))
    def test_moment_accepts_every_sign_method(self, name):
        make, key = _ESTIMATORS[name]
        for sign_method in ("auto", "parameter", "codomain", "shape"):
            _run(make(sign_method=sign_method, **{key: "moment"}))

    @pytest.mark.parametrize("name", list(_ESTIMATORS))
    @pytest.mark.parametrize("sign_axes", [{0}, np.array(0), (5,), (0, 0), "0"])
    def test_sign_axes_values_are_checked_without_registration(self, name, sign_axes):
        make, key = _ESTIMATORS[name]
        with pytest.raises(ValueError, match="sign_axes"):
            _run(make(sign_axes=sign_axes, **{key: None}))

    @pytest.mark.parametrize("name", list(_ESTIMATORS))
    @pytest.mark.parametrize("sign_axes", [(0, 0), (5,), (True,), "0", (), (0.5,), 1])
    def test_sign_axes_are_distinct_axis_indices(self, name, sign_axes):
        make, _ = _ESTIMATORS[name]
        with pytest.raises(ValueError, match="sign_axes must be"):
            _run(make(sign_method="shape", sign_axes=sign_axes))

    @pytest.mark.parametrize("name", ["efa3d", "dha"])
    def test_sign_axes_cannot_name_the_normal_of_a_planar_frame(self, name):
        # The candidates keep the running direction (the disk's orientation),
        # so the side that faces +z is not chosen.
        make = {
            "efa3d": lambda **k: EllipticFourierAnalysis(n_harmonics=4, n_dim=3, **k),
            "dha": _ESTIMATORS["dha"][0],
        }[name]
        key = "registration"

        def run(est):
            if name == "efa3d":
                return est.fit_transform(_curves_3d(1, n_harmonics=4))
            return _run(est)

        with pytest.raises(ValueError, match="axis 2"):
            run(make(sign_method="shape", sign_axes=(0, 2)))
        run(make(sign_method="shape", sign_axes=(2,), **{key: "moment"}))

    @pytest.mark.parametrize("name", list(_ESTIMATORS))
    def test_align_parameter_false_takes_auto_only(self, name):
        make, _ = _ESTIMATORS[name]
        with pytest.raises(ValueError, match="leaves nothing to choose"):
            _run(make(sign_method="codomain", align_parameter=False))


def _efa_action(coeffs, signs, n_dim, n_harmonics):
    """The residual element with codomain ``signs`` on flat EFA coefficients."""
    shift, reverse = signs[0] < 0, signs[0] != signs[1]
    mats = np.array(coeffs).reshape(len(coeffs), n_dim, 2, n_harmonics + 1)
    k = np.arange(n_harmonics + 1)
    factor = np.where(k > 0, (-1.0) ** k if shift else 1.0, 1.0)
    out = mats * factor
    out[:, :, :, 1:] *= np.asarray(signs)[None, :, None, None]
    if reverse:
        out[:, :, 1, 1:] *= -1.0
    return out.reshape(len(coeffs), -1)


def _dha_action(coeffs, signs, n_dim, n_harmonics):
    """The residual element with codomain ``signs`` on flat DHA coefficients."""
    shift, reverse = signs[0] < 0, signs[0] != signs[1]
    mats = (
        np.array(coeffs).reshape(len(coeffs), n_dim, -1)
        * np.asarray(signs)[None, :, None]
    )
    for n in range(n_harmonics + 1):
        for m in range(-n, n + 1):
            col = n * n + n + m
            if shift:
                mats[:, :, col] *= (-1.0) ** abs(m)
            if reverse and m < 0:
                mats[:, :, col] *= -1.0
    return mats.reshape(len(coeffs), -1)


class TestFlip:
    @pytest.mark.parametrize(
        "n_dim, signs",
        [(2, (-1, -1)), (3, (-1, -1, 1)), (3, (1, -1, -1)), (3, (-1, 1, -1))],
    )
    def test_efa_flip_is_the_residual_element(self, n_dim, signs):
        X = _wings() if n_dim == 2 else _curves_3d()
        base = EllipticFourierAnalysis(n_harmonics=6, n_dim=n_dim).fit_transform(X)
        efa = EllipticFourierAnalysis(n_harmonics=6, n_dim=n_dim, flip=signs)
        flipped = efa.fit_transform(X)
        assert_allclose(flipped, _efa_action(base, signs, n_dim, 6), atol=1e-12)
        report = canonical_form_report(efa, flipped)
        assert report.label.tolist() == ["canonical"] * len(X)

    def test_efa_identity_flip_changes_nothing(self):
        X = _wings()
        base = EllipticFourierAnalysis(n_harmonics=6).fit_transform(X)
        same = EllipticFourierAnalysis(n_harmonics=6, flip=(1, 1)).fit_transform(X)
        np.testing.assert_array_equal(same, base)

    def test_efa_flip_turns_psi(self):
        X = _wings(2)
        kwargs = {"n_harmonics": 6, "return_transform": True}
        base = EllipticFourierAnalysis(**kwargs).fit_transform(X)
        flipped = EllipticFourierAnalysis(flip=(-1, -1), **kwargs).fit_transform(X)
        assert_allclose(np.cos(flipped[:, -2] - base[:, -2]), -1.0, atol=1e-12)

    @pytest.mark.parametrize(
        "n_dim, signs",
        [(2, (-1, -1)), (3, (-1, -1, 1)), (3, (1, -1, -1)), (3, (-1, 1, -1))],
    )
    def test_dha_flip_is_the_residual_element(self, n_dim, signs):
        X, r_theta = _disks(n_dim)
        base = DiskHarmonicAnalysis(n_harmonics=3, n_dim=n_dim).fit_transform(
            X, r_theta=r_theta
        )
        dha = DiskHarmonicAnalysis(n_harmonics=3, n_dim=n_dim, flip=signs)
        flipped = dha.fit_transform(X, r_theta=r_theta)
        assert_allclose(flipped, _dha_action(base, signs, n_dim, 3), atol=1e-12)
        report = canonical_form_report(dha, flipped)
        assert report.label.tolist() == ["canonical"] * len(X)

    @pytest.mark.parametrize("signs", [(-1, -1, 1), (1, -1, -1), (-1, 1, -1)])
    def test_dha_flip_twice_gives_back_the_registration(self, signs):
        # sign_method="parameter" keeps a registered input as it is. The same
        # flip applied again therefore undoes the first.
        X, r_theta = _disks(3)
        dha = DiskHarmonicAnalysis(n_harmonics=3, n_dim=3, flip=signs)
        once = np.asarray(dha.fit_transform(X, r_theta=r_theta))
        surfaces = [
            _disk_harm_basis_matrix(3, rt[:, 0], rt[:, 1]) @ c.reshape(3, -1).T
            for c, rt in zip(once, r_theta)
        ]
        twice = dha.fit_transform(surfaces, r_theta=r_theta)
        base = DiskHarmonicAnalysis(n_harmonics=3, n_dim=3).fit_transform(
            X, r_theta=r_theta
        )
        assert_allclose(twice, base, atol=1e-9)

    @pytest.mark.parametrize("index", [0, 1, 2, 3])
    def test_spharm_flip_index_and_signs(self, index):
        raw = TestSphericalHarmonic._raw()
        reg = TestSphericalHarmonic._reg
        base = reg().fit_transform(raw)
        signs = SPHARM_PDM_FLIP_SIGNS[index]
        by_index = reg(flip=index).fit_transform(raw)
        by_signs = reg(flip=signs).fit_transform(raw)
        np.testing.assert_array_equal(by_index, by_signs)
        expected = rotate_spharm_coeffs(
            base, np.diag(np.asarray(signs, dtype=float)), domain="coupled"
        )
        assert_allclose(by_signs, expected, atol=1e-10)
        report = canonical_form_report(reg(), by_signs)
        assert report.label.tolist() == ["canonical"] * len(raw)

    @pytest.mark.parametrize(
        "sign_method, twice_is",
        [("auto", "back"), ("parameter", "back"), ("shape", "same")],
    )
    def test_spharm_flip_twice(self, sign_method, twice_is):
        # "parameter" ("auto") keeps a registered input as it is, and a second
        # flip undoes the first. "shape" decides from the shape and applies the
        # flip to the same choice again.
        raw = TestSphericalHarmonic._raw()
        reg = TestSphericalHarmonic._reg(sign_method=sign_method, flip=1)
        once = reg.fit_transform(raw)
        twice = reg.fit_transform(once)
        base = TestSphericalHarmonic._reg(sign_method=sign_method).fit_transform(raw)
        assert_allclose(twice, base if twice_is == "back" else once, atol=1e-9)

    def test_moment_flip_is_on_the_codomain(self):
        X = _wings()
        base = EllipticFourierAnalysis(n_harmonics=6, registration="moment")
        flipped = EllipticFourierAnalysis(
            n_harmonics=6, registration="moment", flip=(-1, -1)
        )
        assert_allclose(flipped.fit_transform(X), -base.fit_transform(X), atol=1e-12)
        raw = TestSphericalHarmonic._raw()
        m = SphericalHarmonicRegistration(method="moment").fit_transform(raw)
        mf = SphericalHarmonicRegistration(
            method="moment", flip=(1, -1, -1)
        ).fit_transform(raw)
        signs = np.repeat([1.0, -1.0, -1.0], mf.shape[1] // 3)
        assert_allclose(mf, m * signs, atol=1e-12)

    @pytest.mark.parametrize(
        "make, flip, match",
        [
            (lambda f: EllipticFourierAnalysis(n_harmonics=4, flip=f), (-1, 1), "odd"),
            (
                lambda f: EllipticFourierAnalysis(n_harmonics=4, flip=f),
                (1, 1, 1),
                "2 signs",
            ),
            (
                lambda f: EllipticFourierAnalysis(n_harmonics=4, flip=f),
                (2, 1),
                "2 signs",
            ),
            (
                lambda f: EllipticFourierAnalysis(n_harmonics=4, flip=f),
                1,
                "SPHARM first_order only",
            ),
            (
                lambda f: EllipticFourierAnalysis(
                    n_harmonics=4, align_parameter=False, flip=f
                ),
                (-1, -1),
                "leaves nothing to choose",
            ),
            (lambda f: SphericalHarmonicRegistration(flip=f), 4, "odd"),
            (lambda f: SphericalHarmonicRegistration(flip=f), 8, "0-7"),
            (
                lambda f: SphericalHarmonicRegistration(method="moment", flip=f),
                1,
                "SPHARM first_order only",
            ),
            (
                lambda f: DiskHarmonicAnalysis(n_harmonics=2, n_dim=3, flip=f),
                (-1, -1, -1),
                "odd",
            ),
        ],
    )
    def test_errors(self, make, flip, match):
        with pytest.raises(ValueError, match=match):
            _run(make(flip))


def _skewness(points, weights):
    """gamma_i = m3_i / m2_i**1.5 of each axis over the weights."""
    w = weights / weights.sum()
    centered = points - w @ points
    return (w @ centered**3) / (w @ centered**2) ** 1.5


def _skewed_cloud(n_dim, seed):
    """Points whose axis skewness is about (-2, 1, -0.5)[:n_dim]."""
    rng = np.random.default_rng(seed)
    shapes = (1.0, 4.0, 16.0)[:n_dim]
    signs = (-1.0, 1.0, -1.0)[:n_dim]
    return np.column_stack([s * rng.gamma(k, size=2000) for k, s in zip(shapes, signs)])


class TestShapeScores:
    @pytest.mark.parametrize("n_dim", [2, 3])
    def test_the_axes_of_largest_skewness_are_made_positive(self, n_dim):
        points = _skewed_cloud(n_dim, 0)
        patterns = np.array(proper_sign_patterns(n_dim))
        scores = _shape_scores(points, np.ones(len(points)), patterns, tol=1e-9)
        assert scores.sum() == 1
        gamma = _skewness(points * patterns[scores.argmax()], np.ones(len(points)))
        # 2D: the axis of largest |gamma|; 3D: the two of largest |gamma|.
        assert np.all(gamma[: max(1, n_dim - 1)] > 0)

    @pytest.mark.parametrize("n_dim", [2, 3])
    def test_the_choice_moves_with_the_shape(self, n_dim):
        points = _skewed_cloud(n_dim, 1)
        weights = np.ones(len(points))
        patterns = np.array(proper_sign_patterns(n_dim))
        kept = patterns[_shape_scores(points, weights, patterns, tol=1e-9).argmax()]
        for g in patterns:
            moved = _shape_scores(points * g, weights, patterns, tol=1e-9)
            np.testing.assert_array_equal(patterns[moved.argmax()], kept * g)

    def test_a_centrally_symmetric_shape_is_decided_by_order_four(self):
        # Odd moments vanish and, along the principal axes, so do the cross
        # moments of order 2: only order 4 tells the candidates apart.
        rng = np.random.default_rng(3)
        p = rng.standard_normal((300, 3)) @ rng.standard_normal((3, 3))
        p = np.vstack([p, -p])
        p = p @ np.linalg.eigh(p.T @ p)[1]
        weights = np.ones(len(p))
        patterns = np.array(proper_sign_patterns(3))
        scores = _shape_scores(p, weights, patterns, tol=1e-9)
        assert scores.sum() == 1
        assert _shape_scores(p, weights, patterns, tol=1e-9, max_order=3).sum() == 4
        kept = patterns[scores.argmax()]
        for g in patterns:
            moved = _shape_scores(p * g, weights, patterns, tol=1e-9)
            np.testing.assert_array_equal(patterns[moved.argmax()], kept * g)

    def test_a_shape_with_every_symmetry_keeps_every_candidate(self):
        p = np.random.default_rng(4).standard_normal((200, 3))
        patterns = np.array(proper_sign_patterns(3))
        symmetric = np.vstack([p * g for g in patterns])
        scores = _shape_scores(symmetric, np.ones(len(symmetric)), patterns, tol=1e-9)
        np.testing.assert_array_equal(scores, np.ones(4))

    def test_statistics_at_or_below_tol_decide_nothing(self):
        points = _skewed_cloud(3, 5)
        patterns = np.array(proper_sign_patterns(3))
        scores = _shape_scores(points, np.ones(len(points)), patterns, tol=10.0)
        np.testing.assert_array_equal(scores, np.ones(4))

    def test_named_axes_are_decided_in_their_order(self):
        # Skewness about (-2, -1, -0.5): the default makes axes 0 and 1
        # positive and leaves axis 2 negative; naming (2, 0) makes axes 2 and 0
        # positive and leaves axis 1 negative.
        points = -np.abs(_skewed_cloud(3, 6))
        weights = np.ones(len(points))
        patterns = np.array(proper_sign_patterns(3))
        for axes, positive, negative in (((2, 0), [0, 2], 1), (None, [0, 1], 2)):
            scores = _shape_scores(points, weights, patterns, tol=1e-9, axes=axes)
            assert scores.sum() == 1
            gamma = _skewness(points * patterns[scores.argmax()], weights)
            assert np.all(gamma[positive] > 0) and gamma[negative] < 0

    def test_a_named_axis_at_or_below_tol_passes_to_the_next(self):
        # |gamma_2| = 0.5 is below tol, and axis 0 decides; the second bit is
        # left to the hierarchy, whose third order includes the skewness of
        # axis 1, which was not named.
        points = -np.abs(_skewed_cloud(3, 7))
        weights = np.ones(len(points))
        patterns = np.array(proper_sign_patterns(3))
        scores = _shape_scores(points, weights, patterns, tol=0.7, axes=(2, 0))
        assert scores.sum() == 1
        gamma = _skewness(points * patterns[scores.argmax()], weights)
        assert gamma[0] > 0 and gamma[1] > 0


class TestShapeSampling:
    def test_dha_tables_reproduce_the_basis_and_its_derivatives(self):
        radial, d_radial, select, angular, d_angular, _ = _dha_shape_tables(3, 9, 12)
        x, _ = np.polynomial.legendre.leggauss(9)
        r, theta = np.meshgrid(
            (x + 1) / 2, 2 * np.pi * np.arange(12) / 12, indexing="ij"
        )
        c = np.random.default_rng(0).standard_normal((3, 16))
        h = 1e-6

        def basis(dr=0.0, dt=0.0):
            return _disk_harm_basis_matrix(3, r.ravel() + dr, theta.ravel() + dt) @ c.T

        def separable(rad, ang):
            return ((rad[None] * c[:, None, :]) @ select @ ang.T).reshape(3, -1).T

        assert_allclose(separable(radial, angular), basis(), atol=1e-13)
        assert_allclose(
            separable(d_radial, angular),
            (basis(dr=h) - basis(dr=-h)) / (2 * h),
            atol=1e-7,
        )
        assert_allclose(
            separable(radial, d_angular),
            (basis(dt=h) - basis(dt=-h)) / (2 * h),
            atol=1e-7,
        )

    def test_spharm_tables_reproduce_the_basis_and_its_derivatives(self):
        polar, d_polar, select, azimuthal, d_azimuthal, _ = _spharm_shape_tables(
            4, 9, 16
        )
        x, _ = np.polynomial.legendre.leggauss(9)
        theta, phi = np.meshgrid(
            np.arccos(x), 2 * np.pi * np.arange(16) / 16, indexing="ij"
        )
        c = np.random.default_rng(1).standard_normal((3, 25))
        h = 1e-6

        def basis(dt=0.0, dp=0.0):
            return (
                _real_sph_harm_basis_matrix(4, theta.ravel() + dt, phi.ravel() + dp)
                @ c.T
            )

        def separable(pol, azi):
            return ((pol[None] * c[:, None, :]) @ select @ azi.T).reshape(3, -1).T

        assert_allclose(separable(polar, azimuthal), basis(), atol=1e-13)
        assert_allclose(
            separable(d_polar, azimuthal),
            (basis(dt=h) - basis(dt=-h)) / (2 * h),
            atol=1e-7,
        )
        assert_allclose(
            separable(polar, d_azimuthal),
            (basis(dp=h) - basis(dp=-h)) / (2 * h),
            atol=1e-7,
        )

    def test_the_measure_is_the_area(self):
        # The unit sphere (degree 1 only) has area 4 pi.
        sphere = np.zeros((3, 4))
        sphere[:, [3, 1, 2]] = np.eye(3) * np.sqrt(4 * np.pi / 3)  # x, y, z
        _, weights = _sampled(_spharm_shape_chunks, sphere)
        assert weights.sum() == pytest.approx(4 * np.pi, rel=1e-12)
        # The (1, +-1) modes map the disk to (R(r) cos theta, R(r) sin theta)
        # with R increasing on [0, 1]: a disk of radius R(1).
        disk = np.zeros((2, 4))
        disk[0, 3] = disk[1, 1] = 1.0  # m=+1 -> x, m=-1 -> y
        radius = _disk_harm_basis_matrix(1, np.array([1.0]), np.array([0.0]))[0, 3]
        _, weights = _sampled(_dha_shape_chunks, disk)
        assert weights.sum() == pytest.approx(np.pi * radius**2, rel=1e-12)


def _in_plane_axis_is_positive(gamma):
    """The x or y axis of larger |gamma| has gamma > 0 (2D: either axis)."""
    in_plane = gamma[:2]
    return in_plane[np.argmax(np.abs(in_plane))] > 0


def _odd_outlines(n=3, seed=7):
    """Closed 2D outlines of odd harmonics only: x(t + pi) = -x(t)."""
    rng = np.random.default_rng(seed)
    t = 2 * np.pi * np.arange(200) / 200
    k = np.array([1, 3, 5])
    out = []
    for _ in range(n):
        c = rng.standard_normal((2, 2, 3)) * np.array([3.0, 0.6, 0.3])
        X = (c[:, 0] @ np.cos(np.outer(k, t)) + c[:, 1] @ np.sin(np.outer(k, t))).T
        out.append(np.vstack([X, X[:1]]))
    return out


class TestShape:
    @pytest.mark.parametrize("n_dim", [2, 3])
    def test_efa_does_not_depend_on_the_start_point_or_the_pose(self, n_dim):
        efa = EllipticFourierAnalysis(n_harmonics=6, n_dim=n_dim, sign_method="shape")
        X = _wings() if n_dim == 2 else _curves_3d()
        out = efa.fit_transform(X)
        rolled = [_roll(x, 17 + 13 * i) for i, x in enumerate(X)]
        assert_allclose(efa.fit_transform(rolled), out, atol=1e-9)
        Q = _random_rotation(n_dim, 3)
        harmonics = np.ones(2 * n_dim * 7, dtype=bool)
        harmonics[::7] = False  # the offsets are kept as they are
        assert_allclose(
            efa.fit_transform([x @ Q.T for x in X])[:, harmonics],
            out[:, harmonics],
            atol=1e-9,
        )

    @pytest.mark.parametrize("n_dim", [2, 3])
    def test_efa_makes_the_skewness_positive(self, n_dim):
        # In 3D the candidates keep the running direction: the axis is x or
        # y, and the side of the plane that faces +z is the input's.
        efa = EllipticFourierAnalysis(n_harmonics=6, n_dim=n_dim, sign_method="shape")
        X = _wings() if n_dim == 2 else _curves_3d()
        out = efa.fit_transform(X)
        for row in out:
            gamma = _skewness(*_sampled(_efa_shape_chunks, row.reshape(n_dim, -1)))
            assert _in_plane_axis_is_positive(gamma)
        report = canonical_form_report(efa, out)
        assert report.label.tolist() == ["canonical"] * len(X)

    def test_efa_a_centrally_symmetric_outline_falls_back_to_codomain(self):
        # The half turn maps such an outline onto itself. No statistic tells
        # the two candidates apart.
        X = _odd_outlines()
        shape = EllipticFourierAnalysis(n_harmonics=6, sign_method="shape")
        codomain = EllipticFourierAnalysis(n_harmonics=6, sign_method="codomain")
        with pytest.warns(UserWarning, match="3 of 3 samples were not decided"):
            out = shape.fit_transform(X)
        assert_allclose(out, codomain.fit_transform(X), atol=1e-12)

    def test_efa_3d_reads_cross_moments_of_a_centrally_symmetric_curve(self):
        # Odd harmonics only: x(t + pi) = -x(t) and every skewness is 0. The
        # half turn about the normal changes the sign of the xz and yz moments.
        curves = []
        rng = np.random.default_rng(8)
        t = 2 * np.pi * np.arange(240) / 240
        k = np.array([1, 3, 5])
        for _ in range(3):
            c = rng.standard_normal((3, 2, 3)) * np.array([3.0, 0.6, 0.3])
            X = (c[:, 0] @ np.cos(np.outer(k, t)) + c[:, 1] @ np.sin(np.outer(k, t))).T
            curves.append(np.vstack([X, X[:1]]))
        efa = EllipticFourierAnalysis(n_harmonics=6, n_dim=3, sign_method="shape")
        out = efa.fit_transform(curves)
        for row in out:
            gamma = _skewness(*_sampled(_efa_shape_chunks, row.reshape(3, -1)))
            assert np.all(np.abs(gamma) < 1e-9)
        Q = _random_rotation(3, 9)
        harmonics = np.ones(6 * 7, dtype=bool)
        harmonics[::7] = False
        assert_allclose(
            efa.fit_transform([x @ Q.T for x in curves])[:, harmonics],
            out[:, harmonics],
            atol=1e-9,
        )
        rolled = [_roll(x, 31 + 7 * i) for i, x in enumerate(curves)]
        assert_allclose(efa.fit_transform(rolled), out, atol=1e-9)

    @pytest.mark.parametrize("n_dim", [2, 3])
    def test_dha_does_not_depend_on_the_disk_origin_or_the_pose(self, n_dim):
        dha = DiskHarmonicAnalysis(n_harmonics=3, n_dim=n_dim, sign_method="shape")
        X, r_theta = _disks(n_dim)
        out = dha.fit_transform(X, r_theta=r_theta)
        for alpha in (0.9, 2.5, -1.7):
            turned = [np.column_stack([rt[:, 0], rt[:, 1] + alpha]) for rt in r_theta]
            assert_allclose(dha.fit_transform(X, r_theta=turned), out, atol=1e-9)
        Q = _random_rotation(n_dim, 4)
        assert_allclose(
            dha.fit_transform([x @ Q.T for x in X], r_theta=r_theta), out, atol=1e-9
        )
        for row in out:
            gamma = _skewness(*_sampled(_dha_shape_chunks, row.reshape(n_dim, -1)))
            assert _in_plane_axis_is_positive(gamma)
        report = canonical_form_report(dha, out)
        assert report.label.tolist() == ["canonical"] * len(X)

    def test_spharm_does_not_depend_on_the_parameterization_or_the_pose(self):
        raw = TestSphericalHarmonic._raw()
        reg = TestSphericalHarmonic._reg(sign_method="shape")
        out = reg.fit_transform(raw)
        turned = np.stack(
            [
                rotate_spharm_coeffs(c, _random_rotation(3, 10 + i), domain="parameter")
                for i, c in enumerate(raw)
            ]
        )
        assert_allclose(reg.fit_transform(turned), out, atol=1e-9)
        posed = rotate_spharm_coeffs(raw, _random_rotation(3, 5), domain="codomain")
        assert_allclose(reg.fit_transform(posed), out, atol=1e-9)
        for row in out:
            gamma = _skewness(*_sampled(_spharm_shape_chunks, row.reshape(3, -1)))
            assert np.all(gamma[np.argsort(-np.abs(gamma))[:2]] > 0)
        report = canonical_form_report(reg, out)
        assert report.label.tolist() == ["canonical"] * len(raw)

    def test_spharm_every_residual_element_gives_the_same_registration(self):
        # R(h . R(x)) = R(x): the shape, not the input, decides. The whole
        # orbit of the residual group registers to one element of it.
        reg = TestSphericalHarmonic._reg(sign_method="shape")
        registered = reg.fit_transform(TestSphericalHarmonic._raw())
        for g in proper_sign_patterns(3):
            moved = rotate_spharm_coeffs(registered, np.diag(g), domain="coupled")
            assert_allclose(reg.fit_transform(moved), registered, atol=1e-9)

    def test_spharm_reads_cross_moments_of_a_centrally_symmetric_surface(self):
        # Odd degrees only: x(-p) = -x(p), and every skewness is 0.
        raw = TestSphericalHarmonic._raw()
        mat = raw.reshape(len(raw), 3, -1)
        for l in (0, 2, 4):
            mat[:, :, l * l : (l + 1) ** 2] = 0.0
        raw = mat.reshape(len(raw), -1)
        reg = TestSphericalHarmonic._reg(sign_method="shape")
        out = reg.fit_transform(raw)
        for row in out:
            gamma = _skewness(*_sampled(_spharm_shape_chunks, row.reshape(3, -1)))
            assert np.all(np.abs(gamma) < 1e-9)
        posed = rotate_spharm_coeffs(raw, _random_rotation(3, 6), domain="codomain")
        assert_allclose(reg.fit_transform(posed), out, atol=1e-9)
        turned = rotate_spharm_coeffs(raw, _random_rotation(3, 7), domain="parameter")
        assert_allclose(reg.fit_transform(turned), out, atol=1e-9)

    def test_a_large_sign_tol_leaves_the_choice_to_codomain(self):
        # sign_tol is internal; the kernel takes it as an argument.
        raw = TestSphericalHarmonic._raw()

        def register(row, **kwargs):
            return _register_spharm_coef(
                row, 3, "first_order", scale=False, scale_method=None, **kwargs
            )[0]

        for row in raw:
            assert_allclose(
                register(row, sign_method="shape", sign_tol=10.0),
                register(row, sign_method="codomain"),
            )

    @pytest.mark.parametrize("n_dim", [2, 3])
    def test_moment_makes_the_skewness_positive(self, n_dim):
        # The two axes of largest |gamma| in 3D (the four proper sign
        # patterns), the one of largest |gamma| in 2D. The pose does not
        # matter; the start point only to the accuracy of the quadrature,
        # since moment keeps the input's parameterization.
        X = _wings() if n_dim == 2 else _curves_3d()
        efa = EllipticFourierAnalysis(
            n_harmonics=6, n_dim=n_dim, registration="moment", sign_method="shape"
        )
        out = efa.fit_transform(X)
        for row in out:
            gamma = _skewness(*_sampled(_efa_shape_chunks, row.reshape(n_dim, -1)))
            assert np.all(gamma[np.argsort(-np.abs(gamma))[: max(1, n_dim - 1)]] > 0)
        Q = _random_rotation(n_dim, 3)
        assert_allclose(efa.fit_transform([x @ Q.T for x in X]), out, atol=1e-12)
        raw = EllipticFourierAnalysis(
            n_harmonics=6, n_dim=n_dim, registration=None
        ).fit_transform(X)
        rolled_X = [_roll(x, 17 + 13 * i) for i, x in enumerate(X)]
        raw_rolled = EllipticFourierAnalysis(
            n_harmonics=6, n_dim=n_dim, registration=None
        ).fit_transform(rolled_X)
        out_rolled = efa.fit_transform(rolled_X)

        def rotation(a, b):
            a = a.reshape(n_dim, -1)[:, 1:]
            b = b.reshape(n_dim, -1)[:, 1:]
            u, _, vt = np.linalg.svd(b @ a.T)
            return u @ vt  # what moment applied, up to the scale

        for a, b, a_r, b_r in zip(raw, out, raw_rolled, out_rolled):
            assert_allclose(rotation(a_r, b_r), rotation(a, b), atol=1e-8)

    def test_moment_spharm_does_not_depend_on_the_pose(self):
        raw = TestSphericalHarmonic._raw()
        reg = SphericalHarmonicRegistration(method="moment", sign_method="shape")
        out = reg.fit_transform(raw)
        posed = rotate_spharm_coeffs(raw, _random_rotation(3, 5), domain="codomain")
        assert_allclose(reg.fit_transform(posed), out, atol=1e-12)
        for row in out:
            gamma = _skewness(*_sampled(_spharm_shape_chunks, row.reshape(3, -1)))
            assert np.all(gamma[np.argsort(-np.abs(gamma))[:2]] > 0)

    @pytest.mark.parametrize("n_dim", [2, 3])
    def test_moment_auto_is_shape(self, n_dim):
        def both(make, *args, **kwargs):
            return [
                make(sign_method).fit_transform(*args, **kwargs)
                for sign_method in ("auto", "shape")
            ]

        X = _wings() if n_dim == 2 else _curves_3d()
        np.testing.assert_array_equal(
            *both(
                lambda sign_method: EllipticFourierAnalysis(
                    n_harmonics=6,
                    n_dim=n_dim,
                    registration="moment",
                    sign_method=sign_method,
                ),
                X,
            )
        )
        X, r_theta = _disks(n_dim)
        np.testing.assert_array_equal(
            *both(
                lambda sign_method: DiskHarmonicAnalysis(
                    n_harmonics=3,
                    n_dim=n_dim,
                    registration="moment",
                    sign_method=sign_method,
                ),
                X,
                r_theta=r_theta,
            )
        )
        raw = TestSphericalHarmonic._raw()
        if n_dim == 2:
            raw = raw.reshape(len(raw), 3, -1)[:, :2].reshape(len(raw), -1)
        np.testing.assert_array_equal(
            *both(
                lambda sign_method: SphericalHarmonicRegistration(
                    n_dim=n_dim, method="moment", sign_method=sign_method
                ),
                raw,
            )
        )

    def test_moment_auto_warns_with_the_rule_it_resolves_to(self):
        # A centrally symmetric outline: no statistic of the shape tells the
        # two candidates apart, and "auto" falls back to "codomain".
        efa = EllipticFourierAnalysis(n_harmonics=6, registration="moment")
        with pytest.warns(
            UserWarning,
            match="3 of 3 samples were not decided by sign_method='shape'",
        ):
            efa.fit_transform(_odd_outlines())


class TestSignAxes:
    def test_efa_decides_by_the_named_axis(self):
        # The wings' skewness is large along y and small along x (the major
        # axis); naming x decides by the direction of the major axis.
        X = _wings()
        named = EllipticFourierAnalysis(
            n_harmonics=6, sign_method="shape", sign_axes=(0,)
        )
        out = named.fit_transform(X)
        default = EllipticFourierAnalysis(
            n_harmonics=6, sign_method="shape"
        ).fit_transform(X)
        for row, row_default in zip(out, default):
            gamma = _skewness(*_sampled(_efa_shape_chunks, row.reshape(2, -1)))
            assert gamma[0] > 0
            assert abs(gamma[0]) < abs(gamma[1])
        assert not np.allclose(out, default)
        rolled = [_roll(x, 17 + 13 * i) for i, x in enumerate(X)]
        assert_allclose(named.fit_transform(rolled), out, atol=1e-9)

    def test_efa_3d_decides_by_the_named_in_plane_axis(self):
        efa = EllipticFourierAnalysis(
            n_harmonics=6, n_dim=3, sign_method="shape", sign_axes=(1,)
        )
        for row in efa.fit_transform(_curves_3d()):
            assert _skewness(*_sampled(_efa_shape_chunks, row.reshape(3, -1)))[1] > 0

    def test_dha_decides_by_the_named_axis(self):
        X, r_theta = _disks(3)
        dha = DiskHarmonicAnalysis(
            n_harmonics=3, n_dim=3, sign_method="shape", sign_axes=(1,)
        )
        out = dha.fit_transform(X, r_theta=r_theta)
        for row in out:
            assert _skewness(*_sampled(_dha_shape_chunks, row.reshape(3, -1)))[1] > 0
        turned = [np.column_stack([rt[:, 0], rt[:, 1] + 2.5]) for rt in r_theta]
        assert_allclose(dha.fit_transform(X, r_theta=turned), out, atol=1e-9)

    def test_spharm_decides_by_the_named_axes(self):
        raw = TestSphericalHarmonic._raw()
        reg = TestSphericalHarmonic._reg(sign_method="shape", sign_axes=(0, 2))
        out = reg.fit_transform(raw)
        for row in out:
            gamma = _skewness(*_sampled(_spharm_shape_chunks, row.reshape(3, -1)))
            assert gamma[0] > 0 and gamma[2] > 0
        turned = rotate_spharm_coeffs(raw, _random_rotation(3, 7), domain="parameter")
        assert_allclose(reg.fit_transform(turned), out, atol=1e-9)
        posed = rotate_spharm_coeffs(raw, _random_rotation(3, 8), domain="codomain")
        assert_allclose(reg.fit_transform(posed), out, atol=1e-9)

    def test_moment_decides_by_the_named_principal_axes(self):
        X = _curves_3d()
        efa = EllipticFourierAnalysis(
            n_harmonics=6,
            n_dim=3,
            registration="moment",
            sign_method="shape",
            sign_axes=(2, 1),
        )
        for row in efa.fit_transform(X):
            gamma = _skewness(*_sampled(_efa_shape_chunks, row.reshape(3, -1)))
            assert gamma[2] > 0 and gamma[1] > 0

    def test_other_sign_methods_ignore_sign_axes(self):
        X = _wings()
        for sign_method in ("parameter", "codomain"):
            with_axes = EllipticFourierAnalysis(
                n_harmonics=6, sign_method=sign_method, sign_axes=(1,)
            )
            without = EllipticFourierAnalysis(n_harmonics=6, sign_method=sign_method)
            np.testing.assert_array_equal(
                with_axes.fit_transform(X), without.fit_transform(X)
            )


class TestRecordedStage:
    """Which stage of the route decided, as the sample's record carries it."""

    def test_efa_records_the_stage_that_decided(self):
        X = _wings(1)[0]
        for sign_method, stage in (
            ("auto", "parameter"),
            ("codomain", "codomain"),
            ("shape", "skewness"),
        ):
            efa = EllipticFourierAnalysis(n_harmonics=6, sign_method=sign_method)
            assert efa._transform_single_record(X)[1].sign.stage == stage

    def test_a_centrally_symmetric_curve_is_decided_by_cross_moments(self):
        # Odd harmonics only: every skewness is zero, the xz and yz moments not.
        rng = np.random.default_rng(8)
        t = 2 * np.pi * np.arange(240) / 240
        k = np.array([1, 3, 5])
        c = rng.standard_normal((3, 2, 3)) * np.array([3.0, 0.6, 0.3])
        X = (c[:, 0] @ np.cos(np.outer(k, t)) + c[:, 1] @ np.sin(np.outer(k, t))).T
        efa = EllipticFourierAnalysis(n_harmonics=6, n_dim=3, sign_method="shape")
        sign = efa._transform_single_record(np.vstack([X, X[:1]]))[1].sign
        assert (sign.stage, sign.order) == ("hierarchy", 2)


class TestChunks:
    @pytest.mark.parametrize("n_rows, n_columns", [(10, 7), (3, 10**6), (1000, 1)])
    def test_the_slices_cover_each_row_once(self, n_rows, n_columns, monkeypatch):
        monkeypatch.setattr(registration, "_SHAPE_CHUNK_NODES", 64)
        slices = list(node_chunks(n_rows, n_columns))
        covered = np.concatenate([np.arange(n_rows)[s] for s in slices])
        np.testing.assert_array_equal(covered, np.arange(n_rows))
        for s in slices:
            assert (s.stop - s.start) * n_columns <= max(64, n_columns)

    @pytest.mark.parametrize(
        "chunks, mat",
        [
            (_efa_shape_chunks, np.random.default_rng(0).standard_normal((2, 14))),
            (_efa_shape_chunks, np.random.default_rng(1).standard_normal((3, 14))),
            (_dha_shape_chunks, np.random.default_rng(2).standard_normal((3, 16))),
            (_spharm_shape_chunks, np.random.default_rng(3).standard_normal((3, 16))),
        ],
        ids=["efa2d", "efa3d", "dha", "spharm"],
    )
    def test_the_statistics_do_not_depend_on_the_chunks(self, chunks, mat, monkeypatch):
        def statistics():
            grid = _ShapeGrid(lambda: chunks(mat, 2 * _SHAPE_REFINE))
            return np.concatenate(
                [grid.gamma] + [grid.moments(k)[1] for k in (2, 3, 4)]
            )

        whole = statistics()
        monkeypatch.setattr(registration, "_SHAPE_CHUNK_NODES", 97)
        assert_allclose(statistics(), whole, atol=1e-13)
        # Against centring first, on all the nodes at once.
        points, weights = map(np.concatenate, zip(*chunks(mat, 2 * _SHAPE_REFINE)))
        w = weights / weights.sum()
        centered = points - w @ points
        unit = centered / np.sqrt(w @ centered**2)
        assert_allclose(whole[: mat.shape[0]], w @ unit**3, atol=1e-13)
