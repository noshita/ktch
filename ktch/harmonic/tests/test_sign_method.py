"""Tests for sign_method, the choice within the residual group of degree 1."""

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
from ktch.harmonic._disk_harmonic_analysis import _disk_harm_basis_matrix
from ktch.harmonic._registration import (
    SPHARM_PDM_FLIP_SIGNS,
    choose_candidate,
    moment_frame,
    moment_register,
    proper_sign_patterns,
    shift_score,
    sign_route,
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

    def test_shift_score_wraps(self):
        assert shift_score(np.pi / 2) == pytest.approx(-np.pi / 2)
        assert shift_score(-np.pi / 2 + 2 * np.pi) == pytest.approx(-np.pi / 2)
        assert shift_score(0.3 + np.pi) == pytest.approx(-(np.pi - 0.3))

    @pytest.mark.parametrize("n_dim", [2, 3])
    def test_moment_codomain_takes_the_rotation_nearest_the_identity(self, n_dim):
        vectors = np.random.default_rng(1).standard_normal((40, n_dim))
        vectors = vectors @ _random_rotation(n_dim, 2).T
        Q, _, _ = moment_frame(vectors, sign_method="codomain")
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
        for sign_method in ("parameter", "codomain"):
            out = self._reg(sign_method=sign_method).fit_transform(raw)
            assert_allclose(np.abs(out), np.abs(auto), atol=1e-10)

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
        for name in ("sign_method", "flip"):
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
        for sign_method in ("auto", "parameter", "codomain"):
            _run(make(sign_method=sign_method, **{key: "moment"}))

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
        "sign_method, twice_is", [("parameter", "back"), ("auto", "same")]
    )
    def test_spharm_flip_twice(self, sign_method, twice_is):
        # "parameter" keeps a registered input as it is, and a second flip
        # undoes the first. The third moment ("auto") decides from the shape
        # and applies the flip to the same choice again.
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
