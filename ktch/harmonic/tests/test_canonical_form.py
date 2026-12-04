"""Tests for canonical_form_report."""

import numpy as np
import pytest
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

N_SAMPLES = 6


def _about_z(angle):
    P = np.eye(3)
    P[:2, :2] = rotation_matrix_2d(angle)
    return P


def _random_rotation(n_dim, rng):
    if n_dim == 2:
        return rotation_matrix_2d(rng.uniform(0.3, 2.8))
    return Rotation.random(random_state=rng).as_matrix()


class _Config:
    """One of the five configurations: data, registration and the operations.

    A codomain operation is a rotation ``O`` of the coefficient vectors. A
    parameter operation is a start-point shift ``phi`` (EFA), a disk rotation
    ``theta -> theta + alpha`` (DHA) or a rotation of the parameter sphere
    (SPHARM). A coupled operation pairs them so that the polar factor of the
    degree-1 block stays ``E``.
    """

    def __init__(self, name):
        self.name = name
        self.family, dim = name[:-2], name[-2:]
        self.n_dim = 3 if self.family == "spharm" else int(dim[0])
        self.n_harmonics = 4 if self.family == "spharm" else 6

    def estimator(self, **kwargs):
        if self.family == "efa":
            return EllipticFourierAnalysis(
                n_harmonics=self.n_harmonics, n_dim=self.n_dim, **kwargs
            )
        if self.family == "dha":
            return DiskHarmonicAnalysis(
                n_harmonics=self.n_harmonics, n_dim=self.n_dim, **kwargs
            )
        kwargs.setdefault("scale", False)
        if "registration" in kwargs:
            kwargs["method"] = kwargs.pop("registration")
        return SphericalHarmonicRegistration(n_dim=3, **kwargs)

    def _inputs(self, seed):
        rng = np.random.default_rng(seed)
        if self.family == "efa":
            if self.n_dim == 2:
                coords = load_outline_mosquito_wings().coords
                return [np.asarray(coords[i], dtype=float) for i in range(N_SAMPLES)]
            t = np.linspace(2 * np.pi / 200, 2 * np.pi, 200)
            curves = []
            for _ in range(N_SAMPLES):
                c = rng.standard_normal((3, 2, self.n_harmonics))
                c[:, :, 0] *= 3
                k = np.arange(1, self.n_harmonics + 1)
                curves.append(
                    (
                        c[:, 0] @ np.cos(np.outer(k, t))
                        + c[:, 1] @ np.sin(np.outer(k, t))
                    ).T
                )
            return curves
        if self.family == "dha":
            n_coeffs = (self.n_harmonics + 1) ** 2
            X, r_theta = [], []
            for _ in range(N_SAMPLES):
                r = np.sqrt(rng.uniform(0, 1, 400))
                theta = rng.uniform(0, 2 * np.pi, 400)
                basis = _disk_harm_basis_matrix(self.n_harmonics, r, theta)
                X.append(basis @ rng.standard_normal((n_coeffs, self.n_dim)))
                r_theta.append(np.column_stack([r, theta]))
            return X, r_theta
        coeffs = rng.standard_normal((N_SAMPLES, 3, (self.n_harmonics + 1) ** 2))
        # Right-handed degree-1 blocks (columns x, y, z), which
        # align_parameter=False requires.
        left = np.linalg.det(coeffs[:, :, [3, 1, 2]]) < 0
        coeffs[left, 0] *= -1.0
        return coeffs.reshape(N_SAMPLES, -1)

    def register(self, seed=0, **kwargs):
        est = self.estimator(**kwargs)
        data = self._inputs(seed)
        if self.family == "dha":
            return np.asarray(est.fit_transform(data[0], r_theta=data[1]))
        return np.asarray(est.fit_transform(data))

    # -- operations on (n_samples, n_features) coefficients -------------------
    def _mats(self, coeffs):
        return np.array(coeffs, dtype=float).reshape(len(coeffs), self.n_dim, -1)

    def codomain(self, coeffs, rotations):
        mats = self._mats(coeffs)
        return np.einsum("nij,njk->nik", rotations, mats).reshape(len(coeffs), -1)

    def parameter(self, coeffs, ops):
        """``ops``: one angle per sample (EFA, DHA) or one 3 x 3 rotation (SPHARM)."""
        if self.family == "spharm":
            return np.stack(
                [
                    rotate_spharm_coeffs(c, op, domain="parameter")
                    for c, op in zip(coeffs, ops)
                ]
            )
        mats = self._mats(coeffs)
        out = mats.copy()
        n_h = self.n_harmonics
        if self.family == "efa":
            for k in range(1, n_h + 1):
                cols = [k, n_h + 1 + k]
                for i, phi in enumerate(ops):
                    out[i][:, cols] = mats[i][:, cols] @ rotation_matrix_2d(k * phi)
        else:
            for n in range(1, n_h + 1):
                for m in range(1, n + 1):
                    cols = [n * n + n + m, n * n + n - m]
                    for i, alpha in enumerate(ops):
                        out[i][:, cols] = mats[i][:, cols] @ rotation_matrix_2d(
                            -m * alpha
                        )
        return out.reshape(len(coeffs), -1)

    def random_parameter(self, rng, n):
        if self.family == "spharm":
            return [Rotation.random(random_state=rng).as_matrix() for _ in range(n)]
        return list(rng.uniform(0.3, 2.8, n))

    def coupled_codomain(self, op):
        """The codomain rotation that pairs with the parameter operation ``op``."""
        if self.family == "spharm":
            return op
        angle = -op if self.family == "efa" else op
        return rotation_matrix_2d(angle) if self.n_dim == 2 else _about_z(angle)

    def coupled(self, coeffs, ops):
        moved = self.parameter(coeffs, ops)
        return self.codomain(moved, np.stack([self.coupled_codomain(op) for op in ops]))


CONFIGS = ["efa2d", "efa3d", "dha2d", "dha3d", "spharm3d"]


@pytest.fixture(params=CONFIGS)
def config(request):
    return _Config(request.param)


def _report(config, coeffs, **kwargs):
    return canonical_form_report(config.estimator(), coeffs, **kwargs)


class TestFirstOrderForm:
    """Each operation on first_order output lands in the class it should."""

    def test_first_order_output_is_canonical(self, config):
        report = _report(config, config.register())
        assert report.form == "first_order"
        assert report.label.tolist() == ["canonical"] * N_SAMPLES
        expected = 0 if config.family != "spharm" and config.n_dim == 3 else 1
        assert report.direction.tolist() == [expected] * N_SAMPLES
        assert np.all(report.d_q <= 1e-10)
        assert report.population.status == "aligned"
        assert report.population.rotation is None

    def test_coupled_operations_are_coupled(self, config):
        coeffs = config.register()
        ops = config.random_parameter(np.random.default_rng(1), N_SAMPLES)
        report = _report(config, config.coupled(coeffs, ops))
        assert report.label.tolist() == ["coupled"] * N_SAMPLES
        # Every polar factor is still E.
        assert report.population.status == "aligned"

    @pytest.mark.parametrize("domain", ["codomain", "parameter"])
    def test_per_specimen_one_sided_operations_are_uncoupled(self, config, domain):
        coeffs = config.register()
        rng = np.random.default_rng(2)
        if domain == "codomain":
            rotations = np.stack(
                [_random_rotation(config.n_dim, rng) for _ in range(N_SAMPLES)]
            )
            moved = config.codomain(coeffs, rotations)
        else:
            moved = config.parameter(coeffs, config.random_parameter(rng, N_SAMPLES))
        report = _report(config, moved)
        assert report.label.tolist() == ["uncoupled"] * N_SAMPLES
        assert report.population.status == "not_uniform"

    def test_one_codomain_rotation_is_uniform_on_the_codomain(self, config):
        coeffs = config.register()
        rotation = _random_rotation(config.n_dim, np.random.default_rng(3))
        moved = config.codomain(coeffs, np.stack([rotation] * N_SAMPLES))
        report = _report(config, moved)
        assert report.label.tolist() == ["uncoupled"] * N_SAMPLES
        population = report.population
        assert population.status == "uniform"
        assert population.side == "codomain"
        undone = config.codomain(moved, np.stack([population.rotation] * N_SAMPLES))
        assert _report(config, undone).label.tolist() == ["canonical"] * N_SAMPLES

    def test_one_parameter_operation_is_uniform_on_the_parameter(self, config):
        coeffs = config.register()
        op = config.random_parameter(np.random.default_rng(4), 1)[0]
        moved = config.parameter(coeffs, [op] * N_SAMPLES)
        report = _report(config, moved)
        assert report.label.tolist() == ["uncoupled"] * N_SAMPLES
        assert report.population.status == "uniform"
        assert report.population.side == "parameter"

    def test_half_turn_on_the_codomain_alone(self):
        # A negative diagonal: uncoupled per specimen; the side of a common
        # half turn cannot be told from degree 1.
        config = _Config("efa2d")
        coeffs = config.register()
        moved = config.codomain(coeffs, np.stack([-np.eye(2)] * N_SAMPLES))
        report = _report(config, moved)
        assert report.label.tolist() == ["uncoupled"] * N_SAMPLES
        assert report.population.side == "either"

    def test_some_specimens_turned_are_not_uniform(self, config):
        coeffs = config.register()
        rotation = _random_rotation(config.n_dim, np.random.default_rng(5))
        rotations = np.stack([np.eye(config.n_dim)] * N_SAMPLES)
        rotations[:2] = rotation
        report = _report(config, config.codomain(coeffs, rotations))
        assert report.label.tolist() == ["uncoupled"] * 2 + ["canonical"] * 4
        assert report.population.status == "not_uniform"

    def test_translation_and_scale_do_not_change_the_labels(self, config):
        coeffs = config.register(registration="first_order")
        moved = config._mats(coeffs) * 2.5
        moved[:, :, 0] += 3.0  # the constant mode
        report = _report(config, moved.reshape(N_SAMPLES, -1))
        assert report.label.tolist() == ["canonical"] * N_SAMPLES


class TestOtherRegistrations:
    """align_parameter=False, moment and unregistered output."""

    @pytest.mark.filterwarnings("ignore:The samples run in both directions")
    def test_align_parameter_false_output_is_coupled(self, config):
        coeffs = config.register(align_parameter=False)
        report = canonical_form_report(config.estimator(align_parameter=False), coeffs)
        assert report.label.tolist() == ["coupled"] * N_SAMPLES
        assert report.population.status == "aligned"

    def test_clockwise_output_is_coupled_with_its_direction(self):
        # align_parameter=False keeps a clockwise outline clockwise: Q = E J.
        # The label does not depend on the direction; the direction says it.
        efa = EllipticFourierAnalysis(n_harmonics=6, align_parameter=False)
        X = [
            np.asarray(x, dtype=float) for x in load_outline_mosquito_wings().coords[:4]
        ]
        X[1] = X[1][::-1]
        with pytest.warns(UserWarning, match="both directions"):
            coeffs = efa.transform(X)
        report = canonical_form_report(efa, coeffs)
        assert report.label.tolist() == ["coupled"] * 4
        assert report.direction.tolist() == [1, -1, 1, 1]
        assert report.population.status == "aligned"

    def test_moment_output_is_checked_against_its_own_form(self, config):
        coeffs = config.register(registration="moment")
        report = canonical_form_report(config.estimator(registration="moment"), coeffs)
        assert report.form == "moment"
        assert report.label.tolist() == ["canonical"] * N_SAMPLES
        assert report.population is None
        # Against first_order's form the same output is not canonical.
        as_first_order = canonical_form_report(
            config.estimator(registration="moment"), coeffs, form="first_order"
        )
        assert "canonical" not in as_first_order.label.tolist()

    def test_moment_form_sees_codomain_rotations_only(self, config):
        coeffs = config.register(registration="moment")
        rng = np.random.default_rng(6)
        rotations = np.stack(
            [_random_rotation(config.n_dim, rng) for _ in range(N_SAMPLES)]
        )
        turned = config.codomain(coeffs, rotations)
        reparameterized = config.parameter(
            coeffs, config.random_parameter(rng, N_SAMPLES)
        )
        est = config.estimator(registration="moment")
        assert canonical_form_report(est, turned).label.tolist() == (
            ["not_canonical"] * N_SAMPLES
        )
        assert canonical_form_report(est, reparameterized).label.tolist() == (
            ["canonical"] * N_SAMPLES
        )

    def test_unregistered_estimator_is_checked_against_first_order(self, config):
        coeffs = config.register(registration=None)
        report = canonical_form_report(config.estimator(registration=None), coeffs)
        assert report.form == "first_order"
        assert report.label.tolist() == ["uncoupled"] * N_SAMPLES


def _thin_disks(ratios, seed, n_harmonics=3):
    """DHA-3D samples whose first-order ellipse has the semi-axis ratios given."""
    rng = np.random.default_rng(seed)
    r = np.sqrt(rng.uniform(0, 1, 600))
    theta = rng.uniform(0, 2 * np.pi, 600)
    basis = _disk_harm_basis_matrix(n_harmonics, r, theta)
    X = []
    for k, ratio in enumerate(ratios):
        c = rng.standard_normal(((n_harmonics + 1) ** 2, 3)) * 0.05
        m1 = np.zeros((3, 2))
        m1[0, 0], m1[1, 1] = 1.0, ratio
        m1 = Rotation.random(random_state=seed * 10 + k).as_matrix() @ m1
        m1 = m1 @ rotation_matrix_2d(0.7).T
        c[[3, 1]] = m1.T
        X.append(basis @ c)
    dha = DiskHarmonicAnalysis(n_harmonics=n_harmonics, n_dim=3)
    coeffs = dha.fit_transform(X, r_theta=[np.column_stack([r, theta])] * len(X))
    return dha, np.asarray(coeffs)


class TestTolerances:
    """tol, atol and the floors that rounding needs."""

    @pytest.mark.parametrize("ratio", [1e-3, 1e-6, 1e-9])
    def test_a_thin_block_is_canonical(self, ratio):
        # The polar factor of a 3 x 2 block amplifies rounding by 1 / ratio.
        dha, coeffs = _thin_disks([ratio] * N_SAMPLES, seed=3)
        report = canonical_form_report(dha, coeffs)
        assert report.label.tolist() == ["canonical"] * N_SAMPLES
        assert report.population.status == "aligned"

    def test_a_thin_specimen_does_not_move_the_population(self):
        dha, coeffs = _thin_disks([0.3] * 5 + [1e-9], seed=4)
        report = canonical_form_report(dha, coeffs)
        assert report.label.tolist() == ["canonical"] * 6
        assert report.population.status == "aligned"

    def test_a_turned_specimen_is_seen_above_the_floor(self):
        dha, coeffs = _thin_disks([1e-3] * N_SAMPLES, seed=3)
        moved = coeffs.reshape(N_SAMPLES, 3, -1).copy()
        moved[0] = Rotation.from_rotvec([1e-6, 0.0, 0.0]).as_matrix() @ moved[0]
        report = canonical_form_report(dha, moved.reshape(N_SAMPLES, -1))
        assert report.label[0] == "uncoupled"
        assert report.population.status == "not_uniform"

    @pytest.mark.parametrize("ratio", [5e-2, 5e-4, 5e-6])
    def test_atol_reads_rounded_coefficients(self, ratio):
        # A common codomain rotation of canonical samples rounded to six
        # decimals. atol is the rounding, and the rotation is read through it.
        dha, coeffs = _thin_disks([ratio] * 8, seed=5)
        turn = Rotation.from_rotvec([0.3, -0.5, 0.4]).as_matrix()
        mats = np.einsum("ij,njk->nik", turn, coeffs.reshape(8, 3, -1))
        rounded = np.round(mats.reshape(8, -1), 6)
        report = canonical_form_report(dha, rounded, atol=5e-7)
        assert report.population.status == "uniform"
        assert report.population.side == "codomain"
        np.testing.assert_allclose(report.population.rotation, turn.T, atol=1e-3)

    def test_atol_reads_an_axis_below_the_rounding_as_degenerate(self):
        reg = SphericalHarmonicRegistration(scale=False)
        coeffs = np.random.default_rng(6).standard_normal((1, 3, 25)) * 0.01
        coeffs[0][:, [3, 1, 2]] = np.diag([1.0, 0.5, 6e-7])
        rounded = np.round(coeffs.reshape(1, -1), 6)
        assert canonical_form_report(reg, rounded, atol=5e-7).label.tolist() == [
            "degenerate"
        ]

    def test_atol_on_the_moment_form(self, config):
        coeffs = config.register(registration="moment")
        scale = np.abs(coeffs).max()
        rounded = np.round(coeffs / scale, 6) * scale
        est = config.estimator(registration="moment")
        report = canonical_form_report(est, rounded, atol=5e-7 * scale)
        assert report.label.tolist() == ["canonical"] * N_SAMPLES

    @pytest.mark.parametrize("axis", [[0.5, 0.0, 0.0], [0.0, 0.5, 0.0]])
    @pytest.mark.parametrize("config", ["efa3d", "dha3d"], indirect=True)
    def test_a_common_turn_out_of_the_plane_is_on_the_codomain(self, config, axis):
        # A parameter operation leaves Q_bar = E A with A orthogonal; a turn
        # about x or y does not, though its top 2 x 2 is diagonal.
        coeffs = config.register()
        turn = np.broadcast_to(
            Rotation.from_rotvec(axis).as_matrix(), (N_SAMPLES, 3, 3)
        )
        report = _report(config, config.codomain(coeffs, turn))
        assert report.population.status == "uniform"
        assert report.population.side == "codomain"

    def test_an_all_mirrored_spharm_sample(self):
        config = _Config("spharm3d")
        coeffs = config.register()
        mirror = np.broadcast_to(np.diag([-1.0, 1.0, 1.0]), (N_SAMPLES, 3, 3))
        mirrored = config.codomain(coeffs, mirror)
        report = _report(config, mirrored)
        assert report.direction.tolist() == [-1] * N_SAMPLES
        assert report.population.status == "uniform"
        assert np.linalg.det(report.population.rotation) == pytest.approx(-1.0)
        undone = config.codomain(
            mirrored, np.broadcast_to(report.population.rotation, (N_SAMPLES, 3, 3))
        )
        assert _report(config, undone).population.status == "aligned"

    def test_a_common_shift_of_both_directions_is_not_uniform(self):
        # Folding a clockwise specimen by diag(1, -1) inverts a parameter
        # operation. A common start-point shift therefore reads as not
        # uniform; a common codomain rotation still reads as uniform.
        efa = EllipticFourierAnalysis(n_harmonics=6, align_parameter=False)
        X = [
            np.asarray(x, dtype=float) for x in load_outline_mosquito_wings().coords[:4]
        ]
        X[1] = X[1][::-1]
        with pytest.warns(UserWarning, match="both directions"):
            coeffs = efa.transform(X)
        config = _Config("efa2d")
        shifted = config.parameter(coeffs, [0.7] * 4)
        assert canonical_form_report(efa, shifted).population.status == "not_uniform"
        turned = config.codomain(
            coeffs, np.broadcast_to(rotation_matrix_2d(0.7), (4, 2, 2))
        )
        # (side "neither": align_parameter=False output is coupled, and S is
        # not diagonal on either side.)
        assert canonical_form_report(efa, turned).population.status == "uniform"


class TestInputs:
    def test_degenerate_specimen(self):
        config = _Config("efa2d")
        coeffs = config._mats(config.register())
        n_h = config.n_harmonics
        coeffs[0][:, 1] = [1.0, 0.0]  # first-harmonic cosine
        coeffs[0][:, n_h + 2] = [0.0, 0.0]  # first-harmonic sine: a segment
        report = _report(config, coeffs.reshape(N_SAMPLES, -1))
        assert report.label[0] == "degenerate"
        assert report.sigma_ratio[0] == 0.0
        assert np.isnan(report.d_q[0])
        assert report.label[1:].tolist() == ["canonical"] * (N_SAMPLES - 1)
        assert report.population.status == "aligned"

        only = _report(config, coeffs.reshape(N_SAMPLES, -1)[:1])
        assert only.population.status == "empty"

    def test_return_transform_columns_are_not_read(self):
        efa = EllipticFourierAnalysis(n_harmonics=6, return_transform=True)
        X = list(load_outline_mosquito_wings().coords[:3])
        coeffs = efa.fit_transform(X)
        assert coeffs.shape[1] == 4 * 7 + 2
        assert canonical_form_report(efa, coeffs).label.tolist() == ["canonical"] * 3

    def test_spharm_analysis_and_unfitted_registration(self):
        config = _Config("spharm3d")
        coeffs = config.register()
        sha = SphericalHarmonicAnalysis(n_harmonics=config.n_harmonics)
        assert canonical_form_report(sha, coeffs).label.tolist() == (
            ["canonical"] * N_SAMPLES
        )
        # The registration transformer infers l_max from the width.
        reg = SphericalHarmonicRegistration()
        assert canonical_form_report(reg, coeffs).form == "first_order"

    def test_dataframe_input(self):
        efa = EllipticFourierAnalysis(n_harmonics=6).set_output(transform="pandas")
        X = list(load_outline_mosquito_wings().coords[:3])
        report = canonical_form_report(efa, efa.fit_transform(X))
        assert report.label.tolist() == ["canonical"] * 3

    def test_quantities_are_returned_for_rethresholding(self):
        config = _Config("dha2d")
        report = _report(config, config.register())
        for key in ("d_q", "d_s", "delta_order", "sigma_ratio"):
            assert report[key].shape == (N_SAMPLES,)
        loose = _report(config, config.register(), tol=1.0)
        assert loose.tol == 1.0


class TestErrors:
    def test_unsupported_estimator(self):
        with pytest.raises(TypeError, match="EllipticFourierAnalysis"):
            canonical_form_report(object(), np.zeros((2, 4)))

    def test_width_mismatch(self):
        with pytest.raises(ValueError, match="columns"):
            canonical_form_report(
                EllipticFourierAnalysis(n_harmonics=6), np.zeros((2, 10))
            )
        with pytest.raises(ValueError, match="columns"):
            canonical_form_report(
                DiskHarmonicAnalysis(n_harmonics=2, n_dim=3), np.zeros((2, 10))
            )

    def test_bad_form_and_tol(self):
        efa = EllipticFourierAnalysis(n_harmonics=2)
        coeffs = np.zeros((1, 12))
        with pytest.raises(ValueError, match="form"):
            canonical_form_report(efa, coeffs, form="shape")
        with pytest.raises(ValueError, match="tol"):
            canonical_form_report(efa, coeffs, tol=-1.0)
        with pytest.raises(ValueError, match="atol"):
            canonical_form_report(efa, coeffs, atol=-1.0)

    def test_non_finite_coefficients(self):
        efa = EllipticFourierAnalysis(n_harmonics=6)
        coeffs = efa.fit_transform(list(load_outline_mosquito_wings().coords[:3]))
        coeffs[1, 5] = np.nan
        with pytest.raises(ValueError, match=r"non-finite coefficients in rows \[1\]"):
            canonical_form_report(efa, coeffs)

    def test_coeffs_must_be_2d(self):
        with pytest.raises(ValueError, match="2-D"):
            canonical_form_report(EllipticFourierAnalysis(n_harmonics=2), np.zeros(12))

    def test_shape_data_only(self):
        efa = EllipticFourierAnalysis(n_harmonics=2, n_dim=4, registration=None)
        with pytest.raises(ValueError, match="2D/3D"):
            canonical_form_report(efa, np.zeros((1, 24)))

    def test_degree1_modes_required(self):
        dha = DiskHarmonicAnalysis(n_harmonics=0, n_dim=3)
        with pytest.raises(ValueError, match="degree-1"):
            canonical_form_report(dha, np.zeros((1, 3)))

    def test_spharm_first_order_needs_3d(self):
        reg = SphericalHarmonicRegistration(n_dim=2, method="moment")
        coeffs = np.random.default_rng(0).standard_normal((2, 2 * 9))
        assert canonical_form_report(reg, coeffs).form == "moment"
        with pytest.raises(ValueError, match="n_dim=3"):
            canonical_form_report(reg, coeffs, form="first_order")
