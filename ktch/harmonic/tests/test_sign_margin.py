"""Tests for the margin, the numerical floor and the warnings of sign_method."""

import warnings
from itertools import permutations, product

import numpy as np
import pytest
from scipy.optimize import linprog

from ktch.datasets import load_outline_mosquito_wings
from ktch.harmonic import (
    DiskHarmonicAnalysis,
    EllipticFourierAnalysis,
    SignAmbiguityWarning,
    SphericalHarmonicAnalysis,
    SphericalHarmonicRegistration,
)
from ktch.harmonic import _registration as registration
from ktch.harmonic._disk_harmonic_analysis import (
    _disk_harm_basis_matrix,
)
from ktch.harmonic._registration import (
    _SHAPE_FLOOR_MIN,
    _SHAPE_FLOOR_MULTIPLE,
    _SHAPE_REFINE,
    SampleRecord,
    ShapeChoice,
    SignChoice,
    _monomial_exponents,
    _shape_rule,
    _ShapeGrid,
    choose_candidate,
    proper_sign_patterns,
    shape_choice,
    sign_route,
    warn_sign_choices,
)
from ktch.harmonic._spherical_harmonic_analysis import (
    _real_sph_harm_basis_matrix,
)

TWO = np.array([[1.0, 1.0], [-1.0, -1.0]])  # 2D, and moment in 2D
TWO_3D = np.array([[1.0, 1.0, 1.0], [-1.0, -1.0, 1.0]])  # EFA-3D, DHA-3D
FOUR = np.array(proper_sign_patterns(3))  # SPHARM, moment in 3D


class _Statistics(_ShapeGrid):
    """Given statistics in place of a quadrature grid (zero moments unless given)."""

    def __init__(self, gamma, moments=None):
        self.gamma = np.asarray(gamma, dtype=float)
        n_dim = len(self.gamma)
        self.mean = np.zeros(n_dim)
        self._moments = {}
        for order in range(2, 5):
            alphas = _monomial_exponents(n_dim, order)
            mu = (moments or {}).get(order, np.zeros(len(alphas)))
            self._moments[order] = (alphas, np.asarray(mu, dtype=float))

    def moved(self, rng, size, tol=1e-9):
        """The same statistics, each above ``tol`` moved by at most ``size``.

        Those at or below ``tol`` are read as zero, and the margin holds them
        there (the floor checks them separately).
        """

        def move(values):
            return np.where(
                np.abs(values) > tol,
                values + rng.uniform(-size, size, values.shape),
                values,
            )

        out = _Statistics(move(self.gamma))
        for order, (alphas, mu) in self._moments.items():
            out._moments[order] = (alphas, move(mu))
        return out


def _rule(stats, signs, reference=None, tol=1e-9, axes=None):
    return _shape_rule(
        stats, reference or stats, signs, tol=tol, axes=axes, max_order=4
    )


def _parity(signs, alphas):
    negated = (signs < 0).astype(int) @ alphas.T
    return np.where(negated % 2 == 1, -1.0, 1.0)


def _ordered_choice(y, parity):
    """The rule on one family of statistics, in descending |y|."""
    keep = list(range(parity.shape[0]))
    for j in np.argsort(-np.abs(y), kind="stable"):
        p = parity[keep, j]
        if len(keep) == 1 or np.all(p == p[0]) or y[j] == 0:
            continue
        keep = [k for k in keep if parity[k, j] * y[j] > 0]
    return tuple(keep)


def _exact_linf(y, parity):
    """L-infinity distance from y to a change of the choice, by linear programs.

    The outcome is constant on each chamber {x : s_p1 x_p1 >= ... >= s_pn x_pn
    >= 0}; the distance is the smallest over the chambers of another outcome.
    """
    n = len(y)
    here = _ordered_choice(y, parity)
    best = np.inf
    for perm in permutations(range(n)):
        for signs in product((1.0, -1.0), repeat=n):
            inner = np.zeros(n)
            for rank, j in enumerate(perm):
                inner[j] = signs[j] * (n - rank)
            if _ordered_choice(inner, parity) == here:
                continue
            rows, rhs = [], []
            for a, b in zip(perm, perm[1:]):
                r = np.zeros(n + 1)
                r[a], r[b] = -signs[a], signs[b]
                rows.append(r)
                rhs.append(0.0)
            r = np.zeros(n + 1)
            r[perm[-1]] = -signs[perm[-1]]
            rows.append(r)
            rhs.append(0.0)
            for i in range(n):
                for s in (1.0, -1.0):
                    r = np.zeros(n + 1)
                    r[i], r[n] = s, -1.0
                    rows.append(r)
                    rhs.append(s * y[i])
            res = linprog(
                np.r_[np.zeros(n), 1.0],
                A_ub=np.array(rows),
                b_ub=np.array(rhs),
                bounds=[(None, None)] * n + [(0, None)],
                method="highs",
            )
            best = min(best, res.fun)
    return best


class TestMargin:
    @pytest.mark.parametrize("signs", [TWO, TWO_3D, FOUR], ids=["2d", "3d-two", "four"])
    def test_the_skewness_margin_is_the_linf_distance_to_a_change(self, signs):
        rng = np.random.default_rng(0)
        for _ in range(25):
            gamma = rng.standard_normal(signs.shape[1])
            choice = _rule(_Statistics(gamma), signs)
            assert choice.stage == "skewness"
            # Axes whose sign no candidate changes (the normal in 3D) are not
            # statistics of the choice.
            moving = np.flatnonzero(np.any(signs != signs[0], axis=0))
            exact = _exact_linf(gamma[moving], signs[:, moving])
            assert choice.margin == pytest.approx(exact, abs=1e-12)

    def test_the_two_candidate_margin_in_closed_form(self):
        # |gamma_0 + gamma_1| / 2: the axes agree, or they compete.
        for gamma in ([0.3, 0.1], [0.3, -0.1], [-0.2, 0.25]):
            margin = _rule(_Statistics(gamma), TWO).margin
            assert margin == pytest.approx(abs(sum(gamma)) / 2)

    def test_the_four_candidate_margin_in_closed_form(self):
        # (|gamma_(2)| + p |gamma_(3)|) / 2, p = +1 when the third axis agrees
        # with the two that decide.
        for gamma, p in (([0.3, 0.2, 0.05], 1), ([0.3, 0.2, -0.05], -1)):
            margin = _rule(_Statistics(gamma), FOUR).margin
            assert margin == pytest.approx((0.2 + p * 0.05) / 2)

    def test_named_axes_have_no_rivals(self):
        # The order is fixed: only the sign of each named axis can change.
        choice = _rule(_Statistics([0.3, -0.1, 0.05]), FOUR, axes=(2, 0))
        assert choice.margin == pytest.approx(0.05)

    def test_the_hierarchy_margin_counts_its_rival_moments(self):
        # Every skewness is zero; in 2D the moments of order 3 tell the half
        # turn apart (x^2 y and x y^2 here), in 3D the cross moments of order 2.
        rng = np.random.default_rng(1)
        for signs, order, cross in (
            (TWO, 3, [1, 2]),
            (FOUR, 2, None),
        ):
            n_dim = signs.shape[1]
            alphas = _monomial_exponents(n_dim, order)
            parity = _parity(signs, alphas)
            separating = np.flatnonzero(np.any(parity != parity[0], axis=0))
            if cross is not None:
                separating = np.array(cross)
            for _ in range(15):
                mu = np.zeros(len(alphas))
                mu[separating] = rng.standard_normal(len(separating))
                stats = _Statistics(np.zeros(n_dim), {order: mu})
                choice = _rule(stats, signs)
                assert (choice.stage, choice.order) == ("hierarchy", order)
                exact = _exact_linf(mu[separating], parity[:, separating])
                assert choice.margin == pytest.approx(exact, abs=1e-12)

    @pytest.mark.parametrize("signs", [TWO, TWO_3D, FOUR], ids=["2d", "3d-two", "four"])
    def test_a_margin_above_the_floor_certifies_that_the_grids_agree(self, signs):
        # The theorem behind the floor: statistics moved by less than the
        # margin keep the same candidates.
        rng = np.random.default_rng(2)
        checked = 0
        for _ in range(200):
            n_dim = signs.shape[1]
            moments = {2: rng.standard_normal(len(_monomial_exponents(n_dim, 2)))}
            gamma = rng.standard_normal(n_dim) * rng.choice([1.0, 1e-12])
            fine = _Statistics(gamma, moments)
            margin = _rule(fine, signs).margin
            if not np.isfinite(margin):
                continue
            coarse = fine.moved(rng, 0.999 * margin)
            np.testing.assert_array_equal(
                _rule(coarse, signs).scores, _rule(fine, signs).scores
            )
            checked += 1
        assert checked > 100

    def test_nothing_decided_has_an_infinite_margin(self):
        choice = _rule(_Statistics([0.0, 0.0]), TWO)
        assert choice.stage == "" and choice.margin == np.inf
        np.testing.assert_array_equal(choice.scores, [1.0, 1.0])

    def test_a_statistic_that_falls_to_the_tolerance_stops_deciding(self):
        # With gamma = (0.06, 0) and tol = 0.05, a change of 0.01 brings the
        # deciding skewness to the tolerance, where it decides nothing: the
        # margin is |gamma| - tol, not |gamma|.
        signs = np.array([[1.0, 1.0], [-1.0, -1.0]])
        choice = _rule(_Statistics([0.06, 0.0]), signs, tol=0.05)
        assert choice.margin == pytest.approx(0.01)
        moved = _rule(_Statistics([0.045, 0.0]), signs, tol=0.05)
        assert moved.scores.tolist() == [1.0, 1.0]


class TestFloor:
    def test_the_floor_is_the_largest_change_of_the_statistics_used(self):
        fine = _Statistics([0.3, -0.1, 0.05])
        coarse = _Statistics([0.3 + 2e-6, -0.1 - 5e-6, 0.05])
        choice = _rule(fine, FOUR, reference=coarse)
        assert choice.floor == pytest.approx(5e-6)
        assert choice.certified

    def test_identical_grids_leave_the_floor_at_its_lower_bound(self):
        stats = _Statistics([0.3, -0.1])
        assert _rule(stats, TWO).floor == _SHAPE_FLOOR_MIN

    @pytest.mark.parametrize("offset, certified", [(-0.5, False), (0.5, True)])
    def test_the_margin_is_compared_with_a_multiple_of_the_floor(
        self, offset, certified
    ):
        # A margin of 0.005 against a floor that puts it half a floor below,
        # or above, _SHAPE_FLOOR_MULTIPLE floors.
        floor = 0.005 / (_SHAPE_FLOOR_MULTIPLE + offset)
        fine = _Statistics([0.3, -0.29])  # margin 0.005
        coarse = _Statistics([0.3, -0.29 + floor])
        choice = _rule(fine, TWO, reference=coarse)
        assert choice.margin == pytest.approx(0.005)
        assert choice.floor == pytest.approx(floor)
        assert choice.certified is certified

    def test_a_statistic_read_as_zero_must_stay_below_sign_tol(self):
        # Axis 0 decides two of the four candidates; axes 1 and 2 and the
        # moments are read as zero, and codomain decides the rest.
        fine = _Statistics([0.5, 1e-12, 0.0])
        for change, certified in ((1e-15, True), (1e-9, False)):
            coarse = _Statistics([0.5, 1e-12 + change, 0.0])
            choice = _rule(fine, FOUR, reference=coarse)
            assert choice.scores.sum() == 2
            assert choice.certified is certified


def _cloud(seed=0):
    """2D points with skewness of both signs, the first axis larger."""
    rng = np.random.default_rng(seed)
    return np.column_stack([rng.gamma(2.0, size=500), -rng.gamma(4.0, size=500)])


def _sampler(points_by_refine):
    calls = []

    def sample(refine):
        calls.append(refine)
        return [(points_by_refine[refine], np.ones(len(points_by_refine[refine])))]

    return sample, calls


# The grids shape_choice reads: the coarse one, the one it decides on, and the
# one a single refinement adds.
COARSE, FINE, FINER = _SHAPE_REFINE, 2 * _SHAPE_REFINE, 4 * _SHAPE_REFINE


class TestRefinement:
    def test_a_settled_shape_reads_two_grids(self):
        p = _cloud()
        sample, calls = _sampler({COARSE: p, FINE: p})
        choice = shape_choice(sample, TWO, tol=1e-9)
        assert choice.certified and sorted(set(calls)) == [COARSE, FINE]

    def test_an_unsettled_coarse_grid_is_refined_once(self):
        # The coarse grid disagrees with the others, which agree: the second
        # attempt (FINE against FINER) certifies.
        p = _cloud()
        sample, calls = _sampler({COARSE: -p, FINE: p, FINER: p})
        choice = shape_choice(sample, TWO, tol=1e-9)
        assert choice.certified
        assert sorted(set(calls)) == [COARSE, FINE, FINER]
        np.testing.assert_array_equal(
            choice.scores,
            shape_choice(_sampler({COARSE: p, FINE: p})[0], TWO, tol=1e-9).scores,
        )

    def test_a_shape_that_does_not_settle_stops_after_one_refinement(self):
        # Every grid has other statistics; the finest grid decides, and is
        # still far from the one before it.
        p = _cloud()
        q = p[:, ::-1]
        sample, calls = _sampler({COARSE: p, FINE: q, FINER: -q})
        choice = shape_choice(sample, TWO, tol=1e-9)
        assert not choice.certified
        assert sorted(set(calls)) == [COARSE, FINE, FINER]
        settled = shape_choice(_sampler({COARSE: -q, FINE: -q})[0], TWO, tol=1e-9)
        np.testing.assert_array_equal(choice.scores, settled.scores)


class TestChooser:
    def test_a_scoring_anchor_has_half_its_gap_as_margin(self):
        choice = choose_candidate(
            {"codomain": [1.0, 0.4, -2.0]}, sign_route("codomain")
        )
        assert (choice.index, choice.stage) == (0, "codomain")
        assert choice.margin == pytest.approx(0.3)
        assert not choice.fell_back and choice.floor == 0.0

    def test_a_later_anchor_falls_back(self):
        scores = {"parameter": [0.0, 0.0, -1.0], "codomain": [1.0, 2.0, 3.0]}
        choice = choose_candidate(scores, sign_route("parameter"))
        assert (choice.index, choice.stage, choice.fell_back) == (1, "codomain", True)
        assert choice.margin == pytest.approx(0.5)

    def test_a_tie_after_the_route(self):
        scores = {"parameter": [0.0, 0.0], "codomain": [1.0, 1.0]}
        choice = choose_candidate(scores, sign_route("parameter"))
        assert (choice.index, choice.stage, choice.margin) == (0, "tie", 0.0)
        assert choice.fell_back

    def test_the_shape_anchor_brings_its_own_margin_and_floor(self):
        shape = ShapeChoice(np.array([0.0, 1.0]), "skewness", 0, 0.2, 1e-9, True)
        choice = choose_candidate(
            {"shape": shape, "codomain": [1.0, 0.0]}, ("shape", "codomain")
        )
        assert (choice.index, choice.stage, choice.margin, choice.floor) == (
            1,
            "skewness",
            0.2,
            1e-9,
        )
        unsure = ShapeChoice(np.array([1.0, 1.0]), "", 0, np.inf, 1e-14, False)
        choice = choose_candidate(
            {"shape": unsure, "codomain": [0.0, 1.0]}, ("shape", "codomain")
        )
        assert (choice.index, choice.stage, choice.fell_back) == (1, "codomain", True)
        assert not choice.certified


class TestWarning:
    def test_counts_both_kinds_once(self):
        records = [
            SampleRecord(sign=SignChoice(0, "codomain", fell_back=True)),
            SampleRecord(sign=SignChoice(0, "skewness", certified=False)),
            SampleRecord(sign=SignChoice(0, "skewness")),
            SampleRecord(),
        ]
        with pytest.warns(UserWarning) as caught:
            warn_sign_choices(records, sign_method="shape")
        assert len(caught) == 1
        message = str(caught[0].message)
        assert "1 of 3 samples were not decided by sign_method='shape'" in message
        assert (
            "1 of 3 samples were chosen by statistics of the shape within "
            f"{_SHAPE_FLOOR_MULTIPLE:g} times" in message
        )

    def test_a_codomain_tie_names_the_tie_break(self):
        records = [SampleRecord(sign=SignChoice(0, "tie", fell_back=True))]
        with pytest.warns(UserWarning) as caught:
            warn_sign_choices(records, sign_method="codomain")
        message = str(caught[0].message)
        assert "which tied; the tie-break that sign_method describes chose" in message
        assert "sign_method='codomain' chose" not in message

    def test_the_warning_is_a_sign_ambiguity_warning(self):
        records = [SampleRecord(sign=SignChoice(0, "tie", fell_back=True))]
        with pytest.warns(SignAmbiguityWarning):
            warn_sign_choices(records, sign_method="codomain")
        assert issubclass(SignAmbiguityWarning, UserWarning)
        # A filter on the class silences it and nothing else.
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            warnings.simplefilter("ignore", SignAmbiguityWarning)
            warn_sign_choices(records, sign_method="codomain")

    def test_quiet_when_every_choice_is_sure(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            warn_sign_choices(
                [SampleRecord(sign=SignChoice(0, "parameter")), SampleRecord()],
                sign_method="parameter",
            )

    def test_auto_warns_at_an_exact_tie_of_the_start_point(self):
        # Starting at an end of the minor axis, the two ends of the major axis
        # are equally far from the start point: "parameter" ties.
        t = np.linspace(0, 2 * np.pi, 201)
        X = np.column_stack([-3.0 * np.sin(t), np.cos(t)])
        efa = EllipticFourierAnalysis(n_harmonics=4)
        with pytest.warns(
            UserWarning,
            match="1 of 1 samples were not decided by sign_method='parameter'",
        ):
            efa.fit_transform([X])
        _, record = efa._transform_single_record(X)
        assert (record.sign.stage, record.sign.fell_back) == ("codomain", True)

    def test_quiet_on_the_mosquito_wings(self):
        coords = load_outline_mosquito_wings().coords[:20]
        for sign_method in ("auto", "codomain", "shape"):
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                EllipticFourierAnalysis(
                    n_harmonics=12, sign_method=sign_method
                ).fit_transform(list(coords))

    @pytest.mark.parametrize(
        "run",
        [
            lambda: EllipticFourierAnalysis(
                n_harmonics=6, sign_method="shape"
            ).fit_transform(_outlines(3)),
            lambda: EllipticFourierAnalysis(
                n_harmonics=6, n_dim=3, sign_method="shape"
            ).fit_transform(_curves(3)),
            lambda: EllipticFourierAnalysis(
                n_harmonics=6, registration="moment", sign_method="shape"
            ).fit_transform(_outlines(3)),
            lambda: _fit_transform(
                DiskHarmonicAnalysis(n_harmonics=2, n_dim=3, sign_method="shape"),
                *_disk_surfaces(3),
            ),
            lambda: _fit_transform(
                SphericalHarmonicAnalysis(n_harmonics=2, sign_method="shape"),
                *_sphere_surfaces(3),
            ),
            lambda: SphericalHarmonicRegistration(sign_method="shape").fit_transform(
                _spharm_coefficients(3)
            ),
            lambda: SphericalHarmonicRegistration(
                method="moment", sign_method="shape"
            ).fit_transform(_spharm_coefficients(3)),
        ],
        ids=[
            "efa2d",
            "efa3d",
            "efa-moment",
            "dha",
            "spharm-analysis",
            "spharm",
            "spharm-moment",
        ],
    )
    def test_every_estimator_warns_once_for_unsure_samples(self, run, monkeypatch):
        # A multiple no margin reaches makes every shape decision unsure.
        monkeypatch.setattr(registration, "_SHAPE_FLOOR_MULTIPLE", 1e300)
        with pytest.warns(UserWarning) as caught:
            run()
        messages = [str(w.message) for w in caught if "samples were" in str(w.message)]
        assert messages == [messages[0]] and "3 of 3 samples were chosen" in messages[0]


def _fit_transform(estimator, X, params):
    return estimator.fit_transform(X, **params)


def _outlines(n, seed=0):
    rng = np.random.default_rng(seed)
    t = 2 * np.pi * np.arange(160) / 160
    k = np.arange(1, 5)
    out = []
    for _ in range(n):
        c = rng.standard_normal((2, 2, 4)) * np.array([3.0, 1.0, 0.5, 0.3])
        X = (c[:, 0] @ np.cos(np.outer(k, t)) + c[:, 1] @ np.sin(np.outer(k, t))).T
        out.append(np.vstack([X, X[:1]]))
    return out


def _curves(n, seed=1):
    rng = np.random.default_rng(seed)
    t = 2 * np.pi * np.arange(160) / 160
    k = np.arange(1, 5)
    out = []
    for _ in range(n):
        c = rng.standard_normal((3, 2, 4)) * np.array([3.0, 1.0, 0.5, 0.3])
        X = (c[:, 0] @ np.cos(np.outer(k, t)) + c[:, 1] @ np.sin(np.outer(k, t))).T
        out.append(np.vstack([X, X[:1]]))
    return out


def _disk_surfaces(n, n_harmonics=2, seed=2):
    rng = np.random.default_rng(seed)
    X, r_theta = [], []
    for _ in range(n):
        r = np.sqrt(rng.uniform(0, 1, 200))
        theta = rng.uniform(0, 2 * np.pi, 200)
        X.append(
            _disk_harm_basis_matrix(n_harmonics, r, theta)
            @ rng.standard_normal(((n_harmonics + 1) ** 2, 3))
        )
        r_theta.append(np.column_stack([r, theta]))
    return X, {"r_theta": r_theta}


def _spharm_coefficients(n, l_max=3, seed=3):
    rng = np.random.default_rng(seed)
    mat = rng.standard_normal((n, 3, (l_max + 1) ** 2)) * 0.2
    mat[:, :, [3, 1, 2]] += np.diag([3.0, 2.0, 1.0])  # x, y, z of degree 1
    return mat.reshape(n, -1)


def _sphere_surfaces(n, l_max=2, seed=4):
    rng = np.random.default_rng(seed)
    coeffs = _spharm_coefficients(n, l_max, seed).reshape(n, 3, -1)
    X, theta_phi = [], []
    for c in coeffs:
        theta = np.arccos(rng.uniform(-1, 1, 300))
        phi = rng.uniform(0, 2 * np.pi, 300)
        X.append(_real_sph_harm_basis_matrix(l_max, theta, phi) @ c.T)
        theta_phi.append(np.column_stack([theta, phi]))
    return X, {"theta_phi": theta_phi}

    def test_the_warning_points_at_the_caller(self):
        # Through fit_transform and a Pipeline too, where a fixed stacklevel
        # pointed into ktch or scikit-learn.
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import FunctionTransformer

        t = np.linspace(0, 2 * np.pi, 200, endpoint=False)
        ellipses = [np.column_stack([2 * np.cos(t), np.sin(t)])] * 3
        efa = EllipticFourierAnalysis(
            n_harmonics=4, registration="moment", sign_method="shape"
        )
        for call in (
            lambda: efa.transform(ellipses),
            lambda: efa.fit_transform(ellipses),
            lambda: make_pipeline(efa, FunctionTransformer()).fit_transform(ellipses),
        ):
            with pytest.warns(UserWarning, match="not decided") as record:
                call()
            assert record[0].filename == __file__


class TestRecord:
    def test_efa_records_the_stage_that_decided(self):
        X = _outlines(1)[0]
        for sign_method, stage in (
            ("auto", "parameter"),
            ("codomain", "codomain"),
            ("shape", "skewness"),
        ):
            efa = EllipticFourierAnalysis(n_harmonics=6, sign_method=sign_method)
            sign = efa._transform_single_record(X)[1].sign
            assert sign.stage == stage and not sign.fell_back and sign.certified
            assert sign.margin > 0
            assert (sign.floor > 0) is (stage == "skewness")

    def test_a_centrally_symmetric_curve_is_decided_by_cross_moments(self):
        # Odd harmonics only: every skewness is zero, the xz and yz moments not.
        rng = np.random.default_rng(8)
        t = 2 * np.pi * np.arange(240) / 240
        k = np.array([1, 3, 5])
        c = rng.standard_normal((3, 2, 3)) * np.array([3.0, 0.6, 0.3])
        X = (c[:, 0] @ np.cos(np.outer(k, t)) + c[:, 1] @ np.sin(np.outer(k, t))).T
        efa = EllipticFourierAnalysis(n_harmonics=6, n_dim=3, sign_method="shape")
        sign = efa._transform_single_record(np.vstack([X, X[:1]]))[1].sign
        assert (sign.stage, sign.order) == ("hierarchy", 2) and sign.certified

    def test_moment_and_spharm_records(self):
        X = _outlines(1)[0]
        efa = EllipticFourierAnalysis(
            n_harmonics=6, registration="moment", sign_method="codomain"
        )
        assert efa._transform_single_record(X)[1].sign.stage == "codomain"
        auto = EllipticFourierAnalysis(n_harmonics=6, registration="moment")
        assert auto._transform_single_record(X)[1].sign is None
        coeffs = _spharm_coefficients(1)
        for sign_method, stage in (("parameter", "parameter"), ("shape", "skewness")):
            reg = SphericalHarmonicRegistration(sign_method=sign_method).fit(coeffs)
            assert reg._register_single(coeffs[0])[1].sign.stage == stage
        reg = SphericalHarmonicRegistration().fit(coeffs)  # "auto": the third moment
        assert reg._register_single(coeffs[0])[1].sign is None

    def test_dha_records(self):
        X, kw = _disk_surfaces(1)
        dha = DiskHarmonicAnalysis(n_harmonics=2, n_dim=3, sign_method="shape")
        sign = dha._transform_single(X[0], kw["r_theta"][0])[1].sign
        assert sign.stage == "skewness" and sign.certified
